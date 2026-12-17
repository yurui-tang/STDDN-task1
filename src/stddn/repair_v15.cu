// FP32 frozen STDDN pedestrian EGNN. One subgroup per node, no edge tensors.
#include <cuda_runtime.h>
#include <math.h>
__device__ float silu(float x){return x/(1.f+expf(-x));}
template<int D> __device__ float dense(float x,const float *w,float b){
  int l=threadIdx.x%(D);
  unsigned mask=((1u<<D)-1)<<((threadIdx.x%32)-l);
  #pragma unroll
  for(int t=0;t<D;t++) b=fmaf(__shfl_sync(mask,x,t,D),w[t*D+l],b);
  return b;
}
template<int D> __device__ float scalar(float x,const float *w){
  int l=threadIdx.x%D; unsigned mask=((1u<<D)-1)<<((threadIdx.x%32)-l);
  x*=w[l];
  #pragma unroll
  for(int t=D/2;t;t/=2) x+=__shfl_xor_sync(mask,x,t,D);
  return x+w[D];
}
// W layout: offset, speed, acceleration, 2*(edge first,edge second,node first,node second), ax,xx
// Each dense map stores a transposed weight then the bias.
template<int D,bool FIRST,bool ALL> __global__ void layer(int n,const float2*p,const float2*v,const float2*a,const float*s,const int*ids,const float*w,const int*flags,float*h,float2*x,float*y){
  int i=(blockIdx.x*blockDim.x+threadIdx.x)/D,l=threadIdx.x%D;
  if(i>=n || !isfinite(p[i].x) || (!ALL&&!flags[i]))return;
  const int step=6*D*D+5*D;
  const float*e=w+3*D+(FIRST?0:step),*f=e+(2*D+2)*D,*u=f+(D+1)*D,*z=u+(2*D+1)*D;
  const float*fa=w+3*D+2*step,*fx=fa+(D+1)*D+D+1;
  auto embed=[&](int j){return w[l]+w[D+l]*s[8*j+1]+w[2*D+l]*s[8*j+2];};
  float hi=FIRST?embed(i):h[i*D+l];
  float2 pi=FIRST?p[i]:x[i];
  float bias=dense<D>(hi,e,e[(2*D+1)*D+l]);
  float sum=0,ax=0,ay=0;
  int k=(int)s[i*8];
  for(int q=0;q<k;q++){
    int j=ids[i*6+q];
    float hj=FIRST?embed(j):h[j*D+l];
    float2 pj=FIRST?p[j]:x[j];
    float dx=pj.x-pi.x,dy=pj.y-pi.y,r=sqrtf(dx*dx+dy*dy);
    float temp=silu(dense<D>(hj,e+D*D,bias)+r*e[2*D*D+l]);
    float m=silu(dense<D>(temp,f,f[D*D+l]));
    sum+=m;
    if(FIRST){float c=scalar<D>(silu(dense<D>(m,fx,fx[D*D+l])),fx+(D+1)*D);ax+=dx*c;ay+=dy*c;}
  }
  float q=silu(dense<D>(sum,u+D*D,dense<D>(hi,u,u[2*D*D+l])));
  float out=hi+dense<D>(q,z,z[D*D+l]);
  if(FIRST){
    h[i*D+l]=out;
    float c=scalar<D>(silu(dense<D>(hi,fa,fa[D*D+l])),fa+(D+1)*D);
    if(!l){float b=1.f/(k+1e-6f);x[i]=make_float2(pi.x+(v[i].x+(c*a[i].x+ax*b)),pi.y+(v[i].y+(c*a[i].y+ay*b)));}
  }else y[i*D+l]=out;
}
template<int D> __global__ void seed(int n,const float2*p,const float*s,const float*gate,int*flags,float thr){
  int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=n)return;
  float ds=s[i*8+1]-1.2f,da=s[i*8+2]-.4f,score=0.f;
  #pragma unroll
  for(int t=0;t<3*D;t++)score=fmaxf(score,fabsf(ds*gate[2*t]+da*gate[2*t+1]));
  flags[i]=isfinite(p[i].x)&&(thr<0?(s[8*i+1]>3.f||s[8*i+2]>4.f):score>thr);
  flags[3*n+i]=0;
}
__global__ void spread(int n,const int*ids,int*flags,int hop){
  int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=n)return;
  int m=flags[i];
  if(hop>0)for(int q=0;q<6;q++){int j=ids[i*6+q];if(j>=0)m|=flags[j];}
  flags[n+i]=m;
}
__global__ void close_set(int n,const int*ids,int*flags,int hop){
  int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=n)return;
  int m=flags[n+i];
  if(hop>1)for(int q=0;q<6;q++){int j=ids[i*6+q];if(j>=0)m|=flags[n+j];}
  flags[2*n+i]=m;
  if(!m)return;
  atomicExch(flags+3*n+i,1);
  for(int q=0;q<6;q++){int j=ids[i*6+q];if(j>=0)atomicExch(flags+3*n+j,1);}
}
template<int D,bool ALL> void run(int n,int hop,float thr,float2*p,float2*v,float2*a,float*s,int*ids,float*w,float*gate,int*flags,float*h,float2*x,float*y,cudaStream_t stream){
  if(!ALL){
    seed<D><<<(n+127)/128,128,0,stream>>>(n,p,s,gate,flags,thr);
    spread<<<(n+127)/128,128,0,stream>>>(n,ids,flags,hop);
    close_set<<<(n+127)/128,128,0,stream>>>(n,ids,flags,hop);
  }
  int blocks=(n*D+63)/64;
  layer<D,true,ALL><<<blocks,64,0,stream>>>(n,p,v,a,s,ids,w,flags+3*n,h,x,y);
  layer<D,false,ALL><<<blocks,64,0,stream>>>(n,p,v,a,s,ids,w,flags+2*n,h,x,y);
}
extern "C" int apply(int n,int d,int hop,float thr,float2*p,float2*v,float2*a,float*s,int*ids,float*w,float*gate,int*flags,float*h,float2*x,float*y,cudaStream_t stream){
  auto fn=d==8?(hop==3?run<8,true>:run<8,false>):(hop==3?run<16,true>:run<16,false>);
  fn(n,hop,thr,p,v,a,s,ids,w,gate,flags,h,x,y,stream);
  return (int)cudaPeekAtLastError();
}
