// One warp per receiver, evaluating all 32 channels of STDDN's obstacle branch.
#include <cuda_runtime.h>
__device__ float act(float x){return x/(1.f+expf(-x));}
__device__ float dot32(float x,const float*w,float b){
  int l=threadIdx.x%32;
  #pragma unroll
  for(int q=0;q<32;q++) b=fmaf(__shfl_sync(0xffffffff,x,q),w[32*q+l],b);
  return b;
}
__global__ void obs_layer(int n,const float2*p,const float2*obs,const float*s,const int*ids,const float*w,float*y){
  int i=(blockIdx.x*blockDim.x+threadIdx.x)/32,l=threadIdx.x%32;
  if(i>=n||!isfinite(p[i].x))return;
  const float *e=w+96,*f=e+34*32,*u=f+33*32,*z=u+65*32;
  float h=w[l]+w[l+32]*s[8*i+1]+w[l+64]*s[8*i+2];
  float bias=dot32(h,e,e[33*32+l]);float sum=0;
  int k=(int)s[8*i];
  for(int q=0;q<k;q++){
    float2 o=obs[ids[5*i+q]];
    float dx=p[i].x-o.x,dy=p[i].y-o.y,r=sqrtf(dx*dx+dy*dy);
    sum+=act(dot32(act(bias+r*e[32*32+l]),f,f[32*32+l]));
  }
  float t=act(dot32(sum,u+32*32,dot32(h,u,u[64*32+l])));
  y[32*i+l]=h+dot32(t,z,z[32*32+l]);
}
extern "C" int obs_apply(int n,float2*p,float2*obs,float*s,int*ids,float*w,float*y,cudaStream_t stream){
  obs_layer<<<(n+3)/4,128,0,stream>>>(n,p,obs,s,ids,w,y);
  return (int)cudaPeekAtLastError();
}
