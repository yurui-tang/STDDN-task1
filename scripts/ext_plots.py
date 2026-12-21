"""English paper figures generated only from audited CSVs. No tracking service or network."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

BASE=Path(sys.argv[1]); DEST=Path(sys.argv[2]);DEST.mkdir(parents=True,exist_ok=True)
plt.rcParams.update({'font.family':'Arial','font.size':8,'axes.linewidth':.65,'xtick.major.width':.6,
    'ytick.major.width':.6,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42,'svg.fonttype':'none',
    'axes.labelcolor':'#223040','text.color':'#223040','xtick.color':'#223040','ytick.color':'#223040',
    'legend.frameon':False,'axes.labelpad':3,'xtick.major.size':3,'ytick.major.size':3,'lines.linewidth':1.5})
C=['#176A97','#CA6226','#008976','#795391','#57636F']

def fig(name):
    for ext in ('pdf','svg','png'):plt.savefig(DEST/(name+'.'+ext),dpi=360,facecolor='white',bbox_inches='tight',pad_inches=.08)
    plt.close()

def frame(ax,title):
    ax.grid(axis='y',color='#e5eaee',linewidth=.5);ax.set_axisbelow(True)
    ax.set_title(title,loc='left',fontsize=9,fontweight='bold',pad=9)

def read(s):return pd.read_csv(BASE/(s+'.csv'))

def behavior():
    a=read('external_behavior');b=read('external_events')
    f,axs=plt.subplots(1,2,figsize=(7.05,2.45)); f.subplots_adjust(wspace=.38)
    for t,(k,label) in enumerate([('pool','Uniform'),('birth','Short-history'),('phase','V22')]):
        x=a[a.method==k];y=b[b.method==k]
        i=np.arange(3)
        axs[0].bar(i+.24*(t-1),[x[m].mean()*100 for m in ['density05','density1','density2']],.215,color=C[t],label=label)
        rates=[100*x.flow_abs_bins.sum()/x.flow_ref.sum(),100*y.xor.sum()/y.near.sum()]
        axs[1].bar(np.arange(2)+.24*(t-1),rates,.215,color=C[t]);
        for j,h in enumerate(rates):axs[1].text(j+.24*(t-1),h+.025,f'{h:.2f}',size=7,ha='center')
    frame(axs[0],'a   Grid occupancy');frame(axs[1],'b   Crossing and proximity diagnostics')
    axs[0].set_xticks(i,['0.5','1','2']);axs[0].set_xlabel('Grid cell width (m)');axs[0].set_ylabel('Normalized count error (%)');axs[0].set_ylim(bottom=0)
    axs[1].set_xticks([0,1],['Flow across bins','Proximity mismatch']);axs[1].set_ylim(0,1.05);axs[1].set_ylabel('Relative to reference counts (%)')
    f.legend(*axs[0].get_legend_handles_labels(),ncol=3,loc='lower center',bbox_to_anchor=(.5,-.23))
    fig('01_External_behavior')


def timing():
    a=read('macro').set_index('method'); cells=read('timing'); k=np.array([2,4,8,16,32]); x=np.arange(5)
    f,axs=plt.subplots(1,2,figsize=(7.05,2.65));f.subplots_adjust(wspace=.35)
    for index,(m,name) in enumerate([('dd','Adjacent DD'),('pool','Uniform'),('phase','V22')]):
        keys=[m if m=='pool' and n==8 else f'{m}-delta-{n}' for n in k]
        for ax,metric in zip(axs,('live_x','mm')):
            ax.plot(x,a.loc[keys,metric],color=C[index],marker=['s','^','o'][index],markersize=4.5,label=name,mec='white',mew=.5)
            ax.set_xticks(x,k);ax.set_xlabel('Refresh interval (frames)')
    axs[0].set_ylabel('Speedup vs. framewise reference (×)');axs[0].axhline(1,linestyle=':',color='#87929b',lw=.8)
    axs[1].set_ylabel('Mean displacement (mm)');axs[1].set_yscale('log');axs[1].axhline(1,ls=':',color='#87929b',lw=.8)
    frame(axs[0],'a   End-to-end speed');frame(axs[1],'b   Rollout fidelity')
    f.legend(*axs[0].get_legend_handles_labels(),ncol=3,loc='lower center',bbox_to_anchor=(.5,-.21));fig('02_Refresh_frontier')
    f,axs=plt.subplots(1,2,figsize=(7.05,2.7));f.subplots_adjust(wspace=.38)
    q=read('quality');order=['gc','ucy','eth','hotel']; x=np.arange(4)
    for j,(key,title) in enumerate([('pool','Uniform'),('birth','Short-history'),('phase-delta-8','V22')]):
        z=q[q.method==key]
        for i,d in enumerate(order):
            zz=z[z.dataset==d]; vals=zz.drift.to_numpy()*1000
            assert len(vals)==6
            axs[0].bar(i+(j-1)*.25,vals.mean(),.225,color=C[j],label=title if i==0 else None)
            axs[0].scatter(i+(j-1)*.25+np.linspace(-.055,.055,len(vals)),vals,c='#213039',s=5,edgecolors='white',lw=.3,zorder=5)
    frame(axs[0],'a   Original scenes, three training seeds');axs[0].set_ylabel('Mean displacement (mm)');axs[0].set_xticks(x,[d.upper() for d in order])
    for j,(m,name) in enumerate([('fused','Fused, exact history'),('phase-delta-8','V22')]):
        a=cells[cells.method==m].groupby('dataset').mean(numeric_only=True)
        b=cells[cells.method=='live'].groupby('dataset').mean(numeric_only=True)
        axs[1].bar(x+(j-.5)*.35,(b.ms/a.ms)[order],.315,label=name,color=C[4 if j==0 else 2])
    frame(axs[1],'b   Sources of acceleration');axs[1].set_xticks(x,[d.upper() for d in order]);axs[1].set_ylabel('Speedup vs. framewise reference (×)')
    for ax in axs:ax.legend(loc='upper center',bbox_to_anchor=(.5,-.14),ncol=3,fontsize=7,columnspacing=1.05,handlelength=1)
    fig('03_Teacher_weights')


def spdiff():
    q=read('spdiff');f,axs=plt.subplots(1,2,figsize=(7.05,2.45));f.subplots_adjust(wspace=.37)
    for j,(d,name) in enumerate([('gc','GC'),('ucy','UCY')]):
        for i,(k,l) in enumerate([('pool','Uniform'),('phase','V22')]):
            z=q[(q.method==k)&(q.dataset==d)].sort_values('seed')
            assert len(z)==3
            for ax,metric in zip(axs,['speed','mm']):
                a=z[metric].to_numpy();px=j+(i-.5)*.34
                ax.bar(px,float(a.mean()),.3,color=C[2*i],label=l if j==0 else None)
                ax.scatter(px+np.linspace(-.06,.06,len(a)),a,s=13,c='#19303f',edgecolors='white',lw=.45,zorder=4)
    axs[0].axhline(1,c='#424b55',ls='--',lw=.85)
    for ax in axs:ax.set_xticks([0,1],['GC','UCY'])
    frame(axs[0],'a   SPDiff pilot weights: speed');frame(axs[1],'b   SPDiff pilot weights: fidelity')
    axs[0].set_ylabel('Paired speedup vs. batched reference (×)');axs[1].set_ylabel('Mean displacement (mm)')
    f.legend(*axs[0].get_legend_handles_labels(),ncol=2,loc='lower center',bbox_to_anchor=(.5,-.16));fig('04_SPDiff_transfer')


if __name__=='__main__':
    for name in sys.argv[3:] or ['behavior','timing','spdiff']:
        {'behavior':behavior,'timing':timing,'spdiff':spdiff}[name]()
