import sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from config import *
import numpy as np, pandas as pd, pickle
from figstyle import *
from shapely import contains_xy
rng=np.random.default_rng(9)
SM=pickle.load(open(PROC+'/sim.pkl','rb')); out=SM['out']; c18=SM['c18']; Ntot=SM['Ntot']
X=pickle.load(open(PROC+'/temporal3.pkl','rb')); V=X['VARS']; Bm=X['B']
def gomp(t,y0,r,K): return K*np.exp(np.log(y0/K)*np.exp(-r*t))
T=36; H=24; t=np.arange(1,T+1); tt=np.arange(1,T+H+1)
UT=[tuple(u.split('|')) for u in SM['units']]
_L=pickle.load(open(PROC+'/lattice.pkl','rb'))
def _asp(u):
    bx=_L[u]['W'].bounds; return (bx[3]-bx[1])/(bx[2]-bx[0])
_cw3=W2*0.86*(1/3.2)
_r3=max(_asp(u) for u in [('Tumaco','Tenera'),('Tumaco','Hybrid'),('Villavicencio','Tenera')])*_cw3
hr=[1.75,0.6,1.85,0.84,_r3]; _H=sum(hr)+0.5+0.3
fig=plt.figure(figsize=(W2,_H)); _g=fig.add_gridspec(5,4,height_ratios=hr,hspace=0,wspace=0.5,top=1-0.5/_H,bottom=0.3/_H)
class _G:
    def __getitem__(self,k):
        i,j=k; return _g[2*i,j]
gs=_G()
TOPS=[]
for k,u in enumerate(UT):
    a=fig.add_subplot(gs[0,k]); loc,gen=u; key=f'{loc}|{gen}'
    a.axvspan(T,T+H,color='#f3f2ee',lw=0)
    if u!=('Villavicencio','Hybrid'):
        b=Bm[(Bm.Locality==loc)&(Bm.Genotype==gen)&(Bm.Variable=='CI')].iloc[0]; a.plot(tt,gomp(tt,b.y0,b.r,b.K),color=INK,ls=':',lw=1.0,label='Gompertz extrapolation')
    for sc in ['baseline','eradication']:
        cur=np.array([(c18[key]+np.cumsum(r['new']))/Ntot[key]*100 for r in out[(key,sc)]])
        cur=np.hstack([np.full((len(cur),1),V[u]['CI'][-1]),cur]); x=np.arange(T,T+H+1); q=np.quantile(cur,[.05,.25,.5,.75,.95],0)
        a.fill_between(x,q[0],q[4],color=SC[sc],alpha=0.12,lw=0); a.fill_between(x,q[1],q[3],color=SC[sc],alpha=0.25,lw=0)
        a.plot(x,q[2],color=SC[sc],lw=1.4,label=f'{sc.capitalize()} (median, 50/90% PI)')
    a.plot(t,V[u]['CI'],MK[loc],color=COL[gen],mfc=COL[gen] if loc=='Tumaco' else 'white',ms=2.3,mew=0.6,ls='',label='Observed')
    a.set_title(UNITLAB[u],color=COL[gen],fontsize=7); TOPS.append(a); a.set_xticks([1,12,24,36,48,60]); a.set_xlim(1,60); grid(a)
    a.set_xlabel('Month'); a.set_ylim(0,None)
    if k==0: a.set_ylabel('Cumulative incidence (%)')
h,l=a.get_legend_handles_labels(); h0,l0=fig.axes[0].get_legend_handles_labels()
fig.legend(h0[:3],l0[:3],loc='upper center',ncol=3,bbox_to_anchor=(0.5,0.995))
# E: relative change eradication vs baseline
g2=gs[1,:].subgridspec(1,2,width_ratios=[2.6,1],wspace=0.62); a=fig.add_subplot(g2[0,0]); mets=[('new','New\ncases',lambda r:r['new'].sum()),('prev','Mean\nprevalence',lambda r:r['prev'].mean()),('sev','Mean severity\nindex',lambda r:r['sev'].mean()),('peak','Peak\nprevalence',lambda r:r['prev'].max())]
off=np.linspace(-0.27,0.27,4); rows=[]
for j,u in enumerate(UT):
    key=f'{u[0]}|{u[1]}'
    for m,(mk,lab,fn) in enumerate(mets):
        b=np.array([fn(r) for r in out[(key,'baseline')]]); e=np.array([fn(r) for r in out[(key,'eradication')]])
        # paired by posterior draw
        ch=(e.mean()/b.mean()-1)*100
        bs=[]; 
        for _ in range(500):
            ix=rng.integers(0,len(b),len(b)); bs.append((e[ix].mean()/b[ix].mean()-1)*100)
        lo,hi=np.quantile(bs,[.025,.975]); rows.append((key,lab,ch,lo,hi))
        a.errorbar(m+off[j],ch,yerr=[[ch-lo],[hi-ch]],fmt=MK[u[0]],color=COL[u[1]],mfc=COL[u[1]] if u[0]=='Tumaco' else 'white',ms=4,lw=1,capsize=1.5,mew=0.8,label=UNITLAB[u] if m==0 else None)
a.axhline(0,color=MUTED,lw=0.6,ls=':'); a.set_xticks(range(4)); a.set_xticklabels([l for _,l,_ in mets]); grid(a)
a.set_ylabel('Change with eradication\nvs. baseline (%)'); a.legend(ncol=4,loc='upper center',bbox_to_anchor=(0.5,-0.2),fontsize=5.8,columnspacing=1.2,handlelength=1.2,handletextpad=0.3); axE=a
# F: palms eradicated
c=fig.add_subplot(g2[0,1])
for j,u in enumerate(UT):
    key=f'{u[0]}|{u[1]}'; v=np.array([r['removed'] for r in out[(key,'eradication')]])/Ntot[key]*100
    q=np.quantile(v,[.05,.5,.95]); c.barh(j,q[1],color=COL[u[1]],alpha=0.85 if u[0]=='Tumaco' else 0.45,height=0.6)
    c.plot([q[0],q[2]],[j,j],color=INK,lw=0.9)
c.set_yticks(range(4)); c.set_yticklabels([UNITLAB[u].replace(' – ','\n') for u in UT],fontsize=5.8); c.invert_yaxis(); grid(c,'x')
c.set_xlabel('Palms eradicated,\nmonths 37–60 (%)'); axF=c

# G-I risk maps simulated infection probability maps (baseline), with secondary cases placed near sources
L=pickle.load(open(PROC+'/lattice.pkl','rb')); BW=pickle.load(open(PROC+'/kde.pkl','rb'))
B2=pickle.load(open(PROC+'/bayes2.pkl','rb')); sig=B2['res']['spatiotemporal']['sigma'].ravel()
gm=gs[2,:].subgridspec(1,3,wspace=0.1); ax=[fig.add_subplot(gm[0,i]) for i in range(3)]; PRS=[]
for i,u in enumerate(UT[:3]):
    key=f'{u[0]}|{u[1]}'; D=L[u]; nodes=D['nodes']; c=D['cases']; bx=D['W'].bounds; h=BW[u]
    xy=nodes[c.node.values]; d2=((nodes[:,None,:]-xy[None,:,:])**2).sum(-1); w=np.exp(-d2/(2*h*h)).sum(1); w=w/w.mean()+0.1
    sus0=np.ones(len(nodes),bool); sus0[c.node.values]=False; cnt=np.zeros(len(nodes)); scale=len(nodes)/Ntot[key]
    src0=c[c['last']>=T-2].node.values if 'last' in c else c.node.values
    for r in out[(key,'baseline')][:400]:
        sus=sus0.copy(); nsec=int(round(r['sec'].sum()*scale)); nend=int(round((r['new'].sum()-r['sec'].sum())*scale))
        if nend>0:
            p=w*sus; p/=p.sum(); pk=rng.choice(len(nodes),min(nend,sus.sum()),replace=False,p=p); sus[pk]=False; cnt[pk]+=1
        srcs=list(src0) if len(src0) else list(c.node.values)
        for _ in range(nsec):
            s=nodes[rng.choice(srcs)]+rng.normal(0,sig[rng.integers(len(sig))],2); d=np.hypot(*(nodes-s).T); d[~sus]=np.inf; j=np.argmin(d)
            if np.isfinite(d[j]): sus[j]=False; cnt[j]+=1
    PRS.append((u,nodes,bx,xy,cnt/400))
vmx=max(np.quantile(p[-1],0.995) for p in PRS)
for i,(u,nodes,bx,xy,pr) in enumerate(PRS):
    a=ax[i]
    sc_=a.scatter(nodes[:,0]-bx[0],nodes[:,1]-bx[1],c=pr,cmap=CM_PROB,vmin=0,vmax=vmx,s=2.4,lw=0)
    a.scatter(xy[:,0]-bx[0],xy[:,1]-bx[1],s=3,color='#c4441b',lw=0); mapax(a); scalebar(a,x0=4,y0=4,L=50)
    a.set_anchor('N'); a.set_title(UNITLAB[u],color=COL[u[1]])
cax=ax[2].inset_axes([1.04,0.05,0.045,0.9]); cb=fig.colorbar(sc_,cax=cax); cb.ax.tick_params(labelsize=5.5); cb.outline.set_linewidth(0.4); cb.set_label('P(diseased by month 60),\nbaseline scenario',fontsize=5.8)
ax[0].scatter([],[],s=6,color='#c4441b',label='Observed cases, months 1–36'); ax[0].legend(loc='upper left',bbox_to_anchor=(0,-0.02),fontsize=5.8,frameon=False,handletextpad=0.2)
letters_grid(fig,[list(zip(TOPS,'ABCD'))]); letters_grid(fig,[[(axE,'E'),(axF,'F')]])
letters_grid(fig,[list(zip(ax,'GHI'))])
save(fig,'Figure7')
