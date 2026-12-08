import sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from config import *
import numpy as np, pandas as pd, pickle
from figstyle import *
X=pickle.load(open(PROC+'/spinc3.pkl','rb')); R=X['R']; C=X['curves']; FR=X['freq']; RES=X['res']
U3=[('Tumaco','Tenera'),('Tumaco','Hybrid'),('Villavicencio','Tenera')]
FL={'L':'L(r) − r','F':'F(r)','G':'G(r)'}
def std(c,fn):
    half=(c['hi']-c['lo'])/2; half=np.maximum(half,0.5 if fn=='L' else 0.03); return np.clip((c['obs']-c['mu'])/half,-4,4)
def kfg_row(ax,key,fns=('L','F','G')):
    for j,fn in enumerate(fns):
        a=ax[j]; ps=[]; a.axhspan(-1,1,color='#ecebe5',lw=0); a.axhline(0,color=MUTED,lw=0.5,ls=':')
        ys=[]
        for u in U3:
            k=(u[0],u[1],key,fn)
            if k in C:
                pv=RES[(RES.Locality==u[0])&(RES.Genotype==u[1])&(RES.set==key)][f'{fn}_P'].iloc[0]
                yv=std(C[k],fn); ys.append(yv)
                a.plot(R,yv,color=COL[u[1]],ls=LS[u[0]],lw=1.3,label=UNITLAB[u])
                ps.append(f'{u[1][:3]}.–{u[0][:3]}.: P = {pv:.3f}')
        far=R>=28; lo_busy=any((y[far]<-1.6).any() for y in ys); hi_busy=any((y[far]>1.6).any() for y in ys)
        top=(fn=='F' and not hi_busy) or (fn!='F' and lo_busy and not hi_busy)
        a.text(0.97,0.96 if top else 0.04,'\n'.join(ps),transform=a.transAxes,ha='right',va='top' if top else 'bottom',fontsize=5.6,color=INK,path_effects=HALO)
        a.set_ylim(-4.2,4.2); a.set_xlim(0,60); grid(a)
        a.set_title(FL[fn]); a.set_xlabel('Distance r (m)')
        if j==0: a.set_ylabel('Standardized deviation\nfrom random infection')
    for j,fn in enumerate(fns):
        up=fn!='F'; ax[j].text(0.02,0.97 if up else 0.03,'aggregation '+('↑' if up else '↓'),transform=ax[j].transAxes,fontsize=5.8,color=MUTED,va='top' if up else 'bottom')
def freq_panel(a,u,key,ylab=True,title=True):
    f=FR[(u[0],u[1],key)]; r=RES[(RES.Locality==u[0])&(RES.Genotype==u[1])&(RES.set==key)].iloc[0]
    a.bar(f['ks'],f['obs'],0.68,color=COL[u[1]],alpha=0.35 if u[0]=='Villavicencio' else 0.55,edgecolor='none',label='Observed')
    a.plot(f['ks'],f['bin'],'o-',color=INK,ms=3,lw=0.9,label='Binomial')
    a.plot(f['ks'],f['bb'],'s--',color=INK,mfc='white',ms=3,lw=0.9,label='Beta-binomial')
    a.text(0.97,0.95,f"D = {r.D:.2f}\nθ = {r.theta:.3f}\nC(α) P {"< 0.001" if r.Tarone_P<0.001 else "= %.3f"%r.Tarone_P}\n{r.best}",transform=a.transAxes,ha='right',va='top',fontsize=5.8)
    a.set_xticks(range(6)); a.set_xticklabels(['0','1','2','3','4','≥5']); grid(a)
    if title: a.set_title(UNITLAB[u])
    a.set_xlabel('Diseased palms per quadrat')
    if ylab: a.set_ylabel('Quadrats (n)')

from matplotlib.colors import LinearSegmentedColormap as _LSC
PER=[('P1-12','Year 1 (months 1–12)'),('P13-24','Year 2 (months 13–24)'),('P25-36','Year 3 (months 25–36)')]
# ---- S2: F and G by year (L by year is in Figure 4A–C)
fig,ax=plt.subplots(3,2,figsize=(W2*0.78,6.0))
for i,(k,lab) in enumerate(PER):
    kfg_row(ax[i],k,fns=('F','G'))
    for j in range(2):
        if i>0: ax[i,j].set_title('')
        if i<2: ax[i,j].set_xlabel('')
    ax[i,0].set_ylabel(f'{lab}\nstandardized deviation')
h,l=ax[0,1].get_legend_handles_labels(); fig.legend(h,l,loc='upper center',ncol=3,bbox_to_anchor=(0.5,1.0),handlelength=2.4)
plt.tight_layout(rect=(0,0,1,0.955),h_pad=1.0)
letters_grid(fig,[[(ax[i,j],'ABCDEF'[i*2+j]) for j in range(2)] for i in range(3)]); save(fig,'FigureS2')
# ---- S3: monthly F and G (monthly L is in Figure 4G–I)
cm=_LSC.from_list('g2',plt.get_cmap('Greys')(np.linspace(0.25,1,64)))
fig=plt.figure(figsize=(W2*0.8,6.0)); gsx=fig.add_gridspec(3,3,width_ratios=[1,1,0.05],hspace=0.25,wspace=0.28,left=0.15,right=0.9,top=0.95,bottom=0.08)
ax=np.array([[fig.add_subplot(gsx[i,j]) for j in range(2)] for i in range(3)])
for i,u in enumerate(U3):
    for j,fn in enumerate(['F','G']):
        a=ax[i,j]; a.axhspan(-1,1,color='#ecebe5',lw=0); a.axhline(0,color=MUTED,lw=0.5,ls=':')
        for m in range(1,37):
            k=(u[0],u[1],f'M{m:02d}',fn)
            if k in C: a.plot(R,std(C[k],fn),color=cm((m-1)/35),lw=0.7)
        a.set_ylim(-4.2,4.2); a.set_xlim(0,60); grid(a)
        if i==0: a.set_title(FL[fn])
        if j==0: a.set_ylabel(f'{UNITLAB[u]}\nstandardized deviation')
        if i==2: a.set_xlabel('Distance r (m)')
        else: a.set_xticklabels([])
cax=fig.add_subplot(gsx[:,2]); sm=plt.cm.ScalarMappable(cmap=cm,norm=plt.Normalize(1,36)); cb=fig.colorbar(sm,cax=cax); cb.set_label('Month (cumulative cases)'); cb.outline.set_linewidth(0.4)
letters_grid(fig,[[(ax[i,j],'ABCDEF'[i*2+j]) for j in range(2)] for i in range(3)]); save(fig,'FigureS3')
# ---- S4: monthly theta and C(alpha) P (monthly D is in Figure 4M–O)
fig,ax=plt.subplots(1,2,figsize=(W2*0.78,2.4))
for u in U3:
    r=RES[(RES.Locality==u[0])&(RES.Genotype==u[1])&RES.set.str.startswith('M')].copy(); r['m']=r.set.str[1:].astype(int); r=r.dropna(subset=['D'])
    kw=dict(color=COL[u[1]],ls=LS[u[0]],marker=MK[u[0]],ms=2.3,lw=1.0,mfc=COL[u[1]] if u[0]=='Tumaco' else 'white',mew=0.6)
    ax[0].plot(r.m,r.theta,label=UNITLAB[u],**kw); ax[1].plot(r.m,r.Tarone_P,**kw)
ax[1].axhline(0.05,color=MUTED,ls=':',lw=0.7); ax[1].text(1.4,0.065,'P = 0.05',ha='left',va='bottom',fontsize=5.6,color=MUTED)
for a,yl in zip(ax,['Beta-binomial aggregation, θ','P value, C(α) test']): a.set_ylabel(yl); a.set_xlabel('Month (cumulative cases)'); a.set_xticks([1,6,12,18,24,30,36]); a.set_xlim(1,36); grid(a)
h_,l_=ax[0].get_legend_handles_labels(); fig.legend(h_,l_,loc='upper center',ncol=3,bbox_to_anchor=(0.5,1.0),handlelength=2.4)
plt.tight_layout(rect=(0,0,1,0.87)); letters_grid(fig,[list(zip(ax,'AB'))]); save(fig,'FigureS4')
# ---- S5: frequency distributions by year (months 1–36 in Figure 4J–L)
fig,ax=plt.subplots(3,3,figsize=(W2,5.8))
for i,u in enumerate(U3):
    for j,(k,lab) in enumerate(PER):
        a=ax[i,j]
        if (u[0],u[1],k) in FR: freq_panel(a,u,k,ylab=j==0,title=False)
        else: a.text(0.5,0.5,'< 3 cases',transform=a.transAxes,ha='center'); a.set_xticks([])
        if i==0: a.set_title(lab)
        if j==0: a.set_ylabel(f'{UNITLAB[u]}\nQuadrats (n)')
        if i<2: a.set_xlabel('')
h_,l_=ax[0,0].get_legend_handles_labels(); fig.legend(h_,l_,loc='upper center',ncol=3,bbox_to_anchor=(0.5,1.0))
plt.tight_layout(rect=(0,0,1,0.96),h_pad=0.8); letters_grid(fig,[[(ax[i,j],'ABCDEFGHI'[i*3+j]) for j in range(3)] for i in range(3)]); save(fig,'FigureS5')
