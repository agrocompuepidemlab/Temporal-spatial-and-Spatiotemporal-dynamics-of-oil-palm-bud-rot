import sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from config import *
import numpy as np, pandas as pd, pickle
from figstyle import *
from matplotlib.lines import Line2D
from matplotlib.colors import LinearSegmentedColormap, to_rgb
X=pickle.load(open(PROC+'/spinc3.pkl','rb')); R=X['R']; C=X['curves']; FR=X['freq']; RES=X['res']
U3=[('Tumaco','Tenera'),('Tumaco','Hybrid'),('Villavicencio','Tenera')]
def std(c,fn):
    half=(c['hi']-c['lo'])/2; half=np.maximum(half,0.5 if fn=='L' else 0.03); return np.clip((c['obs']-c['mu'])/half,-4,4)
def pfmt(p): return '< 0.01' if p<0.01 else f'= {p:.2f}'
def shade(col,f):  # f in 0..1 -> lighter
    c=np.array(to_rgb(col)); return tuple(1-(1-c)*f)
PER=[('P1-12','Year 1 (months 1–12)',0.35,':'),('P13-24','Year 2 (13–24)',0.6,'--'),('P25-36','Year 3 (25–36)',0.85,'-.'),('P1-36','Months 1–36',1.0,'-')]
DIV=LinearSegmentedColormap.from_list('div',['#2a6f97','#a9cbe0','#f2f1ec','#e8b48f','#b5461b'])
fig=plt.figure(figsize=(W2,9.3))
gs=fig.add_gridspec(5,3,height_ratios=[1,1,1.15,0.95,0.85],hspace=0.55,wspace=0.3,top=0.95,bottom=0.045,left=0.1,right=0.9)
ax=np.array([[fig.add_subplot(gs[i,j]) for j in range(3)] for i in range(5)])
for j,u in enumerate(U3):
    col=COL[u[1]]
    # row 1: L by period
    a=ax[0,j]; a.axhspan(-1,1,color='#ecebe5',lw=0); a.axhline(0,color=MUTED,lw=0.5,ls=':'); txt=[]
    for k,lab,f,ls in PER:
        if (u[0],u[1],k,'L') not in C: continue
        a.plot(R,std(C[(u[0],u[1],k,'L')],'L'),color=shade(col,f),ls=ls if k!='P1-36' else '-',lw=1.6 if k=='P1-36' else 1.0)
        p=RES[(RES.Locality==u[0])&(RES.Genotype==u[1])&(RES.set==k)].L_P.iloc[0]
        txt.append(f"{ {'P1-12':'Y1','P13-24':'Y2','P25-36':'Y3','P1-36':'1–36'}[k]}: P {pfmt(p)}")
    a.text(0.97,0.04,'\n'.join(txt),transform=a.transAxes,ha='right',va='bottom',fontsize=5.6)
    a.set_title(UNITLAB[u],fontweight='bold',color=col); a.set_ylim(-4.2,4.2); a.set_xlim(0,60); grid(a); a.set_xlabel('Distance r (m)')
    # row 2: F and G, months 1-36
    a=ax[1,j]; a.axhspan(-1,1,color='#ecebe5',lw=0); a.axhline(0,color=MUTED,lw=0.5,ls=':')
    r=RES[(RES.Locality==u[0])&(RES.Genotype==u[1])&(RES.set=='P1-36')].iloc[0]
    a.plot(R,std(C[(u[0],u[1],'P1-36','G')],'G'),color=col,lw=1.5,label='G(r)')
    a.plot(R,std(C[(u[0],u[1],'P1-36','F')],'F'),color=col,lw=1.2,ls=(0,(3,1.5)),label='F(r)')
    a.text(0.97,0.04,f'G: P {pfmt(r.G_P)}\nF: P {pfmt(r.F_P)}',transform=a.transAxes,ha='right',va='bottom',fontsize=5.6)
    a.set_ylim(-4.2,4.2); a.set_xlim(0,60); grid(a); a.set_xlabel('Distance r (m)')
    # row 3: monthly heatmap of L
    a=ax[2,j]; M=np.full((36,len(R)),np.nan)
    for m in range(1,37):
        kk=(u[0],u[1],f'M{m:02d}','L')
        if kk in C: M[m-1]=std(C[kk],'L')
    im=a.pcolormesh(R,np.arange(1,37),M,cmap=DIV,vmin=-4,vmax=4,shading='nearest',rasterized=True)
    a.set_facecolor('#d9d8d2'); a.set_xlim(0,60); a.set_ylim(0.5,36.5); a.set_yticks([1,12,24,36]); a.set_xlabel('Distance r (m)')
    for yy in [12.5,24.5]: a.axhline(yy,color='white',lw=0.6)
    # row 4: frequency distribution, months 1-36
    a=ax[3,j]; f=FR[(u[0],u[1],'P1-36')]
    a.bar(f['ks'],f['obs'],0.68,color=col,alpha=0.55 if u[0]=='Tumaco' else 0.35,edgecolor='none',label='Observed')
    a.plot(f['ks'],f['bin'],'o-',color=INK,ms=2.8,lw=0.9,label='Binomial'); a.plot(f['ks'],f['bb'],'s--',color=INK,mfc='white',ms=2.8,lw=0.9,label='Beta-binomial')
    a.text(0.97,0.95,f"D = {r.D:.2f}; θ = {r.theta:.3f}\nC(α): P {'< 0.001' if r.Tarone_P<0.001 else '= %.3f'%r.Tarone_P}",transform=a.transAxes,ha='right',va='top',fontsize=5.6)
    a.set_xticks(range(6)); a.set_xticklabels(['0','1','2','3','4','≥5']); grid(a); a.set_xlabel('Diseased palms per quadrat')
    # row 5: monthly D
    a=ax[4,j]; rr=RES[(RES.Locality==u[0])&(RES.Genotype==u[1])&RES.set.str.startswith('M')].copy(); rr['m']=rr.set.str[1:].astype(int); rr=rr.dropna(subset=['D'])
    a.axhline(1,color=MUTED,ls=':',lw=0.7); a.plot(rr.m,rr.D,color=col,lw=0.9,ls=LS[u[0]])
    sig=rr.Tarone_P<0.05
    a.plot(rr.m[~sig],rr.D[~sig],MK[u[0]],color=col,mfc='white',ms=2.8,mew=0.6,ls='')
    a.plot(rr.m[sig],rr.D[sig],MK[u[0]],color=col,mfc=col,ms=3.2,mew=0.6,ls='')
    a.set_xlim(1,36); a.set_xticks([1,12,24,36]); a.set_xlabel('Month (cumulative cases)'); grid(a); a.set_ylim(0.6,max(1.8,rr.D.max()*1.1))
ax[0,0].set_ylabel('L(r) − r\n(standardized deviation)'); ax[1,0].set_ylabel('G(r) and F(r)\n(standardized deviation)')
ax[2,0].set_ylabel('Month (cumulative cases)'); ax[3,0].set_ylabel('Quadrats (n)'); ax[4,0].set_ylabel('Index of dispersion, D')
ax[0,0].text(0.03,0.96,'aggregation ↑',transform=ax[0,0].transAxes,fontsize=5.6,color=MUTED,va='top')
ax[1,0].text(0.03,0.96,'G aggregation ↑\nF aggregation ↓',transform=ax[1,0].transAxes,fontsize=5.6,color=MUTED,va='top')
# legends at right
def rlegend(a,h,title=None):
    a.legend(handles=h,loc='center left',bbox_to_anchor=(1.02,0.5),fontsize=5.6,frameon=False,title=title,title_fontsize=5.8,handlelength=2.2)
rlegend(ax[0,2],[Line2D([],[],color=shade('#6e6d68',f),ls=(ls if k!='P1-36' else '-'),lw=1.6 if k=='P1-36' else 1.0,label=lab.replace(' (','\n(')) for k,lab,f,ls in PER]+[plt.Rectangle((0,0),1,1,fc='#ecebe5',label='95% envelope')])
rlegend(ax[1,2],[Line2D([],[],color='#6e6d68',lw=1.5,label='G(r)'),Line2D([],[],color='#6e6d68',lw=1.2,ls=(0,(3,1.5)),label='F(r)'),plt.Rectangle((0,0),1,1,fc='#ecebe5',label='95% envelope')])
cax=ax[2,2].inset_axes([1.06,0.08,0.06,0.84]); cb=fig.colorbar(im,cax=cax); cb.set_label('Standardized\nL(r) − r',fontsize=5.8); cb.ax.tick_params(labelsize=5.5); cb.outline.set_linewidth(0.4)
rlegend(ax[3,2],[plt.Rectangle((0,0),1,1,fc='#9a9993',label='Observed'),Line2D([],[],color=INK,marker='o',ms=2.8,label='Binomial'),Line2D([],[],color=INK,marker='s',mfc='white',ms=2.8,ls='--',label='Beta-\nbinomial')])
rlegend(ax[4,2],[Line2D([],[],color='#6e6d68',marker='o',ls='',ms=3.2,label='C(α) P < 0.05'),Line2D([],[],color='#6e6d68',marker='o',mfc='white',ls='',ms=2.8,label='C(α) P ≥ 0.05')])
letters_grid(fig,[[(ax[i,j],'ABCDEFGHIJKLMNO'[i*3+j]) for j in range(3)] for i in range(5)])
save(fig,'Figure4')
