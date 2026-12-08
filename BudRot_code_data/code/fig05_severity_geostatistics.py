import sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from config import *
# ---- helpers shared with the severity maps (inlined)
import numpy as np, pandas as pd, pickle
from figstyle import *
from matplotlib.patches import Rectangle
G=pickle.load(open(PROC+'/geostat.pkl','rb')); R=G['R']; vg=G['vg']; kr=G['kr']
L=pickle.load(open(PROC+'/lattice.pkl','rb'))
S=np.load(PROC+'/S.npy'); SMAX=6
U3=[('Tumaco','Tenera'),('Tumaco','Hybrid'),('Villavicencio','Tenera')]
def sph(h,c0,c,a): return np.where(h<a,c0+c*(1.5*h/a-0.5*(h/a)**3),c0+c)
def exp_(h,c0,c,a): return c0+c*(1-np.exp(-3*h/a))
def gau(h,c0,c,a): return c0+c*(1-np.exp(-3*(h/a)**2))
VM={'spherical':sph,'exponential':exp_,'gaussian':gau}
def quad_values(u,a_,b_):
    D=L[u]; nodes=D['nodes']; c=D['cases']; inv=D['qinv']; nq=D['qcnt']; keep=D['qkeep']
    Sn=np.zeros((len(nodes),S.shape[1]))
    for _,r in c.iterrows(): Sn[int(r.node)]=S[int(r.id)]
    q=np.array([Sn[inv==k].sum(0) for k in range(len(D['quq']))])/(SMAX*nq[:,None])*100
    return q[:,a_-1:b_].sum(1), keep
def quad_map(a,u,a_,b_,vmax):
    D=L[u]; bx=D['W'].bounds; z,keep=quad_values(u,a_,b_)
    for k,qid in enumerate(D['quq']):
        if not keep[k]: continue
        i,j=qid//1000,qid%1000; x=D['minx']+i*D['qx']-bx[0]; y=D['miny']+j*D['qy']-bx[1]
        a.add_patch(Rectangle((x,y),D['qx'],D['qy'],facecolor=CM_SEV(min(z[k]/vmax,1)) if z[k]>0 else '#f7f6f2',edgecolor='white',lw=0.4))
    a.plot(*np.array(D['W'].exterior.coords).T-np.array([[bx[0]],[bx[1]]]),color='#8a8981',lw=0.5)
    mapax(a); a.set_xlim(-5,bx[2]-bx[0]+5); a.set_ylim(-5,bx[3]-bx[1]+5)
def vario(a,key,u,title=True,ylab=True):
    if (u,key) not in vg: a.text(0.5,0.5,'not estimable',transform=a.transAxes,ha='center',color=MUTED); return
    v=vg[(u,key)]; hh=np.linspace(0,125,250)
    a.scatter(v['h'],v['g'],s=6+v['n']/25,color=COL[u[1]],alpha=0.85,edgecolor='white',lw=0.4,zorder=3)
    f=v['F'][v['best']]; yy=np.full_like(hh,f['c0']) if v['best']=='pure nugget' else VM[v['best']](hh,f['c0'],f['c'],f['a'])
    a.plot(hh,yy,color=INK,lw=1.3)
    r=R[(R.Locality==u[0])&(R.Genotype==u[1])&(R.set==key)].iloc[0]
    txt=f"{v['best'].capitalize()}\nC$_0$/(C$_0$+C) = {r.nug_ratio:.0f}% ({r.dependence})"+('' if v['best']=='pure nugget' else f"\nRange = {r.range_m:.0f} m")
    a.text(0.97,0.05,txt,transform=a.transAxes,ha='right',va='bottom',fontsize=5.8)
    a.set_ylim(0,max(v['g'].max(),yy.max())*1.25); a.set_xlim(0,125); grid(a)
    a.set_xlabel('Lag distance h (m)')
    if ylab: a.set_ylabel('Semivariance γ(h)')

from matplotlib.colors import to_rgb
from matplotlib.lines import Line2D
def shade(col,f): c=np.array(to_rgb(col)); return tuple(1-(1-c)*f)
PER=[('P1-12','Y1',0.35,':'),('P13-24','Y2',0.6,'--'),('P25-36','Y3',0.85,'-.'),('P1-36','1–36',1.0,'-')]
TOP=[];MID=[];BOT=[]
def _asp(u,mb=5):
    bx=L[u]['W'].bounds; return (bx[3]-bx[1]+10)/(bx[2]-bx[0]+10)
LEFT,RIGHT,WS,HS=0.09,0.9,0.3,0.5
cw=W2*(RIGHT-LEFT)/(3+2*WS)
rows=[max(_asp(u) for u in U3)*cw, 1.75, _asp(('Villavicencio','Tenera'))*cw]
SP1,SP2=0.3,0.62   # inches: maps→semivariograms, semivariograms→kriging
hr=[rows[0],SP1,rows[1],SP2,rows[2]]; TOPm,BOTm=0.3,0.3; H=sum(hr)+TOPm+BOTm
fig=plt.figure(figsize=(W2,H))
_g=fig.add_gridspec(5,3,height_ratios=hr,hspace=0,wspace=WS,top=1-TOPm/H,bottom=BOTm/H,left=LEFT,right=RIGHT)
class _G:
    def __getitem__(self,k): i,j=k; return _g[2*i,j]
gs=_G()
vmax=max(np.quantile(quad_values(u,1,36)[0],0.98) for u in U3); hh=np.linspace(0,125,250)
for j,u in enumerate(U3):
    col=COL[u[1]]
    a=fig.add_subplot(gs[0,j]); quad_map(a,u,1,36,vmax); a.set_anchor('N'); scalebar(a,x0=4,y0=4,L=50); a.set_title(UNITLAB[u],color=col); TOP.append(a)
    if j==2: axs=a
    b=fig.add_subplot(gs[1,j]); ymax=0; txt=[]
    if j==2: bF=b
    for k,lab,f,ls in PER:
        if (u,k) not in vg: continue
        v=vg[(u,k)]; fb=v['F'][v['best']]
        yy=np.full_like(hh,fb['c0']) if v['best']=='pure nugget' else VM[v['best']](hh,fb['c0'],fb['c'],fb['a'])
        big=k=='P1-36'
        b.scatter(v['h'],v['g'],s=(5+v['n']/30) if big else 4,color=shade(col,f),edgecolor='white' if big else 'none',lw=0.3,zorder=3 if big else 2)
        b.plot(hh,yy,color=shade(col,f) if not big else INK,lw=1.4 if big else 0.9,ls=ls,zorder=4 if big else 2)
        ymax=max(ymax,v['g'].max(),yy.max())
        r=R[(R.Locality==u[0])&(R.Genotype==u[1])&(R.set==k)].iloc[0]
        txt.append(f"{lab}: "+('pure nugget' if v['best']=='pure nugget' else f"{v['best'].capitalize()}, {r.nug_ratio:.0f}%, {r.range_m:.0f} m"))
    tx,ty,tha,tva=(0.03,0.97,'left','top') if j==2 else (0.97,0.04,'right','bottom')
    b.text(tx,ty,'\n'.join(txt),transform=b.transAxes,ha=tha,va=tva,fontsize=5.5,bbox=dict(boxstyle='round,pad=0.2',fc='white',ec='none',alpha=0.8),zorder=6)
    b.set_ylim(0,ymax*(1.45 if j==2 else 1.15)); b.set_xlim(0,125); grid(b); b.set_xlabel('Lag distance h (m)')
    if j==0: b.set_ylabel('Semivariance γ(h)\nof ln(1 + AUDPS)')
    MID.append(b)
cax=axs.inset_axes([1.06,0.05,0.05,0.9]); sm=plt.cm.ScalarMappable(cmap=CM_SEV,norm=plt.Normalize(0,vmax)); cb=fig.colorbar(sm,cax=cax); cb.set_label('AUDPS per quadrat\n(% × month)',fontsize=5.8); cb.ax.tick_params(labelsize=5.5); cb.outline.set_linewidth(0.4)
lg=[Line2D([],[],color=shade('#6e6d68',f),ls=ls,marker='o',ms=2.5,lw=1.4 if k=='P1-36' else 0.9,label={'Y1':'Year 1','Y2':'Year 2','Y3':'Year 3','1–36':'Months 1–36'}[lab]) for k,lab,f,ls in PER]
bF.legend(handles=lg,loc='center left',bbox_to_anchor=(1.02,0.5),fontsize=5.6,frameon=False,handlelength=3.4)
# row 3: kriging, Tenera - Villavicencio
u=('Villavicencio','Tenera'); D=L[u]; bx=D['W'].bounds
ks=[('P13-24','Year 2 (months 13–24)'),('P25-36','Year 3 (months 25–36)'),('P1-36','Months 1–36')]
vm=max(np.nanmax(kr[(u,k)]['Z']) for k,_ in ks)
c18=D['cases']
for j,(k,lab) in enumerate(ks):
    a=fig.add_subplot(gs[2,j]); q=kr[(u,k)]
    a.pcolormesh(q['gx']-bx[0],q['gy']-bx[1],q['Z'],cmap=CM_SEV,vmin=0,vmax=vm,shading='auto',rasterized=True)
    a.plot(*np.array(D['W'].exterior.coords).T-np.array([[bx[0]],[bx[1]]]),color='#8a8981',lw=0.5); mapax(a); a.set_anchor('N'); BOT.append(a)
    r=R[(R.Locality==u[0])&(R.Genotype==u[1])&(R.set==k)].iloc[0]
    a.set_title(lab,fontsize=6.8); a.set_xlabel(f"{r.model.capitalize()}; C$_0$/(C$_0$+C) = {r.nug_ratio:.0f}%; range = {r.range_m:.0f} m",fontsize=5.8,labelpad=2)
    a.xaxis.label.set_visible(True)
    if j==0: scalebar(a,x0=4,y0=4,L=50)
    if j==0: a.set_ylabel('Tenera – Villavicencio\nkriged AUDPS',fontsize=7,fontweight='bold',color=COL['Tenera'])
    if j==2: cax=a.inset_axes([1.06,0.05,0.05,0.9]); cb=fig.colorbar(plt.cm.ScalarMappable(cmap=CM_SEV,norm=plt.Normalize(0,vm)),cax=cax); cb.set_label('Kriged AUDPS\n(% × month)',fontsize=5.8); cb.ax.tick_params(labelsize=5.5); cb.outline.set_linewidth(0.4)
letters_grid(fig,[list(zip(TOP,'ABC')),list(zip(MID,'DEF')),list(zip(BOT,'GHI'))])
save(fig,'Figure5')
