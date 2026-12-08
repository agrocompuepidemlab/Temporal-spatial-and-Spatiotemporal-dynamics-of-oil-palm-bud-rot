import sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from config import *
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

ROWS=[(('Tumaco','Tenera'),['P1-12','P13-24','P25-36','P1-36']),(('Tumaco','Hybrid'),['P1-12','P13-24','P25-36','P1-36']),(('Villavicencio','Tenera'),['P1-12'])]
LAB={'P1-12':'Months 1–12','P13-24':'Months 13–24','P25-36':'Months 25–36','P1-36':'Months 1–36'}
def _asp(u):
    bx=L[u]['W'].bounds; return (bx[3]-bx[1]+6)/(bx[2]-bx[0]+6)
LEFT,RIGHT,WS=0.085,0.915,0.08
cw=W2*(RIGHT-LEFT)/(4+0.05+4*WS)
rh=[_asp(u)*cw for u,_ in ROWS]; gap=0.42; H=sum(rh)+2*gap+0.55
fig=plt.figure(figsize=(W2,H))
gsx=fig.add_gridspec(3,5,width_ratios=[1,1,1,1,0.05],height_ratios=rh,hspace=gap/np.mean(rh),wspace=WS,left=LEFT,right=RIGHT,top=1-0.3/H,bottom=0.25/H)
rows=[]
VM=max(np.nanmax(kr[(u,k)]['Z']) for u,ks in ROWS for k in ks)*1.02
for i,(u,ks) in enumerate(ROWS):
    D=L[u]; bx=D['W'].bounds
    vm=VM
    rw=[]
    for j in range(4):
        a=fig.add_subplot(gsx[i,j])
        if j>=len(ks): a.axis('off'); rw.append(None); continue
        k=ks[j]; q=kr[(u,k)]
        a.pcolormesh(q['gx']-bx[0],q['gy']-bx[1],q['Z'],cmap=CM_SEV,vmin=0,vmax=vm,shading='auto',rasterized=True)
        a.plot(*np.array(D['W'].exterior.coords).T-np.array([[bx[0]],[bx[1]]]),color='#8a8981',lw=0.5); mapax(a)
        a.set_xlim(-3,bx[2]-bx[0]+3); a.set_ylim(-3,bx[3]-bx[1]+3)
        r=R[(R.Locality==u[0])&(R.Genotype==u[1])&(R.set==k)].iloc[0]
        a.set_title(LAB[k],fontsize=6.8); a.set_xlabel(f"Pure nugget; uniform value = {np.nanmean(q['Z']):.2f}",fontsize=5.8,labelpad=1.5)
        if j==0: a.set_ylabel(UNITLAB[u].replace(' – ',' –\n'),fontsize=7,fontweight='bold',color=COL[u[1]]); scalebar(a,x0=4,y0=4,L=50)
        rw.append((a,None))
    rows.append(rw)
cax=fig.add_subplot(gsx[0:2,4]); cb=fig.colorbar(plt.cm.ScalarMappable(cmap=CM_SEV,norm=plt.Normalize(0,VM)),cax=cax); cb.ax.tick_params(labelsize=5.5); cb.set_label('Kriged AUDPS (% × month), common scale',fontsize=5.8); cb.outline.set_linewidth(0.4)
lt=iter('ABCDEFGHI'); rows=[[None if it is None else (it[0],next(lt)) for it in rw] for rw in rows]
letters_grid(fig,rows); save(fig,'FigureS6')
