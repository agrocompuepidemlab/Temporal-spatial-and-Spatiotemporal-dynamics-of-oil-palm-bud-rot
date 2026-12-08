import sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from config import *
import numpy as np, pandas as pd, pickle
from figstyle import *
from shapely import contains_xy
L=pickle.load(open(PROC+'/lattice.pkl','rb'))
U3=[('Tumaco','Tenera'),('Tumaco','Hybrid'),('Villavicencio','Tenera')]
PER=[('1–12',1,12),('13–24',13,24),('25–36',25,36),('1–36',1,36)]
def loocv(xy):
    best=None
    for h in np.arange(8,61,2):
        d2=((xy[:,None,:]-xy[None,:,:])**2).sum(-1); K=np.exp(-d2/(2*h*h))/(2*np.pi*h*h); np.fill_diagonal(K,0)
        ll=np.sum(np.log(K.sum(1)/(len(xy)-1)+1e-300))
        if best is None or ll>best[1]: best=(h,ll)
    return best[0]
BW={}
# common extent per unit; figure with equal-scale maps across columns
MB=16; MG=3
asp=[]
for u in U3:
    bx=L[u]['W'].bounds; asp.append((bx[3]-bx[1]+MG+MB)/(bx[2]-bx[0]+2*MG))
cw=(W2*0.86)/4; hts=[a*cw for a in asp]; H=sum(hts)+0.36*3+0.25
fig=plt.figure(figsize=(W2,H)); gsx=fig.add_gridspec(3,5,width_ratios=[1,1,1,1,0.05],height_ratios=asp,hspace=0.25,wspace=0.06,left=0.1,right=0.93,top=1-0.22/H,bottom=0.25/H)
ax=np.array([[fig.add_subplot(gsx[i,j]) for j in range(4)] for i in range(3)]); cax=[fig.add_subplot(gsx[i,4]) for i in range(3)]
for i,u in enumerate(U3):
    D=L[u]; c=D['cases']; nodes=D['nodes']; W=D['W']; bx=W.bounds; h=loocv(nodes[c.node.values]); BW[u]=h
    gx,gy=np.meshgrid(np.arange(bx[0],bx[2],2.5),np.arange(bx[1],bx[3],2.5)); ins=contains_xy(W,gx,gy)
    Z={}
    for lab,a_,b_ in PER:
        xy=nodes[c[(c['first']>=a_)&(c['first']<=b_)].node.values]
        if len(xy)==0: Z[lab]=(np.where(ins,0.,np.nan),xy); continue
        d2=(gx[...,None]-xy[:,0])**2+(gy[...,None]-xy[:,1])**2
        z=(np.exp(-d2/(2*h*h))/(2*np.pi*h*h)).sum(-1)*1e4; Z[lab]=(np.where(ins,z,np.nan),xy)
    vmax_a=np.nanmax(Z['1–36'][0])
    for j,(lab,a_,b_) in enumerate(PER):
        a=ax[i,j]; z,xy=Z[lab]; vm=vmax_a
        im=a.pcolormesh(gx-bx[0],gy-bx[1],z,cmap=CM_INC,vmin=0,vmax=vm,shading='auto',rasterized=True)
        a.plot(*np.array(W.exterior.coords).T-np.array([[bx[0]],[bx[1]]]),color='#8a8981',lw=0.5)
        if len(xy): a.scatter(xy[:,0]-bx[0],xy[:,1]-bx[1],s=4,color='white',edgecolor=INK,lw=0.4,zorder=3)
        mapax(a); a.set_xlim(-MG,bx[2]-bx[0]+MG); a.set_ylim(-MB,bx[3]-bx[1]+MG)
        a.set_xlabel(f'n = {len(xy)} cases',fontsize=6,labelpad=1.5)
        if i==0: a.set_title(f'Months {lab}')
        if j==0: a.set_ylabel(UNITLAB[u].replace(' – ',' –\n')+f'\n(h = {h:.0f} m)',fontsize=7)
        if j==0: scalebar(a,x0=4,y0=-MB+4,L=50)
    cb=fig.colorbar(im,cax=cax[i]); cb.ax.tick_params(labelsize=5.5,width=0.5,length=2); cb.outline.set_linewidth(0.4); cb.set_label('Cases/ha',fontsize=6)
pickle.dump(BW,open(PROC+'/kde.pkl','wb')); print(BW)
letters_grid(fig,[[(ax[i,j],'ABCDEFGHIJKL'[i*4+j]) for j in range(4)] for i in range(3)])
save(fig,'Figure3')
