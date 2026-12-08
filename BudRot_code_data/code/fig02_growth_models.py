import sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from config import *
from fig_temporal_base import *
from matplotlib.patches import Patch
E=pd.read_csv(PROC+'/eradication_monthly.csv')
UN=[('Tumaco','Tenera'),('Tumaco','Hybrid'),('Villavicencio','Tenera'),('Villavicencio','Hybrid')]
def ukw(u,lab=True):
    loc,gen=u; d=dict(color=COL[gen],marker=MK[loc],ms=2.3,mfc=COL[gen] if loc=='Tumaco' else 'white',mec=COL[gen],mew=0.6)
    if lab: d['label']=UNITLAB[u]
    return d
fig=plt.figure(figsize=(W2,7.0))
gt=fig.add_gridspec(3,3,hspace=0.16,wspace=0.26,top=0.895,bottom=0.075,left=0.115,right=0.99)
ax=np.array([[fig.add_subplot(gt[i,j]) for j in range(3)] for i in range(3)])
for i,var in enumerate(['CI','CSI','AUDPS']):
    for j,u in enumerate(U3):
        a=ax[i,j]; loc,gen=u; y=V[u][var]; col=COL[gen]
        b,bp=bestpar(loc,gen,var); K=b.K; top=max(y.max(),K if K<=2*y.max() else y.max())*1.16
        for (a0,a1,lab),sh in zip(phases(loc,gen,var),PHC):
            a.axvspan(a0,a1,color=sh,lw=0,zorder=0); a.text((a0+a1)/2,0.975,lab,transform=a.get_xaxis_transform(),ha='center',va='top',fontsize=6.3,fontweight='bold',color=MUTED)
        for m,(ls,lw) in MS.items():
            if m==b.Model: continue
            r=F[(F.Locality==loc)&(F.Genotype==gen)&(F.Variable==var)&(F.Model==m)].iloc[0]
            pr=[r.y0,r.r] if m=='Exponential' else [r.y0,r.r,r.K]; yy=FN[m](tt,*pr); yy=np.where(yy>top,np.nan,yy)
            a.plot(tt,yy,color='#8a8984',lw=lw,ls=ls,zorder=2)
        a.plot(tt,FN[b.Model](tt,*bp),color=col,lw=1.7,zorder=3)
        if K<=2*y.max():
            a.axhline(K,color=col,lw=0.6,ls=(0,(1,1.5)),zorder=1); a.text(1.6,K,f'K = {K:.1f}',fontsize=5.8,color=col,va='bottom',ha='left',path_effects=HALO)
        a.plot(t,y,MK[loc],color=col,mfc=col if loc=='Tumaco' else 'white',mec=col,ms=2.8,mew=0.7,ls='',zorder=4)
        bx,by,ha,va=(0.03,0.78,'left','top') if j==2 else (0.97,0.06,'right','bottom')
        a.text(bx,by,f'{b.Model}: $r_G$ = {b.r:.3f}\nR$^2$ = {b.R2:.3f}; $w_i$ = {b.w:.2f}',transform=a.transAxes,fontsize=5.8,va=va,ha=ha,bbox=dict(boxstyle='round,pad=0.25',fc='white',ec='#cfcec8',lw=0.5),zorder=5)
        a.set_ylim(0,top); a.set_xlim(1,T); a.set_xticks([1,6,12,18,24,30,36]); grid(a)
        if i<2: a.set_xticklabels([])
        else: a.set_xlabel('Month (1 = Sep 2011)')
        if i==0: a.set_title(UNITLAB[u],fontweight='bold',color=col)
        if j==0:
            a.set_ylabel(VL[var])
h1=[Line2D([],[],marker='o',ls='',color=INK,ms=3,label='Observed'),Line2D([],[],color=INK,lw=1.7,label='Best model (Gompertz)'),Line2D([],[],color=INK,lw=0.6,ls=(0,(1,1.5)),label='Asymptote K')]+[Line2D([],[],color='#8a8984',ls=MS[m][0],lw=0.9,label=m) for m in ['Exponential','Monomolecular','Logistic']]
h2=[Patch(fc=PHC[0],ec='#bdbcb5',lw=0.4,label='Phase I – early (y < 0.21K)'),Patch(fc=PHC[1],ec='#bdbcb5',lw=0.4,label='Phase II – intermediate (0.21K–0.79K)'),Patch(fc=PHC[2],ec='#bdbcb5',lw=0.4,label='Phase III – late (y > 0.79K)')]
fig.legend(handles=h1,loc='upper center',ncol=6,bbox_to_anchor=(0.54,1.0),handlelength=2.2,columnspacing=1.0)
fig.legend(handles=h2,loc='upper center',ncol=3,bbox_to_anchor=(0.54,1-0.2/7.0),handlelength=1.4,columnspacing=1.2,fontsize=6.2)
letters_grid(fig,[[(ax[i,j],'ABCDEFGHI'[i*3+j]) for j in range(3)] for i in range(3)])
fig.canvas.draw(); rr=fig.canvas.get_renderer(); inv=fig.transFigure.inverted()
x0=min(inv.transform([[ax[i,0].get_tightbbox(rr).x0,0]])[0][0] for i in range(3))
for i,var in enumerate(['CI','CSI','AUDPS']):
    p=ax[i,0].get_position(); fig.text(x0-0.012,(p.y0+p.y1)/2,ROWT[var],rotation=90,ha='right',va='center',fontsize=7.5,fontweight='bold')
save(fig,'Figure2')
