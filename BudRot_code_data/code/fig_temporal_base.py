import sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from config import *
import numpy as np, pandas as pd, pickle
from figstyle import *
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
X=pickle.load(open(PROC+'/temporal3.pkl','rb')); V=X['VARS']; F=X['F']; B=X['B']; PH=X['PH']
T=36; t=np.arange(1,T+1); tt=np.linspace(1,T,300)
def expo(t,y0,r): return y0*np.exp(r*t)
def mono(t,y0,r,K): return K-(K-y0)*np.exp(-r*t)
def logi(t,y0,r,K): return K/(1+(K-y0)/y0*np.exp(-r*t))
def gomp(t,y0,r,K): return K*np.exp(np.log(y0/K)*np.exp(-r*t))
FN={'Exponential':expo,'Monomolecular':mono,'Logistic':logi,'Gompertz':gomp}
MS={'Exponential':((0,(1,2.4)),1.0),'Monomolecular':('-.',0.8),'Logistic':('--',0.8),'Gompertz':('-',0.8)}
ROWT={'CI':'Incidence','CSI':'Severity','AUDPS':'Accumulated severity'}
VL={'CI':'Cumulative incidence, I(t) (%)','CSI':'Cumulative severity\nindex, CSI(t) (%)','AUDPS':'Cumulative AUDPS\n(% × month)'}
PHC=['#f4f3ee','#e6e5de','#d6d5cc']
U3=[('Tumaco','Tenera'),('Tumaco','Hybrid'),('Villavicencio','Tenera')]
def phases(loc,gen,var):
    p=PH[(PH.Locality==loc)&(PH.Genotype==gen)&(PH.Variable==var)].sort_values('Phase')
    out=[]
    for k,(_,r) in enumerate(p.iterrows()):
        if r.n>0 and not np.isnan(r.start): out.append((max(1,r.start-0.5),min(T,r.end+0.5),['I','II','III'][k]))
    return out
def bestpar(loc,gen,var):
    b=B[(B.Locality==loc)&(B.Genotype==gen)&(B.Variable==var)].iloc[0]
    return b,([b.y0,b.r] if b.Model=='Exponential' else [b.y0,b.r,b.K])
if __name__=='__main__':
    fig,ax=plt.subplots(3,3,figsize=(W2,6.6),sharex=True)
    for i,var in enumerate(['CI','CSI','AUDPS']):
        for j,u in enumerate(U3):
            a=ax[i,j]; loc,gen=u; y=V[u][var]; col=COL[gen]
            b,bp=bestpar(loc,gen,var)
            K=b.K; top=max(y.max(),K if K<=2*y.max() else y.max())*1.16
            for (a0,a1,lab),sh in zip(phases(loc,gen,var),PHC):
                a.axvspan(a0,a1,color=sh,lw=0,zorder=0); a.text((a0+a1)/2,0.975,lab,transform=a.get_xaxis_transform(),ha='center',va='top',fontsize=6.3,fontweight='bold',color=MUTED)
            for m,(ls,lw) in MS.items():
                if m==b.Model: continue
                r=F[(F.Locality==loc)&(F.Genotype==gen)&(F.Variable==var)&(F.Model==m)].iloc[0]
                pr=[r.y0,r.r] if m=='Exponential' else [r.y0,r.r,r.K]
                yy=FN[m](tt,*pr); yy=np.where(yy>top,np.nan,yy)
                a.plot(tt,yy,color='#8a8984',lw=lw,ls=ls,zorder=2)
            a.plot(tt,FN[b.Model](tt,*bp),color=col,lw=1.7,zorder=3)
            if K<=2*y.max():
                a.axhline(K,color=col,lw=0.6,ls=(0,(1,1.5)),zorder=1)
                a.text(1.6,K,f'K = {K:.1f}',fontsize=5.8,color=col,va='bottom',ha='left')
            a.plot(t,y,MK[loc],color=col,mfc=col if loc=='Tumaco' else 'white',mec=col,ms=2.8,mew=0.7,ls='',zorder=4)
            bx,by,ha,va=(0.03,0.78,'left','top') if j==2 else (0.97,0.06,'right','bottom')
            a.text(bx,by,f'{b.Model}: $r_G$ = {b.r:.3f}\nR$^2$ = {b.R2:.3f}; $w_i$ = {b.w:.2f}',transform=a.transAxes,fontsize=5.8,va=va,ha=ha,
                   bbox=dict(boxstyle='round,pad=0.25',fc='white',ec='#cfcec8',lw=0.5),zorder=5)
            a.set_ylim(0,top); a.set_xlim(1,T); a.set_xticks([1,6,12,18,24,30,36]); grid(a)
            if i==0: a.set_title(UNITLAB[u],fontweight='bold',color=col)
            if j==0:
                a.set_ylabel(VL[var])
                a.annotate(ROWT[var],xy=(-0.42,0.5),xycoords='axes fraction',rotation=90,ha='center',va='center',fontsize=7.5,fontweight='bold')
            if i==2: a.set_xlabel('Month (1 = Sep 2011)')
            plab(a,'ABCDEFGHI'[i*3+j],x=-0.2 if j==0 else -0.14)
    h1=[Line2D([],[],marker='o',ls='',color=INK,mfc=INK,ms=3,label='Observed'),Line2D([],[],color=INK,lw=1.7,label='Best-fitting model'),
        Line2D([],[],color=INK,lw=0.6,ls=(0,(1,1.5)),label='Asymptote K')]+[Line2D([],[],color='#8a8984',ls=MS[m][0],lw=0.9,label=m+(' (alt.)')) for m in ['Exponential','Monomolecular','Logistic']]
    h2=[Patch(fc=PHC[0],ec='#bdbcb5',lw=0.4,label='Phase I – early: y < 0.21K, rate $r_E$ (exponential)'),
        Patch(fc=PHC[1],ec='#bdbcb5',lw=0.4,label='Phase II – intermediate: 0.21K–0.79K, rate $r_L$ (logistic)'),
        Patch(fc=PHC[2],ec='#bdbcb5',lw=0.4,label='Phase III – late: y > 0.79K, rate $r_M$ (monomolecular)')]
    l1=fig.legend(handles=h1,loc='lower center',ncol=6,bbox_to_anchor=(0.5,0.028),handlelength=2.2,columnspacing=1.2)
    fig.legend(handles=h2,loc='lower center',ncol=3,bbox_to_anchor=(0.5,-0.008),handlelength=1.4,columnspacing=1.0,fontsize=6.2)
    plt.tight_layout(rect=(0.02,0.07,1,1)); save(fig,'Figure2')
