from matplotlib.lines import Line2D
import sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from config import *
import numpy as np, pandas as pd, pickle
from figstyle import *
Bd=pickle.load(open(PROC+'/bayes_derived.pkl','rb')); Bs=pickle.load(open(PROC+'/bayes_sev.pkl','rb'))
out=Bd['out']; units=Bd['units']; U=Bd['u']; obs=Bd['obs']; lam=Bd['lam']; ppc=Bd['ppc']
UT=[tuple(u.split('|')) for u in units]
hr=[1.85,0.62,2.35,0.66,1.45]; _H=sum(hr)+0.25+0.45
fig=plt.figure(figsize=(W2,_H)); _g=fig.add_gridspec(5,2,height_ratios=hr,hspace=0,wspace=0.95,width_ratios=[1,1],top=1-0.25/_H,bottom=0.45/_H)
class _G:
    def __getitem__(self,k):
        i,j=k; return _g[2*i,j]
gs=_G()
# A stacked bars
a=fig.add_subplot(gs[0,0]); y=np.arange(4)
for i,u in enumerate(units):
    e=np.median(out[f'Expected endemic cases {u}']); s=np.median(out[f'Expected secondary cases {u}']); g=UT[i][1]
    a.barh(i,e,color=COL[g],height=0.62,edgecolor='white',lw=0.8,alpha=0.9 if UT[i][0]=='Tumaco' else 0.55)
    a.barh(i,s,left=e,color='white',height=0.62,edgecolor=COL[g],hatch='//////',lw=0.8)
    sh=out[f'Secondary share (%) {u}']; a.text(e+s+2,i,f'{np.median(sh):.0f}% ({np.quantile(sh,.025):.0f}–{np.quantile(sh,.975):.0f}%)',va='center',fontsize=5.8)
a.set_yticks(y); a.set_yticklabels([UNITLAB[u] for u in UT]); a.invert_yaxis(); a.set_xlim(0,135); grid(a,'x')
a.set_xlabel('Expected new cases, months 2–36')
from matplotlib.patches import Patch
a.legend(handles=[Patch(facecolor=MUTED,label='Primary (endemic)'),Patch(facecolor='white',edgecolor=MUTED,hatch='//////',label='Secondary (epidemic);\n% share (95% CrI)')],loc='lower right',ncol=1,fontsize=5.8)
axA=a
# B forest
b=fig.add_subplot(gs[0,1]); bb=Bs['b']
items=[('Primary: Ten./Hyb., Tumaco',out['Endemic RR Tenera/Hybrid, Tumaco']),('Primary: Ten./Hyb., Villavicencio',out['Endemic RR Tenera/Hybrid, Villavicencio']),
       ('Primary: Tum./Vil., Tenera',out['Endemic RR Tumaco/Villavicencio, Tenera']),('Primary: Tum./Vil., Hybrid',out['Endemic RR Tumaco/Villavicencio, Hybrid']),
       ('Secondary: Ten./Hyb.',out['Secondary RR Tenera/Hybrid']),('Secondary: Tum./Vil.',out['Secondary RR Tumaco/Villavicencio']),
       ('Severity OR: Ten./Hyb.',np.exp(bb[:,0])),('Severity OR: Tum./Vil.',np.exp(bb[:,1])),('Severity OR: nearby severity',np.exp(bb[:,3]))]
for i,(nm,v) in enumerate(items):
    m=np.median(v); lo,hi=np.quantile(v,[.025,.975]); sig=lo>1 or hi<1; cl=INK if sig else '#9a9993'
    b.plot([lo,hi],[i,i],color=cl,lw=1.3); b.plot(m,i,'o',color=cl,ms=4,mfc=cl if sig else 'white',mew=0.9)
    b.text(60,i,f'{m:.2f} ({lo:.2f}–{hi:.2f})',va='center',fontsize=5.6)
b.axvline(1,color=MUTED,lw=0.6,ls=':'); b.set_xscale('log'); b.set_xlim(0.05,400); b.set_xticks([0.1,1,10]); b.set_xticklabels(['0.1','1','10'])
b.set_yticks(range(len(items))); b.set_yticklabels([n for n,_ in items],fontsize=5.8); b.invert_yaxis(); grid(b,'x')
b.set_xlabel('Posterior RR or OR (median, 95% CrI)'); b.minorticks_off()
for yy in [3.5,5.5]: b.axhline(yy,color=GRID,lw=0.6)
# C monthly primary risk
gc=gs[1,:].subgridspec(2,1,height_ratios=[3,1.25],hspace=0.22); c=fig.add_subplot(gc[0]); tm=np.arange(2,37)
for row,loc,col in [(1,'Tumaco','#3d3d3a'),(0,'Villavicencio','#8a8981')]:
    r=np.exp(U[:,row,:]); q=np.quantile(r,[.025,.5,.975],0)
    c.fill_between(tm,q[0],q[2],color=col,alpha=0.15,lw=0); c.plot(tm,q[1],color=col,ls=LS[loc],lw=1.4,label=f'{loc}')
c.axhline(1,color=MUTED,lw=0.6,ls=':'); c.set_yscale('log'); c.set_ylim(0.15,6); c.minorticks_off(); c.set_yticks([0.25,0.5,1,2,4]); c.set_yticklabels(['0.25','0.5','1','2','4'])
mon=['Sep','Dec','Mar','Jun']; xt=list(range(1,37,3)); c.set_xticks(xt); c.set_xticklabels([f"{['Sep','Dec','Mar','Jun'][(k//3)%4]}\n{2011+((k+8)//12)}" if True else '' for k in [x-1 for x in xt]],fontsize=6)
c.set_xlim(0.5,36.5); grid(c); c.set_ylabel('Relative monthly\nprimary infection risk'); xtl=c.get_xticklabels(); c.tick_params(labelbottom=False)
cl=pd.read_csv(PROC+'/climate_monthly.csv'); d=fig.add_subplot(gc[1],sharex=c)
def midx(s): y,m=map(int,s.split('-')); return (y-2011)*12+m-9+1
tx=np.array([midx(x) for x in cl.Tumaco_date]); ok=tx<=36
d.bar(tx[ok]-0.2,cl.Tumaco_P_mm[ok],0.4,color='#3d3d3a',label='Tumaco')
vx=np.array([midx(x) for x in cl.Villavicencio_date]); d.bar(vx+0.2,cl.Villavicencio_P_mm_month,0.4,color='#b9b8b1',label='Villavicencio')
d.set_ylabel('Rainfall\n(mm)'); grid(d); d.set_xticks(xt); d.set_xticklabels([f"{['Sep','Dec','Mar','Jun'][(k//3)%4]}\n{2011+((k+8)//12)}" for k in [x-1 for x in xt]],fontsize=6); d.set_xlabel('Month')
d.legend(loc='upper right',ncol=2,fontsize=5.8,frameon=False,bbox_to_anchor=(1,1.22))
c.legend(loc='upper right',ncol=2)

gp=gs[2,:].subgridspec(1,4,wspace=0.32); PP=[]
for k,u in enumerate(UT):
    a=fig.add_subplot(gp[0,k]); lo,hi=np.quantile(ppc[:,k],[.025,.975],0)
    a.fill_between(tm,lo,hi,color='#e2e1db',lw=0,label='95% predictive interval'); a.plot(tm,np.median(lam[:,k],0),color=MUTED,lw=1.0,label='Posterior median')
    a.plot(tm,obs[k],MK[u[0]],color=COL[u[1]],ms=2.6,mfc=COL[u[1]] if u[0]=='Tumaco' else 'white',ls='',label='Observed')
    a.set_title(UNITLAB[u],fontsize=6.5,color=COL[u[1]],fontweight='bold'); a.set_xlabel('Month'); grid(a); a.set_xticks([2,12,24,36]); a.set_xlim(1,36)
    PP.append(a)
    if k==0: a.set_ylabel('New cases per month')
h,l=a.get_legend_handles_labels()
fig.canvas.draw(); _r=fig.canvas.get_renderer(); _y=fig.transFigure.inverted().transform([[0,PP[0].get_tightbbox(_r).y0]])[0][1]
fig.legend([Line2D([],[],marker='o',ls='',color='#6e6d68',ms=3),h[1],h[0]],['Observed','Posterior median','95% predictive interval'],loc='upper center',ncol=3,bbox_to_anchor=(0.5,_y-0.004),fontsize=6)
letters_grid(fig,[[(axA,'A'),(b,'B')]]); letters_grid(fig,[[(c,'C')],[(d,'D')],[(PP[0],'E')]]); letters_grid(fig,[[None]+list(zip(PP[1:],'FGH'))])
save(fig,'Figure6')
