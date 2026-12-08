import sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from config import *
from fig_temporal_base import *
E=pd.read_csv(PROC+'/eradication_monthly.csv')
UN=[('Tumaco','Tenera'),('Tumaco','Hybrid'),('Villavicencio','Tenera'),('Villavicencio','Hybrid')]
fig,ax=plt.subplots(3,3,figsize=(W2,6.4))
def kw(u,lab=True):
    loc,gen=u; d=dict(color=COL[gen],marker=MK[loc],ms=2.4,mfc=COL[gen] if loc=='Tumaco' else 'white',mec=COL[gen],mew=0.6)
    if lab: d['label']=UNITLAB[u]
    return d
for j,var in enumerate(['CI','CSI','AUDPS']):
    a=ax[0,j]
    for u in UN:
        loc,gen=u; y=V[u][var]
        a.plot(t,y,ls='',**kw(u,j==0 and False))
        if u in U3:
            b,bp=bestpar(loc,gen,var); a.plot(tt,FN[b.Model](tt,*bp),color=COL[gen],ls=LS[loc],lw=1.1)
        else: a.plot(t,y,color=COL[gen],ls=LS[loc],lw=0.8)
    a.set_ylabel({'CI':'Cumulative incidence (%)','CSI':'Cumulative severity index (%)','AUDPS':'Cumulative AUDPS (% × month)'}[var])
for u in UN:
    loc,gen=u
    ax[1,0].plot(t,V[u]['PREV'],ls=LS[loc],lw=0.9,**kw(u))
    ax[1,1].plot(t,V[u]['SI'],ls=LS[loc],lw=0.9,**kw(u,False))
    ax[1,2].step(t,np.cumsum(E[f'{loc}|{gen}']),where='mid',color=COL[gen],ls=LS[loc],lw=1.1)
ax[1,0].set_ylabel('Prevalence (%)'); ax[1,1].set_ylabel('Monthly severity index, SI (%)'); ax[1,2].set_ylabel('Cumulative eradicated palms (n)')
for a in ax[:2].ravel(): a.set_xlim(1,T); a.set_xticks([1,6,12,18,24,30,36]); a.set_xlabel('Month (1 = Sep 2011)'); grid(a); a.set_ylim(bottom=0)
# phase-specific absolute rates
PHL=['I','II','III']; xw=0.26
for j,var in enumerate(['CI','CSI','AUDPS']):
    a=ax[2,j]
    for k,u in enumerate(U3):
        loc,gen=u; p=PH[(PH.Locality==loc)&(PH.Genotype==gen)&(PH.Variable==var)].sort_values('Phase')
        vals=p.abs_rate.values
        for q in range(3):
            x=q+(k-1)*xw
            if np.isnan(vals[q]): a.text(x,0.005,'n.r.',ha='center',va='bottom',fontsize=5.4,color=MUTED); continue
            a.bar(x,vals[q],width=xw*0.92,color=COL[gen] if loc=='Tumaco' else 'white',ec=COL[gen],lw=0.8,hatch=None if loc=='Tumaco' else '/////',zorder=3)
    a.set_xlim(-0.5,2.5); a.set_xticks([0,1,2]); a.set_xticklabels(['I\nearly','II\nintermediate','III\nlate']); a.set_xlabel('Epidemic phase'); grid(a)
    a.set_ylabel({'CI':'Absolute rate (%/month)','CSI':'Absolute rate (%/month)','AUDPS':'Absolute rate\n(% × month/month)'}[var])
    a.set_title({'CI':'Incidence','CSI':'Cumulative severity index','AUDPS':'Cumulative AUDPS'}[var],fontsize=7)
from matplotlib.patches import Patch
h=[Line2D([],[],ls=LS[u[0]],lw=1.0,**kw(u)) for u in UN]
fig.legend(handles=h,loc='upper center',ncol=4,bbox_to_anchor=(0.5,1.0),handlelength=2.6)
plt.tight_layout(rect=(0,0,1,0.965),h_pad=1.2); letters_grid(fig,[[(ax[i,j],'ABCDEFGHI'[i*3+j]) for j in range(3)] for i in range(3)])
save(fig,'Figure1')
