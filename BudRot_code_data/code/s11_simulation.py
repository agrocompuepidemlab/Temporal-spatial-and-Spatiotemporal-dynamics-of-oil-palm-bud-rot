import sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from config import *
from common import *
import pickle
from shapely import contains_xy
rng=np.random.default_rng(2026)
B=pickle.load(open(PROC+'/bayes2.pkl','rb')); s=B['res']['spatiotemporal']; flat=lambda x:x.reshape(-1,*x.shape[2:])
a0,aT,aL,aI,sm=[flat(s[k]) for k in ['a0','aT','aL','aI','sig_mat']]; zm=flat(s['zm']); U=flat(s['u']); TH=flat(s['theta'])
muniq=B['muniq']; mten=np.array(B['mten']); mtum=np.array(B['mtum'])
P=pd.read_csv(PROC+'/palms_feat.csv'); f=P['first'].values
mlab=(P['loc']+'|'+P.mat).values; mcode=np.array([muniq.index(m) for m in mlab])
units=B['units']; uidx=np.array([units.index(f'{l}|{g}') for l,g in zip(P['loc'],P.gen)])
L=pickle.load(open(PROC+'/lattice.pkl','rb'))
H=24; NSIM=1000; T0=T
# empirical episode trajectories per unit (from first symptomatic month to last non-zero)
traj={}
for k,u in enumerate(units):
    ids=np.where((uidx==k)&(f>0))[0]; tl=[]
    for i in ids:
        r=S[i,f[i]-1:]; nz=np.nonzero(r)[0]; tl.append(r[:nz[-1]+1])
    traj[u]=tl
traj['Villavicencio|Hybrid']=traj['Villavicencio|Hybrid']+traj['Tumaco|Hybrid']   # pool hybrids (single case)
# continuation prob for palms symptomatic at month 18
sym=S>0; pc=(sym[:,:-1]&sym[:,1:]).sum()/sym[:,:-1].sum()
def run(k,u,scenario,draw):
    loc=u.split('|')[0]; lt=1 if loc=='Tumaco' else 0
    mats=np.where([m.startswith(loc) and (m.split('|')[1][0]==('T' if 'Tenera' in u else 'H')) for m in muniq])[0]
    eta=a0[draw]+aT[draw]*mten[mats]+aL[draw]*mtum[mats]+aI[draw]*mten[mats]*mtum[mats]+0*sm[draw]*zm[draw,mats]
    Nm=np.array([((mcode==m)&(f==0)).sum() for m in mats]).astype(float)
    th=TH[draw,k]
    # active episodes: list of remaining class sequences
    act=[]
    for i in np.where((uidx==k)&sym[:,T0-1])[0]:
        cls=S[i,T0-1]; d=rng.geometric(1-pc)   # remaining months
        act.append([cls]*d)
    removed=0; newc=np.zeros(H); sec=np.zeros(H); prev=np.zeros(H); sev=np.zeros(H); erad=np.zeros(H)
    Ntot=(uidx==k).sum()
    if scenario=='eradication':
        keep=[]
        for e in act:
            if e[0]>=3: removed+=1; erad[0]+=1
            else: keep.append(e)
        act=keep
    for h in range(H):
        nsrc=len(act)   # symptomatic at previous month
        ut=U[draw,lt,rng.integers(0,T-1)]
        lend=Nm*np.exp(eta+ut); lsec=th*nsrc
        lam=lend.sum()+lsec; Nr=Nm.sum()
        n_new=min(rng.poisson(lam),int(Nr)) if Nr>0 else 0
        if n_new>0:
            w=Nm*np.exp(eta); w=w/w.sum(); alloc=rng.multinomial(n_new,w); alloc=np.minimum(alloc,Nm.astype(int)); Nm-=alloc; n_new=alloc.sum()
        sec[h]=n_new*lsec/lam if lam>0 else 0; newc[h]=n_new
        # advance existing episodes one month, add new ones
        nxt=[e[1:] for e in act if len(e)>1]
        for _ in range(n_new): nxt.append(list(traj[u][rng.integers(len(traj[u]))]))
        # current month classes
        cur=[e for e in nxt if len(e)>0]
        if scenario=='eradication':
            keep=[]
            for e in cur:
                if e[0]>=3: removed+=1; erad[h]+=1
                else: keep.append(e)
            cur_obs=cur; cur=keep
        else: cur_obs=cur
        prev[h]=sum(1 for e in cur_obs if e[0]>0)/Ntot*100
        sev[h]=sum(e[0] for e in cur_obs)/(SMAX*Ntot)*100
        act=[e for e in cur if e[0]>0] + [e for e in cur if e[0]==0 and len(e)>1]
        act=[e for e in act if e[0]>0]   # sources = symptomatic palms remaining in stand
    return dict(new=newc,sec=sec,prev=prev,sev=sev,erad=erad,removed=removed,Ntot=Ntot)
out={}
draws=rng.integers(0,a0.shape[0],NSIM)
for k,u in enumerate(units):
    for sc in ['baseline','eradication']:
        out[(u,sc)]=[run(k,u,sc,d) for d in draws]
    print(u,'done')
# summaries
rows=[]
for k,u in enumerate(units):
    Ntot=(uidx==k).sum(); c18=((uidx==k)&(f>0)).sum()
    base=None
    for sc in ['baseline','eradication']:
        R=out[(u,sc)]
        new=np.array([r['new'].sum() for r in R]); sec=np.array([r['sec'].sum() for r in R])
        ci42=(c18+new)/Ntot*100
        cum=np.array([np.cumsum(r['new']) for r in R])
        audps_inc=np.array([((c18+np.cumsum(r['new']))/Ntot*100).mean() for r in R])
        audps_sev=np.array([r['sev'].mean() for r in R]); prev=np.array([r['prev'].mean() for r in R]); peak=np.array([r['prev'].max() for r in R])
        rem=np.array([r['removed'] for r in R])/Ntot*100
        shs=np.where(new>0,sec/np.maximum(new,1)*100,np.nan)
        rec=dict(Unit=u,Scenario=sc)
        for nm,v in [('New cases, months 19-42',new),('Cumulative incidence at month 42 (%)',ci42),('sAUDPS incidence 19-42 (%)',audps_inc),('sAUDPS severity index 19-42 (%)',audps_sev),
                     ('Mean prevalence (%)',prev),('Peak prevalence (%)',peak),('Secondary cases (%)',shs),('Palms eradicated (%)',rem)]:
            rec[nm]=f'{np.nanmedian(v):.2f} ({np.nanquantile(v,0.05):.2f}–{np.nanquantile(v,0.95):.2f})'
            rec[nm+'_med']=np.nanmedian(v)
        if sc=='baseline': base=new
        else:
            red=(1-new.mean()/max(base.mean(),1e-9))*100; rec['Reduction of new cases (%)']=f'{red:.1f}'
        rows.append(rec)
SUM=pd.DataFrame(rows); pd.set_option('display.width',300); print(SUM[[c for c in SUM.columns if not c.endswith('_med')]].to_string())
SUM.to_csv(TAB+'/simulation_summary.csv',index=False)
pickle.dump(dict(out=out,units=units,c18={u:((uidx==k)&(f>0)).sum() for k,u in enumerate(units)},Ntot={u:(uidx==k).sum() for k,u in enumerate(units)},traj=traj,pc=pc),open(PROC+'/sim.pkl','wb'))
# effective R per scenario: theta x mean symptomatic months per episode
for k,u in enumerate(units):
    tl=traj[u]; db=np.mean([(np.array(t_)>0).sum() for t_ in tl])
    de=np.mean([ (np.array(t_[:np.argmax(np.array(t_)>=3)+1])>0).sum() if (np.array(t_)>=3).any() else (np.array(t_)>0).sum() for t_ in tl])
    th=TH[:,k]; print(u,'D base %.2f erad %.2f'%(db,de),'R base',np.round(np.quantile(th*db,[.5,.025,.975]),2),'R erad',np.round(np.quantile(th*de,[.5,.025,.975]),2))
