import sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from config import *
from common import *
from scipy.spatial import ConvexHull
from scipy.spatial.distance import cdist
import jax, jax.numpy as jnp, numpyro, numpyro.distributions as dist
from numpyro.infer import MCMC, NUTS
numpyro.set_host_device_count(2)
P=pd.read_csv(PROC+'/palms_feat.csv'); f=P['first'].values; sym=S>0
P['u']=P['loc']+'|'+P.gen; units=['Tumaco|Tenera','Tumaco|Hybrid','Villavicencio|Tenera','Villavicencio|Hybrid']
uidx=P.u.map({u:i for i,u in enumerate(units)}).values
mlab=P['loc']+'|'+P.mat; mcode,muniq=pd.factorize(mlab)
mten=np.array([1 if m.split('|')[1].startswith('T') else 0 for m in muniq]); mtum=np.array([1 if m.startswith('Tum') else 0 for m in muniq])
ten_u=np.array([1,0,1,0]); tum_u=np.array([1,1,0,0])
# window areas per locality
A={}
for l in ['Tumaco','Villavicencio']:
    xy=P[(P['loc']==l)&P.ever&P.located][['Ex','Nx']].values; h=ConvexHull(xy); v=xy[h.vertices]; c=v.mean(0); d=v-c
    v2=c+d*(1+10/np.linalg.norm(d,axis=1,keepdims=True)); A[l]=ConvexHull(v2).volume
print('areas ha',{k:v/1e4 for k,v in A.items()})
Tm=np.arange(2,T+1); nT=len(Tm)
# at-risk counts per material x month
Nmt=np.zeros((len(muniq),nT))
for k,tt in enumerate(Tm):
    risk=(f==0)|(f>=tt); Nmt[:,k]=np.bincount(mcode[risk],minlength=len(muniq))
# located sources per unit x month (symptomatic at t-1)
loc_ok=P.located.values
nsrc=np.zeros((4,nT))
for k,tt in enumerate(Tm):
    s=sym[:,tt-2]&loc_ok; nsrc[:,k]=np.bincount(uidx[s],minlength=4)
# events
ev=np.where((f>=2))[0]; print('events',len(ev),'of',(f>0).sum())
KMAX=40; Dk=np.full((len(ev),KMAX),1e6)
for q,i in enumerate(ev):
    if not loc_ok[i]: continue
    s=np.where(sym[:,f[i]-2]&loc_ok&(uidx==uidx[i]))[0]
    if len(s): dd=cdist(P[['Ex','Nx']].values[[i]],P[['Ex','Nx']].values[s])[0]; dd=np.sort(dd)[:KMAX]; Dk[q,:len(dd)]=np.maximum(dd,1.0)
Au=np.array([(uidx==k).sum()/143.0*1e4 for k in range(4)]); print('host area ha',Au/1e4)
evA=Au[uidx[ev]]
H=np.zeros(len(ev)); BW=30.0
for q,i in enumerate(ev):
    if not loc_ok[i]: continue
    o=np.where(P.ever.values&loc_ok&(uidx==uidx[i]))[0]; o=o[o!=i]
    if len(o)==0: H[q]=1/Au[uidx[i]]; continue
    dd=cdist(P[['Ex','Nx']].values[[i]],P[['Ex','Nx']].values[o])[0]
    H[q]=(np.exp(-dd**2/(2*BW**2))/(2*np.pi*BW**2)).mean()
data=dict(Nmt=jnp.array(Nmt),mten=jnp.array(mten),mtum=jnp.array(mtum),nsrc=jnp.array(nsrc),
  e_m=jnp.array(mcode[ev]),e_t=jnp.array(f[ev]-2),e_u=jnp.array(uidx[ev]),e_loc=jnp.array(loc_ok[ev].astype(float)),e_A=jnp.array(evA),Dk=jnp.array(Dk),H=jnp.array(H),
  ten_u=jnp.array(ten_u),tum_u=jnp.array(tum_u))
mloc=jnp.array(mtum)
def model(Nmt,mten,mtum,nsrc,e_m,e_t,e_u,e_loc,e_A,Dk,H,ten_u,tum_u,epi=True,het=True,spatial=True):
    a0=numpyro.sample('a0',dist.Normal(-7,2)); aT=numpyro.sample('aT',dist.Normal(0,1.5)); aL=numpyro.sample('aL',dist.Normal(0,1.5)); aI=numpyro.sample('aI',dist.Normal(0,1.5))
    sm=numpyro.sample('sig_mat',dist.HalfNormal(0.5)); zm=numpyro.sample('zm',dist.Normal(0,1).expand([Nmt.shape[0]]))
    su=numpyro.sample('sig_t',dist.HalfNormal(0.5)); zu=numpyro.sample('zu',dist.Normal(0,1).expand([2,nT]))
    u=jnp.cumsum(zu*su,1); u=u-u.mean(1,keepdims=True); numpyro.deterministic('u',u)   # row0=Villavicencio,1=Tumaco
    eta_m=a0+aT*mten+aL*mtum+aI*mten*mtum+0*sm*zm
    Lend=Nmt*jnp.exp(eta_m[:,None]+u[mtum])               # materials x months
    # unit-month blocks
    end_um=jnp.zeros((4,nT)); 
    uofm=jnp.where(mtum==1,jnp.where(mten==1,0,1),jnp.where(mten==1,2,3))
    end_um=jax.ops.segment_sum(Lend,uofm,4)
    lend_k=Lend[e_m,e_t]
    if het:
        w=numpyro.sample('w_het',dist.Beta(1,1)); hk=(1-w)/e_A+w*H
    else: hk=1/e_A
    if epi:
        b0=numpyro.sample('b0',dist.Normal(-2,1.5)); bT=numpyro.sample('bT',dist.Normal(0,1.5)); bL=numpyro.sample('bL',dist.Normal(0,1.5))
        sig=numpyro.sample('sigma',dist.LogNormal(jnp.log(25.),0.8))
        th=jnp.exp(b0+bT*ten_u+bL*tum_u); numpyro.deterministic('theta',th)
        epi_um=th[:,None]*nsrc
        phi=(jnp.exp(-Dk**2/(2*sig**2))/(2*jnp.pi*sig**2)).sum(1)
        epi_k=th[e_u]*phi if spatial else th[e_u]*nsrc[e_u,e_t]/e_A
        dens=jnp.where(e_loc==1, lend_k*hk+epi_k, lend_k+epi_um[e_u,e_t])
        numpyro.deterministic('epi_share',jnp.where(e_loc==1,epi_k/(lend_k*hk+epi_k),0.))
    else:
        epi_um=jnp.zeros((4,nT)); dens=jnp.where(e_loc==1,lend_k*hk,lend_k)
    ll_ev=jnp.log(dens)
    blk=-(end_um+epi_um)
    blk=blk.at[e_u,e_t].add(ll_ev)
    numpyro.deterministic('blk',blk); numpyro.factor('ll',blk.sum())
import pickle
res={}
for name,ep,ht,sp in [('spatiotemporal',True,False,True),('temporal_contagion',True,False,False),('endemic',False,False,True)]:
    mc=MCMC(NUTS(model,target_accept_prob=0.95),num_warmup=2000,num_samples=2000,num_chains=2,progress_bar=False)
    mc.run(jax.random.PRNGKey(3),**data,epi=ep,het=ht,spatial=sp)
    s={k:np.array(v) for k,v in mc.get_samples(group_by_chain=True).items()}
    vs=[v for v in ['a0','aT','aL','aI','b0','bT','bL','sigma','w_het','sig_mat','sig_t'] if v in s]
    from numpyro.diagnostics import summary as nsum
    sm_=nsum({k:s[k] for k in vs},prob=0.95); print(name); print(pd.DataFrame({k:{c:float(np.ravel(v[c])[0]) for c in ['mean','std','2.5%','97.5%','n_eff','r_hat']} for k,v in sm_.items()}).T.round(3).to_string())
    print('divergences',int(mc.get_extra_fields()['diverging'].sum()))
    ll=s['blk'].reshape(-1,4*nT); lppd=np.log(np.exp(ll).mean(0)).sum(); pw=ll.var(0).sum(); res[name+'_waic']=(-2*(lppd-pw),pw); print('WAIC',-2*(lppd-pw),pw)
    res[name]=s
pickle.dump(dict(res=res,ev=ev,units=units,muniq=list(muniq),A=Au,H=H,nsrc=nsrc,Nmt=Nmt,mten=mten,mtum=mtum),open(PROC+'/bayes2.pkl','wb'))
