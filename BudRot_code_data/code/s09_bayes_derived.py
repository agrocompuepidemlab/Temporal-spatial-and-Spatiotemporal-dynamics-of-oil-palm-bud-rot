import sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from config import *
from common import *
import pickle
B=pickle.load(open(PROC+'/bayes2.pkl','rb')); res=B['res']
print({k:v for k,v in res.items() if 'waic' in k})
s=res['spatiotemporal']; flat=lambda x:x.reshape(-1,*x.shape[2:])
a0,aT,aL,aI,b0,bT,bL=[flat(s[k]) for k in ['a0','aT','aL','aI','b0','bT','bL']]
sm=flat(s['sig_mat']); zm=flat(s['zm']); u=flat(s['u']); th=flat(s['theta'])
def q(x): return f'{np.median(x):.2f} ({np.quantile(x,.025):.2f}-{np.quantile(x,.975):.2f})'
out={}
out['Endemic RR Tenera/Hybrid, Tumaco']=np.exp(aT+aI); out['Endemic RR Tenera/Hybrid, Villavicencio']=np.exp(aT)
out['Endemic RR Tumaco/Villavicencio, Hybrid']=np.exp(aL); out['Endemic RR Tumaco/Villavicencio, Tenera']=np.exp(aL+aI)
out['Secondary RR Tenera/Hybrid']=np.exp(bT); out['Secondary RR Tumaco/Villavicencio']=np.exp(bL)
for k,uu in enumerate(B['units']): out[f'theta {uu}']=th[:,k]
P=pd.read_csv(PROC+'/palms_feat.csv'); D=P[P.ever]
dur={}
for k,uu in enumerate(B['units']):
    l,g=uu.split('|'); dur[uu]=D[(D['loc']==l)&(D.gen==g)].dur.mean()
    out[f'R (secondary cases per diseased palm) {uu}']=th[:,k]*dur[uu]
for k,v in out.items(): print(k,q(v),'P(>1)=%.3f'%(v>1).mean())
# expected cases per unit-month: endemic and epidemic
Nmt=B['Nmt']; mten=B['mten']; mtum=B['mtum']; nsrc=B['nsrc']; nT=Nmt.shape[1]
uofm=np.where(mtum==1,np.where(mten==1,0,1),np.where(mten==1,2,3))
eta=(a0[:,None]+aT[:,None]*mten+aL[:,None]*mtum+aI[:,None]*mten*mtum+0*sm[:,None]*zm)   # draws x materials
Lend=Nmt[None]*np.exp(eta[:,:,None]+u[:,mtum,:])
end_um=np.stack([Lend[:,uofm==k].sum(1) for k in range(4)],1)   # draws x 4 x months
epi_um=th[:,:,None]*nsrc[None]
f=P['first'].values; uidx=P['loc'].map({'Tumaco':0,'Villavicencio':2}).values+(P.gen=='Hybrid').values
obs=np.zeros((4,nT))
for i in np.where(f>=2)[0]: obs[uidx[i],f[i]-2]+=1
tot_end=end_um.sum(2); tot_epi=epi_um.sum(2)
for k,uu in enumerate(B['units']):
    sh=tot_epi[:,k]/(tot_end[:,k]+tot_epi[:,k]); print(uu,'obs',obs[k].sum(),'exp endemic',q(tot_end[:,k]),'exp secondary',q(tot_epi[:,k]),'secondary share',q(sh*100))
    out[f'Secondary share (%) {uu}']=sh*100; out[f'Expected endemic cases {uu}']=tot_end[:,k]; out[f'Expected secondary cases {uu}']=tot_epi[:,k]
# posterior predictive draws (Poisson)
rng=np.random.default_rng(5); lam=end_um+epi_um; ppc=rng.poisson(lam)
pickle.dump(dict(out=out,obs=obs,lam=lam,ppc=ppc,end=end_um,epi=epi_um,u=u,units=B['units'],dur=dur),open(PROC+'/bayes_derived.pkl','wb'))
pd.DataFrame({k:[np.median(v),np.quantile(v,.025),np.quantile(v,.975),(v>1).mean()] for k,v in out.items()},index=['median','q2.5','q97.5','P>1']).T.to_csv(TAB+'/bayes_derived.csv')
# coverage
cov=((np.quantile(ppc,.025,0)<=obs)&(obs<=np.quantile(ppc,.975,0))).mean(); print('PPC 95% coverage of monthly counts',cov)
