import sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from config import *
from common import *
from scipy.spatial.distance import cdist
import jax, jax.numpy as jnp, numpyro, numpyro.distributions as dist
from numpyro.infer import MCMC, NUTS
from numpyro.diagnostics import summary as nsum
numpyro.set_host_device_count(2)
P=pd.read_csv(PROC+'/palms_feat.csv'); C=P[P.ever&P.located].copy().reset_index(drop=True)
xy=C[['Ex','Nx']].values; Dm=cdist(xy,xy)
ns=np.zeros(len(C))
for k in range(len(C)):
    pr=(C['loc']==C['loc'][k])&(C['first']<C['first'][k])
    ns[k]=(C.peak[pr]*np.exp(-Dm[k,pr.values]/30)).sum()
C['ns']=ns
y=np.digitize(C.peak.values,[3,4])   # 0 mild(1-2),1 moderate(3),2 severe(4-6)
X=np.column_stack([(C.gen=='Tenera').astype(float),(C['loc']=='Tumaco').astype(float),(C['first']-C['first'].mean())/C['first'].std(),
                   (np.log1p(ns)-np.log1p(ns).mean())/np.log1p(ns).std()])
names=['Tenera','Tumaco','Onset month (z)','Prior nearby severity (z)']
def model(X,y=None):
    b=numpyro.sample('b',dist.Normal(0,1.5).expand([X.shape[1]]))
    c=numpyro.sample('c',dist.TransformedDistribution(dist.Normal(0,3).expand([2]),dist.transforms.OrderedTransform()))
    numpyro.sample('y',dist.OrderedLogistic(X@b,c),obs=y)
mc=MCMC(NUTS(model),num_warmup=1500,num_samples=2000,num_chains=2,progress_bar=False); mc.run(jax.random.PRNGKey(1),jnp.array(X),jnp.array(y))
s=mc.get_samples(); b=np.array(s['b'])
print('n',len(y),np.bincount(y)); sm=nsum(mc.get_samples(group_by_chain=True)); print('rhat',np.round(sm['b']['r_hat'],3))
rows=[]
for j,nm in enumerate(names):
    OR=np.exp(b[:,j]); rows.append(dict(term=nm,OR=np.median(OR),lo=np.quantile(OR,.025),hi=np.quantile(OR,.975),P_gt1=(OR>1).mean()))
R=pd.DataFrame(rows); print(R.round(3)); R.to_csv(TAB+'/bayes_severity.csv',index=False)
# predicted probability of severe episode by genotype x locality (onset, ns at mean)
cc=np.array(s['c'])
for ten in [1,0]:
    for tum in [1,0]:
        eta=b[:,0]*ten+b[:,1]*tum; p=1-1/(1+np.exp(-(cc[:,1]-eta)))
        print('Tenera' if ten else 'Hybrid','Tumaco' if tum else 'Vill','P(severe)',np.round(np.quantile(p,[.5,.025,.975]),3))
import pickle; pickle.dump(dict(b=b,c=cc,names=names),open(PROC+'/bayes_sev.pkl','wb'))
