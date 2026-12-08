import sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from config import *
from common import *
from scipy.spatial import ConvexHull
from scipy.spatial.distance import pdist, squareform
from matplotlib.path import Path
rng=np.random.default_rng(2024); NSIM=999
P=pd.read_csv(PROC+'/palms_feat.csv')
C=P[P.ever&P.located].copy()
R=np.arange(5,81,5.0)
def window(xy,buf=10):
    # buffered convex hull polygon (approx: hull vertices pushed outward from centroid)
    h=ConvexHull(xy); v=xy[h.vertices]; c=v.mean(0); d=v-c; nrm=np.linalg.norm(d,axis=1,keepdims=True)
    v2=c+d*(1+buf/nrm); return Path(np.vstack([v2,v2[:1]])), ConvexHull(v2).volume
def csr(path,n):
    (x0,y0),(x1,y1)=path.vertices.min(0),path.vertices.max(0); out=[]
    while len(out)<n:
        p=np.column_stack([rng.uniform(x0,x1,4*n),rng.uniform(y0,y1,4*n)]); p=p[path.contains_points(p)]; out.extend(p.tolist())
    return np.array(out[:n])
def Lfun(xy,A):
    n=len(xy); d=pdist(xy); K=np.array([(d<r).sum()*2 for r in R])*A/(n*(n-1)); return np.sqrt(K/np.pi)-R
rows=[];curves={};knoxrows=[]
SETS=[('Tumaco','Tenera'),('Tumaco','Hybrid'),('Villavicencio','Tenera')]
for loc,gen in SETS:
    g=C[(C['loc']==loc)&(C.gen==gen)]; xy=g[['Ex','Ny' if False else 'Nx']].values
    path,A=window(xy)
    obs=Lfun(xy,A); sims=np.array([Lfun(csr(path,len(xy)),A) for _ in range(NSIM)])
    lo,hi=np.quantile(sims,[.025,.975],0)
    sel=R<=50; T0=np.sum((obs-sims.mean(0))[sel]); Ts=np.sum((sims-sims.mean(0))[:,sel],1); pg=(1+(Ts>=T0).sum())/(NSIM+1)
    curves[(loc,gen)]=dict(obs=obs,lo=lo,hi=hi,pg=pg)
    nn=squareform(pdist(xy)); np.fill_diagonal(nn,np.inf); nnd=nn.min(1)
    # Clark-Evans R
    ce=nnd.mean()/(0.5/np.sqrt(len(xy)/A))
    ces=[];  
    for _ in range(NSIM):
        s=csr(path,len(xy)); m=squareform(pdist(s)); np.fill_diagonal(m,np.inf); ces.append(m.min(1).mean()/(0.5/np.sqrt(len(xy)/A)))
    pce=(1+(np.array(ces)<=ce).sum())/(NSIM+1)
    # Knox among located cases
    tf=g['first'].values; D=squareform(pdist(xy)); dt=np.abs(tf[:,None]-tf[None,:]); iu=np.triu_indices(len(xy),1)
    for s0,t0 in [(20,1),(20,2),(40,2),(60,3)]:
        X=((D[iu]<=s0)&(dt[iu]<=t0)).sum(); Xs=np.array([((D[iu]<=s0)&((lambda tp:np.abs(tp[:,None]-tp[None,:]))(rng.permutation(tf))[iu]<=t0)).sum() for _ in range(NSIM)])
        knoxrows.append(dict(Locality=loc,Genotype=gen,s=s0,t=t0,obs=X,exp=Xs.mean(),ratio=X/Xs.mean() if Xs.mean()>0 else np.nan,p=(1+(Xs>=X).sum())/(NSIM+1)))
    # severity mark correlation: Moran's I of peak and AUDPS among cases, bands
    for mark in ['peak','sev_audps']:
        z=g[mark].values-g[mark].values.mean(); s2=(z**2).sum()
        for a,b in [(0,20),(20,40),(40,80)]:
            W=((D>a)&(D<=b)).astype(float); np.fill_diagonal(W,0)
            if W.sum()==0: continue
            I=len(z)/W.sum()*(z@W@z)/s2; Is=np.array([len(z)/W.sum()*((zp:=rng.permutation(z))@W@zp)/s2 for _ in range(NSIM)])
            rows.append(dict(Locality=loc,Genotype=gen,stat=f'Moran_{mark}_{a}-{b}',value=I,p=(1+(np.abs(Is-Is.mean())>=abs(I-Is.mean())).sum())/(NSIM+1),n_pairs=int(W.sum()/2)))
    rows.append(dict(Locality=loc,Genotype=gen,stat='n_located',value=len(xy)))
    rows.append(dict(Locality=loc,Genotype=gen,stat='window_ha',value=A/1e4))
    rows.append(dict(Locality=loc,Genotype=gen,stat='L_global',value=T0,p=pg))
    rows.append(dict(Locality=loc,Genotype=gen,stat='ClarkEvans',value=ce,p=pce))
    rows.append(dict(Locality=loc,Genotype=gen,stat='mean_nn_m',value=nnd.mean()))
    sig=R[obs>hi]; rows.append(dict(Locality=loc,Genotype=gen,stat='L_sig_r',value=float(len(sig)),note=','.join(str(int(x)) for x in sig)))
    rows.append(dict(Locality=loc,Genotype=gen,stat='L_max',value=obs.max(),note=str(R[obs.argmax()])))
S2=pd.DataFrame(rows); K2=pd.DataFrame(knoxrows)
print(S2.round(4).to_string()); print(K2.round(3).to_string())
S2.to_csv(TAB+'/spatial_cases.csv',index=False); K2.to_csv(TAB+'/knox.csv',index=False)
import pickle; pickle.dump(dict(R=R,curves=curves),open(PROC+'/spatial2.pkl','wb'))
