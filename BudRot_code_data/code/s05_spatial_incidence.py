import sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from config import *
from common import *
import pickle
from scipy.spatial import cKDTree
from scipy.optimize import minimize
from scipy.special import betaln, gammaln
from scipy import stats
rng=np.random.default_rng(42)
L=pickle.load(open(PROC+'/lattice.pkl','rb'))
R=np.arange(0,61,2.0); NS=199
PERIODS={'1-12':(1,12),'13-24':(13,24),'25-36':(25,36),'1-36':(1,36)}
def kfg(nodes,sel,W_area,samp):
    pts=nodes[sel]; n=len(pts); tr=cKDTree(pts)
    d=tr.sparse_distance_matrix(tr,R.max(),output_type='ndarray')['v']; d=d[d>0]
    K=np.array([(d<=r).sum() for r in R])*W_area/(n*(n-1)); Lr=np.sqrt(K/np.pi)-R
    nn=tr.query(pts,2)[0][:,1]; G=np.array([(nn<=r).mean() for r in R])
    es=tr.query(samp)[0]; F=np.array([(es<=r).mean() for r in R])
    return Lr,F,G
def bb_fit(k,n):
    # beta-binomial ML in (p,theta), theta=1/(a+b)
    def nll(par):
        p=1/(1+np.exp(-par[0])); th=np.exp(par[1]); a=p/th; b=(1-p)/th
        return -np.sum(gammaln(n+1)-gammaln(k+1)-gammaln(n-k+1)+betaln(k+a,n-k+b)-betaln(a,b))
    p0=max(k.sum()/n.sum(),1e-4); best=None
    for th0 in [0.01,0.1,1]:
        r=minimize(nll,[np.log(p0/(1-p0)),np.log(th0)],method='Nelder-Mead',options=dict(maxiter=4000,xatol=1e-8,fatol=1e-10))
        if best is None or r.fun<best.fun: best=r
    p=1/(1+np.exp(-best.x[0])); th=np.exp(best.x[1])
    llb=np.sum(stats.binom.logpmf(k,n,k.sum()/n.sum()))
    return p,th,-best.fun,llb
def tarone(k,n):
    p=k.sum()/n.sum(); S=np.sum((k-n*p)**2/(p*(1-p)))-np.sum(n)  # C(alpha)
    Z=S/np.sqrt(2*np.sum(n*(n-1))); return Z,1-stats.norm.cdf(Z)
def dispersion(k,n):
    p=k.sum()/n.sum(); vobs=np.var(k/n,ddof=1); vbin=p*(1-p)*np.mean(1/n); return vobs/vbin
res=[];curves={};freq={}
for (loc,gen),D in L.items():
    nodes=D['nodes']; c=D['cases']; A=D['W'].area
    from shapely import contains_xy
    bx=D['W'].bounds; samp=np.column_stack([rng.uniform(bx[0],bx[2],6000),rng.uniform(bx[1],bx[3],6000)]); samp=samp[contains_xy(D['W'],samp[:,0],samp[:,1])][:3000]
    sets={}
    for nm,(a,b) in PERIODS.items(): sets['P'+nm]=c[(c['first']>=a)&(c['first']<=b)].node.values
    for m in range(1,T+1): sets[f'M{m:02d}']=c[c['first']<=m].node.values   # cumulative to month m
    for key,ids in sets.items():
        n=len(ids); rec=dict(Locality=loc,Genotype=gen,set=key,n_cases=n)
        if n>=5:
            sel=np.zeros(len(nodes),bool); sel[ids]=True
            obs=kfg(nodes,sel,A,samp)
            sims=[kfg(nodes,np.isin(np.arange(len(nodes)),rng.choice(len(nodes),n,replace=False)),A,samp) for _ in range(NS)]
            for fi,fname in enumerate(['L','F','G']):
                S_=np.array([s[fi] for s in sims]); mu=S_.mean(0); lo,hi=np.quantile(S_,[.025,.975],0)
                # DCLF global test over 0-60 m
                u=lambda z:np.sum((z-mu)**2); Tobs=u(obs[fi]); Ts=np.array([u(s) for s in S_]); p=(1+(Ts>=Tobs).sum())/(NS+1)
                # direction: positive => aggregation for L and G, negative for F
                dev=np.mean(obs[fi][(R>=5)&(R<=40)]-mu[(R>=5)&(R<=40)])
                rec[f'{fname}_P']=p; rec[f'{fname}_dev']=dev
                curves[(loc,gen,key,fname)]=dict(obs=obs[fi],mu=mu,lo=lo,hi=hi)
        # quadrat incidence
        kq=np.bincount(D['qinv'],weights=np.isin(np.arange(len(nodes)),ids).astype(float),minlength=len(D['quq']))[D['qkeep']].astype(int)
        nq=D['qcnt'][D['qkeep']]
        rec.update(quadrats=len(kq),q_pos=int((kq>0).sum()))
        if kq.sum()>=3:
            p,th,llbb,llb=bb_fit(kq,nq); Z,pz=tarone(kq,nq); Dd=dispersion(kq,nq)
            LR=2*(llbb-llb); pLR=0.5*(1-stats.chi2.cdf(max(LR,0),1)) if LR>0 else 1.0
            rec.update(p_hat=kq.sum()/nq.sum(),theta=th,D=Dd,Tarone_Z=Z,Tarone_P=pz,LR=LR,LR_P=pLR,best=('beta-binomial' if pLR<0.05 else 'binomial'))
            # frequency table for n=9 quadrats
            m9=nq==9; ks=np.arange(0,6)
            obsf=np.array([(kq[m9]==k).sum() for k in ks]); obsf[-1]+= (kq[m9]>ks[-1]).sum()
            pb=k_=None
            eb=stats.binom.pmf(ks,9,kq.sum()/nq.sum())*m9.sum()
            a=p/th; b=(1-p)/th; ebb=stats.betabinom.pmf(ks,9,a,b)*m9.sum()
            freq[(loc,gen,key)]=dict(ks=ks,obs=obsf,bin=eb,bb=ebb)
        res.append(rec)
Rz=pd.DataFrame(res); pd.set_option('display.width',250)
print(Rz[Rz.set.str.startswith('P')].round(3).to_string())
print(Rz[Rz.set.str.startswith('M')][['Locality','Genotype','set','n_cases','L_P','F_P','G_P','D','theta','Tarone_P','LR_P','best']].round(3).to_string())
Rz.to_csv(TAB+'/spatial_incidence_KFG_bb.csv',index=False)
pickle.dump(dict(R=R,curves=curves,freq=freq,res=Rz),open(PROC+'/spinc3.pkl','wb'))
