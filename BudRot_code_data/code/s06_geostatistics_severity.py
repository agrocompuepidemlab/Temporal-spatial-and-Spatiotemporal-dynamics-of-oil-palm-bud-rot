import sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from config import *
from common import *
import pickle, warnings; warnings.filterwarnings('ignore')
from scipy.optimize import minimize, curve_fit
from scipy.special import gammaln
from scipy import stats
from scipy.spatial.distance import pdist, squareform
from pykrige.ok import OrdinaryKriging
from shapely import contains_xy
L=pickle.load(open(PROC+'/lattice.pkl','rb'))
P=pd.read_csv(PROC+'/palms_feat.csv')
PER={'1-12':(1,12),'13-24':(13,24),'25-36':(25,36),'1-36':(1,36)}
def sph(h,c0,c,a): return np.where(h<a,c0+c*(1.5*h/a-0.5*(h/a)**3),c0+c)
def exp_(h,c0,c,a): return c0+c*(1-np.exp(-3*h/a))
def gau(h,c0,c,a): return c0+c*(1-np.exp(-3*(h/a)**2))
VM={'spherical':sph,'exponential':exp_,'gaussian':gau}
def empvar(xy,z,lag=10,maxd=120):
    D=squareform(pdist(xy)); G=0.5*(z[:,None]-z[None,:])**2; iu=np.triu_indices(len(z),1); d=D[iu]; g=G[iu]
    bins=np.arange(0,maxd+lag,lag); h=[];gm=[];nn=[]
    for a,b in zip(bins[:-1],bins[1:]):
        s=(d>a)&(d<=b)
        if s.sum()>=10: h.append(d[s].mean()); gm.append(g[s].mean()); nn.append(s.sum())
    return np.array(h),np.array(gm),np.array(nn)
def fitvar(h,g,n,var):
    out={}
    for nm,fn in VM.items():
        best=None
        for a0 in [15,30,60,90]:
            def obj(p):
                c0,c,a=p; m=fn(h,c0,c,a); return np.sum(n*(g-m)**2/np.maximum(m,1e-9)**2)
            r=minimize(obj,[var*0.3,var*0.7,a0],method='L-BFGS-B',bounds=[(0,3*var),(0,3*var),(5,120)])
            if best is None or r.fun<best.fun: best=r
        c0,c,a=best.x; m=fn(h,c0,c,a); sse=np.sum(n*(g-m)**2/np.maximum(m,1e-9)**2)
        out[nm]=dict(c0=c0,c=c,a=a,wsse=sse,aic=len(h)*np.log(sse/len(h))+6)
    c0=np.average(g,weights=n); sse=np.sum(n*(g-c0)**2/c0**2); out['pure nugget']=dict(c0=c0,c=0,a=0,wsse=sse,aic=len(h)*np.log(sse/len(h))+2)
    return out
def nb_test(y):
    mu=y.mean(); llp=stats.poisson.logpmf(y,mu).sum()
    def nll(lk):
        k=np.exp(lk); return -np.sum(gammaln(y+k)-gammaln(k)-gammaln(y+1)+k*np.log(k/(k+mu))+y*np.log(mu/(k+mu)))
    r=minimize(lambda p:nll(p[0]),[0.0],method='Nelder-Mead'); k=np.exp(r.x[0]); LR=2*(-r.fun-llp)
    return dict(mean=mu,var=y.var(ddof=1),VMR=y.var(ddof=1)/mu if mu>0 else np.nan,k=k,LR=LR,P=0.5*(1-stats.chi2.cdf(max(LR,0),1)) if LR>0 else 1.0)
res=[];vg={};kr={}
for u,D in L.items():
    nodes=D['nodes']; c=D['cases']; keep=D['qkeep']; inv=D['qinv']; nq=D['qcnt']
    # quadrat centroids
    cent=np.array([nodes[inv==q].mean(0) for q in range(len(D['quq']))])
    # severity class per node per month
    Snode=np.zeros((len(nodes),T)); 
    for _,r in c.iterrows(): Snode[int(r.node)]=S[int(r.id)]
    qsum=np.array([Snode[inv==q].sum(0) for q in range(len(D['quq']))])     # sum of classes per quadrat per month
    SIq=qsum/(SMAX*nq[:,None])*100
    sets={f'P{k}':v for k,v in PER.items()}; sets.update({f'M{m:02d}':(m,m) for m in range(1,T+1)})
    for key,(a,b) in sets.items():
        sel=slice(a-1,b)
        z=SIq[:,sel].sum(1)[keep]          # AUDPS (stairs, monthly) for periods; SI for single months
        cnt=qsum[:,sel].sum(1)[keep].astype(int)
        xy=cent[keep]; rec=dict(Locality=u[0],Genotype=u[1],set=key,variable='AUDPS' if key[0]=='P' else 'SI',quadrats=len(z),nonzero=int((z>0).sum()),mean=z.mean())
        if (z>0).sum()>=3: rec.update({f'nb_{k}':v for k,v in nb_test(cnt).items()})
        if (z>0).sum()>=5:
            zt=np.log1p(z); h,g,n=empvar(xy,zt)
            if len(h)>=4:
                F=fitvar(h,g,n,zt.var())
                bm=min(F,key=lambda k:F[k]['aic']); bf=F[bm]
                ratio=bf['c0']/(bf['c0']+bf['c']) if bf['c']>0 else 1.0
                cls='strong' if ratio<0.25 else ('moderate' if ratio<=0.75 else 'weak')
                rec.update(model=bm,nugget=bf['c0'],psill=bf['c'],range_m=bf['a'],nug_ratio=ratio*100,dependence=cls,shapiro_P=stats.shapiro(zt).pvalue)
                vg[(u,key)]=dict(h=h,g=g,n=n,F=F,best=bm)
                if key[0]=='P':
                    W=D['W']; bx=W.bounds; gx=np.arange(bx[0],bx[2],3.0); gy=np.arange(bx[1],bx[3],3.0)
                    if bm=='pure nugget': Z=np.full((len(gy),len(gx)),np.expm1(zt.mean()))
                    else:
                        ok=OrdinaryKriging(xy[:,0],xy[:,1],zt,variogram_model=bm,variogram_parameters={'sill':bf['c0']+bf['c'],'range':bf['a'],'nugget':bf['c0']},verbose=False,enable_plotting=False)
                        Z,ss=ok.execute('grid',gx,gy); Z=np.expm1(np.asarray(Z))
                    GX,GY=np.meshgrid(gx,gy); Z=np.where(contains_xy(W,GX,GY),Z,np.nan)
                    # LOO cross-validation
                    kr[(u,key)]=dict(gx=gx,gy=gy,Z=Z,xy=xy,z=z,bx=bx)
        res.append(rec)
R=pd.DataFrame(res); pd.set_option('display.width',250)
print(R[R.set.str.startswith('P')].round(3).to_string())
print(R[R.set.str.startswith('M')][['Locality','Genotype','set','nonzero','nb_VMR','nb_k','nb_P','model','nug_ratio','dependence']].round(3).to_string())
R.to_csv(TAB+'/geostat_severity.csv',index=False)
pickle.dump(dict(R=R,vg=vg,kr=kr),open(PROC+'/geostat.pkl','wb'))
