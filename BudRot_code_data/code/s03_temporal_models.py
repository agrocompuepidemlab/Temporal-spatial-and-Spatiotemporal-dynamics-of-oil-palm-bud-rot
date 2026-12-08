import sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from config import *
from common import *
from scipy.optimize import curve_fit
import pickle, warnings; warnings.filterwarnings('ignore')
P=pd.read_csv(PROC+'/palms_feat.csv'); f=P['first'].values
def expo(t,y0,r): return y0*np.exp(r*t)
def mono(t,y0,r,K): return K-(K-y0)*np.exp(-r*t)
def logi(t,y0,r,K): return K/(1+(K-y0)/y0*np.exp(-r*t))
def gomp(t,y0,r,K): return K*np.exp(np.log(y0/K)*np.exp(-r*t))
MOD={'Exponential':(expo,2),'Monomolecular':(mono,3),'Logistic':(logi,3),'Gompertz':(gomp,3)}
RN={'Exponential':'r_E','Monomolecular':'r_M','Logistic':'r_L','Gompertz':'r_G'}
def b0(name,y0,K):
    if name=='Exponential': return np.log(y0)
    if name=='Monomolecular': return np.log(K/(K-y0))
    if name=='Logistic': return np.log(y0/(K-y0))
    return -np.log(-np.log(y0/K))
VARS={}
UN3=UNITS[:3]
for loc,gen in UNITS:
    m=((P['loc']==loc)&(P.gen==gen)).values; Sm=S[m]; n=m.sum()
    ci=np.array([((f[m]>0)&(f[m]<=k)).mean() for k in t])*100
    cmax=np.maximum.accumulate(Sm,axis=1); csi=cmax.sum(0)/(SMAX*n)*100
    si=Sm.sum(0)/(SMAX*n)*100; caud=np.cumsum(si)   # stairs with 1-month steps
    VARS[(loc,gen)]=dict(CI=ci,CSI=csi,AUDPS=caud,SI=si,PREV=(Sm>0).mean(0)*100)
rows=[];best={}
rng=np.random.default_rng(1)
for (loc,gen) in UN3:
  for var in ['CI','CSI','AUDPS']:
    y=VARS[(loc,gen)][var]; ymax=y.max(); ypos=y[y>0].min()
    for name,(fn,k) in MOD.items():
        bestfit=None
        for s in range(40):
            if k==2: p0=[ypos*rng.uniform(.05,1),rng.uniform(.05,.8)]; bd=([1e-6,1e-4],[ymax,5])
            else: p0=[ypos*rng.uniform(.01,1),rng.uniform(.02,1.2),ymax*rng.uniform(1.0,3)]; bd=([1e-6,1e-4,ymax*0.9],[ymax,5,ymax*50])
            try: p,cov=curve_fit(fn,t,y,p0=p0,bounds=bd,maxfev=20000)
            except Exception: continue
            rss=((y-fn(t,*p))**2).sum()
            if bestfit is None or rss<bestfit[2]: bestfit=(p,cov,rss)
        p,cov,rss=bestfit; nn=len(y)
        aicc=nn*np.log(rss/nn)+2*(k+1)+2*(k+1)*(k+2)/(nn-k-2); se=np.sqrt(np.abs(np.diag(cov)))
        K=p[2] if k==3 else np.nan
        rows.append(dict(Locality=loc,Genotype=gen,Variable=var,Model=name,rate_symbol=RN[name],b0=b0(name,p[0],K),y0=p[0],r=p[1],r_se=se[1],K=K,K_se=se[2] if k==3 else np.nan,
                         R2=1-rss/((y-y.mean())**2).sum(),RMSE=np.sqrt(rss/nn),AICc=aicc,Kbound=(k==3 and p[2]>ymax*49)))
F=pd.DataFrame(rows)
F['dAICc']=F.groupby(['Locality','Genotype','Variable']).AICc.transform(lambda a:a-a.min())
F['w']=F.groupby(['Locality','Genotype','Variable']).dAICc.transform(lambda a:np.exp(-a/2)/np.exp(-a/2).sum())
B=F.sort_values('AICc').groupby(['Locality','Genotype','Variable']).head(1).copy()
# phase-specific rates based on best model thresholds 0.21K and 0.79K (logistic curvature points)
def tcross(row,frac):
    fn=MOD[row.Model][0]; tt=np.linspace(0,60,6001); pr=[row.y0,row.r] if row.Model=='Exponential' else [row.y0,row.r,row.K]
    yy=fn(tt,*pr); K=row.K if row.Model!='Exponential' else np.nan
    if np.isnan(K): return np.nan
    i=np.argmax(yy>=frac*K); return tt[i] if yy.max()>=frac*K else np.inf
ph=[]
for _,b in B.iterrows():
    y=VARS[(b.Locality,b.Genotype)][b.Variable]; K=b.K
    t1,t2=tcross(b,(3-np.sqrt(3))/6),tcross(b,(3+np.sqrt(3))/6)
    for phase,(a,c) in {'I (early, exponential)':(0,t1),'II (intermediate, logistic)':(t1,t2),'III (late, monomolecular)':(t2,99)}.items():
        sel=(t>a)&(t<=c)&(y>0)
        rec=dict(Locality=b.Locality,Genotype=b.Genotype,Variable=b.Variable,Phase=phase,start=np.nan,end=np.nan,n=int(sel.sum()),r_phase=np.nan,r_se=np.nan,abs_rate=np.nan)
        if sel.sum()>=3:
            tt=t[sel]; yy=y[sel]
            if phase.startswith('I '): z=np.log(yy)
            elif phase.startswith('II'): z=np.log(yy/np.maximum(K-yy,1e-9))
            else: z=np.log(K/np.maximum(K-yy,1e-9))
            A=np.vstack([np.ones_like(tt),tt]).T; coef,res,_,_=np.linalg.lstsq(A,z,rcond=None)
            dof=len(tt)-2; s2=((z-A@coef)**2).sum()/max(dof,1); se=np.sqrt(s2*np.linalg.inv(A.T@A)[1,1]) if dof>0 else np.nan
            rec.update(start=tt.min(),end=tt.max(),r_phase=coef[1],r_se=se,abs_rate=np.polyfit(tt,yy,1)[0])
        ph.append(rec)
PH=pd.DataFrame(ph)
pd.set_option('display.width',250)
print(B[['Locality','Genotype','Variable','Model','b0','y0','r','r_se','K','R2','RMSE','w','Kbound']].round(4).to_string())
print(PH.round(4).to_string())
F.to_csv(TAB+'/growth_models_3vars.csv',index=False); PH.to_csv(TAB+'/phase_rates.csv',index=False)
pickle.dump(dict(VARS=VARS,F=F,B=B,PH=PH),open(PROC+'/temporal3.pkl','wb'))
