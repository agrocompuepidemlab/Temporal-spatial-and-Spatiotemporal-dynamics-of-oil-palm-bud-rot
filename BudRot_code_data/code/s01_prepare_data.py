import sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from config import *
import pandas as pd, numpy as np, re
from pyproj import Transformer
OUT=PROC
raw=pd.read_excel(RAW_MAIN,sheet_name='basedatostesis',header=None)
d=raw.iloc[2:].reset_index(drop=True)
meta=d.iloc[:,:9].copy(); meta.columns=['planta','zona','lote','rep','material','c1','c2','E','N']
meta['loc']=meta.zona.astype(str).str.strip().str.lower().map({'tumaco':'Tumaco','libertad':'Villavicencio'})
meta['gen']=meta.lote.astype(str).str.strip().str.lower().map(lambda s:'Tenera' if 'ten' in s else 'Hybrid')
S=d.iloc[:,9:45].apply(pd.to_numeric,errors='coerce').values
S=np.nan_to_num(S).astype(int); T=S.shape[1]
# ---- coordinates: match damaged strings (zeros stripped) to intact GPS strings of earlier files
def zkey(s):
    s=str(s)
    if not re.search(r'\d',s) or s.strip() in ('0','nan'): return None
    k=re.sub(r'[^1-9]','',s); return k if len(k)>=8 else None
def parse_ok(s):
    s=str(s).replace(',','.'); s=re.sub(r'\s*\.\s*','.',s); s=re.sub(r'\.(?=\D)|\.$',' ',s)
    n=[float(x) for x in re.findall(r'\d+(?:\.\d+)?',s)]
    if len(n)!=6: return None
    return n[0]+n[1]/60+n[2]/3600, -(n[3]+n[4]/60+n[5]/3600)
tr={'Tumaco':Transformer.from_crs(4326,32617,always_xy=True),'Villavicencio':Transformer.from_crs(4326,32618,always_xy=True)}
ref=[]
for f,sheet,col in [(RAW_COORDS,0,'coordenadas'),(RAW_PC,'datostesis','coordenadas')]:
    x=pd.read_excel(f,sheet_name=sheet); x.columns=[str(c).strip() for c in x.columns]
    for z,s in zip(x['zona'],x[col]):
        k=zkey(s); p=parse_ok(s)
        if k and p:
            loc='Tumaco' if 'tumaco' in str(z).lower() else 'Villavicencio'
            e,n=tr[loc].transform(p[1],p[0]); ref.append((loc,k,e,n))
R=pd.DataFrame(ref,columns=['loc','key','E','N']).drop_duplicates(['loc','key'])
R=R.groupby(['loc','key'])[['E','N']].median().reset_index()
dis=S.max(1)>0
Ex=np.full(len(meta),np.nan); Nx=Ex.copy(); src=np.array(['none']*len(meta),dtype=object)
t3114=Transformer.from_crs(3114,32617,always_xy=True)
for i in np.where(dis)[0]:
    loc=meta.loc[i,'loc']
    for s in [meta.loc[i,'c1'],meta.loc[i,'c2'],str(meta.loc[i,'c1'])+' '+str(meta.loc[i,'c2'])]:
        k=zkey(s)
        if k is None: continue
        hit=R[(R['loc']==loc)&(R.key==k)]
        if len(hit): Ex[i],Nx[i]=hit.E.iloc[0],hit.N.iloc[0]; src[i]='matched GPS'; break
    if src[i]=='none' and loc=='Tumaco':
        try:
            e,n=float(meta.loc[i,'E']),float(meta.loc[i,'N'])
            if 1_000_000<e<2_000_000 and 600_000<n<700_000: Ex[i],Nx[i]=t3114.transform(e,n); src[i]='MAGNA 3114'
        except: pass
P=meta[['loc','gen']].copy(); P['Ex']=Ex; P['Nx']=Nx; P['src']=src
# plausibility filter: within 400 m of locality case median
for loc in ['Tumaco','Villavicencio']:
    m=(P['loc']==loc)&P.Ex.notna(); med=P.loc[m,['Ex','Nx']].median()
    far=m&(np.hypot(P.Ex-med.Ex,P.Nx-med.Nx)>400); P.loc[far,['Ex','Nx']]=np.nan; P.loc[far,'src']='rejected'
P['located']=P.Ex.notna()
P['mat']=P.gen.str[0]+'_all'
P['id']=np.arange(len(P))
f=np.where(dis,(S>0).argmax(1)+1,0); P['first']=f; P['ever']=f>0
P['peak']=S.max(1); P['dur']=(S>0).sum(1)
P['last']=np.where(dis,T-np.argmax((S>0)[:,::-1],axis=1),0)
P['last_class']=[S[i,P['last'][i]-1] if dis[i] else 0 for i in range(len(P))]
P['relapse']=[((np.diff((r>0).astype(int))==1).sum()+(r[0]>0))>1 for r in S]
P['sev_audps']=[(r/6*100).sum() for r in S]   # monthly stairs
P['E']=P.Ex; P['N']=P.Nx
P.to_csv(f'{OUT}/palms_feat.csv',index=False); np.save(f'{OUT}/S.npy',S)
print(P.groupby(['loc','gen']).agg(N=('id','size'),cases=('ever','sum'),located=('located','sum')))
print(P[P.ever].groupby(['loc','gen','src']).size())
print(P[P.ever].groupby(['loc','gen'])[['peak','dur','relapse']].mean().round(2))
# ---- eradication from summary sheets (month 1 = Sept 2011)
def er(sheet,col_lab='erradicadas'):
    r=pd.read_excel(RAW_MAIN,sheet_name=sheet,header=None)
    pos=[(i,j) for i in range(r.shape[0]) for j in range(r.shape[1]) if str(r.iat[i,j]).strip().lower()==col_lab]
    i0,j0=[p for p in pos if p[1]>=10][0]
    mcol=[j for j in range(r.shape[1]) if str(r.iat[i0,j]).strip().lower() in ('mes','')][:1]
    vals=r.iloc[i0+1:i0+40,j0].tolist(); months=r.iloc[i0+1:i0+40,j0-2 if sheet!='TenLIB' else j0-3].tolist()
    return vals,months
E={}
for sh,u in [('TumTen','Tumaco|Tenera'),('TumHib','Tumaco|Hybrid'),('TenLIB','Villavicencio|Tenera')]:
    r=pd.read_excel(RAW_MAIN,sheet_name=sh,header=None)
    # locate header row containing 'erradicadas' in columns >=10
    hit=[(i,j) for i in range(r.shape[0]) for j in range(10,r.shape[1]) if str(r.iat[i,j]).strip().lower()=='erradicadas'][0]
    i0,j0=hit
    mj=[j for j in range(9,j0) if str(r.iat[i0+1,j]).strip().lower().startswith('sep')][0]
    mon=[str(r.iat[i,mj]).strip().lower()[:3] for i in range(i0+1,i0+40)]
    val=[r.iat[i,j0] for i in range(i0+1,i0+40)]
    seq=['sep','oct','nov','dic','ene','feb','mar','abr','may','jun','jul','ago']
    out=np.zeros(T); m=0; prev=None
    for mo,v in zip(mon,val):
        if mo=='nan' or mo=='': break
        mo='ago' if mo.startswith('ag') else mo
        if prev is not None:
            step=(seq.index(mo)-seq.index(prev))%12; m+=step if step>0 else 12
        prev=mo
        if m<T: out[m]=0 if pd.isna(v) else float(v)
    E[u]=out
E['Villavicencio|Hybrid']=np.zeros(T)
pd.DataFrame(E).to_csv(f'{OUT}/eradication_monthly.csv',index_label='month0')
print({k:int(v.sum()) for k,v in E.items()})
for k,v in E.items(): print(k,v.astype(int).tolist())
