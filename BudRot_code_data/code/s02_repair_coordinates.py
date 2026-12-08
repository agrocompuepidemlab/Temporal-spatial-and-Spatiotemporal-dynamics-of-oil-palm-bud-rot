import sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from config import *
import pandas as pd, numpy as np, re, itertools
from pyproj import Transformer
OUT=PROC
raw=pd.read_excel(RAW_MAIN,sheet_name='basedatostesis',header=None); d=raw.iloc[2:].reset_index(drop=True)
P=pd.read_csv(f'{OUT}/palms_feat.csv')
c1=d.iloc[:,5].map(lambda v:'nan' if pd.isna(v) else str(v)); c2=d.iloc[:,6].map(lambda v:'nan' if pd.isna(v) else str(v))
tr={'Tumaco':Transformer.from_crs(4326,32617,always_xy=True),'Villavicencio':Transformer.from_crs(4326,32618,always_xy=True)}
def toks(s):
    s=s.replace(',','.').replace('°',' ').replace("'",' ').replace('"',' ')
    s=re.sub(r'\s*\.\s*(?=\d)','.',s); s=re.sub(r'[NWnw]',' ',s)
    return re.findall(r'\d+\.?\d*',s)
# reference ranges from intact strings in older files
ref={'Tumaco':[], 'Villavicencio':[]}
for f,sh in [(RAW_COORDS,0),(RAW_PC,'datostesis')]:
    x=pd.read_excel(f,sheet_name=sh); x.columns=[str(c).strip() for c in x.columns]
    for z,s in zip(x.zona,x.coordenadas):
        t=toks(str(s))
        if len(t)==6:
            loc='Tumaco' if 'tumaco' in str(z).lower() else 'Villavicencio'
            ref[loc].append([float(v) for v in t])
EXP={'Tumaco':(1,29,78,46),'Villavicencio':(4,5,73,27)}
RNG={}
for loc,v in ref.items():
    v=np.array(v); ok=(v[:,0]==EXP[loc][0])&(v[:,1]==EXP[loc][1])&(v[:,3]==EXP[loc][2])&(v[:,4]==EXP[loc][3])
    v=v[ok]; RNG[loc]=dict(lat=(np.percentile(v[:,2],1)-2,np.percentile(v[:,2],99)+2,np.median(v[:,2])),lon=(np.percentile(v[:,5],1)-2,np.percentile(v[:,5],99)+2,np.median(v[:,5])))
print(RNG)
def cands(tok):
    out=set()
    base=tok if '.' in tok else tok
    for k in range(0,3):
        for pos in itertools.combinations_with_replacement(range(len(base)+1),k):
            s=list(base)
            for p in sorted(pos,reverse=True): s.insert(p,'0')
            s=''.join(s)
            if s.endswith('.'): s+='0'
            try: out.add(float(s))
            except: pass
    return out
def repair(s,loc):
    t=toks(s)
    if len(t)!=6: return None
    exp=EXP[loc]
    dm=[float(x) for x in (t[0],t[1],t[3],t[4])]
    def fix(v,e):
        return e if (v==e or e in cands(str(int(v)) if float(v).is_integer() else str(v))) else None
    if None in [fix(dm[0],exp[0]),fix(dm[1],exp[1]),fix(dm[2],exp[2]),fix(dm[3],exp[3])]: return None
    res=[]
    for tok,key in [(t[2],'lat'),(t[5],'lon')]:
        lo,hi,md=RNG[loc][key]; cs=[c for c in cands(tok) if lo<=c<=hi and c<60]
        if not cs: return None
        # prefer fewest inserted zeros, then closest to median
        def nz(c): return abs(len(f'{c}'.replace('.0',''))-len(tok.rstrip('.')))
        cs.sort(key=lambda c:(abs(c-md)>12, abs(c-md))); res.append(cs[0])
    lat=exp[0]+exp[1]/60+res[0]/3600; lon=-(exp[2]+exp[3]/60+res[1]/3600)
    return tr[loc].transform(lon,lat)
n_rep=0
for i in np.where(P.ever & ~P.located)[0]:
    loc=P.loc[i,'loc']
    for s in [c1[i],c2[i],c1[i]+' '+c2[i]]:
        if s in ('nan','nan nan'): continue
        r=repair(s,loc)
        if r: P.loc[i,['Ex','Nx']]=r; P.loc[i,'src']='repaired GPS'; n_rep+=1; break
for loc in ['Tumaco','Villavicencio']:
    m=(P['loc']==loc)&P.Ex.notna(); med=P.loc[m,['Ex','Nx']].median()
    far=m&(np.hypot(P.Ex-med.Ex,P.Nx-med.Nx)>400); P.loc[far,['Ex','Nx']]=np.nan; P.loc[far,'src']='rejected'
# isolated points: located cases > 100 m from any other located case of the same locality (likely GPS errors)
for loc in ['Tumaco','Villavicencio']:
    idx=np.where((P['loc']==loc)&P.Ex.notna())[0]; xy=P.loc[idx,['Ex','Nx']].values
    dd=np.hypot(xy[:,None,0]-xy[None,:,0],xy[:,None,1]-xy[None,:,1]); np.fill_diagonal(dd,np.inf)
    iso=idx[dd.min(1)>100]; P.loc[iso,['Ex','Nx']]=np.nan; P.loc[iso,'src']='isolated'
P['located']=P.Ex.notna(); P['E']=P.Ex; P['N']=P.Nx
P.to_csv(f'{OUT}/palms_feat.csv',index=False)
print('repaired',n_rep); print(P[P.ever].groupby(['loc','gen']).agg(cases=('ever','sum'),located=('located','sum')))
print(P[P.ever].groupby(['loc','gen','src']).size())
