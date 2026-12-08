"""Descriptive comparisons reported in the Results: Fisher's exact tests of final incidence and of the
proportion of severe cases (peak class >= 4), Mann-Whitney U test of the per-palm AUDPS, and relapse rates."""
import sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from config import *
import numpy as np, pandas as pd
from scipy import stats
P=pd.read_csv(PROC+'/palms_feat.csv')
U={('Tumaco','Tenera'):'TT',('Tumaco','Hybrid'):'TH',('Villavicencio','Tenera'):'VT',('Villavicencio','Hybrid'):'VH'}
g={v:P[(P['loc']==l)&(P.gen==k)] for (l,k),v in U.items()}
rows=[]
def fisher(a,b,lab,what,fa,fb):
    t=[[fa(a).sum(),(~fa(a)).sum()],[fb(b).sum(),(~fb(b)).sum()]]; o,p=stats.fisher_exact(t)
    rows.append(dict(comparison=lab,variable=what,group1=f'{t[0][0]}/{sum(t[0])}',group2=f'{t[1][0]}/{sum(t[1])}',odds_ratio=round(o,2),P=p))
inc=lambda d:d.ever.astype(bool)
for a,b in [('TT','TH'),('VT','VH'),('TT','VT'),('TH','VH')]: fisher(g[a],g[b],f'{a} vs {b}','final incidence',inc,inc)
sev=lambda d:(d.peak>=4)
for a,b in [('TT','TH'),('TT','VT')]:
    fisher(g[a][g[a].ever],g[b][g[b].ever],f'{a} vs {b}','severe cases (peak class >= 4) among diseased',sev,sev)
for a,b in [('TT','TH'),('TT','VT')]:
    x=g[a][g[a].ever].sev_audps; y=g[b][g[b].ever].sev_audps; p=stats.mannwhitneyu(x,y).pvalue
    rows.append(dict(comparison=f'{a} vs {b}',variable='per-palm AUDPS of diseased palms (median)',group1=round(x.median(),1),group2=round(y.median(),1),odds_ratio=np.nan,P=p))
for k,d in g.items():
    dd=d[d.ever]; rows.append(dict(comparison=k,variable='relapse (% of diseased)',group1=f'{dd.relapse.sum()}/{len(dd)}',group2=round(100*dd.relapse.mean(),1) if len(dd) else np.nan,odds_ratio=np.nan,P=np.nan))
R=pd.DataFrame(rows); R.to_csv(TAB+'/descriptive_tests.csv',index=False); print(R.to_string())
