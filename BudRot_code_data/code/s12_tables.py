import sys, os, json; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from config import *; from common import *
import pickle
X=pickle.load(open(PROC+'/temporal3.pkl','rb')); F=X['F']; B=X['B']; PH=X['PH']
SI=pd.read_csv(TAB+'/spatial_incidence_KFG_bb.csv'); GE=pd.read_csv(TAB+'/geostat_severity.csv')
SIM=pd.read_csv(TAB+'/simulation_summary.csv')
K=pd.read_csv(TAB+'/knox.csv'); SC=pd.read_csv(TAB+'/spatial_cases.csv')
U3=UNITS[:3]; VN={'CI':'Cumulative incidence','CSI':'Cumulative severity index','AUDPS':'Cumulative AUDPS'}
RS={'Exponential':'*r*_{E}','Monomolecular':'*r*_{M}','Logistic':'*r*_{L}','Gompertz':'*r*_{G}'}
fmt=lambda x,d=3: '–' if pd.isna(x) else f'{x:.{d}f}'
T={}
# Table 2 best models
t=[]
for loc,gen in U3:
    for v in ['CI','CSI','AUDPS']:
        b=B[(B.Locality==loc)&(B.Genotype==gen)&(B.Variable==v)].iloc[0]
        t.append([f'{gen}, {loc}',VN[v],b.Model,fmt(b.b0,2),fmt(b.y0,4),f'{RS[b.Model]} = {b.r:.3f} ({b.r_se:.3f})',fmt(b.K,2),fmt(b.R2,3),fmt(b.RMSE,3),fmt(b.w,2)])
T['t2']=t
# Table 3 phases
t=[]
for loc,gen in U3:
    for v in ['CI','CSI','AUDPS']:
        row=[f'{gen}, {loc}',VN[v]]
        for ph in ['I','II','III']:
            r=PH[(PH.Locality==loc)&(PH.Genotype==gen)&(PH.Variable==v)&(PH.Phase.str.startswith(ph+' '))].iloc[0]
            if np.isnan(r.r_phase): row+=['n.r.' if r.n==0 else 'n.e.','–','–']
            else: row+=[f'{int(r.start)}–{int(r.end)}',f'{r.r_phase:.3f} ({r.r_se:.3f})',f'{r.abs_rate:.3f}']
        t.append(row)
T['t3']=t
# Table 4 spatial incidence by period
t=[]
for loc,gen in U3:
    for p in ['P1-12','P13-24','P25-36','P1-36']:
        r=SI[(SI.Locality==loc)&(SI.Genotype==gen)&(SI.set==p)].iloc[0]
        f2=lambda c: '–' if pd.isna(r[c]) else f'{r[c]:.2f}'
        t.append([f'{gen}, {loc}',p[1:].replace('-','–'),str(int(r.n_cases)),f2('L_P'),f2('F_P'),f2('G_P'),f2('D'),'–' if pd.isna(r.theta) else f'{r.theta:.3f}',f2('Tarone_P'),'–' if pd.isna(r.best) else r.best])
T['t4']=t
# Table 5 geostat severity periods
t=[]
for loc,gen in U3:
    for p in ['P1-12','P13-24','P25-36','P1-36']:
        r=GE[(GE.Locality==loc)&(GE.Genotype==gen)&(GE.set==p)].iloc[0]
        if pd.isna(r.get('nb_VMR')): t.append([f'{gen}, {loc}',p[1:].replace('-','–'),str(int(r.nonzero)),'–','–','–','–','–','–','–']); continue
        mdl=r.model if isinstance(r.model,str) else '–'
        rng_='–' if mdl in ('–','pure nugget') else (f'≥{r.range_m:.0f}' if r.range_m>=119.9 else f'{r.range_m:.0f}')
        t.append([f'{gen}, {loc}',p[1:].replace('-','–'),str(int(r.nonzero)),f'{r.nb_VMR:.2f}',f'{r.nb_k:.3f}',mdl.capitalize() if mdl!='–' else '–',fmt(r.nugget,3) if mdl!='–' else '–',fmt(r.psill,3) if mdl!='–' else '–',rng_,(f'{r.nug_ratio:.0f} ({r.dependence})' if mdl!='–' else '–')])
T['t5']=t
# Table 6 simulation
lab=['New cases, months 19-42','Cumulative incidence at month 42 (%)','sAUDPS incidence 19-42 (%)','sAUDPS severity index 19-42 (%)','Peak prevalence (%)','Secondary cases (%)','Palms eradicated (%)']
labE=['New cases, months 37–60','Cumulative incidence at month 60 (%)','sAUDPS of incidence, months 37–60 (%)','sAUDPS of severity index, months 37–60 (%)','Peak prevalence (%)','Secondary cases (%)','Palms eradicated (%)']
Rv={'Tumaco|Tenera':('0.06 (0.01–0.21)','0.04 (0.01–0.15)'),'Tumaco|Hybrid':('0.12 (0.01–0.35)','0.09 (0.01–0.24)'),'Villavicencio|Tenera':('0.15 (0.01–0.55)','0.10 (0.01–0.36)'),'Villavicencio|Hybrid':('0.28 (0.04–1.61)','0.20 (0.03–1.15)')}
t=[]
for u in ['Tumaco|Tenera','Tumaco|Hybrid','Villavicencio|Tenera','Villavicencio|Hybrid']:
    l,g=u.split('|'); b=SIM[(SIM.Unit==u)&(SIM.Scenario=='baseline')].iloc[0]; e=SIM[(SIM.Unit==u)&(SIM.Scenario=='eradication')].iloc[0]
    for k,(a,ae) in enumerate(zip(lab,labE)):
        t.append([f'{g}, {l}' if k==0 else '',ae,b[a],e[a]])
    t.append(['','Effective reproduction number, *R*',Rv[u][0],Rv[u][1]])
    t.append(['','Reduction of new cases (%)','–',f'{float(e["Reduction of new cases (%)"]):.1f}'])
T['t6']=t
# Supplementary: S1 all models
s1=[]
for _,r in F.sort_values(['Locality','Genotype','Variable','AICc']).iterrows():
    if r.Locality=='Villavicencio' and r.Genotype=='Hybrid': continue
    s1.append([f'{r.Genotype}, {r.Locality}',VN[r.Variable],r.Model,fmt(r.b0,2),fmt(r.y0,4),f'{r.r:.3f} ({r.r_se:.3f})',fmt(r.K,2),fmt(r.R2,3),fmt(r.RMSE,3),fmt(r.dAICc,1),fmt(r.w,2)])
T['s1']=s1
T['s2']=[]
s3=[]
for _,r in SI[SI.set.str.startswith('M')&(SI.n_cases>=5)].iterrows():
    f2=lambda c: '–' if pd.isna(r[c]) else f'{r[c]:.2f}'
    s3.append([f'{r.Genotype}, {r.Locality}',str(int(r.set[1:])),str(int(r.n_cases)),f2('L_P'),f2('F_P'),f2('G_P'),f2('D'),'–' if pd.isna(r.theta) else f'{r.theta:.3f}',f2('Tarone_P'),r.best if isinstance(r.best,str) else '–'])
T['s3']=s3
s4=[]
for _,r in GE[GE.set.str.startswith('M')&(GE.nonzero>=3)].iterrows():
    mdl=r.model if isinstance(r.model,str) else 'n.e.'
    s4.append([f'{r.Genotype}, {r.Locality}',str(int(r.set[1:])),str(int(r.nonzero)),fmt(r.nb_VMR,2),fmt(r.nb_k,3) if r.nb_k<100 else '>100',mdl,('–' if mdl=='n.e.' else f'{r.nug_ratio:.0f} ({r.dependence})')])
T['s4']=s4
s5=[]
for loc,gen in U3:
    for _,r in K[(K.Locality==loc)&(K.Genotype==gen)].iterrows():
        s5.append([f'{gen}, {loc}',f'≤{int(r.s)} m, ≤{int(r.t)} mo',f'{int(r.obs)}',f'{r.exp:.1f}',f'{r.p:.3f}'])
T['s5']=s5
json.dump(T,open(PROC+'/tables2.json','w'),ensure_ascii=False)
for k in ['t2','t3','t4','t5']:
    print(k); [print(r) for r in T[k]]
