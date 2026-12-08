"""Build the organized database (Excel + CSV) from the curated data.
Run after s01, s02 and s03. Output: data/BudRot_database_organized.xlsx and data/organized_csv/*.csv"""
import sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from config import *
import numpy as np, pandas as pd, pickle
from pyproj import Transformer
from openpyxl import load_workbook
from openpyxl.styles import Font, PatternFill, Alignment, Border, Side
from openpyxl.utils import get_column_letter

P=pd.read_csv(PROC+'/palms_feat.csv'); S=np.load(PROC+'/S.npy'); T=S.shape[1]
raw=pd.read_excel(RAW_MAIN,sheet_name='basedatostesis',header=None); d=raw.iloc[2:].reset_index(drop=True)
assert len(d)==len(P)
dates=pd.period_range('2011-09',periods=T,freq='M')
MCOL=[f'M{m:02d}_{dates[m-1].strftime("%Y-%m")}' for m in range(1,T+1)]
# ---------- palms
lat=np.full(len(P),np.nan); lon=lat.copy()
for loc,epsg in [('Tumaco',32617),('Villavicencio',32618)]:
    m=(P['loc']==loc)&P.located; tr=Transformer.from_crs(epsg,4326,always_xy=True)
    lo,la=tr.transform(P.loc[m,'E'].values,P.loc[m,'N'].values); lat[m.values]=la; lon[m.values]=lo
mat=d.iloc[:,4].astype(str).str.strip().replace({'nan':'','':''})
rep=d.iloc[:,3].astype(str).str.strip().replace({'nan':''})
palms=pd.DataFrame({
 'palm_id':P.id+1,'palm_label':d.iloc[:,0].values,'locality':P['loc'],'zone_risk':P['loc'].map({'Tumaco':'hot spot','Villavicencio':'cold spot'}),
 'genotype':P.gen.map({'Tenera':'Tenera','Hybrid':'OxG hybrid'}),'progeny_code':mat.values,'replicate':rep.values,
 'utm_E_m':P.E.round(2),'utm_N_m':P.N.round(2),'utm_zone':P['loc'].map({'Tumaco':'WGS84 / UTM 17N (EPSG:32617)','Villavicencio':'WGS84 / UTM 18N (EPSG:32618)'}),
 'lat_wgs84':np.round(lat,7),'lon_wgs84':np.round(lon,7),'coord_status':P.src.map({'none':'not diseased / no GPS','matched GPS':'matched to intact GPS string','repaired GPS':'repaired (lost zeros restored)','MAGNA 3114':'converted from MAGNA-SIRGAS (EPSG:3114)','rejected':'rejected (>400 m from plantation)','isolated':'rejected (>100 m from other cases)'}).fillna(P.src),
 'located':P.located,'diseased_ever':P.ever,'first_month':P['first'].replace(0,np.nan),'first_date':[dates[f-1].strftime('%Y-%m') if f>0 else '' for f in P['first']],
 'peak_class':P.peak,'months_symptomatic':P.dur,'last_symptom_month':P['last'].replace(0,np.nan),'last_class':P.last_class,'relapse':P.relapse,
 'AUDPS_palm':P.sev_audps.round(2)})
# ---------- severity wide / long
wide=pd.concat([palms[['palm_id','locality','genotype']],pd.DataFrame(S,columns=MCOL)],axis=1)
long=pd.DataFrame({'palm_id':np.repeat(palms.palm_id.values,T),'locality':np.repeat(palms.locality.values,T),'genotype':np.repeat(palms.genotype.values,T),
                   'month':np.tile(np.arange(1,T+1),len(P)),'date':np.tile([x.strftime('%Y-%m') for x in dates],len(P)),'severity_class':S.ravel()})
long['symptomatic']=long.severity_class>0
long=long[(long.palm_id.isin(palms.palm_id[palms.diseased_ever]))].reset_index(drop=True)
# ---------- monthly variables per epidemic unit
V=pickle.load(open(PROC+'/temporal3.pkl','rb'))['VARS']
E=pd.read_csv(PROC+'/eradication_monthly.csv')
rows=[]
for (loc,gen) in [('Tumaco','Tenera'),('Tumaco','Hybrid'),('Villavicencio','Tenera'),('Villavicencio','Hybrid')]:
    m=((P['loc']==loc)&(P.gen==gen)).values; N=m.sum(); f=P['first'].values[m]
    new=np.array([(f==k).sum() for k in range(1,T+1)]); er=E[f'{loc}|{gen}'].values
    v=V[(loc,gen)]
    for k in range(T):
        rows.append({'locality':loc,'genotype':'Tenera' if gen=='Tenera' else 'OxG hybrid','month':k+1,'date':dates[k].strftime('%Y-%m'),'palms_N':N,
          'new_cases':int(new[k]),'cumulative_cases':int(new[:k+1].sum()),'symptomatic_palms':int((S[m,k]>0).sum()),
          'cumulative_incidence_pct':round(float(v['CI'][k]),3),'prevalence_pct':round(float(v['PREV'][k]),3),'severity_index_pct':round(float(v['SI'][k]),3),
          'cumulative_severity_index_pct':round(float(v['CSI'][k]),3),'cumulative_AUDPS':round(float(v['AUDPS'][k]),3),
          'eradicated_palms':int(er[k]),'cumulative_eradicated':int(er[:k+1].sum())})
units_m=pd.DataFrame(rows)
# ---------- unit summary
summ=units_m.groupby(['locality','genotype'],sort=False).agg(palms_N=('palms_N','first'),cases_36m=('new_cases','sum'),final_incidence_pct=('cumulative_incidence_pct','last'),
     peak_prevalence_pct=('prevalence_pct','max'),final_cumulative_AUDPS=('cumulative_AUDPS','last'),eradicated_36m=('eradicated_palms','sum')).reset_index()
pk=units_m.loc[units_m.groupby(['locality','genotype'],sort=False).prevalence_pct.idxmax(),'month'].values; summ.insert(5,'peak_prevalence_month',pk)
for c,f in [('located_cases',lambda g:g.located.sum()),('severe_cases_class_ge4',lambda g:(g.peak_class>=4).sum()),('relapsing_cases',lambda g:g.relapse.sum())]:
    summ[c]=[f(palms[(palms.locality==r.locality)&(palms.genotype==r.genotype)&palms.diseased_ever]) for r in summ.itertuples()]
# ---------- climate
cl=pd.read_csv(PROC+'/climate_monthly.csv')
clim=pd.concat([
  pd.DataFrame({'locality':'Tumaco','date':cl.Tumaco_date,'mean_temperature_C':cl.Tumaco_T,'relative_humidity_pct':cl.Tumaco_RH,'rainfall_mm_month':cl.Tumaco_P_mm,'rainfall_mm_day_original':np.nan}),
  pd.DataFrame({'locality':'Villavicencio','date':cl.Villavicencio_date,'mean_temperature_C':cl.Villavicencio_T,'relative_humidity_pct':cl.Villavicencio_RH,'rainfall_mm_month':cl.Villavicencio_P_mm_month,'rainfall_mm_day_original':cl.Villavicencio_P_mm_day})],ignore_index=True)
clim['study_month']=[(int(x[:4])-2011)*12+int(x[5:])-8 for x in clim.date]
clim=clim[['locality','study_month','date','mean_temperature_C','relative_humidity_pct','rainfall_mm_month','rainfall_mm_day_original']]
# ---------- dictionary
DIC=[
('README','','Base de datos organizada del estudio de pudrición del cogollo (PC, Phytophthora palmivora) en palma de aceite: Tenera vs. híbrido OxG en Tumaco (hot spot) y Villavicencio (cold spot), 36 evaluaciones mensuales (septiembre 2011 – agosto 2014). Generada por code/s00_build_organized_database.py a partir de data/raw.'),
('palms','palm_id','Identificador único de palma (1–3009), en el orden de la hoja basedatostesis'),
('palms','palm_label','Número de planta en el archivo original'),
('palms','locality / zone_risk','Localidad y su condición epidemiológica (hot spot / cold spot)'),
('palms','genotype','Tenera (E. guineensis dura × pisifera) u OxG hybrid (E. oleifera × E. guineensis)'),
('palms','progeny_code / replicate','Código de progenie y repetición tal como aparecen en el archivo original (vacío si no se registró)'),
('palms','utm_E_m, utm_N_m','Coordenadas UTM WGS84 en metros (zona 17N en Tumaco, 18N en Villavicencio); solo palmas enfermas con GPS verificado'),
('palms','lat_wgs84, lon_wgs84','Coordenadas geográficas en grados decimales'),
('palms','coord_status','Origen o estado de la coordenada tras la depuración (ver Supplementary Methods S1)'),
('palms','located','TRUE si la palma tiene coordenada verificada'),
('palms','diseased_ever','TRUE si la palma presentó síntomas (clase ≥1) al menos una vez'),
('palms','first_month / first_date','Mes del estudio (1 = sep-2011) y fecha del primer síntoma'),
('palms','peak_class','Clase máxima de severidad alcanzada (escala 0–6; Martínez et al. 2008)'),
('palms','months_symptomatic','Número de meses con síntomas'),
('palms','last_symptom_month / last_class','Último mes con síntomas y su clase'),
('palms','relapse','TRUE si la palma tuvo más de un episodio (síntomas, recuperación y nuevos síntomas)'),
('palms','AUDPS_palm','Área bajo los escalones de la curva de severidad de la palma: Σ (clase/6 × 100) sobre los 36 meses (% × mes)'),
('severity_wide','M01_2011-09 … M36_2014-08','Clase de severidad (0 = sin síntomas, 1–6) de cada palma en cada mes; todas las palmas'),
('severity_long','severity_class / symptomatic','Formato largo (una fila por palma y mes), solo palmas que enfermaron alguna vez'),
('units_monthly','palms_N','Número de palmas de la unidad epidémica (localidad × genotipo)'),
('units_monthly','new_cases / cumulative_cases','Palmas con primer síntoma en el mes y acumuladas'),
('units_monthly','cumulative_incidence_pct','Incidencia acumulada I(t) = casos acumulados / N × 100'),
('units_monthly','prevalence_pct','Palmas con síntomas en el mes / N × 100'),
('units_monthly','severity_index_pct','Índice de severidad SI(t) = Σ clases / (6N) × 100'),
('units_monthly','cumulative_severity_index_pct','CSI(t): índice de severidad usando la clase máxima alcanzada por cada palma hasta el mes t'),
('units_monthly','cumulative_AUDPS','AUDPS acumulado de la unidad = suma de SI hasta el mes t (% × mes)'),
('units_monthly','eradicated_palms / cumulative_eradicated','Palmas erradicadas por el manejo de la plantación (hojas resumen del archivo original)'),
('units_summary','','Resumen por unidad epidémica de los 36 meses'),
('climate_monthly','','Temperatura media (°C), humedad relativa (%) y lluvia (mm/mes) de las estaciones de cada sitio. En Villavicencio el valor original parecía mm/día y se multiplicó por los días del mes (columna rainfall_mm_day_original). En Tumaco falta enero de 2014.'),
]
dic=pd.DataFrame(DIC,columns=['sheet','column','description'])
# ---------- write
out=str(BASE/'data'/'BudRot_database_organized.xlsx'); csvd=BASE/'data'/'organized_csv'; os.makedirs(csvd,exist_ok=True)
SHEETS=[('README_dictionary',dic),('palms',palms),('severity_wide',wide),('severity_long',long),('units_monthly',units_m),('units_summary',summ),('climate_monthly',clim)]
with pd.ExcelWriter(out,engine='openpyxl') as w:
    for n,df in SHEETS:
        df.to_excel(w,sheet_name=n,index=False)
        if n!='README_dictionary': df.to_csv(csvd/f'{n}.csv',index=False)
wb=load_workbook(out); hdr=PatternFill('solid',fgColor='1F4E78'); thin=Side(style='thin',color='BFBFBF')
for ws in wb.worksheets:
    for c in ws[1]: c.font=Font(bold=True,color='FFFFFF',name='Arial',size=10); c.fill=hdr; c.alignment=Alignment(wrap_text=True,vertical='center',horizontal='center')
    ws.freeze_panes='B2' if ws.title not in ('README_dictionary',) else 'A2'
    ws.auto_filter.ref=ws.dimensions
    for j,col in enumerate(ws.iter_cols(min_row=1,max_row=min(ws.max_row,200)),1):
        L=max(len(str(c.value)) if c.value is not None else 0 for c in col)
        ws.column_dimensions[get_column_letter(j)].width=min(max(8,L+2),60 if ws.title=='README_dictionary' else 28)
    ws.row_dimensions[1].height=30
    for row in ws.iter_rows(min_row=2):
        for c in row: c.font=Font(name='Arial',size=10)
ws=wb['README_dictionary']; ws.column_dimensions['C'].width=110
for row in ws.iter_rows(min_row=2):
    row[2].alignment=Alignment(wrap_text=True,vertical='top')
ws=wb['severity_wide']
for j in range(4,4+T): ws.column_dimensions[get_column_letter(j)].width=8.5
wb.save(out)
print('saved',out,{n:df.shape for n,df in SHEETS})
