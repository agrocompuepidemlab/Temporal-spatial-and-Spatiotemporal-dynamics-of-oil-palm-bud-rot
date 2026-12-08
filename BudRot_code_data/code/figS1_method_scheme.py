import sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from config import *
from figstyle import *
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
fig=plt.figure(figsize=(W2,5.95)); ax=fig.add_axes([0,0,1,1]); ax.set_xlim(0,100); ax.set_ylim(7.6,100); ax.axis('off')
C_DATA='#ecebe5'; C_VAR='#dde8f6'; C_T='#fbe3d6'; C_S='#dceee6'; C_ST='#e7e2f1'; C_SIM='#f3ead2'; EDGE='#5a5955'
def box(x,y,w,h,fc,title=None,lines=(),fs=6.2,tfs=7,bold_first=False,ec=EDGE,lw=0.7,align='left'):
    ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0.25,rounding_size=1.2',fc=fc,ec=ec,lw=lw))
    yy=y+h-1.6
    if title: ax.text(x+w/2,yy,title,ha='center',va='top',fontsize=tfs,fontweight='bold'); yy-=3.0
    for l in lines:
        b=l.startswith('**'); l=l.lstrip('*')
        if b and yy<y+h-5: yy-=0.6
        ax.text(x+1.2 if align=='left' else x+w/2,yy,l,ha=align if align=='left' else 'center',va='top',fontsize=fs,color=INK,fontweight='bold' if b else 'normal'); yy-=2.45
def arrow(x0,y0,x1,y1,c=EDGE,lw=0.9,ls='-'):
    ax.add_patch(FancyArrowPatch((x0,y0),(x1,y1),arrowstyle='-|>',mutation_scale=7,color=c,lw=lw,ls=ls,shrinkA=0,shrinkB=0))
def tag(x,y,t,fc):
    ax.text(x,y,t,ha='left',va='center',fontsize=6.6,fontweight='bold',color='white',bbox=dict(boxstyle='round,pad=0.25',fc=fc,ec='none'))
# Row 1: design and data
box(2,86,30,12,C_DATA,'Epidemiological design',['Tumaco (hot spot) vs. Villavicencio (cold spot)','Tenera (susceptible) vs. O×G hybrid (tolerant)','Natural infection; standard agronomic management'])
box(35,86,30,12,C_DATA,'Field assessment (Sep 2011 – Aug 2014)',['36 monthly visual diagnoses, 3,009 palms','Severity scale 0–6 per palm and month','GPS of diseased palms; monthly eradication record'])
box(68,86,30,12,C_DATA,'Data curation',['Restoration and validation of GPS coordinates','Virtual 9-m planting lattice; 3 × 3-palm quadrats','Epidemic units: locality × genotype'])
arrow(32.4,92,34.6,92); arrow(65.4,92,67.6,92)
# Row 2: intensity variables
box(2,70,96,12.5,C_VAR,'Intensity variables',[],tfs=7)
ax.text(6,76.6,'Incidence (binary, per palm):',fontsize=6.3,fontweight='bold',va='top'); ax.text(6,74.1,'cumulative incidence I(t); location and onset month of each new case',fontsize=6.2,va='top')
ax.text(52,76.6,'Severity (ordinal, per palm):',fontsize=6.3,fontweight='bold',va='top'); ax.text(52,74.1,'severity index SI(t); cumulative severity index CSI(t);',fontsize=6.2,va='top'); ax.text(52,71.65,'AUDPS per epidemic unit, quadrat and period; peak class per case',fontsize=6.2,va='top')
arrow(50,85.6,50,83.0)
# Row 3: three analytical dimensions
colx=[2,34.7,67.4]; w=30.6
for x,t_,fc,c in zip(colx,['TEMPORAL','SPATIAL','SPATIOTEMPORAL'],[C_T,C_S,C_ST],['#c9632f','#2f8a64','#6d5a9c']):
    arrow(x+w/2,69.6,x+w/2,66.4)
box(colx[0],36,w,30,C_T,'Temporal analysis',[
 '**Variables','I(t), CSI(t) and cumulative AUDPS',
 '**Models','Exponential, monomolecular, logistic and','Gompertz (b₀, y₀, r, K); AICc, Akaike weight','Phase rates: early (I), intermediate (II), late (III)',
 '**Questions','• How fast does BR progress?','• Monocyclic or polycyclic epidemic?','• In which phase is each epidemic?'])
box(colx[1],36,w,30,C_S,'Spatial analysis',[
 '**Incidence (location of new cases)','L(r) − r, F(r), G(r) vs. random labeling','Binomial vs. beta-binomial (D, θ, C(α)); KDE maps',
 '**Severity (AUDPS per quadrat)','Poisson vs. negative binomial (VMR, k)','Semivariograms, C₀/(C₀+C), ordinary kriging',
 '**Questions','• Do infections form foci?','• Is incidence heterogeneous?','• Is severe disease spatially structured?'])
box(colx[2],36,w,30,C_ST,'Spatiotemporal analysis',[
 '**Clustering in space and time','Knox test (distance × time-lag thresholds)',
 '**Bayesian models','Endemic (primary) + epidemic (secondary) terms;','WAIC; derived RR, secondary share and R','Ordinal cumulative-logit model of peak severity',
 '**Questions','• Primary or secondary infection?','• Does spread depend on distance?','• What drives episode severity?'])
for x,t_,c in zip(colx,['1','2','3'],['#c9632f','#2f8a64','#6d5a9c']): tag(x+0.6,65.0,t_,c)
# Row 4: simulation
for x in colx: arrow(x+w/2,35.6,x+w/2,30.6)
box(2,18,96,12.5,C_SIM,'Simulation of epidemics (months 37–60) from the posterior of the Bayesian model',[],tfs=7)
ax.text(6,24.4,'Scenario 1 – baseline: dynamics, recovery and eradication observed in 2011–2014 continue',fontsize=6.2,va='top')
ax.text(6,21.95,'Scenario 2 – systematic eradication of palms reaching severity class ≥3',fontsize=6.2,va='top')
ax.text(60,24.4,'Parameters: new cases, incidence, prevalence,',fontsize=6.2,va='top'); ax.text(60,21.95,'severity index, R, palms eradicated',fontsize=6.2,va='top')
arrow(50,17.6,50,15.4)
box(2,8.8,96,6.2,'white','',[],ec=EDGE)
ax.text(50,11.9,'Epidemiological interpretation: role of locality (hot vs. cold spot), genotype susceptibility, primary vs. secondary infection and management',ha='center',va='center',fontsize=6.6,fontweight='bold')
save(fig,'FigureS1')
