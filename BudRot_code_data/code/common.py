import sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from config import *
import numpy as np, pandas as pd, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
P=pd.read_csv(PROC+'/palms_feat.csv'); S=np.load(PROC+'/S.npy'); T=S.shape[1]; t=np.arange(1,T+1)
SMAX=6
COL={'Hybrid':'#2a78d6','Tenera':'#eb6834'}
LS={'Tumaco':'-','Villavicencio':'--'}; MK={'Tumaco':'o','Villavicencio':'^'}
UNITS=[('Tumaco','Tenera'),('Tumaco','Hybrid'),('Villavicencio','Tenera'),('Villavicencio','Hybrid')]
plt.rcParams.update({'font.family':'DejaVu Serif','font.size':9,'axes.spines.top':False,'axes.spines.right':False,
 'axes.edgecolor':'#52514e','axes.labelcolor':'#0b0b0b','xtick.color':'#52514e','ytick.color':'#52514e','savefig.dpi':600,'legend.frameon':False})
def audps(y,tt):
    y=np.asarray(y,float); n=len(y); D=tt[-1]-tt[0]
    audpc=np.sum((y[:-1]+y[1:])/2*np.diff(tt))
    return audpc+(y[0]+y[-1])/2*D/(n-1)
def first_month(S):
    s=S>0; f=np.where(s.any(1), s.argmax(1)+1, 0); return f
