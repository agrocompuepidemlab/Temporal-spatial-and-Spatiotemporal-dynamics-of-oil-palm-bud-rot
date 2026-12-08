# virtual planting lattice (9-m triangular) within buffered case window; snap cases; 3x3-palm quadrats
import sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from config import *
from common import *
from shapely.geometry import MultiPoint, Point, Polygon
from shapely import contains_xy
from scipy.spatial import cKDTree
import pickle
P=pd.read_csv(PROC+'/palms_feat.csv')
SP=9.0; DY=SP*np.sqrt(3)/2
L={}
for loc,gen in UNITS[:3]:
    c=P[(P['loc']==loc)&(P.gen==gen)&P.ever&P.located].copy()
    xy=c[['Ex','Nx']].values; x0,y0=xy.min(0)-30
    W=MultiPoint([tuple(p) for p in xy]).convex_hull.buffer(10)
    minx,miny,maxx,maxy=W.bounds
    nodes=[]; row=0; yy=miny
    while yy<=maxy:
        xs=np.arange(minx+(SP/2 if row%2 else 0),maxx+SP,SP); nodes+= [(x,yy) for x in xs]; yy+=DY; row+=1
    nodes=np.array(nodes); nodes=nodes[contains_xy(W,nodes[:,0],nodes[:,1])]
    tr=cKDTree(nodes); taken=set(); idx=[]
    order=np.argsort(c['first'].values)
    for i in range(len(c)):
        d,j=tr.query(xy[i],k=12)
        for jj in j:
            if jj not in taken: taken.add(jj); idx.append(jj); break
    c['node']=idx
    # quadrats 3 palms x 3 rows
    qx=3*SP; qy=3*DY
    qi=np.floor((nodes[:,0]-minx)/qx).astype(int); qj=np.floor((nodes[:,1]-miny)/qy).astype(int)
    qid=qi*1000+qj; uq,inv,cnt=np.unique(qid,return_inverse=True,return_counts=True)
    keep=cnt>=7
    L[(loc,gen)]=dict(W=W,nodes=nodes,cases=c,qinv=inv,qcnt=cnt,qkeep=keep,quq=uq,qx=qx,qy=qy,minx=minx,miny=miny)
    print(loc,gen,'window ha %.2f'%(W.area/1e4),'nodes',len(nodes),'real palms',((P['loc']==loc)&(P.gen==gen)).sum(),'cases',len(c),'quadrats kept',keep.sum(),'median n',np.median(cnt[keep]))
pickle.dump(L,open(PROC+'/lattice.pkl','wb'))
