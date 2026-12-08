import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
W2=6.85; W1=3.35          # double / single column width (in): 174 / 85 mm
import logging; logging.getLogger('matplotlib.font_manager').setLevel(logging.ERROR)  # silence fallback-font warnings
plt.rcParams.update({'font.family':['Liberation Sans','Arial','Helvetica','DejaVu Sans'],'font.size':7,'axes.titlesize':7.5,'axes.labelsize':7.5,
 'xtick.labelsize':6.5,'ytick.labelsize':6.5,'legend.fontsize':6.3,'axes.linewidth':0.6,'xtick.major.width':0.6,'ytick.major.width':0.6,
 'xtick.major.size':2.5,'ytick.major.size':2.5,'axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':'#3d3d3a',
 'axes.labelcolor':'#0b0b0b','xtick.color':'#3d3d3a','ytick.color':'#3d3d3a','legend.frameon':False,'savefig.dpi':600,
 'axes.titleweight':'bold','axes.titlepad':4,'lines.linewidth':1.2,'mathtext.default':'regular'})
COL={'Tenera':'#eb6834','Hybrid':'#2a78d6'}
LS={'Tumaco':'-','Villavicencio':'--'}; MK={'Tumaco':'o','Villavicencio':'^'}
GRID='#e9e8e3'; INK='#0b0b0b'; MUTED='#6b6a65'
SC={'baseline':'#4a4945','eradication':'#1f9e74'}
CM_INC=LinearSegmentedColormap.from_list('inc',['#f5f8fc','#c9dcf3','#86b1ea','#2a78d6','#174f99','#0b2a55'])
CM_SEV=LinearSegmentedColormap.from_list('sev',['#fbf6ee','#f1d9b5','#e2ad6b','#c97a2c','#8d4a12','#4e2606'])
CM_PROB=LinearSegmentedColormap.from_list('prob',['#f4f6f4','#c3e6d6','#6cc3a0','#1f9e74','#0d5c42'])
UNITLAB={('Tumaco','Tenera'):'Tenera – Tumaco',('Tumaco','Hybrid'):'Hybrid – Tumaco',('Villavicencio','Tenera'):'Tenera – Villavicencio',('Villavicencio','Hybrid'):'Hybrid – Villavicencio'}
def plab(ax,l,x=-0.16,y=1.06): ax.text(x,y,l,transform=ax.transAxes,fontsize=9,fontweight='bold',va='bottom',ha='left')
def grid(ax,axis='y'): ax.grid(axis=axis,color=GRID,lw=0.5); ax.set_axisbelow(True)
def mapax(ax):
    ax.set_aspect('equal'); ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values(): s.set_visible(True); s.set_color('#bdbcb4'); s.set_linewidth(0.5)
def scalebar(ax,x0=5,y0=5,L=50,label=True):
    ax.plot([x0,x0+L],[y0,y0],color=INK,lw=1.4,solid_capstyle='butt')
    if label: ax.text(x0+L/2,y0+4,f'{L} m',ha='center',va='bottom',fontsize=5.8,path_effects=[__import__('matplotlib.patheffects',fromlist=['x']).withStroke(linewidth=1.6,foreground='white')])
import os
def save(fig,name,folder=None):
    if folder is None:
        from config import FIG_MAIN, FIG_SUPP
        folder=os.environ.get('FIGOUT') or (FIG_SUPP if name.startswith('FigureS') else FIG_MAIN)
    if os.environ.get('FIGCHECK'): print(name); overlaps(fig)
    fig.savefig(f'{folder}/{name}.png',dpi=600,bbox_inches='tight',pad_inches=0.03)
    if os.environ.get('FIGJPG'): fig.savefig(f'{folder}/{name}.jpg',dpi=400,bbox_inches='tight',pad_inches=0.03,pil_kwargs={'quality':95})
    if not name.startswith('FigureS'): fig.savefig(f'{folder}/{name}.tif',dpi=600,bbox_inches='tight',pad_inches=0.03,pil_kwargs={'compression':'tiff_lzw'})
    plt.close(fig)

# ---------- layout helpers ----------
from matplotlib.text import Text
import matplotlib.patheffects as pe
HALO=[pe.withStroke(linewidth=1.6,foreground='white')]
def letters(fig,pairs,pad=0.004,size=9):
    """Place bold panel letters at the top-left corner of each axes' tight bounding box (aligned, never on top of labels)."""
    fig.canvas.draw(); r=fig.canvas.get_renderer(); inv=fig.transFigure.inverted()
    for ax,l in pairs:
        tb=ax.get_tightbbox(r); (x0,y0),(x1,y1)=inv.transform([[tb.x0,tb.y0],[tb.x1,tb.y1]])
        fig.text(x0-pad,y1+pad,l,fontsize=size,fontweight='bold',ha='left',va='bottom')
def overlaps(fig,min_area=2.0,verbose=True):
    """Report pairs of visible texts/legends that overlap, and texts that intrude into a different panel."""
    fig.canvas.draw(); r=fig.canvas.get_renderer()
    items=[]; drawn=set(); ticklab=set()
    for ax in fig.axes:
        if not ax.axison:
            for axis in (ax.xaxis,ax.yaxis):
                for tk in axis.get_major_ticks()+axis.get_minor_ticks(): ticklab.add(id(tk.label1)); ticklab.add(id(tk.label2))
            continue
        for axis in (ax.xaxis,ax.yaxis):
            for tk in axis.get_major_ticks()+axis.get_minor_ticks(): ticklab.add(id(tk.label1)); ticklab.add(id(tk.label2))
            for tk in axis._update_ticks():
                if tk.label1.get_visible(): drawn.add(id(tk.label1))
                if tk.label2.get_visible(): drawn.add(id(tk.label2))
    for t in fig.findobj(Text):
        if not t.get_visible() or not t.get_text().strip(): continue
        if id(t) in ticklab and id(t) not in drawn: continue
        try: bb=t.get_window_extent(r)
        except Exception: continue
        if bb.width<=0 or bb.height<=0: continue
        bb=bb.expanded(1.0,1.0).padded(1.5)
        items.append((t,bb))
    def area(a,b):
        w=min(a.x1,b.x1)-max(a.x0,b.x0); h=min(a.y1,b.y1)-max(a.y0,b.y0); return w*h if (w>0 and h>0) else 0
    probs=[]
    for i in range(len(items)):
        for j in range(i+1,len(items)):
            a=area(items[i][1],items[j][1])
            if a>min_area: probs.append(('text/text',items[i][0].get_text()[:30],items[j][0].get_text()[:30],round(a)))
    axs=[(ax,ax.get_window_extent(r)) for ax in fig.axes if ax.get_visible() and ax.axison]
    for t,bb in items:
        owner=t.axes
        for ax,ab in axs:
            if ax is owner: continue
            if owner is not None and (ax in getattr(owner,'child_axes',[]) or owner in getattr(ax,'child_axes',[])): continue
            a=area(bb,ab)
            if a>min_area: probs.append(('text/axes',t.get_text()[:30],ax.get_label() or str(id(ax))[-4:],round(a)))
    for ax in fig.axes:
        lg=ax.get_legend()
        if lg is None: continue
        lb=lg.get_window_extent(r)
        for ax2,ab in axs:
            if ax2 is ax: continue
            a=area(lb,ab)
            if a>min_area: probs.append(('legend/axes',str([t.get_text() for t in lg.get_texts()][:2]),str(id(ax2))[-4:],round(a)))
    for lg in fig.legends:
        lb=lg.get_window_extent(r)
        for ax2,ab in axs:
            a=area(lb,ab)
            if a>min_area: probs.append(('figlegend/axes',str([t.get_text() for t in lg.get_texts()][:2]),str(id(ax2))[-4:],round(a)))
    if verbose:
        print(f'  overlap check: {len(probs)} issue(s)')
        for p in probs[:40]: print('   ',p)
    return probs
def letters_grid(fig,rows,pad=0.004,size=9,dy=0.0):
    """rows: list of lists of (ax,letter) or None. Same-row letters share a baseline just above the highest axes frame;
    same-column letters share x = leftmost edge of the column's tight bounding boxes (outside tick and axis labels)."""
    fig.canvas.draw(); r=fig.canvas.get_renderer(); inv=fig.transFigure.inverted()
    ncol=max(len(rw) for rw in rows); colx=[None]*ncol
    for j in range(ncol):
        xs=[]
        for rw in rows:
            if j<len(rw) and rw[j] is not None:
                b=rw[j][0].get_tightbbox(r); xs.append(inv.transform([[b.x0,b.y0]])[0][0])
        colx[j]=min(xs) if xs else None
    for rw in rows:
        its=[it for it in rw if it is not None]
        if not its: continue
        def _top(ax):
            yt=ax.get_position().y1
            for tl in [tk.label1 for tk in ax.yaxis._update_ticks()]:
                if tl.get_visible() and tl.get_text().strip():
                    try: yt=max(yt,inv.transform([[0,tl.get_window_extent(r).y1]])[0][1])
                    except Exception: pass
            return yt
        y=max(_top(it[0]) for it in its)
        for j,it in enumerate(rw):
            if it is None: continue
            fig.text(colx[j]-pad,y+pad+dy,it[1],fontsize=size,fontweight='bold',ha='left',va='bottom')
