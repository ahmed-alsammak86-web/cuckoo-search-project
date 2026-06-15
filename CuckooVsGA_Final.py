import numpy as np
import matplotlib
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.gridspec import GridSpec
from matplotlib.patches import Ellipse
from matplotlib.widgets import Button, RadioButtons
from scipy.special import gamma
import warnings
warnings.filterwarnings('ignore')

# ═══════════════ PALETTE ═══════════════
BG     = '#0a0e1a'
PANEL  = '#0f1623'
CARD   = '#141c2e'
BORDER = '#1e2d45'
CS_C   = '#38bdf8'
GA_C   = '#f97316'
GOLD   = '#fbbf24'
GREEN  = '#34d399'
TEXT1  = '#f0f6fc'
TEXT2  = '#8b949e'

plt.rcParams.update({
    'figure.facecolor': BG, 'axes.facecolor': PANEL,
    'text.color': TEXT1, 'axes.labelcolor': TEXT2,
    'xtick.color': TEXT2, 'ytick.color': TEXT2,
    'axes.edgecolor': BORDER, 'grid.color': '#1e2d45',
    'font.family': 'DejaVu Sans',
    'axes.spines.top': False, 'axes.spines.right': False,
})

# ═══════════════ ALGORITHMS ═══════════════
def levy_flight(dim=2, beta=1.5):
    num = gamma(1+beta)*np.sin(np.pi*beta/2)
    den = gamma((1+beta)/2)*beta*(2**((beta-1)/2))
    s   = (num/den)**(1/beta)
    u   = np.random.normal(0, s, dim)
    v   = np.random.normal(0, 1, dim)
    return u / (np.abs(v)**(1/beta))

def sphere(x):    return float(np.sum(x**2))
def rastrigin(x): return float(10*len(x)+np.sum(x**2-10*np.cos(2*np.pi*x)))

np.random.seed(42)
N_JOBS, N_MACH = 8, 4
PROC = np.random.randint(2,15,(N_JOBS,N_MACH)).astype(float)

def flowshop(perm):
    perm = np.array(perm,dtype=int)
    nj,nm = PROC.shape
    C = np.zeros((nj,nm))
    for i,job in enumerate(perm):
        for m in range(nm):
            C[i,m] = max(C[i-1,m] if i>0 else 0,
                         C[i,m-1] if m>0 else 0)+PROC[job,m]
    return float(C[-1,-1])

def cuckoo(func, dim=10, n=25, iters=200, lb=-5.12, ub=5.12, pa=0.25):
    nests = np.random.uniform(lb,ub,(n,dim))
    fits  = np.array([func(x) for x in nests])
    best  = nests[np.argmin(fits)].copy()
    curve = [func(best)]
    for _ in range(iters):
        for i in range(n):
            step = levy_flight(dim)*(nests[i]-best)
            cand = np.clip(nests[i]+0.01*step,lb,ub)
            if func(cand)<fits[i]: nests[i]=cand; fits[i]=func(cand)
        ab = np.random.random(n)<pa
        nests[ab]=np.random.uniform(lb,ub,(ab.sum(),dim))
        fits[ab]=[func(x) for x in nests[ab]]
        bi=np.argmin(fits)
        if fits[bi]<func(best): best=nests[bi].copy()
        curve.append(func(best))
    return func(best), curve

def cuckoo_fs(n=30, iters=200, pa=0.25):
    nests=[np.random.permutation(N_JOBS) for _ in range(n)]
    fits=np.array([flowshop(p) for p in nests])
    bi=np.argmin(fits); best=nests[bi].copy(); bf=fits[bi]; curve=[bf]
    for _ in range(iters):
        for i in range(n):
            c=nests[i].copy()
            for _ in range(max(1,int(abs(levy_flight(1)[0])%3)+1)):
                a,b=np.random.choice(N_JOBS,2,replace=False); c[a],c[b]=c[b],c[a]
            j=np.random.randint(n); fc=flowshop(c)
            if fc<fits[j]: nests[j]=c; fits[j]=fc
        ab=np.where(np.random.random(n)<pa)[0]
        for k in ab: nests[k]=np.random.permutation(N_JOBS); fits[k]=flowshop(nests[k])
        bi=np.argmin(fits)
        if fits[bi]<bf: best=nests[bi].copy(); bf=fits[bi]
        curve.append(bf)
    return bf, curve

def ga(func, dim=10, pop=25, iters=200, lb=-5.12, ub=5.12, cr=0.8, mr=0.02):
    P=np.random.uniform(lb,ub,(pop,dim))
    F=np.array([func(x) for x in P])
    best=P[np.argmin(F)].copy(); curve=[func(best)]
    for _ in range(iters):
        nP=[]
        for _ in range(pop):
            i1,i2=np.random.choice(pop,2,replace=False)
            nP.append(P[i1].copy() if F[i1]<F[i2] else P[i2].copy())
        P=np.array(nP)
        for i in range(0,pop-1,2):
            if np.random.random()<cr:
                a=np.random.random(dim)
                P[i]=np.clip(a*P[i]+(1-a)*P[i+1],lb,ub)
                P[i+1]=np.clip((1-a)*P[i]+a*P[i+1],lb,ub)
        mask=np.random.random((pop,dim))<mr
        P=np.clip(P+mask*np.random.normal(0,0.3*(ub-lb),(pop,dim)),lb,ub)
        F=np.array([func(x) for x in P]); bi=np.argmin(F)
        if F[bi]<func(best): best=P[bi].copy()
        curve.append(func(best))
    return func(best), curve

def ga_fs(pop=30, iters=200, cr=0.85, mr=0.1):
    P=[np.random.permutation(N_JOBS) for _ in range(pop)]
    F=np.array([flowshop(p) for p in P]); bi=np.argmin(F)
    best=P[bi].copy(); bf=F[bi]; curve=[bf]
    for _ in range(iters):
        nP=[]
        for _ in range(pop):
            i1,i2=np.random.choice(pop,2,replace=False)
            nP.append(P[i1].copy() if F[i1]<F[i2] else P[i2].copy())
        P=nP
        for i in range(0,pop-1,2):
            if np.random.random()<cr:
                p1,p2=P[i],P[i+1]
                a,b=sorted(np.random.choice(N_JOBS,2,replace=False))
                def ox(p1,p2,a,b):
                    ch=[-1]*N_JOBS; ch[a:b]=list(p1[a:b])
                    rm=[x for x in p2 if x not in ch]; ri=0
                    for k in range(N_JOBS):
                        if ch[k]==-1: ch[k]=rm[ri]; ri+=1
                    return np.array(ch)
                P[i]=ox(p1,p2,a,b); P[i+1]=ox(p2,p1,a,b)
        for i in range(pop):
            if np.random.random()<mr:
                a,b=np.random.choice(N_JOBS,2,replace=False); P[i][a],P[i][b]=P[i][b],P[i][a]
        F=np.array([flowshop(p) for p in P]); bi=np.argmin(F)
        if F[bi]<bf: best=P[bi].copy(); bf=F[bi]
        curve.append(bf)
    return bf, curve

# ═══════════════ RUN DATA ═══════════════
print("⏳ جاري حساب النتائج (10 runs × 3 مسائل)... - CuckooVsGA_Final.py:147")
RUNS = 10

def multi(fn):
    bs,cs=[],[]
    for _ in range(RUNS): b,c=fn(); bs.append(b); cs.append(c)
    return np.array(bs), np.array(cs)

np.random.seed(0)
csb_sp,csc_sp = multi(lambda: cuckoo(sphere))
np.random.seed(0)
gab_sp,gac_sp = multi(lambda: ga(sphere))
np.random.seed(0)
csb_ra,csc_ra = multi(lambda: cuckoo(rastrigin))
np.random.seed(0)
gab_ra,gac_ra = multi(lambda: ga(rastrigin))
np.random.seed(0)
csb_fs,csc_fs = multi(lambda: cuckoo_fs())
np.random.seed(0)
gab_fs,gac_fs = multi(lambda: ga_fs())
print("✅ انتهى! - CuckooVsGA_Final.py:167")

# ═══════════════ DRAW HELPERS ═══════════════
def draw_nest(ax, cx, cy, size=0.16, color='#92400e', alpha=1.0):
    np.random.seed(int(cx*1000+cy*100) % 9999)
    angles = np.linspace(0,2*np.pi,32)
    for layer in range(3):
        r=size*(0.75+layer*0.12); ry=r*0.48
        pts_x=cx+r*np.cos(angles)+np.random.uniform(-0.012,0.012,len(angles))*size
        pts_y=cy+ry*np.sin(angles)+np.random.uniform(-0.008,0.008,len(angles))*size
        ax.plot(pts_x,pts_y,color=color,lw=1.6-layer*0.3,
                alpha=alpha*(0.9-layer*0.1),solid_capstyle='round')
    for _ in range(18):
        a1,a2=np.random.uniform(0,2*np.pi,2)
        r1,r2=np.random.uniform(0.15,0.9,2)*size
        ax.plot([cx+r1*np.cos(a1),cx+r2*np.cos(a2)],
                [cy+r1*0.48*np.sin(a1),cy+r2*0.48*np.sin(a2)],
                color=color,lw=0.7,alpha=alpha*0.55,solid_capstyle='round')
    ax.plot(cx+size*np.cos(angles),cy+size*0.48*np.sin(angles),
            color=color,lw=2.5,alpha=alpha*0.3,solid_capstyle='round')

def draw_egg(ax, cx, cy, r=0.048, color='#bae6fd', spot=None, alpha=1.0):
    e=Ellipse((cx,cy),r,r*1.35,color=color,alpha=alpha,zorder=6)
    ax.add_patch(e)
    if spot:
        for _ in range(5):
            sx=cx+np.random.uniform(-r*0.3,r*0.3)
            sy=cy+np.random.uniform(-r*0.4,r*0.4)
            ax.plot(sx,sy,'.',color=spot,markersize=1.2,alpha=alpha*0.7,zorder=7)
    ax.plot(cx+r*0.18,cy+r*0.45,'o',color='white',markersize=1.8,alpha=0.8*alpha,zorder=8)

def draw_bird(ax, cx, cy, sz=0.10, color=CS_C, alpha=1.0, flip=False):
    s=-1 if flip else 1
    for ang,lw in [(-0.3,1.8),(0,2.2),(0.3,1.8)]:
        tx=cx-s*sz*0.55+np.cos(np.pi+ang*s)*sz*0.45
        ty=cy-sz*0.05+np.sin(np.pi+ang*s)*sz*0.3
        ax.plot([cx-s*sz*0.55,tx],[cy-sz*0.05,ty],
                color=color,lw=lw,alpha=alpha*0.85,solid_capstyle='round',zorder=7)
    body=Ellipse((cx,cy),sz*1.7,sz*0.72,facecolor=color,edgecolor='none',alpha=alpha,zorder=8)
    ax.add_patch(body)
    wx=[cx-s*sz*0.05,cx-s*sz*0.55,cx-s*sz*0.3,cx+s*sz*0.05]
    wy=[cy+sz*0.05,cy+sz*0.52,cy+sz*0.72,cy+sz*0.18]
    ax.fill(wx,wy,color=color,alpha=alpha*0.65,zorder=7)
    belly=Ellipse((cx+s*sz*0.1,cy-sz*0.08),sz*0.85,sz*0.38,
                  facecolor='white',edgecolor='none',alpha=alpha*0.18,zorder=9)
    ax.add_patch(belly)
    head=Ellipse((cx+s*sz*0.73,cy+sz*0.12),sz*0.52,sz*0.52,
                 facecolor=color,edgecolor='none',alpha=alpha,zorder=8)
    ax.add_patch(head)
    ax.plot(cx+s*sz*0.84,cy+sz*0.2,'o',color='white',markersize=3.0,zorder=10,alpha=alpha)
    ax.plot(cx+s*sz*0.84,cy+sz*0.2,'o',color='#0a0e1a',markersize=1.5,zorder=11,alpha=alpha)
    ax.plot(cx+s*sz*0.87,cy+sz*0.23,'o',color='white',markersize=0.8,zorder=12,alpha=alpha)
    bk_x=[cx+s*sz*0.98,cx+s*sz*1.28,cx+s*sz*0.98]
    bk_y=[cy+sz*0.2,   cy+sz*0.12,  cy+sz*0.05]
    ax.fill(bk_x,bk_y,color=GOLD,alpha=alpha,zorder=9)

def draw_tree(ax, cx, cy, h=0.55):
    ax.fill([cx-0.022,cx+0.022,cx+0.022,cx-0.022],
            [cy,cy,cy+h*0.38,cy+h*0.38],color='#5c3317',alpha=0.85,zorder=2)
    shades=['#14532d','#166534','#15803d']
    for i,(frac,w) in enumerate([(0.32,0.21),(0.50,0.17),(0.66,0.12)]):
        base=cy+h*frac
        ax.fill([cx-w,cx+w,cx],[base,base,base+h*0.23],color=shades[i],alpha=0.88,zorder=3+i)
        ax.plot([cx-w,cx],[base,base+h*0.23],color='#4ade80',lw=0.6,alpha=0.3,zorder=5)

# ═══════════════════════════════════════════════════════
#  VIEWS
# ═══════════════════════════════════════════════════════
def draw_nest_scene(ax_n):
    """رسم مشهد الأعشاش الكامل"""
    ax_n.cla()
    ax_n.set_facecolor('#060c18')
    ax_n.set_xlim(0,1); ax_n.set_ylim(0,1)
    ax_n.axis('off')

    np.random.seed(1)
    for _ in range(80):
        sx,sy=np.random.uniform(0,1),np.random.uniform(0.42,1.0)
        ax_n.plot(sx,sy,'.',color='white',
                  markersize=np.random.uniform(0.4,2.2),
                  alpha=np.random.uniform(0.2,0.85),zorder=0)
    ax_n.fill([0,1,1,0],[0,0,0.14,0.14],color='#0a1f0a',alpha=0.95,zorder=1)
    ax_n.fill_between([0,1],[0.14,0.14],[0.18,0.18],color='#1a3a1a',alpha=0.6,zorder=1)

    tree_data=[
        (0.08,0.08,0.58, 0.080,0.435, 3,False,None,None),
        (0.22,0.06,0.62, 0.222,0.455, 2,False,None,None),
        (0.38,0.07,0.60, 0.380,0.445, 3,True, 0.13,0.10),
        (0.53,0.07,0.56, 0.530,0.430, 2,False,None,None),
        (0.67,0.08,0.61, 0.672,0.450, 3,True, 0.74,0.11),
        (0.80,0.07,0.59, 0.800,0.440, 2,False,None,None),
        (0.92,0.06,0.57, 0.920,0.428, 3,False,None,None),
    ]
    egg_pal=[('#bae6fd','#1e3a5f'),('#d1fae5','#14532d'),('#fde68a','#78350f')]
    np.random.seed(3)
    for idx,td in enumerate(tree_data):
        cx,cy,h,nx,ny,ne,ab,new_x,new_y=td
        draw_tree(ax_n,cx,cy,h=h)
        if ab:
            draw_nest(ax_n,nx,ny,size=0.055,color='#374151',alpha=0.45)
            for dx,dy in [(-0.022,0.016),(0.022,0.016)]:
                ax_n.plot([nx+dx,nx-dx],[ny+0.022,ny-0.010],
                          color='#6b7280',lw=2.0,alpha=0.7,zorder=9)
            ax_n.text(nx,ny-0.062,'مهجور',ha='center',fontsize=6.5,color='#6b7280',zorder=10)
            bird_sy=ny+0.10
            mid_x=(nx+new_x)/2+np.random.uniform(-0.08,0.08)
            mid_y=bird_sy+np.random.uniform(0.18,0.30)
            t=np.linspace(0,1,40)
            px=(1-t)**2*nx+2*(1-t)*t*mid_x+t**2*new_x
            py=(1-t)**2*bird_sy+2*(1-t)*t*mid_y+t**2*(new_y+0.10)
            ax_n.plot(px,py,'--',color=CS_C,lw=1.4,alpha=0.55,zorder=5,dashes=(4,3))
            ax_n.annotate('',xy=(px[-1],py[-1]),xytext=(px[-4],py[-4]),
                arrowprops=dict(arrowstyle='->',color=CS_C,lw=1.6,alpha=0.85))
            draw_bird(ax_n,px[20],py[20],sz=0.052,alpha=0.90,flip=new_x<nx)
            draw_nest(ax_n,new_x,new_y+0.035,size=0.048,color='#15803d',alpha=0.92)
            ep=egg_pal[idx%len(egg_pal)]
            draw_egg(ax_n,new_x,new_y+0.042,r=0.032,color=ep[0],spot=ep[1],alpha=0.95)
            ax_n.text(new_x,new_y-0.01,'جديد',ha='center',fontsize=6.5,
                      color=GREEN,fontweight='bold',zorder=10)
        else:
            draw_nest(ax_n,nx,ny,size=0.058,alpha=0.95)
            ep=egg_pal[idx%len(egg_pal)]
            for ei in range(ne):
                off=(ei-ne/2+0.5)*0.048
                draw_egg(ax_n,nx+off,ny+0.008,r=0.033,color=ep[0],spot=ep[1],alpha=0.95)
            draw_bird(ax_n,nx,ny+0.095,sz=0.048,alpha=0.88,flip=idx%2==0)

    ax_n.annotate('Lévy Flight\nمسار الطيران',
        xy=(0.25,0.61),xytext=(0.03,0.78),fontsize=8,color=CS_C,fontweight='bold',
        arrowprops=dict(arrowstyle='->',color=CS_C,lw=1.2,connectionstyle='arc3,rad=-0.3'))
    ax_n.annotate('عش مهجور\n(pa=0.25)',
        xy=(0.38,0.43),xytext=(0.44,0.72),fontsize=8,color='#9ca3af',
        arrowprops=dict(arrowstyle='->',color='#6b7280',lw=1.1))
    ax_n.annotate('عش جديد\n(موقع عشوائي)',
        xy=(0.13,0.15),xytext=(0.01,0.33),fontsize=8,color=GREEN,
        arrowprops=dict(arrowstyle='->',color=GREEN,lw=1.1,connectionstyle='arc3,rad=0.25'))

    ax_n.text(0.5,0.985,
        '🪺  هجر الأعشاش — Nest Abandonment  (pa=0.25)',
        ha='center',va='top',fontsize=13,color=TEXT1,fontweight='bold',
        transform=ax_n.transAxes)
    ax_n.text(0.5,0.955,
        '2 من 7 أعشاش مُهجَرة  →  الطيور تنشئ أعشاشاً جديدة  |  يحافظ على التنوع ويتجنب المحليات',
        ha='center',va='top',fontsize=9,color=TEXT2,transform=ax_n.transAxes)

    legend_items=[
        mpatches.Patch(color=CS_C+'88',label='🐦 Cuckoo Search — Lévy Flight'),
        mpatches.Patch(color='#37415177',label='🪺 عش مهجور'),
        mpatches.Patch(color='#15803d88',label='🌿 عش جديد'),
    ]
    ax_n.legend(handles=legend_items,loc='lower right',facecolor=CARD,
                edgecolor=BORDER,fontsize=8.5,framealpha=0.9,
                bbox_to_anchor=(0.99,0.02))


def draw_convergence(ax_list, prob_idx):
    """رسم منحنى التقارب لمسألة محددة"""
    data=[
        ('Sphere',    csc_sp,gac_sp,csb_sp,gab_sp,True, 'f(x)=Σxᵢ²  |  dim=10'),
        ('Rastrigin', csc_ra,gac_ra,csb_ra,gab_ra,True, '10n+Σ[xᵢ²-10cos(2πxᵢ)]'),
        ('Flow Shop', csc_fs,gac_fs,csb_fs,gab_fs,False,f'Scheduling {N_JOBS}×{N_MACH}'),
    ]
    name,csc,gac,csb,gab,logy,sub = data[prob_idx]
    ax_c, ax_b = ax_list

    # convergence
    ax_c.cla(); ax_c.set_facecolor(PANEL)
    cs_m=csc.mean(0); ga_m=gac.mean(0); its=np.arange(len(cs_m))
    ax_c.fill_between(its,csc.min(0),csc.max(0),alpha=0.12,color=CS_C)
    ax_c.fill_between(its,gac.min(0),gac.max(0),alpha=0.12,color=GA_C)
    ax_c.plot(its,cs_m,color=CS_C,lw=2.5,label='🐦 Cuckoo Search')
    ax_c.plot(its,ga_m,color=GA_C,lw=2.5,label='🧬 Genetic Algorithm')
    if logy: ax_c.set_yscale('symlog',linthresh=1e-4)
    w='🐦 Cuckoo' if csb.mean()<gab.mean() else '🧬 GA'
    ax_c.text(0.97,0.96,f'الفائز: {w}',transform=ax_c.transAxes,
              fontsize=9,color=TEXT1,ha='right',va='top',
              bbox=dict(facecolor=CARD,edgecolor=BORDER,boxstyle='round,pad=0.3'))
    ax_c.set_title(f'📉  {name}  —  {sub}',fontsize=11,color=TEXT1,pad=9,fontweight='bold')
    ax_c.set_xlabel('التكرار',fontsize=9); ax_c.set_ylabel('أفضل f',fontsize=9)
    ax_c.legend(facecolor=CARD,edgecolor=BORDER,fontsize=9)
    ax_c.grid(True,alpha=0.15)

    # box plot
    ax_b.cla(); ax_b.set_facecolor(PANEL)
    bp=ax_b.boxplot([csb,gab],patch_artist=True,widths=0.42,
        medianprops=dict(color=GOLD,lw=2.5),
        whiskerprops=dict(color=TEXT2,lw=1.2),
        capprops=dict(color=TEXT2,lw=1.2),
        flierprops=dict(marker='D',color=TEXT2,markersize=3.5,alpha=0.5),
        boxprops=dict(lw=1.8))
    bp['boxes'][0].set(facecolor=CS_C+'33',edgecolor=CS_C)
    bp['boxes'][1].set(facecolor=GA_C+'33',edgecolor=GA_C)
    jit=np.random.normal(0,0.05,RUNS)
    ax_b.scatter(np.ones(RUNS)+jit,csb,color=CS_C,alpha=0.6,s=25,zorder=5)
    ax_b.scatter(np.ones(RUNS)*2+jit,gab,color=GA_C,alpha=0.6,s=25,zorder=5)
    ax_b.set_xticks([1,2])
    ax_b.set_xticklabels(['🐦 Cuckoo','🧬 GA'],fontsize=10)
    ax_b.set_title(f'📦  توزيع النتائج — {name}',fontsize=11,color=TEXT1,pad=9,fontweight='bold')
    ax_b.set_ylabel('أفضل قيمة',fontsize=9)
    ax_b.grid(True,alpha=0.15,axis='y')


def draw_levy_explain(ax):
    """شرح Lévy Flight بصرياً"""
    ax.cla(); ax.set_facecolor('#060c18'); ax.axis('off')
    ax.set_xlim(0,1); ax.set_ylim(0,1)

    # رسم مسار Lévy
    np.random.seed(7)
    lx,ly=[0.15],[0.50]
    for _ in range(80):
        ang=np.random.uniform(0,2*np.pi)
        st=abs(levy_flight(1)[0])*0.055
        lx.append(np.clip(lx[-1]+st*np.cos(ang),0.05,0.60))
        ly.append(np.clip(ly[-1]+st*np.sin(ang),0.10,0.90))
    lx,ly=np.array(lx),np.array(ly)
    ss=np.sqrt(np.diff(lx)**2+np.diff(ly)**2)
    big=ss>np.percentile(ss,80)
    for i in range(len(lx)-1):
        c=CS_C if big[i] else '#1e4d6b'
        ax.plot(lx[i:i+2],ly[i:i+2],'-',color=c,
                lw=2.5 if big[i] else 0.9,
                alpha=0.95 if big[i] else 0.4,zorder=4)
    for i in np.where(big)[0][:6]:
        ax.annotate('',xy=(lx[i+1],ly[i+1]),xytext=(lx[i],ly[i]),
            arrowprops=dict(arrowstyle='->',color=GOLD,lw=1.8,alpha=0.9))
    ax.scatter(lx[0],ly[0],s=140,color=GREEN,zorder=8,edgecolors='white',lw=1.2)
    ax.scatter(lx[-1],ly[-1],s=140,color=GA_C,marker='*',zorder=8,edgecolors='white',lw=1.2)
    ax.text(lx[0]-0.04,ly[0]+0.04,'البداية',fontsize=8,color=GREEN)
    ax.text(lx[-1]+0.01,ly[-1]+0.04,'النهاية',fontsize=8,color=GA_C)

    # شرح نصي على اليمين
    explanations = [
        (CS_C,  '━━━', 'قفزة كبيرة (Lévy Step)'),
        ('#1e4d6b','━━━','خطوة صغيرة محلية'),
        (GOLD,  '→',   'اتجاه القفزة'),
        (GREEN, '●',   'نقطة البداية'),
        (GA_C,  '★',   'نقطة النهاية'),
    ]
    for i,(color,sym,desc) in enumerate(explanations):
        y=0.85-i*0.13
        ax.text(0.66,y,sym,color=color,fontsize=12,va='center',fontweight='bold')
        ax.text(0.72,y,desc,color=TEXT2,fontsize=8.5,va='center')

    # معادلة Lévy
    ax.text(0.65,0.25,'معادلة Lévy:',color=TEXT1,fontsize=9,fontweight='bold')
    ax.text(0.65,0.17,'L(β) = u / |v|^(1/β)',color=CS_C,fontsize=9,
            fontfamily='monospace')
    ax.text(0.65,0.10,'β = 1.5  (القيمة المثلى)',color=TEXT2,fontsize=8)

    ax.text(0.5,0.98,'✨  Lévy Flight — سر قوة Cuckoo Search',
        ha='center',va='top',fontsize=12,color=TEXT1,fontweight='bold',
        transform=ax.transAxes)
    ax.text(0.5,0.955,
        'خطوات قصيرة للاستغلال المحلي  +  قفزات كبيرة نادرة للاستكشاف البعيد',
        ha='center',va='top',fontsize=9,color=TEXT2,transform=ax.transAxes)


def draw_all_convergence(ax_list):
    """المقارنة الكاملة للمسائل الثلاث"""
    data=[
        ('Sphere',    csc_sp,gac_sp,csb_sp,gab_sp,True),
        ('Rastrigin', csc_ra,gac_ra,csb_ra,gab_ra,True),
        ('Flow Shop', csc_fs,gac_fs,csb_fs,gab_fs,False),
    ]
    for ax,(name,csc,gac,csb,gab,logy) in zip(ax_list,data):
        ax.cla(); ax.set_facecolor(PANEL)
        cs_m=csc.mean(0); ga_m=gac.mean(0); its=np.arange(len(cs_m))
        ax.fill_between(its,csc.min(0),csc.max(0),alpha=0.10,color=CS_C)
        ax.fill_between(its,gac.min(0),gac.max(0),alpha=0.10,color=GA_C)
        ax.plot(its,cs_m,color=CS_C,lw=2.2,label='🐦 Cuckoo')
        ax.plot(its,ga_m,color=GA_C,lw=2.2,label='🧬 GA')
        if logy: ax.set_yscale('symlog',linthresh=1e-4)
        w='🐦' if csb.mean()<gab.mean() else '🧬'
        ax.text(0.97,0.96,f'الفائز: {w}',transform=ax.transAxes,
                fontsize=9,color=TEXT1,ha='right',va='top',
                bbox=dict(facecolor=CARD,edgecolor=BORDER,boxstyle='round,pad=0.3'))
        ax.set_title(f'📉  {name}',fontsize=10,color=TEXT1,pad=8,fontweight='bold')
        ax.set_xlabel('التكرار',fontsize=8); ax.set_ylabel('أفضل f',fontsize=8)
        ax.legend(facecolor=CARD,edgecolor=BORDER,fontsize=8)
        ax.grid(True,alpha=0.15)


# ═══════════════════════════════════════════════════════
#  STATE
# ═══════════════════════════════════════════════════════
state = {
    'view': 'nests',      # nests | convergence | levy | compare
    'prob': 0,            # 0=Sphere 1=Rastrigin 2=FlowShop
}

# ═══════════════════════════════════════════════════════
#  BUILD FIGURE
# ═══════════════════════════════════════════════════════
fig = plt.figure(figsize=(22, 14))
fig.patch.set_facecolor(BG)

# مناطق الأزرار
btn_h = 0.052
btn_y = 0.955

# ── أزرار العرض الرئيسية ──────────────────────────────
ax_btn_nests = fig.add_axes([0.05, btn_y, 0.16, btn_h])
ax_btn_levy  = fig.add_axes([0.22, btn_y, 0.16, btn_h])
ax_btn_conv  = fig.add_axes([0.39, btn_y, 0.16, btn_h])
ax_btn_cmp   = fig.add_axes([0.56, btn_y, 0.16, btn_h])

# ── أزرار المسائل ──────────────────────────────────────
ax_btn_sp = fig.add_axes([0.74, btn_y, 0.08, btn_h])
ax_btn_ra = fig.add_axes([0.83, btn_y, 0.08, btn_h])
ax_btn_fs = fig.add_axes([0.92, btn_y, 0.08, btn_h])

def style_btn(ax_b, label, active=False):
    bg = CS_C+'33' if active else CARD
    ec = CS_C if active else BORDER
    b = Button(ax_b, label,
               color=bg, hovercolor=CS_C+'55')
    b.label.set_color(TEXT1 if active else TEXT2)
    b.label.set_fontsize(9)
    b.label.set_fontweight('bold' if active else 'normal')
    ax_b.set_facecolor(bg)
    for sp in ax_b.spines.values():
        sp.set_edgecolor(ec); sp.set_linewidth(1.5)
    return b

# ── منطقة العرض الرئيسية ──────────────────────────────
# نترك مساحة للأزرار في الأعلى
main_top = 0.88

# axes للعروض المختلفة
ax_main   = fig.add_axes([0.03, 0.04, 0.94, main_top-0.04])   # للأعشاش و Lévy
ax_main.set_visible(False)

ax_c1 = fig.add_axes([0.05, 0.30, 0.55, 0.55])
ax_b1 = fig.add_axes([0.63, 0.30, 0.34, 0.55])
ax_c1.set_visible(False); ax_b1.set_visible(False)

ax_cmp1 = fig.add_axes([0.04, 0.30, 0.30, 0.54])
ax_cmp2 = fig.add_axes([0.37, 0.30, 0.30, 0.54])
ax_cmp3 = fig.add_axes([0.69, 0.30, 0.30, 0.54])
ax_cmp1.set_visible(False); ax_cmp2.set_visible(False); ax_cmp3.set_visible(False)

# label الوصف
ax_desc = fig.add_axes([0.05, 0.04, 0.90, 0.22])
ax_desc.set_facecolor(CARD); ax_desc.axis('off')
for sp in ax_desc.spines.values():
    sp.set_edgecolor(BORDER); sp.set_linewidth(1)

desc_texts = {
    'nests': [
        ('🐦  مبدأ Cuckoo Search', TEXT1, 11, 'bold'),
        ('مستوحاة من الوقواق (Cuckoo) الذي يضع بيضه في أعشاش طيور أخرى ويتركها تحتضنه.', TEXT2, 9, 'normal'),
        ('كل عش = حل مرشح  |  كل بيضة = قيمة الحل  |  هجر الأعشاش السيئة = تجنب المحليات', CS_C, 9, 'normal'),
    ],
    'levy': [
        ('✨  Lévy Flight — قلب الخوارزمية', TEXT1, 11, 'bold'),
        ('نمط تنقل طبيعي موجود في الطيور والحيوانات: خطوات قصيرة كثيرة + قفزة كبيرة نادرة.', TEXT2, 9, 'normal'),
        ('هذا النمط أثبت رياضياً أنه أمثل لاستكشاف الفضاء — يتجنب الانحشار في المحليات.', GREEN, 9, 'normal'),
    ],
    'convergence': [
        ('📉  منحنى التقارب — كيف يتحسن الحل مع الوقت', TEXT1, 11, 'bold'),
        ('المنطقة الملونة = النطاق بين أفضل وأسوأ تشغيل من 10 runs مستقلة.', TEXT2, 9, 'normal'),
        ('Cuckoo أبطأ في البداية لأن Lévy يستكشف بعيداً — لكنه يتجنب المحليات أفضل.', CS_C, 9, 'normal'),
    ],
    'compare': [
        ('📊  المقارنة الكاملة — Sphere | Rastrigin | Flow Shop', TEXT1, 11, 'bold'),
        ('GA أسرع تقاربًا في المسائل البسيطة (Sphere) لأن Crossover يستغل البنية الرياضية.', TEXT2, 9, 'normal'),
        ('Cuckoo أقوى في FlowShop (permutation) لأن Lévy يقفز للمناطق البعيدة ويتجنب المحليات.', GREEN, 9, 'normal'),
    ],
}

def update_desc(view):
    ax_desc.cla(); ax_desc.set_facecolor(CARD); ax_desc.axis('off')
    for sp in ax_desc.spines.values():
        sp.set_edgecolor(BORDER); sp.set_linewidth(1)
    lines = desc_texts.get(view, [])
    y_positions = [0.70, 0.38, 0.10]
    for (txt,col,fs,fw),yp in zip(lines, y_positions):
        ax_desc.text(0.02, yp, txt, color=col, fontsize=fs,
                     fontweight=fw, transform=ax_desc.transAxes, va='center')


def refresh(view=None, prob=None):
    if view: state['view'] = view
    if prob is not None: state['prob'] = prob
    v = state['view']

    # إخفاء الكل
    ax_main.set_visible(False)
    ax_c1.set_visible(False); ax_b1.set_visible(False)
    ax_cmp1.set_visible(False); ax_cmp2.set_visible(False); ax_cmp3.set_visible(False)

    # إخفاء أزرار المسائل إلا في convergence
    show_prob = (v == 'convergence')
    ax_btn_sp.set_visible(show_prob)
    ax_btn_ra.set_visible(show_prob)
    ax_btn_fs.set_visible(show_prob)

    if v == 'nests':
        ax_main.set_visible(True)
        draw_nest_scene(ax_main)

    elif v == 'levy':
        ax_main.set_visible(True)
        draw_levy_explain(ax_main)

    elif v == 'convergence':
        ax_c1.set_visible(True); ax_b1.set_visible(True)
        draw_convergence([ax_c1, ax_b1], state['prob'])

    elif v == 'compare':
        ax_cmp1.set_visible(True); ax_cmp2.set_visible(True); ax_cmp3.set_visible(True)
        draw_all_convergence([ax_cmp1, ax_cmp2, ax_cmp3])

    update_desc(v)

    # تحديث لون الأزرار النشطة
    views = ['nests','levy','convergence','compare']
    btn_axes = [ax_btn_nests, ax_btn_levy, ax_btn_conv, ax_btn_cmp]
    labels   = ['🪺 الأعشاش','✨ Lévy Flight','📉 التقارب','📊 مقارنة كاملة']
    for i,(bax,lbl) in enumerate(zip(btn_axes,labels)):
        active = (views[i]==v)
        bax.set_facecolor(CS_C+'44' if active else CARD)
        for sp in bax.spines.values():
            sp.set_edgecolor(CS_C if active else BORDER)
            sp.set_linewidth(2 if active else 1)

    probs = ['Sphere','Rastrigin','FlowShop']
    prob_axes = [ax_btn_sp, ax_btn_ra, ax_btn_fs]
    for i,(pax,plbl) in enumerate(zip(prob_axes,probs)):
        active = (i==state['prob'])
        pax.set_facecolor(GA_C+'44' if active else CARD)
        for sp in pax.spines.values():
            sp.set_edgecolor(GA_C if active else BORDER)
            sp.set_linewidth(2 if active else 1)

    fig.canvas.draw_idle()


# ── إنشاء الأزرار ──────────────────────────────────────
btn_nests = style_btn(ax_btn_nests,'🪺  الأعشاش',   active=True)
btn_levy  = style_btn(ax_btn_levy, '✨  Lévy Flight')
btn_conv  = style_btn(ax_btn_conv, '📉  التقارب')
btn_cmp   = style_btn(ax_btn_cmp,  '📊  مقارنة كاملة')

btn_sp = style_btn(ax_btn_sp, 'Sphere')
btn_ra = style_btn(ax_btn_ra, 'Rastrigin')
btn_fs = style_btn(ax_btn_fs, 'FlowShop')

# ── ربط الأزرار ──────────────────────────────────────
btn_nests.on_clicked(lambda e: refresh(view='nests'))
btn_levy .on_clicked(lambda e: refresh(view='levy'))
btn_conv .on_clicked(lambda e: refresh(view='convergence'))
btn_cmp  .on_clicked(lambda e: refresh(view='compare'))
btn_sp.on_clicked(lambda e: refresh(prob=0))
btn_ra.on_clicked(lambda e: refresh(prob=1))
btn_fs.on_clicked(lambda e: refresh(prob=2))

# ── عنوان الصفحة ──────────────────────────────────────
fig.text(0.50, 0.993,
    '🐦  Cuckoo Search  vs  🧬  Genetic Algorithm  —  عرض تفاعلي',
    ha='center', va='top', fontsize=14, color=TEXT1, fontweight='bold')

# ── إخفاء أزرار المسائل في البداية ───────────────────
ax_btn_sp.set_visible(False)
ax_btn_ra.set_visible(False)
ax_btn_fs.set_visible(False)

# ── عرض أولي ──────────────────────────────────────────
refresh(view='nests')

plt.show()
