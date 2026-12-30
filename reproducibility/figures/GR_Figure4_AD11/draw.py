"""Single AD11 comparison. All dimensions are millimetres at the approved trim."""
from prepare import *
from matplotlib.colors import to_rgb
from matplotlib.patches import Circle
sys.path.insert(0,str(root/'GR_Figure2_choices'))
from style import Plate,plt,Rectangle,Polygon,fitz,P,wash,require_matplotlib_panel_alignment
sys.path.remove(str(root/'GR_Figure2_choices'))
import matplotlib as mpl
width_mm=163
height_mm=168.01538
plt.rcParams.update({'font.family':'Arial','font.size':8.1,'pdf.fonttype':42,'svg.fonttype':'none',
    'svg.hashsalt':'heart_AD11_review','figure.facecolor':'white','savefig.facecolor':'white'})
L,R=3.13,159.87
blue='#377EB9';deep='#3170A5';green='#4DAE48';purple='#974F9F'
ink='#151515';mid='#38464F';guide='#B9C3C8';grey='#65747D';bg='#C9D4DA'
empty='#E2E8EC';pos='#388E42'
states=['#B57736','#6692A3',green,blue,purple,'#28857D','#525194']
sites=['#91509A','#BD94C1','#468E4D','#8FB785','#47779E','#B88B46']
statecolors=[blue,purple,green]
def frame(ax,x0,x1,y0,y1):
    ax.set(xlim=(x0,x1),ylim=(y0,y1),aspect='equal')
class Page(Plate):
    def __init__(self):
        super().__init__('A',0,height_mm,'','')
        for item in [*self.fig.texts,*self.fig.artists]:item.remove()
    def text(self,x,y,s,size=8.1,bold=False,col=ink,ha='center',**kw):
        return super().text(x,y,s,size,bold,col,ha,**kw)
    def head(self,i,y):
        self.text(L,y,'ABCD'[i],10,True,ha='left')
        self.text(7.84,y,titles[i],9.45,True,ha='left')
        self.rule(L,y+3.37,R,y+3.37,guide,.55)
    def key(self,x,y,s,fc,m='o',size=4.5):
        self.dot(x,y,fc,size,m)
        self.text(x+2.32,y,s,ha='left')
def recurrent(p):
    p.head(0,4.77)
    for j,c in enumerate(statecolors):p.box(84.45+1.65*j,3.82,1.64,1.90,c)
    p.text(90.42,4.77,'Covered',ha='left')
    p.key(106.7,4.77,'Not covered',empty,'s',5)
    p.text(R,4.77,'Folds    F1   F2   F3   F4',8.1,True,mid,'right')
    p.text(L,10.95,'Method',8.2,True,ha='left')
    p.text(L,27.47,'All 4 folds',8.2,True,ha='left')
    p.text(L,30.97,'Any fold',8.1,False,mid,'left')
    p.rule(L,32.8,R,32.8,guide,.45)
    p.text(L,17.53,'Recurrent',8.1,False,mid,'left')
    p.text(L,20.92,'states',8.1,False,mid,'left')
    for s,label in enumerate(v.names):
        y=34.78+3.02*s
        p.dot(4.15,y,states[s],4.54)
        p.text(6.33,y,label,8.1,False,ink,'left')
    start=26.55;step=(R-start)/6
    for m,name in enumerate(v.methods):
        cx=start+step*(m+.5)
        p.text(cx,10.95,name,8.1,True,deep if m==0 else ink)
        ax=p.ax(cx-7,12.45,14,13.33,group='A.maps')
        frame(ax,-18.6,14.4,-15.75,17.25)
        z=v.z
        assert z.x.between(-18.6,14.4).all() and z.y.between(-15.75,17.25).all()
        ax.scatter(z.x,z.y,c='#D2DBE0',s=.245,lw=0,rasterized=True)
        for s,lab in enumerate(v.states):
            data=v.pools[m];data=data[data.author_label==lab]
            assert bool(len(data))==v.ac[s,m].all()
            if len(data):ax.scatter(data.x,data.y,c=states[s],s=.64,lw=0,rasterized=True)
            for f,val in enumerate(v.ac[s,m]):
                p.box(cx+(f-1.5)*4.48-1.99,34.78+s*3.02-1.18,3.98,2.36,states[s] if val else empty)
        assert sum(len(pc.get_offsets()) for pc in ax.collections)==9456+len(v.pools[m])
        p.text(cx,27.47,f'{sum(v.af[:,m]==4)}/33',8.65,True,deep if not m else ink)
        p.text(cx,30.97,f'{sum(v.af[:,m]>0)}/33',8.1,False,mid)
def regional_pairs():
    """Use the site of the largest absolute mean change, not a new site per fold."""
    groups = ['evaluated', 'scRIVE qualifying']
    idx = pd.MultiIndex.from_product([v.states, v.folds, groups, v.sites],
                                     names=['state', 'unit', 'population', 'region'])
    data = v.bt.set_index(idx.names, verify_integrity=True).loc[idx]
    counts = data.cells.to_numpy().reshape(7, 4, 2, 6)
    totals = counts.sum(axis=-1)
    assert (totals > 0).all()
    np.testing.assert_array_equal(data.total_cells, np.repeat(totals, 6))
    pct = 100.0 * counts / totals[..., None]
    np.testing.assert_allclose(pct.mean(axis=1), v.avg, atol=1e-11, rtol=0)
    delta = v.avg[:, 1] - v.avg[:, 0]
    sites_by_state = np.abs(delta).argmax(axis=1)
    rows = []
    for i, k in enumerate(sites_by_state):
        for j, fold in enumerate(v.folds):
            rows.append([v.states[i], v.sites[k], fold,
                         counts[i,j,0,k], totals[i,j,0], counts[i,j,1,k], totals[i,j,1],
                         *pct[i,j,:,k], pct[i,j,1,k] - pct[i,j,0,k], *v.avg[i,:,k], delta[i,k]])
    columns = ('state region fold all_at_site all_in_state selected_at_site selected_in_state '
               'all_pct selected_pct shift_pp mean_all_pct mean_selected_pct mean_shift_pp')
    table = pd.DataFrame(rows, columns=columns.split())
    shifts = table.shift_pp.to_numpy().reshape(7, 4)
    np.testing.assert_allclose(shifts.mean(axis=1), delta[np.arange(7), sites_by_state],
                               atol=1e-11, rtol=0)
    (root/'output').mkdir(exist_ok=True)
    table.to_csv(root/'output/Figure4B_fold_pairs.tsv', sep='\t', float_format='%.12g', index=False)
    return sites_by_state, shifts


def fold_heatmap(p, shifts):
    """Fold-specific percentage-point changes, with signs redundant to colour."""
    assert np.isfinite(shifts).all() and np.abs(shifts).max() <= 50
    ax = p.ax(2.85, 60.68, 33, 30.02)
    ax.set(xlim=(2.85, 35.85), ylim=(90.70, 60.68))

    def tile(x,y,w,h,d):
        t = abs(d) / 50
        colour = (1-t)*np.array(to_rgb('#EDF1F2')) + t*np.array(to_rgb(green if d>0 else purple))
        ax.add_patch(Rectangle((x,y), w, h, lw=0, fc=colour))

    def stroke(x,y,u,w,c):
        ax.plot([x,u], [y,w], color=c, lw=.88, solid_capstyle='butt')

    p.text(L,62.89,'−50',col=mid,ha='left')
    p.text(35.13,62.89,'+50 pp',col=mid,ha='right')
    for k in range(11):
        tile(9.36+k*1.385,62.08,1.39,1.62,(k-5)*10)
    for j in range(4):
        x = L + 4 + 8*j
        p.text(x,66.33,'F'+str(j+1),8.1,True,mid)
        for i,d in enumerate(shifts[:,j]):
            y = 69.65 + 3.14*i
            tile(x-3.78,y-1.385,7.56,2.77,d)
            if d == 0:
                ax.add_patch(Circle((x,y),.41,fc='none',ec=mid,lw=.78))
            else:
                sign = ('#24582F' if d>0 else '#66296D') if abs(d)<27 else '#15291C'
                stroke(x-.67,y,x+.67,y,sign)
                if d>0:
                    stroke(x,y-.67,x,y+.67,sign)


def regional(p):
    p.head(1,56.99)
    for idx,q in enumerate([5,25,50,80]):
        x=108.8+13.52*idx
        p.dot(x,56.99,mid,9.6*np.sqrt(q/100))
        p.text(x+2.55,56.99,f'{q}%',ha='left')
    site_index, shifts = regional_pairs()
    fold_heatmap(p, shifts)
    cx0=[75.75,110.9]
    for i,label in enumerate(['All evaluated','scRIVE selected']):
        p.text(cx0[i],62.89,label,8.35,True,deep if i else ink)
        for r,site in enumerate(v.sites):
            x=cx0[i]+[-14.35,-9.27,-4.15,.90,6.53,13.72][r]
            p.text(x,66.33,site,8.1,True,mid)
            for j in range(7):p.dot(x,69.65+3.14*j,sites[r],9.6*np.sqrt(v.avg[j,i,r]/100))
    p.text(144.56,62.89,'Largest shift',8.35,True)
    p.text(132.9,66.33,'Site',col=mid)
    p.text(155.44,66.33,'Δ (pp)',col=mid)
    for x in (93.32,128.34):p.rule(x,61.76,x,90.09,guide,.44)
    p.rule(140.59,67.74,140.59,90.03,guide,.54,z=1)
    for j,name in enumerate(v.names):
        y=69.65+j*3.14
        if not j%2:p.box(36.5,y-1.505,123.37,3.01,'#F4F7F8')
        p.dot(37.91,y,states[j],4.33)
        p.text(58.84,y,name,8.1,False,ink,'right')
        diff=v.avg[j,1]-v.avg[j,0]
        index=site_index[j];u=diff[index]
        p.text(132.90,y,v.sites[index],8.1,True)
        p.rule(140.59,y,140.59+.344*u,y,green if u>0 else purple,3.27)
        p.text(R-.22,y,f'{u:+.1f}',8.1,True,ink,'right')
    p.text(140.59,66.33,'0',col=mid)
def marker_panel(p):
    p.head(2,92.94)
    p.key(78.4,92.94,'Evaluated nuclei','#B9C9D1')
    for i,co in enumerate(statecolors):p.dot(110.2+1.76*i,92.94,co,4.42)
    p.text(116.25,92.94,'Selected, marker detected',ha='left')
    for j,t in enumerate(v.cc):
        x=L+53.4*j;w=49.94
        co=statecolors[j]
        p.text(x+w/2,98.81,v.hd.SN[j],8.36,True)
        ax=p.ax(x+.3,100.27,9.1,7.75,group='C.overview')
        frame(ax,-19,17,-17,19)
        ax.scatter(v.z.x,v.z.y,c='#D5DEE3',s=.23,lw=0,rasterized=True)
        ax.scatter(t.x,t.y,s=.77,c=co,lw=0,rasterized=True)
        view=v.planes.iloc[2*j]
        ax.add_patch(Rectangle((view.x0,view.y0),view.x1-view.x0,view.y1-view.y0,ec=ink,fc='none',lw=.54,zorder=3))
        for i,(label,num) in enumerate([('Evaluated',len(t)),('Selected',int(t.selected.sum()))]):
            y=102.27+i*3.53
            p.text(x+11.05,y,label,8.1,False,mid,'left')
            p.rule(x+26.2,y,x+42.4,y,empty,2.93)
            p.rule(x+26.2,y,x+26.2+num/len(t)*16.2,y,co if i else grey,2.93)
            p.text(x+w-.35,y,num,8.18,True,mid if not i else ink,'right')
        for k in range(2):
            g=v.planes.iloc[2*j+k]
            cy=112.02+8.07*k
            p.text(x+.4,cy-1.71,g.gene,8.1,True,ink,'left',style='italic')
            p.text(x+.4,cy+1.61,f'{g.selected_positive}/{g.selected_nuclei}',8.11,True,mid,'left')
            # Apply one affine transformation to both windows, with no displacement of coincident nuclei.
            win=p.ax(x+12.4+(1-k)*1.1,cy-3.82,14.86,7.64,group=('C.window',k))
            win.set(xlim=(-.02,1.02),ylim=(-.03,1.03))
            X=(t.x.to_numpy()-g.x0)/(g.x1-g.x0)
            Y=(t.y.to_numpy()-g.y0)/(g.y1-g.y0)
            inside=(X>=0)&(X<=1)&(Y>=0)&(Y<=1)
            yes=(t.selected&t[g.gene].gt(0)).to_numpy()
            assert inside.sum()==g.in_zoom and inside[yes].all() and yes.sum()==g.selected_positive
            def trans(u,v0):return .855*u+.145*v0,.955*v0+.045*(1-u)
            xx,yy=trans(X,Y)
            win.add_patch(Polygon([trans(*a) for a in [(0,0),(1,0),(1,1),(0,1)]],closed=True,fc=wash(co,.032),ec='#A6B6C2',lw=.48,zorder=0))
            other=inside&~yes
            win.scatter(xx[other],yy[other],s=.52,c='#B9C9D1',lw=0,zorder=1)
            win.scatter(xx[yes],yy[yes],s=1.32 if j!=1 else .97,c=co,ec='white',lw=.135,zorder=2)
            # Separate binary strips, ordered within each gene. They are not co-expression maps.
            hits=np.sort(t.loc[t.selected,g.gene].to_numpy())[::-1]>0
            assert len(hits)==g.selected_nuclei and hits.sum()==g.selected_positive
            for m,hit in enumerate(hits):
                row,u=divmod(m,30)
                tx=x+30.45+(u+.5)*.6375;ty=cy+.988*(row-(int(np.ceil(len(hits)/30))-1)/2)
                p.rule(tx,ty-.399,tx,ty+.399,co if hit else '#C4D1D9',1.22)
def chamber(p,j):
    x=L+j*42.7
    name=v.hd.DG[j];t=v.my[v.my.lineage==name]
    missed=t.reviewed&t.uncovered;qual=t.reviewed&t.qualifies
    assert not (missed&qual).any()
    co=[purple,pos][j]
    p.text(x+.25,132.92,['Atrial','Ventricular'][j],8.2,True,ha='left')
    for i,mask in enumerate([missed,qual]):
        xx=x+18.9+11.62*i
        p.dot(xx,132.92,co if not i else blue,4.43,'o' if not i else 'D')
        p.text(xx+2.02,132.92,int(mask.sum()),8.1,True,ha='left')
    # Preserve the D42 viewport. Insets use the same UMAP coordinates with equal aspect.
    lo,hi=t[['x','y']].quantile([.025,.975]).values
    center=(lo+hi)/2;W=max((hi-lo)*[1,1.15])*1.14
    half=np.array([W/2,W/2*21.95/24.65])
    a=center-half;b=center+half
    minxy=np.minimum(a,t[['x','y']].min().values)-.65
    maxxy=np.maximum(b,t[['x','y']].max().values)+.65
    for i,(left,w,u,vv,sz) in enumerate([(x+.72,16.4,minxy,maxxy,.54),(x+18.63,17.32,a,b,1.02)]):
        h=10.48
        if i:
            w_target=h*(vv[0]-u[0])/(vv[1]-u[1])
            left+=(w-w_target)/2
            w=w_target
        ax=p.ax(left,134.71,w,h,group=('D.map',i))
        ctr=(u+vv)/2
        dist=max((vv-u)/[w,h])
        rx,ry=dist*np.array([w,h])/2
        if i:np.testing.assert_allclose([rx,ry],half)
        frame(ax,ctr[0]-rx,ctr[0]+rx,ctr[1]-ry,ctr[1]+ry)
        other=~(missed|qual)
        ax.scatter(t.x[other],t.y[other],c=bg,s=sz*.51,lw=0,rasterized=True)
        for mask,fc,m in [(missed,co,'o'),(qual,blue,'D')]:
            if mask.any():ax.scatter(t.x[mask],t.y[mask],c=fc,s=1.68*sz,marker=m,ec='white',lw=.11,zorder=3)
        if not i:ax.add_patch(Rectangle(a,*(2*half),ec=ink,fc='none',lw=.5,zorder=4))
        assert sum(len(pc.get_offsets()) for pc in ax.collections)==len(t)
def heat(val):
    return wash(green if val>=0 else purple,abs(val)/6*.82)
def myocardial(p):
    p.head(3,127.02)
    p.dot(90.41,127.02,purple,4.6)
    p.dot(92.29,127.02,pos,4.6)
    p.text(94.55,127.02,'Missed states',ha='left')
    p.key(119.68,127.02,'In qualifying groups',blue,'D',4.15)
    for i in range(2):chamber(p,i)
    p.text(83.8,132.78,'V − A by donor (log1p CP10k)',8.11,True,ha='left')
    p.text(131.0,132.78,'−6',ha='right',col=mid)
    for i,j in enumerate(range(-6,7)):
        p.box(132.25+1.56*i,131.85,1.57,1.86,heat(j))
    p.text(153.8,132.78,'+6',ha='left',col=mid)
    for k,gene in enumerate(v.hd.GD):
        y=135.86+3.155*k
        p.text(96.54,y+.155,gene,8.1,True,ink,'right',style='italic')
        for i,val in enumerate(v.dd[:,k]):
            cx=102.32+i*8.83
            p.box(cx-4.16,y-1.482,8.32,2.964,heat(val))
            p.text(cx,y+.155,f'{val:.1f}',8.1,col=ink)
    p.text(L,148.47,'Method',8.16,True,ha='left')
    p.text(153.5,148.47,'Covered',8.1,True)
    steps=np.cumsum(np.r_[0,v.da.groupby(level=0).size().values])
    for i,f in enumerate(v.folds):
        left=25.1+steps[i]*4.26+i*7.6
        p.text(left+3.65,148.47,'F'+str(i+1),8.1,True,mid)
        p.rule(left+6.65,150.23,left+6.65,165.57,guide,.43)
        for j,name in enumerate(v.da.loc[f].index):
            xx=left+9.03+4.26*j
            p.text(xx,148.47,name[0].upper()+name[-1],8.1,col=mid)
            for m in range(6):
                y=151.48+m*2.766
                co=blue if m==0 else grey
                p.box(xx-1.92,y-1.13,3.84,2.26,co if v.dm[m,steps[i]+j] else empty)
    for m,name in enumerate(v.methods):
        y=151.48+m*2.766
        p.text(L,y,name,8.1,m==0,deep if not m else ink,'left')
        p.text(153.5,y,f'{v.tot[m]}/21',8.1,True,deep if not m else mid)
def draw():
    assert validate()==json.loads((meta/'original.json').read_text())
    assert pd.read_csv(meta/'claim_to_evidence_matrix.tsv',sep='\t').panel_id.tolist()==list('ABCD')
    p=Page()
    recurrent(p);regional(p);marker_panel(p);myocardial(p)
    from printlayout import typeset    
    typeset(p.fig)
    p.fig.canvas.draw()
    sets=lambda x:[g for g in x.values() if len(g)>1]
    require_matplotlib_panel_alignment(p.fig,row_groups=sets(p.rows),column_groups=sets(p.cols),json_out=meta/'alignment.json')
    p.fig.savefig(out/'Figure4.pdf',dpi=600,metadata={'Title':'Figure 4. Cardiac state coverage in a retrospective atlas','CreationDate':None})
    plt.close(p.fig)

if __name__=="__main__":draw()
