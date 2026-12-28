"""Author review V2, all dimensions in mm. A and B use the previous drawing functions unchanged."""
from inputs import here,base,v,checks,json,pd,np
import draw as ad
from draw import (L,R,deep,blue,pos,green,purple,statecolors,mid,ink,guide,grey,empty,bg,
                  wash,frame,Polygon,Rectangle,heat,require_matplotlib_panel_alignment,plt,fitz,P)
width_mm=163
# Add complete 600 dpi rows so that the fixed A/B raster layers retain their pixel grid.
height_mm=ad.height_mm+992*25.4/600
plt.rcParams.update({'font.family':'Arial','font.size':8.1,'svg.hashsalt':'F4AD11V2','pdf.fonttype':42,'svg.fonttype':'none'})
class Page(ad.Page):
    def __init__(self):
        ad.Plate.__init__(self,'A',0,height_mm,'','')
        for item in list(self.fig.texts)+list(self.fig.artists):item.remove()

def windows(p,x,j,co,t):
    # Original C60 affine transform and same data rectangle for both genes.
    def trans(u,w):return .83*u+.17*w,.9388*w+.0612*(1-u)
    corners=[trans(*q) for q in [(0,0),(1,0),(1,1),(0,1)]]
    for k in range(2):
        g=v.planes.iloc[2*j+k]
        top=112.0+14.02*k
        ax=p.ax(x+11.90+1.96*(1-k),top,36.08,13.52,group=('C.planes',k))
        ax.set(xlim=(-.02,1.02),ylim=(-.03,1.03))
        a=(t.x.to_numpy()-g.x0)/(g.x1-g.x0)
        b=(t.y.to_numpy()-g.y0)/(g.y1-g.y0)
        keep=(a>=0)&(a<=1)&(b>=0)&(b<=1)
        detected=(t.selected&t[g.gene].gt(0)).to_numpy()
        assert keep.sum()==g.in_zoom and keep[detected].all() and detected.sum()==g.selected_positive
        xy=trans(a,b)
        ax.add_patch(Polygon(corners,closed=True,fc=wash(co,.027),ec='#94A7B7',lw=.55,zorder=0))
        scale=36.08*13.52/180*(.53 if j==1 else 1)
        for mask,sz,fc,ec,stroke,order in [(keep&~detected,.8,'#BACBD5','none',0,1),(detected,1.62,co,'white',.19,3)]:
            ax.scatter(xy[0][mask],xy[1][mask],s=sz*scale,c=fc,ec=ec,lw=stroke,zorder=order)
        p.text(x+.14,top+4.64,g.gene,8.47,True,ink,'left',style='italic')
        p.text(x+.14,top+8.87,f'{g.selected_positive}/{g.selected_nuclei}',8.17,True,mid,'left')
        # Each row sequence is independent. No cross-gene pairing is implied.
        seq=np.sort(t.loc[t.selected,g.gene].to_numpy())[::-1]>0
        assert len(seq)==g.selected_nuclei and seq.sum()==g.selected_positive
        cy=141.99+4.41*k
        p.text(x+.14,cy,g.gene,8.12,True,ink,'left',style='italic')
        for m,hit in enumerate(seq):
            row,u=divmod(m,60)
            tx=x+11.98+(u+.5)*.626
            ty=cy+1.115*(row-(int(np.ceil(len(seq)/60))-1)/2)
            p.rule(tx,ty-.44,tx,ty+.44,co if hit else '#C0CED7',1.22)
def markers(p):
    p.head(2,92.94)
    p.key(78.4,92.94,'Evaluated nuclei','#BACBD5')
    for i,co in enumerate(statecolors):p.dot(110.2+1.76*i,92.94,co,4.42)
    p.text(116.25,92.94,'Selected, marker detected',ha='left')
    for j,t in enumerate(v.cc):
        x=L+53.4*j;w=49.94;co=statecolors[j]
        p.text(x+w/2,99.15,v.hd.SN[j],8.57,True)
        ax=p.ax(x+.2,101.12,11.87,10.46,group='C.overview')
        frame(ax,-19,17,-17,19)
        ax.scatter(v.z.x,v.z.y,c='#D5DEE3',s=.34,lw=0,rasterized=True)
        ax.scatter(t.x,t.y,s=1.1,c=co,lw=0,rasterized=True)
        g=v.planes.iloc[2*j]
        assert np.allclose(v.planes.iloc[2*j+1][['x0','x1','y0','y1']].astype(float),g[['x0','x1','y0','y1']].astype(float))
        ax.add_patch(Rectangle((g.x0,g.y0),g.x1-g.x0,g.y1-g.y0,ec=ink,fc='none',lw=.59,zorder=3))
        for i,(label,num) in enumerate([('Evaluated',len(t)),('Selected',int(t.selected.sum()))]):
            y=102.6+i*5.25
            p.text(x+13.50,y,label,8.1,False,mid,'left')
            p.text(x+w-.41,y,num,8.25,True,ink,'right')
            p.rule(x+13.5,y+2.12,x+49.53,y+2.12,empty,2.45)
            p.rule(x+13.5,y+2.12,x+13.5+36.03*num/len(t),y+2.12,co if i else grey,2.45)
        windows(p,x,j,co,t)
def chamber(p,j):
    x=L+j*42.05
    name=v.hd.DG[j];t=v.my[v.my.lineage==name]
    missed=t.reviewed&t.uncovered;qual=t.reviewed&t.qualifies
    assert not (missed&qual).any()
    co=[purple,pos][j]
    p.text(x+.25,158.17,['Atrial','Ventricular'][j],8.48,True,ha='left')
    for i,mask in enumerate([missed,qual]):
        xx=x+20.48+10.72*i
        p.dot(xx,158.17,co if not i else blue,4.65,'o' if not i else 'D')
        p.text(xx+2.02,158.17,int(mask.sum()),8.1,True,ha='left')
    # Preserve the D42 viewport. Insets use the same UMAP coordinates with equal aspect.
    lo,hi=t[['x','y']].quantile([.025,.975]).values
    center=(lo+hi)/2;W=max((hi-lo)*[1,1.15])*1.14
    half=np.array([W/2,W/2*21.95/24.65])
    a=center-half;b=center+half
    minxy=np.minimum(a,t[['x','y']].min().values)-.65
    maxxy=np.maximum(b,t[['x','y']].max().values)+.65
    for i,(left,w,u,vv,sz) in enumerate([(x+.25,14.44,minxy,maxxy,1.38),(x+16.05,22.08,a,b,2.84)]):
        h=18.71
        if i:
            w_target=h*(vv[0]-u[0])/(vv[1]-u[1])
            left+=(w-w_target)/2
            w=w_target
        ax=p.ax(left,160.39,w,h,group=('D.map',i))
        ctr=(u+vv)/2
        dist=max((vv-u)/[w,h])
        rx,ry=dist*np.array([w,h])/2
        if i:np.testing.assert_allclose([rx,ry],half)
        frame(ax,ctr[0]-rx,ctr[0]+rx,ctr[1]-ry,ctr[1]+ry)
        # Do not serialize distant out-of-viewport paths that the PDF would clip.
        # Keep the original edge clipping for markers touching the viewport.
        pad=dist*.6
        visible=t.x.between(ctr[0]-rx-pad,ctr[0]+rx+pad)&t.y.between(ctr[1]-ry-pad,ctr[1]+ry+pad)
        if not i:assert visible.all()
        other=~(missed|qual)&visible
        ax.scatter(t.x[other],t.y[other],c=bg,s=sz*.51,lw=0,rasterized=True)
        for mask,fc,m in [(missed&visible,co,'o'),(qual&visible,blue,'D')]:
            if mask.any():ax.scatter(t.x[mask],t.y[mask],c=fc,s=1.68*sz,marker=m,ec='white',lw=.145,zorder=3)
        if not i:ax.add_patch(Rectangle(a,*(2*half),ec=ink,fc='none',lw=.5,zorder=4))
        assert sum(len(pc.get_offsets()) for pc in ax.collections)==visible.sum()
def paired_rna(p):
    p.text(86.8,158.17,'V − A (log1p CP10k)',8.27,True,ha='left')
    p.text(128.62,158.17,'−6',ha='right',col=mid)
    for idx,val in enumerate(range(-6,7)):
        p.box(130.23+1.72*idx,157.23,1.73,1.88,heat(val))
    p.text(154,158.17,'+6',ha='left',col=mid)
    p.text(98.04,161.96,'Donor',8.1,False,mid,'right')
    for i in range(7):p.text(103.59+i*8.62,161.96,i+1,8.1,False,mid)
    for k,gene in enumerate(v.hd.GD):
        y=165.58+3.94*k
        p.text(98.04,y+.09,gene,8.23,True,ink,'right',style='italic')
        for i,val in enumerate(v.dd[:,k]):
            cx=103.59+i*8.62
            p.box(cx-4.11,y-1.794,8.22,3.588,heat(val))
            p.text(cx,y+.11,f'{val:.1f}',8.23,col=ink)
def state_grid(p):
    p.rule(L,180.76,R,180.76,guide,.5)
    p.text(L+.1,186.12,'Method',8.2,True,ha='left')
    p.text(152.8,186.12,'Covered',8.2,True)
    steps=np.cumsum(np.r_[0,v.da.groupby(level=0).size().values])
    assert np.diff(steps).tolist()==[5,5,6,5]
    for i,f in enumerate(v.folds):
        left=27.52+steps[i]*5.17+i*2.54
        width=(steps[i+1]-steps[i])*5.17
        p.text(left+width/2,183.38,'F'+str(i+1),8.35,True)
        p.rule(left+.17,185.15,left+width-.17,185.15,'#A0B2BC',.53)
        for j,name in enumerate(v.da.loc[f].index):
            x=left+(j+.5)*5.17
            p.text(x,187.05,name[0].upper()+name[-1],8.1,True,purple if name.startswith('a') else '#307636')
            for m in range(6):
                y=190.56+m*3.32
                fc=(blue if m==0 else grey) if v.dm[m,steps[i]+j] else empty
                p.box(x-2.357,y-1.401,4.714,2.802,fc)
    for m,name in enumerate(v.methods):
        y=190.56+m*3.32
        p.text(L+.1,y,name,8.17,m==0,deep if not m else ink,'left')
        p.text(152.8,y,f'{v.tot[m]}/21',8.18,True,deep if not m else mid)
def myocardial(p):
    p.head(3,151.69)
    p.dot(89.22,151.69,purple,4.6)
    p.dot(91.13,151.69,pos,4.6)
    p.text(93.21,151.69,'Missed states',ha='left')
    p.key(119.68,151.69,'In qualifying groups',blue,'D',4.15)
    for i in range(2):chamber(p,i)
    paired_rna(p)
    state_grid(p)
def render():

    assert pd.read_csv(checks/'claim_to_evidence_matrix.tsv',sep='\t').panel_id.tolist()==list('ABCD')
    p=Page()
    ad.recurrent(p)
    ad.regional(p)
    markers(p)
    myocardial(p)
    from printlayout import typeset    
    typeset(p.fig)
    p.fig.canvas.draw()
    sets=lambda x:[g for g in x.values() if len(g)>1]
    require_matplotlib_panel_alignment(p.fig,row_groups=sets(p.rows),column_groups=sets(p.cols),json_out=checks/'alignment.json')
    p.fig.savefig(here/'Figure4.pdf',dpi=600,metadata={'Title':'Figure 4. Cardiac cell states across donor folds','CreationDate':None})
    plt.close(p.fig)

if __name__=="__main__":render()
