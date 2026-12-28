"""Keep the D23 panels, data and reading order at Figure 1/2 trim size."""
from prepare import out,meta,titles
from art import (a,b,c,lab,ct,dt,groups,names,methods,N,k,Plate,grid,code,pd,np,plt,fitz,
                 P,ink,blue,dark,green,purple,guide,edge,mid,grey,band,wash,
                 require_matplotlib_panel_alignment)
width_mm,height_mm=163,168.01538
plt.rcParams.update({'font.family':'Arial','font.size':8.1,'axes.linewidth':.46,'path.simplify':False,
 'svg.hashsalt':'D23-kidney','svg.fonttype':'none','pdf.fonttype':42,'savefig.facecolor':'white'})
tone=[blue,blue,blue,blue,blue,green,blue,dark,blue,purple,dark,blue,blue,blue]
partners=['#869FB8','#AE9DBF','#A5BDAA','#D8C89F','#E1E7EB']
light='#BECBD3'
dash=(0,(2.1,1.45))
col3=grid(3,13.85,159.26,4.55)
col5=grid(5,13.85,159.26,4.0)
labels=['Podocytes','Parietal epithelium','Interstitial pericytes','Thin ascending limb','Thin descending limb',
        'Papillary tip cells','B cells','Plasma cells','Conventional DCs','Mast cells','Neutrophils',
        'Non-classical mono.','Mononuclear phag.','Alt.-act. macrophages']
class Page(Plate):
    def __init__(self):
        super().__init__('A',0,height_mm,'','')
        for item in [*self.fig.texts,*self.fig.artists]:item.remove()
    def text(self,x,y,s,size=8.1,bold=False,col=ink,ha='center',**kw):
        return super().text(x,y,s,size,bold,col,ha,**kw)
    def head(self,i,y):
        self.text(3.13,y,'ABCD'[i],10,True,ha='left')
        self.text(7.84,y,titles[i],9.45,True,ha='left')
        self.rule(3.13,y+3.37,159.87,y+3.37,guide,.55)
    def key(self,x,y,s,fc,ec='none',m='o',ms=4.25):
        self.dot(x,y,fc,ms,m,ec,.65)
        self.text(x+2.25,y,s,ha='left')
    def chart(self,x,y,w,h,xt,yt,xlim,ylim,first,kind):
        ax=self.ax(x,y,w,h,False,kind)
        ax.set(xticks=xt,yticks=yt,xlim=xlim,ylim=ylim)
        ax.tick_params(labelleft=first,labelsize=8.1,length=1.35,width=.46,pad=1.25,colors=mid)
        ax.tick_params(axis='y',pad=2.11)
        for sp in ax.spines.values():sp.set_color(edge)
        return ax
def budget(ax,cut):
    ax.axvspan(0,cut,facecolor=band,edgecolor='none',zorder=0)
    ax.axvline(cut,color=mid,lw=.54,ls=dash,zorder=1)
def renal(p):
    y=4.77
    p.head(0,y)
    p.box(71,y-1.16,3.3,2.32,band,guide,.38)
    p.text(75.45,y,'20% budget',ha='left')
    p.key(95.5,y,'Beyond budget',grey)
    p.key(120.4,y,'Qualifying',ink)
    p.key(139.8,y,'Other group','white',ink)
    for j in range(6):
        r,m=divmod(j,3)
        x,w=col3[m];y=13.48+12.08*r
        p.text(x+w/2,y-2.52,names[j],8.35,True)
        ax=p.chart(x,y,w,7.24,[0,50,100],[0,50,100],(-2.6,102.6),(-9,110),m==0,'renal')
        ax.tick_params(labelbottom=bool(r))
        budget(ax,100*k/N)
        z=a[a.author_label==lab[j]].sort_values('rank')
        for early in [False,True]:
            for good in [False,True]:
                sub=z[(z['rank'].le(k)==early)&(z.qualifies==good)]
                co=tone[j] if early else grey
                ax.scatter(sub['rank']*100/N,100*sub.purity,s=6.3 if early else 4.5,
                    fc=co if good else 'white',ec=co,lw=.56 if early else .46,zorder=2+2*early+good)
        assert sum(len(a0.get_offsets()) for a0 in ax.collections)==len(z)
    p.text(4.28,23.14,'Target cells (%)',8.1,True,rotation=90)
    p.text(86.55,37.84,'Position in the scRIVE queue (%)',col=mid)
def methods_plot(p):
    p.head(1,43.23)
    for m in range(6):
        r,col=divmod(m,3)
        x=[77.4,103.3,132.1][col]
        yy=41.46+3.4*r
        co=dark if m==0 else ink
        p.text(x,yy,code[m],8.1,True,co,'left')
        p.text(x+2.87,yy,methods[m],8.1,m==0,co,'left')
    for j in range(14):
        r,m=divmod(j,5);x,w=col5[m]
        y=50.98+14.23*r
        p.text(x+w/2,y-2.48,labels[j],8.1,True)
        ax=p.chart(x,y,w,6.23,np.arange(6),[0,50,100],(-.65,5.65),(0,100),m==0,'methods')
        ax.set_axisbelow(True)
        ax.grid(axis='y',lw=.38,color='#DBE2E5')
        ax.set_xticklabels(list(code))
        ax.tick_params(axis='x',length=.89,pad=.92)
        ax.get_xticklabels()[0].set_color(dark)
        ax.get_xticklabels()[0].set_weight('bold')
        z=b[b.author_label==lab[j]].set_index('method').loc[methods]
        q=z.qualifying_pct.to_numpy()
        rest=z.other_reviewed_pct.to_numpy()
        np.testing.assert_allclose(q+rest,z.seen_pct)
        for t in range(6):
            if q[t]>0:ax.bar(t,q[t],width=.72,color=blue if not t else grey,lw=0,zorder=2)
            if rest[t]>0:ax.bar(t,rest[t],bottom=q[t],width=.72,color=light,lw=0,zorder=2)
    p.text(4.28,67.92,'Target cells encountered (%)',8.1,True,rotation=90)
    x,w=col5[-1]
    for l,cc in enumerate([blue,grey]):p.box(x+l*1.53,78.8,1.53,2.01,cc)
    p.text(x+4.15,79.8,'Qualifying groups',ha='left')
    p.box(x,83.4,3.06,2.01,light)
    p.text(x+4.15,84.4,'Other groups',ha='left')
def trajectories(p):
    p.head(2,91.15)
    p.key(84.4,91.15,'Cells seen by rank 133','white',ink)
    p.key(123.9,91.15,'First qualifying rank','white',dark,'D',4.05)
    for l,r,t,co in [(0,1,'Delayed coverage',dark),(2,4,'No qualifying group',mid)]:
        left=col5[l][0];right=sum(col5[r])
        p.text((left+right)/2,96.96,t,8.35,True,co)
        p.rule(left,98.63,right,98.63,co,.56)
    hist=pd.read_csv(meta/'timing.tsv',sep='\t')
    for m,j in enumerate(ct):
        x,w=col5[m];cx=x+w/2
        g=c[c.author_label==lab[j]].sort_values('rank')
        z=g.cells_seen.to_numpy();n=int(g.total_cells.iloc[0]);rank=g.first_qualifying_rank.iloc[0]
        rr=np.arange(N+1);frac=100*z/n;co=tone[j]
        p.text(cx,100.9,labels[j],8.12,True)
        off=cx-(5.96 if np.isfinite(rank) else 0)
        p.dot(off-4.56,104.22,'white',3.4,'o',ink,.68)
        p.text(off+1.47,104.22,f'{z[k]}/{n}',col=mid)
        if np.isfinite(rank):
            p.dot(cx+2.82,104.22,'white',3.85,'D',co,.76)
            p.text(cx+7.42,104.22,int(rank),8.12,True)
        ax=p.chart(x,106.53,w,8.03,[],[0,50,100],(-7,670),(-5,106),m==0,'steps')
        bx=p.chart(x,117.55,w,4.99,[0,133,663],[0,10],(-7,670),(0,10),m==0,'bins')
        for axis in (ax,bx):budget(axis,k)
        ax.fill_between(rr[k:],frac[k],frac[k:],step='post',color=wash(co,.167),lw=0)
        ax.hlines(frac[k],k,N,color=co,lw=.47,ls=dash)
        ax.step(rr,frac,where='post',lw=.88,color=co)
        ax.plot(k,frac[k],'o',ms=3.4,mfc='white',mec=ink,mew=.68,zorder=4,clip_on=False)
        if np.isfinite(rank):
            ax.plot(rank,frac[int(rank)],marker='D',ms=4.05,mfc='white',mec=co,mew=.78,zorder=5,clip_on=False)
        edges=(np.arange(11)*N+9)//10
        bins=np.histogram(np.flatnonzero(np.diff(z,prepend=0))-.5,edges)[0]
        np.testing.assert_array_equal(bins,hist.iloc[m,-10:].to_numpy(int))
        bx.bar(edges[:-1]+3,bins,width=np.diff(edges)-6,color=co,align='edge',lw=0)
    p.text(4.28,109.37,'Cells (%)',8.1,True,rotation=90)
    p.text(4.28,121.65,'Groups',8.1,True,rotation=90)
    p.text(86.55,127.7,'Group rank in the scRIVE queue',col=mid)
def composition(p):
    p.head(3,131.7)
    for i,j in enumerate(dt):
        x,w=col3[i];mat,ss=groups(j)
        count=mat[:,0];total=mat.sum(axis=1);n=len(mat)
        pos=np.arange(n);xl=(-.65,n-.35)
        colors=[tone[j]]+partners
        p.text(x+w/2,137.46,f'{labels[j]} ({count.sum()} cells)',8.2,True)
        ax=p.chart(x,139.6,w,4.68,[0,n-1],[0,5],xl,(0,7),i==0,'count')
        bx=p.chart(x,147.76,w,6.14,[],[0,50,100],xl,(0,100),i==0,'composition')
        ax.bar(pos,count,width=.69,color=colors[0],lw=0)
        ax.axhline(5,color=mid,lw=.56,ls=dash,zorder=4)
        pct=mat*100/total[:,None]
        for q,co in enumerate(colors):
            bx.bar(pos,pct[:,q],bottom=pct[:,:q].sum(axis=1),width=.73,color=co,lw=0)
        bx.axhline(50,color=mid,lw=.56,ls=dash,zorder=5)
        ax.set_xticklabels(['1',str(n)])
        ax.tick_params(axis='x',pad=1.44)
        for h,row in enumerate(mat[:3]):
            cx=x+(h+.5)*w/3
            p.text(cx,155.95,f'{row[0]}/{row.sum()}',8.1,True)
            seq=np.repeat(np.arange(6),row)
            nr=(len(seq)+5)//6
            for idx,cat in enumerate(seq):
                r,u=divmod(idx,6);nc=min(6,len(seq)-6*r)
                p.dot(cx+1.10*(u-(nc-1)/2),160.78+1.10*(r-(nr-1)/2),colors[cat],2.45,
                      'o','#AEBCC5' if cat==5 else 'none',.32)
    p.text(4.28,140.31,'Cells',8.1,True,rotation=90)
    p.text(4.28,151.53,'Share (%)',8.1,True,rotation=90)
    for i,j in enumerate(dt):p.box(3.13+i*1.55,164.84,1.55,1.92,tone[j])
    p.text(8.8,165.8,'Target',ha='left')
    for x,co,t in zip([23.42,50.7,79.75,108.55,145.15],partners,
                      ['Proximal tubule','CD principal','Thick asc. limb','Mononuclear phag.','Other']):
        p.box(x,164.84,2.46,1.92,co)
        p.text(x+3.34,165.8,t,ha='left')
def draw():
    assert pd.read_csv(meta/'claim_to_evidence_matrix.tsv',sep='\t').panel_id.tolist()==list('ABCD')
    p=Page()
    renal(p); methods_plot(p); trajectories(p); composition(p)
    from printlayout import typeset    
    typeset(p.fig)
    p.fig.canvas.draw()
    select=lambda obj:[v for v in obj.values() if len(v)>1]
    require_matplotlib_panel_alignment(p.fig,row_groups=select(p.rows),column_groups=select(p.cols),
                       json_out=meta/'alignment.json')
    p.fig.savefig(out/'Figure3.pdf',metadata={'Title':'Figure 3. Kidney atlas review with scRIVE','CreationDate':None})
    plt.close(p.fig)

if __name__=="__main__":draw()
