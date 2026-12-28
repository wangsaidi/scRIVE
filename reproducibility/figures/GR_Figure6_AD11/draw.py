"""AD11 spacing and colour proof, based on GR_Figure6_review/draw.py.
All rank, AUC, distribution and contrast coordinates are from the frozen source.
"""
from source import (out, work, heads, check, root_dir, sys, np, json, sha)
from verify import (A,B,C,Delta,W,E,ml,bands,levels,bt,PRE)
sys.path.insert(0,str(root_dir/'GR_Figure2_choices'))
from style import (plt, fitz, P, Plate as BasePlate, Polygon, Rectangle, wash,
                   require_matplotlib_panel_alignment)
import matplotlib
from matplotlib.patches import Wedge
from matplotlib.collections import PatchCollection
width_mm=163
H=210.0100467
plt.rcParams.update({'font.family':'Arial','font.size':7.1,'axes.labelsize':7.3,
                     'pdf.fonttype':42,'svg.fonttype':'none','ps.fonttype':42})
L,R=3.1,159.9
X=81.5
Aend=77.4
Yc,Yd,Ye=50.85,119.62,162.56
ink='#151515'; mid='#38464F'; navy='#3170A5'; sky='#377EB9'; grey='#65747D'
global_term='#4DAE48'; donor_term='#974F9F'
pale='#E2E8EC';light='#F5F8F9';line='#A6B6C1';guide='#B9C3C8';baseblue='#E2EDF6'
teal='#247760';shared='#28857D';ochre='#B57736';muted='#B2C2CC'
rule=(0,(2.6,1.8))
tints=[sky,pale,grey,mid]
joint_sizes=[[2.33,3.05,3.94],[1.54,2.02,2.92]]
# One scale factor for all 27 plots. The four-point padding does not change AUC.
cell_w=14.72
cell_h=9.85
unit_area=.87
delta_h=2.47
def keydot(p,x,y,fc,label,ec='none',mark='o',sz=4.1):
    p.dot(x,y,fc,sz,mark,ec,.65)
    p.text(x+2.25,y,label,6.7,ha='left')

class Plate(BasePlate):
    def text(self,x,y,s,size=7.1,bold=False,col=ink,ha='center',**kw):
        return super().text(x,y,s,size,bold,navy if col==sky else col,ha,**kw)
def frame(ax,x,y,xt,yt,labels=True):
    ax.set_axis_on()
    ax.spines[['top','right']].set_visible(False)
    for s in ['bottom','left']:
        ax.spines[s].set_color(line);ax.spines[s].set_linewidth(.54)
    ax.set(xlim=x,ylim=y,xticks=xt,yticks=yt)
    ax.tick_params(axis='both',colors=mid,labelsize=6.35,pad=1.15,length=1.87,width=.5,labelleft=labels)
    ax.set_axisbelow(True)
    ax.grid(axis='y',lw=.46,c=pale)
def header(p,j,x,y,r):
    p.text(x,y+4.6,'ABCDE'[j],11.02,True,ha='left')
    p.text(x+4.7,y+4.65,heads[j],9.42,True,ha='left')
    p.rule(x,y+7.82,r,y+7.82,guide,.62)
def sw(p,x,y,col,txt,s=6.38):
    p.dot(x,y,col,4.4,'s')
    p.text(x+1.77,y,txt,s,ha='left')
def ring(p,x,y,r,row):
    assert sum(row)==480
    ax=p.ax(x-r,y-r,2*r,2*r,group='a.ring')
    ax.set(xlim=(-1,1),ylim=(-1,1))
    t=90
    for i,n in enumerate(row):
        if n:
            deg=360*n/sum(row)
            ax.add_patch(Wedge((0,0),.997,t-deg,t,width=.456,fc=tints[i],ec='none'))
            t-=deg
    assert abs(t+270)<.0001
def squares(p,x,y,row,w,h):
    assert sum(row)==40
    ax=p.ax(x,y,w,h,group=('units',int((x-13.45)//21.86)))
    ax.set(xlim=(0,8),ylim=(5,0))
    cols=np.repeat(tints,row)
    ax.add_collection(PatchCollection([Rectangle((i%8+.07,i//8+.067),.86,.866) for i in range(40)],
                       facecolors=cols,edgecolors='none',linewidths=0))
def targets(p):
    header(p,0,L,0,Aend)
    for x,col,txt in zip([3.96,23.8,34.1,53.5],tints,['scRIVE earlier','Tied','Facility earlier','No qualifying group']):
        sw(p,x,10.57,col,txt,6.31)
    p.text(L,16.27,'Prevalence',6.22,True,ha='left')
    p.text(L,22.04,'Signal',6.26,True,ha='left')
    p.text(4.65,37.10,'Donors',6.68,True,rotation=90,rotation_mode='anchor')
    for i,donor in enumerate([1,2,4,8]):
        p.text(9.4,27.02+i*6.66,donor,6.97,True)
    for j,lv in enumerate(levels):
        x=13.45+j*21.86
        ring(p,x+5.97,16.17,2.92,A[j].sum((0,1)))
        p.text(x+14.38,16.26,lv,7.31,True)
        p.rule(x,19.65,x+20.22,19.65,line,.46)
        for k,ss in enumerate(['0.55','0.75','0.90']):
            u=x+k*6.98
            p.text(u+3.12,22.04,ss,6.22,True)
            for i in range(4):
                yc=27.02+i*6.66
                squares(p,u+.17,yc-2.55,A[j,i,k],5.95,5.1)
                if k==0 and i<3:p.rule(x,yc+3.33,x+20.22,yc+3.33,pale,.46)
        if j<2:p.rule(x+21.04,13.55,x+21.04,49.78,line,.41)
def joint(p,x,y,j):
    # Each method gets its own symbol, including shared rank pairs; no displaced coordinates.
    ax=p.ax(x,y,21.19,12.38,group='joint')
    frame(ax,(.15,14.85),(5.91,15.08),[1,7,14],[7,10,14],j==0)
    ax.grid(False)
    ax.tick_params(labelsize=6.21,length=1.5,pad=1.)
    ax.plot([6,14.85],[6,14.85],lw=.51,c=line,ls=rule)
    for m in [0,1]:
        pos,num=np.unique(B[j][:,:,m],axis=0,return_counts=True)
        assert sum(num)==len(B[j])
        # Categorical symbol sizes keep a singleton legible next to the dominant rank pair.
        level=np.searchsorted([4,20],num)
        sizes=np.choose(level,joint_sizes[m])
        if m==0:
            ax.scatter(*pos.T,s=sizes**2,marker='s',facecolors='none',edgecolors=grey,lw=.49,zorder=4)
        else:
            ax.scatter(*pos.T,s=sizes**2,marker='o',facecolors=sky,edgecolors='none',zorder=5)
def both(p):
    xleft=X+.3
    header(p,1,xleft,0,R)
    keydot(p,129.2,4.78,sky,'scRIVE',sz=3.7)
    keydot(p,144.12,4.78,'white','Facility only',grey,'s',3.94)
    yp=12.85
    yt=34.56
    p.text(83.14,yp+6.18,'Second rank',6.44,rotation=90,rotation_mode='anchor')
    p.text(123.64,yp+17.5,'First rank',6.49)
    p.text(83.14,yt+7.66,'Donors',6.51,True,rotation=90,rotation_mode='anchor')
    for i,num in enumerate([1,2,4,8]):p.text(88.37,yt+1.93+i*3.81,num,6.37,True)
    for j,pr in enumerate(levels):
        x=91.62+j*23.28
        p.text(x+.12,10.56,pr,6.95,True,ha='left')
        p.text(x+21.17,10.56,f'{len(B[j])}/240',6.39,col=mid,ha='right')
        joint(p,x,yp,j)
        for k,sig in enumerate([.55,.75,.90]):
            u=x+k*7.25
            p.text(u+3.36,yt-1.41,f'{sig:.2f}',6.21,True)
            for i,n in enumerate([1,2,4,8]):
                tbl=bt.loc[(PRE[j],n,sig)]
                assert len(tbl)==20 and (tbl.notna().all(axis=1).sum()==(0 if j==0 and i==3 else 20))
                q=tbl.loc[tbl.notna().all(axis=1)].to_numpy().reshape(-1,2,2)
                yy=yt+.37+i*3.81
                if len(q)==0:
                    assert j==0 and i==3
                    p.box(u,yy,6.66,3.12,mid)
                    continue
                diff=q[:,:,0]-q[:,:,1]
                order=np.lexsort((-diff[:,1],-diff[:,0]))
                ax=p.ax(u,yy,6.66,3.12,group=('bpair',j))
                ax.set(xlim=(0,20),ylim=(2,0))
                fc=[sky if z>0 else grey if z<0 else pale for z in diff[order].T.ravel()]
                ax.add_collection(PatchCollection([Rectangle((a%20+.047,a//20+.039),.906,.922) for a in range(40)],
                                 facecolors=fc,edgecolors='none',linewidths=0))
        if j<2:p.rule(x+22.28,yt-2.67,x+22.28,yt+15.25,line,.44)
def auc_cell(p,x,y,s,t,g):
    vals=Delta[s,t,g]
    mean=vals.mean()
    col=sky if mean>0 else grey
    weight=.10+.90*abs(mean)/30
    p.box(x,y,cell_w,3.16,wash(col,weight))
    p.text(x+cell_w/2,y+1.655,f'{mean:+.2f}'.replace('-','−'),6.62,True,
           ink if weight<.85 else 'white')
    top=y+3.61
    ax=p.ax(x,top,cell_w,cell_h,group=('c.scatter',g))
    ax.set(xlim=(-4,104),ylim=(-4,104))
    ax.plot([0,100],[0,100],color='#91A7B6',lw=.49,ls=rule,zorder=1)
    pos,counts=np.unique(C[s,t,g],axis=0,return_counts=True)
    assert sum(counts)==40
    # Small points are drawn last. Never displace a measured pair, even for near ties.
    order=np.argsort(-counts,kind='stable')
    fc=[sky if b>a else grey if b<a else line for a,b in pos[order]]
    rad=np.sqrt(counts*unit_area)/2/P+.056/P
    clearance=np.minimum(pos+4,104-pos)*np.array([cell_w,cell_h])/108
    assert (clearance>rad[:,None]).all()
    ax.scatter(*pos[order].T,s=counts[order]*unit_area,c=fc,ec='white',lw=.112,alpha=.95,zorder=2)
    p.box(x,top,cell_w,cell_h,'none',muted,.42,z=2)
    # One shared vertical scale per row. The ticks mark the unpadded AUC domain.
    if t==0 and g==0:
        for v in (0,100):
            yy=top+cell_h*(104-v)/108
            p.rule(x-.56,yy,x,yy,mid,.47)
            p.text(x-.9,yy,v,6.42,col=mid,ha='right')
    dx=np.sort(vals)
    sub=p.ax(x,y+13.91,cell_w,delta_h,group=('c.delta',g))
    sub.set(xlim=(-.5,39.5),ylim=(-80,60))
    sub.axhline(0,c=line,lw=.44)
    for series,tone in [(dx.clip(min=0),sky),(dx.clip(max=0),grey)]:
        sub.stairs(series,np.arange(41)-.5,baseline=0,fill=True,color=tone,lw=0)
    sub.step(np.arange(41)-.5,np.r_[dx,dx[-1]],where='post',color=mid,lw=.32)

def decoys(p):
    y=Yc
    header(p,2,L,y,R)
    p.text(82.32,y+4.72,'Recall AUC (0–100)',6.75,True)
    p.text(112.,y+4.72,'x  Facility only',6.68,False,mid)
    p.text(131.6,y+4.72,'y  scRIVE',6.68,False,sky)
    p.box(R-16.58,y+2.62,16.58,4.09,baseblue)
    p.text(R-.9,y+4.72,'Mean ΔAUC',6.69,True,ha='right')
    p.text(L,y+14.53,'Signal',6.43,True,ha='left')
    for s,ss in enumerate(['0.20','0.30','0.40']):
        p.text(6.94,y+25.06+17.32*s,ss,6.86,True)
    for g,dec in enumerate(['0% decoys','5% decoys','10% decoys']):
        x=12.02+50.07*g
        p.text(x+23.87,y+10.38,dec,7.51,True)
        p.rule(x,y+12.61,x+47.74,y+12.61,guide,.51)
        for t,lab in enumerate(['1 donor','2 donors','4 donors']):
            u=x+16.51*t
            p.text(u+cell_w/2,y+14.53,lab,6.51,True)
            for s in range(3):
                auc_cell(p,u,y+16.52+s*17.32,s,t,g)
        if g<2:p.rule(x+48.905,y+9.33,x+48.905,y+67.74,line,.49)
def waiting(p):
    y=Yd
    header(p,3,L,y,R)
    p.text(R,y+4.7,'Additional groups reviewed',6.76,True,ha='right')
    p.text(85.16,y+4.7,'Cumulative %',6.49,True)
    p.text(98.61,y+4.7,'Median',6.52,ha='left')
    p.dot(96.84,y+4.7,ink,3.22)
    p.rule(109.55,y+4.7,114.1,y+4.7,grey,2.42)
    p.text(115.37,y+4.7,'IQR',6.5,ha='left')
    p.text(L,y+10.63,'First rank',6.6,True,ha='left')
    cols=[grey,global_term,donor_term,sky]
    for j in range(4):
        x=17.15+j*36.31
        p.text(x+16.77,y+10.63,ml[j],7.15,True,[mid,'#307636','#86468E',navy][j])
        p.rule(x,y+12.67,x+33.87,y+12.67,line,.5)
        for r in range(4):
            m,k=j,r
            w=W[m][k];n=len(w);med=np.median(w);col=cols[m]
            if not j:
                p.text(9.01,y+16.05+6.78*r,bands[r],6.75,True)
            yy=y+13.27+6.78*r
            ax=p.ax(x,yy,24.48,5.93,group='wait')
            ax.set(xlim=(0,256),ylim=(-.35,1.04))
            xs=np.r_[0,w,256];ys=np.r_[0,np.arange(1,n+1)/n,1]
            ax.fill_between(xs,0,ys,step='post',color=wash(col,.17),lw=0)
            ax.fill_between(xs,ys,1,step='post',color=light,lw=0)
            ax.hlines(.5,0,256,lw=.41,color=line,ls=rule)
            ax.step(xs,ys,where='post',color=col,lw=.77)
            ax.vlines(med,0,.5,color=mid,lw=.47)
            ax.plot(med,.5,'o',ms=2.95,mfc=ink,mec='white',mew=.24)
            lo,q1,q3,hi=np.percentile(w,[0,25,75,100])
            ax.hlines(-.17,lo,hi,color=col,lw=.49)
            ax.hlines(-.17,q1,q3,color=col,lw=2.29)
            ax.plot(med,-.17,'o',ms=2.62,mfc='white',mec=ink,mew=.52)
            p.text(x+29.67,yy+1.46,f'{med:g}',6.71,True)
            p.text(x+29.67,yy+4.34,'n='+str(n),6.2,col=mid)
        for val in [0,128,256]:p.text(x+val/256*24.48,y+41.17,val,6.25,col=mid)
        if j<3:p.rule(x+35.1,y+9.34,x+35.1,y+41.88,line,.46)
def margin(p,ax,values,vertical):
    counts,edges=np.histogram(values,bins=np.arange(-60,61,6))
    assert counts.sum()==100 and counts.max()<=40
    col=[teal if x>=0 else ochre for x in edges[:-1]]
    if vertical:
        ax.set(ylim=(-60,60),xlim=(0,41))
        ax.barh(edges[:-1]+3,counts,height=5.5,color=col,lw=0)
        ax.axhline(0,c=mid,lw=.46)
    else:
        ax.set(xlim=(-60,60),ylim=(0,41))
        ax.bar(edges[:-1]+3,counts,width=5.5,color=col,lw=0)
        ax.axvline(0,c=mid,lw=.46)
def paired(p):
    y=Ye
    header(p,4,L,y,R)
    for x,col,lab in [(69.72,shared,'Both non-negative'),(97.52,ochre,'Both negative'),(120.32,grey,'Other pairs')]:
        keydot(p,x,y+4.68,col,lab,sz=3.68)
    keydot(p,140.44,y+4.68,sky,'Atlas mean',mark='D',sz=4.3)
    p.text(4.75,y+28.24,'Second donor (groups saved)',6.63,True,rotation=90,rotation_mode='anchor')
    p.text(83.66,y+45.94,'First donor (groups saved)',6.85,True)
    for j,ee in enumerate(E):
        x=12.82+j*50.54
        w=29.70;h=23.92
        p.text(x+17.37,y+10.59,'scRIVE vs '+ml[j],7.27,True)
        margin(p,p.ax(x,y+12.52,w,3.32,group='mx'),ee[:,0],False)
        margin(p,p.ax(x+w+.52,y+16.22,4.49,h,group='my'),ee[:,1],True)
        ax=p.ax(x,y+16.22,w,h,off=False,group='shifts')
        frame(ax,(-60,60),(-60,60),[-60,-30,0,30,60],[-60,-30,0,30,60],not j)
        ax.grid(False)
        ax.set_xticklabels(['−60','−30','0','30','60'])
        if not j:ax.set_yticklabels(['−60','−30','0','30','60'])
        if not j:ax.get_xticklabels()[0].set_horizontalalignment('left')
        ax.plot([-60,60],[-60,60],lw=.57,c=line,ls=rule)
        ax.axvline(0,lw=.52,c=line)
        ax.axhline(0,lw=.52,c=line)
        a1,b1=ee.T
        cc=np.where((a1>=0)&(b1>=0),shared,np.where((a1<0)&(b1<0),ochre,grey))
        ax.scatter(a1,b1,c=cc,s=6.76,lw=.20,ec='white',alpha=.84,zorder=3)
        ax.scatter(*ee.mean(0),marker='D',s=19.04,lw=.67,ec='white',c=sky,zorder=5)
        for k,val in enumerate(ee.T):
            xx=x+40.65;yy=y+18.78+k*12.56
            p.text(xx,yy,['First','Second'][k],6.23)
            p.text(xx,yy+3.91,f'{val.mean():+.2f}'.replace('-','−'),6.7,True,navy)
            l=xx-4.71
            for i,col in zip([sum(val<0),sum(val==0),sum(val>0)],[ochre,pale,teal]):
                if i:p.box(l,yy+6.01,9.42*i/100,1.34,col)
                l+=9.42*i/100
def render():
    check()
    p=Plate('A',71,H,'','')
    for obj in [*p.fig.texts,*p.fig.artists]:obj.remove()
    targets(p)
    both(p)
    start=len(p.fig.texts)
    decoys(p)
    labels=p.fig.texts[start:]
    waiting(p)
    paired(p)
    from printlayout import typeset    
    typeset(p.fig)
    for t in labels:
        if t.get_text().startswith(('+','−')): t.set_fontsize(8.85)
        elif t.get_text().endswith('decoys'): t.set_fontsize(8.7)
        elif t.get_fontsize()<8.35: t.set_fontsize(8.35)
    p.fig.canvas.draw()
    collect=lambda groups:[ids for ids in groups.values() if len(ids)>1]
    require_matplotlib_panel_alignment(p.fig,row_groups=collect(p.rows),column_groups=collect(p.cols),
                       json_out=work/'Figure6_alignment.json')
    p.fig.savefig(out/'Figure6.pdf',dpi=600,metadata={'CreationDate':None,'Title':'Figure 6 | Simulated rare-state coverage'})
    plt.close(p.fig)

if __name__=="__main__":render()
