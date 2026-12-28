"""Spacing and colour only. Based on GR_Figure5_review/draw.py, original V2 path."""
from primitives import *
heads=v.read(work/'claim_to_evidence_matrix.tsv').visible_panel_title_or_label.to_list()
from matplotlib.path import Path as MPath
from matplotlib.patches import PathPatch
plt.rcParams.update({'font.family':'Arial','font.size':7.1,'axes.labelsize':7.3,
                     'pdf.fonttype':42,'svg.fonttype':'none','ps.fonttype':42})
width_mm=163
H=210.0100467
Y=[0,46.25,102.65,161.60]
L,R=3.1,159.9
vindex=[0,1,2,3,7,8]
seq=[np.flatnonzero(ranks[:,k]<=175) for k in [0,1]]
vnames=['Venous-like EC','Tip EC','Venous EC','Capillary EC','Pericyte cS19','Pericyte cS15']
unit_names=['CRC','Muscle','Kidney','Heart F1','Heart F2','Heart F3','Heart F4']
newhits=stat[:,:,6]-stat[:,:,5]
assert [bn[j] for j in vindex]==vnames
pale0=colors['empty']
def header(p,j):
    y=Y[j]
    p.text(L,y+4.6,'ABCD'[j],11.02,True,ha='left')
    p.text(L+4.7,y+4.65,heads[j],9.42,True,ha='left')
    p.rule(L,y+7.82,R,y+7.82,line,.62)
    return y
def swatch(p,x,y,col,lab):
    p.dot(x,y,col,4.69,'s')
    p.text(x+2.02,y,lab,6.47,ha='left')
def overlap(p):
    header(p,0)
    for x,co,lab in [(98.44,colors['shared_state'],'Shared'),(113.25,sky,'scRIVE only'),(137.33,grey,'FacilityLocation only')]:
        swatch(p,x,4.7,co,lab)
    for j,(x,w) in enumerate(width_by(2)):
        a,b,c,d=ad[j];u=units[j];nh=stat[j,0,5]
        assert a==c and nh==a+b
        note=f'{nh}/{stat[j,0,0]} each'
        band(p,x,10.75,w,atlas[j]+[' (t-SNE)',' (UMAP)'][j],note+(f'     {b} shared' if not j else ''))
        for h in (0,1):
            X=x+25.56*h;W=23.94
            col=mcol[h]
            p.text(X+W/2,15.76,M[h],6.99,True,sky if not h else ink)
            ax=p.ax(X,17.41,W,19.99,group=('whole',u))
            layer=pts[u+'_a'+str(h)]
            maps(ax,u,layer,[bg,colors['shared_state'],col],[.235,.86,2.57])
            if j:continue
            # The locator box is the exact crop used for both methods, in native t-SNE space.
            xy=C[C.code.isin(codes[:4])][['x','y']].to_numpy()
            ctr=(xy.min(0)+xy.max(0))/2
            wh=np.array([23.81,9.95])
            half=wh*.5*max((np.ptp(xy,axis=0)+2.4)/wh)
            clip=np.array([ctr-half,ctr+half])
            ax.add_patch(Rectangle(clip[0],*2*half,fc='none',ec=ink,lw=.52,zorder=6))
            wh=wh*.936
            Z=x+w-11.905-wh[0]/2;t=17.66+10.23*h
            ax0=p.ax(Z,t,*wh,group='zoom')
            maps(ax0,u,layer,[bg,colors['shared_state'],col],[.7,2.09,6.41],clip)
            p.box(Z,t,*wh,'none',line,.48,4)
            p.rule(Z,t,Z,t+wh[1],col,1.55,z=5)
        X=x+w-23.81
        p.text(X+11.9,15.76,'Endothelial region' if not j else 'T-cell rank',6.65,True)
        if j:
            for i,s in enumerate(['CD4','CD8']):
                r=aa[1][aa[1].state.str.startswith(s+'-positive, alpha-beta')].iloc[0]
                ty=19.92+9.09*i
                p.text(X+.24,ty,s+'+',6.72,True,ha='left')
                p.text(X+23.7,ty,f'{int(r[M[0]])} / {int(r[M[1]])}',6.44,ha='right')
                p.rule(X+.63,ty+3.84,X+23.2,ty+3.84,line,.53)
                for h,m in enumerate(M[:2]):
                    p.dot(X+.63+22.57*(r[m]-1)/117,ty+3.84,mcol[h],4.86,'D' if h else 'o')
            p.text(X+.4,36.46,1,6.2,col=mid,ha='left')
            p.text(X+23.56,36.46,118,6.2,col=mid,ha='right')
        for h in range(2):
            yy=39.66+h*3.56
            p.text(x,yy,M[h],6.45,not h,sky if not h else ink,ha='left')
            step=(w-19.46)/35
            for k in range(int(a+b+c)):
                co=colors['shared_state'] if a<=k<a+b else mcol[h] if (not h and k<a) or (h and k>=a+b) else pale0
                p.box(x+19.46+k*step,yy-1.28,step-.20,2.56,co)
        if j:
            p.text(x+w,41.53,f'{b} shared states',6.92,True,teal,ha='right')

def ribbon(p,x0,y0,x1,y1,col,lw):
    dx=(x1-x0)*.47
    vv=[p.tr(x,y) for x,y in [(x0,y0),(x0+dx,y0),(x1-dx,y1),(x1,y1)]]
    p.fig.add_artist(PathPatch(MPath(vv,[1,4,4,4]),transform=p.fig.transFigure,
        fc='none',ec=wash(col,.79),lw=lw,capstyle='butt',zorder=1))
def steps(p,x,y,w,h,idx,axis=False):
    rx=ranks[idx];xx=np.sort(rx)
    ax=p.ax(x,y,w,h,group='queue-steps')
    ax.set(xlim=(-13,885),ylim=(-.64,6.54))
    ax.axvspan(1,175,fc=baseblue,ec='none')
    ax.axvline(175,color=grey,lw=.52,ls=rule)
    ax.plot([1,874],[0,0],lw=.45,c=line)
    ax.step(np.r_[1,xx,874],np.r_[0,np.arange(1,7),6],where='post',color=mid,lw=.8)
    for m in (0,1):
        ax.plot(rx[m],sum(rx<=rx[m]),marker='D' if m else 'o',ls='',ms=3.44,
                mec='white',mew=.22,mfc=mcol[m],zorder=5,clip_on=False)
    if axis:
        for v in [1,175,874]:
            p.text(x+(v+13)*w/898,y+h+1.92,v,6.22,v==175,navy if v==175 else mid)
def heat(p,x,y,w,h,j):
    for m,v in enumerate(ranks[j]):
        p.box(x+w*m/6+.125,y-h/2,w/6-.25,h,shared if v<=175 else pale0)
def letters(p,x,y,w):
    for m,txt in enumerate('SFDEKG'):
        p.text(x+w*(m+.5)/6,y,txt,6.48,True,sky if not m else ink)
def bkey(p,y):
    keydot(p,97.52,y+4.68,sky,'scRIVE',sz=4.21)
    keydot(p,113.28,y+4.68,grey,'FacilityLocation',mark='D',sz=4.05)
    swatch(p,139.49,y+4.68,shared,'Within 175 groups')
def pair_flow(p):
    y=header(p,1);bkey(p,y)
    for h,(x,w) in enumerate(width_by(2)):
        co=mcol[h]
        p.text(x, y+11.16, M[h]+', not '+M[1-h],7.04,True,co,ha='left')
        p.text(x+46.3,y+11.16,'Methods (0–6)',6.8,True)
        letters(p,x+60.05,y+11.16,16.01)
        p.rule(x,y+13.38,x+w,y+13.38,line,.47)
        for r,j in enumerate(seq[h]):
            yy=y+16.99+6.45*r
            ribbon(p,x+.18,y+33.115+(r-2.5)*1.77,x+9.32,yy,co,3.72)
            p.dot(x+10.07,yy,hue[j],4.39)
            lab=bn[j].replace('CD8+ CXCL13+ cycling','CD8+ CXCL13+\ncycling')
            p.text(x+12.06,yy,lab,6.59,ha='left')
            steps(p,x+34.50,yy-2.565,23.6,5.13,j,r==5)
            heat(p,x+60.05,yy,16.01,3.22,j)
        p.text(x+32.65,y+53.725,'Group rank',6.41,col=mid,ha='right')
    p.rule(81.5,y+9.88,81.5,y+54.02,line,.48)

def vascular(p):
    y=header(p,2)
    keydot(p,83.60,y+4.67,sky,'scRIVE')
    keydot(p,99.31,y+4.67,grey,'FacilityLocation',mark='D')
    p.text(122.38,y+4.67,'Detected',6.57,ha='left')
    for k in range(11):
        p.box(136.35+k*1.54,y+3.51,1.54,2.32,wash(shared,.058+.91*k/10))
    for z,xx in [('0',134.55),('100%',157.08)]:p.text(xx,y+4.67,z,6.26)
    x0=3.1
    w=15.4
    for k,lab in enumerate(['CRC','EC','Pericytes']):
        X=x0+17.12*k
        p.text(X+w/2,y+10.86,lab,6.61,True)
        res=context(p,X,y+12.82,w,11.31,k)
        if not k:ax=res
        else:
            lo,rad=res
            ax.add_patch(Rectangle(lo,*rad*2,fc='none',ec=ink,lw=.54,zorder=7))
            p.box(X,y+12.82,w,11.31,'none',line,.45,5)
    for k,gene in enumerate(genes):
        p.text(x0+12.42+5.67*k,y+34.39,gene,6.26,True,style='italic',rotation=75,rotation_mode='anchor',ha='left')
    for j in range(6):
        ym=y+37.27+j*3.63
        p.dot(x0+.72,ym,mcol[sig(j)],3.66,'D' if sig(j) else 'o')
        p.text(x0+2.35,ym,codes[j],6.42,ha='left')
        for k,g in enumerate(genes):
            f0=pos[j,k]/n[j]
            p.box(x0+10.48+5.67*k,ym-1.62,5.45,3.24,wash(shared,.058+.91*f0))
    for j in range(6):
        X=56.39+j%3*35.31
        co=mcol[sig(j)];top=y+10.86+24.38*(j//3)
        p.dot(X+.69,top,co,4.28,'D' if sig(j) else 'o')
        p.text(X+2.55,top,names[j] if j<4 else 'Pericyte',6.83,True,ha='left')
        p.text(X+32.77,top,codes[j],6.25,True,mid,ha='right')
        tiny(p,X+.15,top+3.44,18.8,n[j],N[j],co,.9)
        p.text(X+32.78,top+3.44,f'{n[j]}/{N[j]} early',6.21,ha='right')
        for k,gene in enumerate(['VWF',mark[j]]):
            T=top+5.15+k*8.28
            p.text(X+.12,T+2.28,gene,6.54,True,ha='left',style='italic')
            p.text(X+.12,T+5.77,f'{pos[j,genes.index(gene)]}/{n[j]}',6.42,True,co,ha='left')
            plane(p,j,k,X+10.58+1.39*(1-k),T,20.87,8.22,.17,False)

def gains(p,y,x,j,h,dx=3.04):
    for k in range(5):
        yes=k<newhits[j,h]
        p.dot(x+dx*k,y,mcol[h] if yes else 'white',4.5 if h==0 else 4.28,
              'D' if h else 'o','none' if yes else colors['open_edge'],.45)
def state_map(p,x,y,w,h,j):
    u=units[j]
    layer=pts[u+'_layer']
    ax=p.ax(x,y,w,h,group='new')
    maps(ax,u,layer,[bg,sky,teal,teal,teal],[.236,.8,3.62,3.62,3.62])
    assert set(np.unique(layer))==set(range(2+newhits[j,0]))
def pathcrc(p,x,y,w,h,mm):
    ax=p.ax(x,y,w,h,group='byrank')
    xx=np.arange(175,266)
    ax.set(xlim=(171.6,268.3),ylim=(28.68,34.4))
    for yy in (29,32,34):
        ax.hlines(yy,175,265,color=pale if yy!=29 else line,lw=.53)
        p.text(x-.8,y+h*(34.4-yy)/5.72,yy,6.35,ha='right',col=mid)
    for ii in (175,220,265):
        dx=x+(ii-171.6)*w/96.7
        p.text(dx,y+h+1.69,ii,6.36,col=mid)
        ax.vlines(ii,28.71,29,color=line,lw=.51)
    for m in mm:
        values=ds.loc[ds.method.eq(M[m]),'first_rank'].to_numpy()
        counts=(values[:,None]<=xx[None,:]).sum(0)
        assert tuple(counts[[0,-1]])==tuple(stat[0,m,5:7])
        ix=np.flatnonzero(np.diff(counts,prepend=counts[0])>0)
        assert list(xx[ix])==added[added.method==M[m]].first_rank.to_list()
        ax.step(xx,counts,where='post',lw=1.1 if len(mm)==1 else (1.35 if not m else 1.08),
                ls='-' if not m or len(mm)==1 else (0,(3.05,1.7)),c=mcol[m],zorder=3)
        size=np.full(len(ix),15.8 if not m else 13.8)
        if len(mm)>1:
            # Simultaneous first steps are not the same state. Both shapes must remain visible.
            assert xx[ix[0]]==205 and counts[ix[0]]==30
            size[0]=10.4 if m else 39
        ax.scatter(xx[ix],counts[ix],s=size,c=mcol[m],marker='D' if m else 'o',ec='white',lw=.39,zorder=5+m)
    return ax
def sensitivity(p):
    y=header(p,3)
    p.text(80.18,y+4.63,'Post hoc',6.85,True,mid)
    methodkey(p,y+4.68,97.52,113.28)
    keydot(p,136.50,y+4.68,teal,'New scRIVE targets')
    for j,lab in enumerate(unit_names):
        x=4.02+j*13.54
        p.text(x+5.8,y+10.97,lab,6.43,True)
        for m in [0,1]:gains(p,y+14.83+3.5*m,x+1.08,j,m,2.37)
    p.rule(3.1,y+20.87,97.08,y+20.87,line,.48)
    for k,j in enumerate([0,2,4,5]):
        x=3.54+k*24.01
        state_map(p,x,y+22.26,21.61,19.92,j)
        p.text(x+10.8,y+45.08,unit_names[j],6.86,True)
    p.rule(99,y+9.48,99,y+46.26,line,.49)
    p.text(131.52,y+10.97,'CRC states covered',7.23,True)
    for m in [0,1]:
        x=104.38+m*30.04
        p.text(x+12.18,y+15.52,M[m],6.71,True,mcol[m])
        pathcrc(p,x,y+18.59,24.35,20.62,[m])
    p.text(131.52,y+45.09,'Groups reviewed',6.68)
def render():
    tag='Figure5'
    p=OriginalPage('A',72,H,'','')
    for item in [*p.fig.texts,*p.fig.artists]:item.remove()
    np.testing.assert_allclose(p.fig.get_size_inches()*25.4,[163,H])
    overlap(p)
    pair_flow(p)
    vascular(p)
    sensitivity(p)
    from printlayout import typeset    
    typeset(p.fig)
    p.fig.canvas.draw()
    collect=lambda groups:[ids for ids in groups.values() if len(ids)>1]
    require_matplotlib_panel_alignment(p.fig,row_groups=collect(p.rows),column_groups=collect(p.cols),
        json_out=work/(tag+'_alignment.json'))
    p.fig.savefig(out/(tag+'.pdf'),dpi=600,metadata={'CreationDate':None,'Title':tag+' | State identity and review budget'})
    plt.close(p.fig)

if __name__=="__main__":render()
