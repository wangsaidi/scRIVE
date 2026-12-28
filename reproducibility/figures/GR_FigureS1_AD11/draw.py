"""Figure S1. Millimetres from the upper left; original oral atlas and frozen ranks."""
from source import check, out, work, heads
from plate_s1 import *
from matplotlib.colors import LinearSegmentedColormap
plt.rcParams.update({'font.family':'Arial','font.size':7.1,'axes.labelsize':7.3,'axes.linewidth':.55,
 'xtick.labelsize':6.7,'ytick.labelsize':6.7,'xtick.major.size':2.2,'ytick.major.size':2.2,
 'pdf.fonttype':42,'ps.fonttype':42,'svg.fonttype':'none','axes.unicode_minus':False,
 'figure.dpi':115,'path.simplify':False,'figure.facecolor':'white','savefig.facecolor':'white'})
width_mm=163
H=222.0100467
Yc,Yd=65.27,164.36
BX=81.5
codes='SFDEKG'
no='#8D501C'
ramps=['#395E7B','#186B62']
rank_ink=[blue_text]+[grey]*5

def header(p,j,x,y,r):
    p.text(x,y+4.6,'ABCD'[j],11.02,True,ha='left')
    p.text(x+4.7,y+4.65,heads[j],9.42,True,ha='left')
    p.rule(x,y+7.82,r,y+7.82,guide,.62)

def atlas(p):
    header(p,0,L,0,BX-4.4)
    small(p,BX-4.4,4.7,'32,000 cells',mid,ha='right',fs=6.66)
    span=35.475
    for z in range(2):
        xx=L+z*38.525
        mask=mapq==1-z
        small(p,xx+span/2,10.47,['Qualifying groups','Nonqualifying groups'][z],ink,True,fs=7.14)
        small(p,xx+span/2,13.51,f'{mask.sum():,} target cells',mid,fs=6.56)
        w=31.97
        ax=xx+(span-w)/2
        submap(p,ax,15.03,w,mask,loc=True,group='atlas')
        if not z:compass(p,ax+1.88,41.55)
        for j in range(3):
            sx=xx+.2+j*12.25
            small(p,sx+5.275,47.98,['Mast','DC','Mel'][j],text_colors[j],True,fs=6.58)
            submap(p,sx,50.03,10.55,mask,j,group='target'+str(z))
            small(p,sx+5.275,62.86,int(sum(mask&(cat==j))),ink,True,fs=6.54)

def tile(i,f,j):
    if not den[i,f]:return light,'–',mid
    if not avail[i,f]:return wash(O,.118),'0' if j else '×',no
    val=pct[i,f] if j else ng[i,f]
    fill=wash(ramps[j],.06+.94*val/[8,100][j])
    rgb=np.array(fill)
    luminance=np.dot(np.where(rgb<=.04045,rgb/12.92,((rgb+.055)/1.055)**2.4),[.2126,.7152,.0722])
    return fill,str(round(val)),'white' if luminance<.18 else '#000000'

def eligibility(p):
    x=BX
    header(p,1,x,0,R)
    small(p,x+.87,10.88,'×',no,True,fs=8)
    small(p,x+2.92,10.88,'No qualifying group',ink,ha='left',fs=6.46)
    small(p,x+29.62,10.88,'–',mid,True,fs=8)
    small(p,x+31.69,10.88,'Not eligible',ink,ha='left',fs=6.46)
    small(p,R,10.88,f'{avail.sum()}/{den.sum()} with a group',mid,True,'right',6.57)
    start=x+29.18
    cw=(R-start-7.65-1.12)/8
    midx=start+4*cw+.56+7.65/2
    small(p,x,17.12,'Cell type',ink,True,'left',6.75)
    small(p,midx,17.12,'Folds',ink,True,fs=6.5)
    for j,x0 in enumerate([start,R-4*cw]):
        small(p,x0+2*cw,14.28,['Groups','Cells (%)'][j],ink,True,fs=6.76)
        # Keys show independent ranges. Zero in an eligible fold is not an absent observation.
        scale0=p.ax(x0+3.05,16.44,4*cw-8.06,1.18,group='scale')
        ramp=LinearSegmentedColormap.from_list('availability'+str(j),[wash(ramps[j],.06),ramps[j]])
        scale0.imshow(np.linspace(0,1,256)[None,:],cmap=ramp,aspect='auto',interpolation='nearest')
        small(p,x0+1.11,17.07,'0',mid,fs=6.22)
        small(p,x0+4*cw-2.29,17.07,['8','100'][j],mid,fs=6.22)
        for f in range(4):small(p,x0+(f+.5)*cw,20.07,S[f],mid,True,fs=6.27)
    for i in range(13):
        yy=23.24+i*3.22
        if i<3:p.box(x,yy-1.55,start-x-.29,2.91,wash(colors[i],.070))
        small(p,x+.10,yy,names[i],text_colors[i] if i<3 else ink,i<3,'left',6.37)
        small(p,midx,yy,f'{avail[i].sum()}/{den[i].sum()}',mid,True,fs=6.4)
        for f in range(4):
            for j,x0 in enumerate([start,R-4*cw]):
                cx=x0+(f+.5)*cw
                fill,txt,co=tile(i,f,j)
                p.box(cx-cw/2+.094,yy-1.55,cw-.188,2.91,fill)
                small(p,cx,yy,txt,co,co=='white' or not avail[i,f],fs=6.33 if den[i,f] else 6.85)

def slabs(k,gap,start=32.67,end=159.9):
    w=(end-start-(k-1)*gap)/k
    return [(start+j*(w+gap),w) for j in range(k)]
def ranks(p,y):
    header(p,2,L,y,R)
    small(p,83.0,y+4.65,'Within 20% budget',ink,True,'left',6.55)
    key(p,107.87,y+4.65,blue_text,'scRIVE')
    key(p,121.16,y+4.65,grey,'Other queues')
    p.box(149.63,y+3.46,2.2,2.25,wash(grey,.12))
    small(p,152.84,y+4.65,'Later',ha='left',fs=6.54)
    dy=y
    small(p,L,dy+10.56,'Fold (n)    Budget / total',ink,True,'left',6.61)
    small(p,L,dy+14.88,'First rank',mid,ha='left',fs=6.42)
    for f,(x,w) in enumerate(slabs(4,2.26,start=32.26)):
        small(p,x,dy+10.56,S[f]+'  ('+str(int(den[:,f].sum()))+')',ink,True,'left',7.1)
        small(p,x+w,dy+10.56,f'{K[f]} / {N[f]}',mid,True,'right',6.68)
        p.rule(x,dy+12.56,x+w,dy+12.56,line,.49)
        cw=w/6
        for j,code in enumerate(codes):small(p,x+cw*(j+.5),dy+14.88,code,blue_text if not j else ink,True,fs=6.65)
        labels_by_method=[[] for _ in codes]
        for i in range(11):
            yy=dy+17.92+i*3.27
            if not f:small(p,L,yy,names[i],text_colors[i] if i<3 else ink,i<3,'left',6.47)
            if not avail[i,f]:
                p.box(x+.085,yy-1.585,w-.17,3.08,light if not den[i,f] else wash(O,.107))
                small(p,x+w/2,yy,'\u00d7' if den[i,f] else '\u2013',no if den[i,f] else mid,True,fs=6.78)
                continue
            for j in range(6):
                cx=x+cw*(j+.5)
                co=rank_ink[j]
                ok=hit[i,f,j]
                p.box(cx-cw/2+.083,yy-1.585,cw-.166,3.08,co if ok else wash(co,.10))
                labels_by_method[j].append((cx,yy,int(RANK[i,f,j]),'white' if ok else ink,ok))
        # Each method is a separate column, also when text is extracted from the PDF.
        for col in labels_by_method:
            for cell in col:small(p,*cell,fs=6.22)
        p.rule(x,dy+53.07,x+w,dy+53.07,line,.43)
        if f==0:small(p,L,dy+55.18,'Within budget (n)',ink,True,'left',6.75)
        for j in range(6):
            small(p,x+cw*(j+.5),dy+55.18,str(int(hit[:,f,j].sum())),blue_text if not j else mid,True,fs=6.21)
    ry=y+5.40
    small(p,L,ry+53.8,'Queue position (%)',ink,True,'left',6.95)
    for j,(x,w) in enumerate(slabs(6,4.74,start=32.88,end=158.0)):
        col=mc[j]
        small(p,x+w/2,ry+53.8,m[j],blue_text if not j else ink,True,fs=6.32)
        top=ry+55.97; bot=top+33.88
        p.box(x,top,w*.2,bot-top,baseblue)
        p.rule(x+w*.2,top,x+w*.2,bot,'#789DB9',.59,rule)
        for i in range(11):
            yy=top+1.54+i*3.08
            if not j:small(p,L,yy,names[i],text_colors[i] if i<3 else ink,i<3,'left',6.39)
            start,end=np.nanmin(PCT[i,:,j]),np.nanmax(PCT[i,:,j])
            p.rule(x,yy,x+w,yy,'#E4EAEE',.31)
            p.rule(x+w*start/100,yy,x+w*end/100,yy,muted,1.23)
            p.dot(x+w*avg[i,j]/100,yy,col,3.36,'D' if avail[i].sum()>1 else 'o')
        scale(p,x,bot,w,[0,50,100])

def local(p,y):
    header(p,3,L,y,R)
    for i,name in enumerate(['Qualifying groups','Other groups']):
        x=75.1+i*30.66
        for j,hue in enumerate(colors):p.dot(x+2*j,y+4.58,hue if not i else wash(hue,.28),4.3,'s')
        small(p,x+6.08,y+4.65,name,ha='left',fs=6.49)
    small(p,R,y+4.65,'Cells per 0.5 \u00d7 0.5 bin',mid,ha='right',fs=6.52)
    for j,(x,w) in enumerate(width_by(3)):
        co=colors[j]
        small(p,x,y+10.55,names[j],text_colors[j],True,'left',7.42)
        n1=nq[j].sum();n0=nt[j].sum()
        small(p,x+w,y+10.55,f'{n1}/{n0}    {100*n1/n0:.1f}%',ink,True,'right',6.82)
        p.rule(x,y+12.48,x+w,y+12.48,line,.45)
        side(p,x+.59,y+13.67,10.47,j)
        heat(p,x+.63,y+25.46,10.39,j,-1,0,group='overhead')
        terrace(p,x+14.64,y+13.00,34.20,j,2)
        for f in range(4):
            ww=9.56
            xx=x+(w-ww)*f/3
            small(p,xx+ww/2,y+38.50,S[f],mid,True,fs=6.44)
            if not den[j,f]:
                small(p,xx+ww/2,y+45.40,'\u2013',mid,True,fs=8.1)
                continue
            submap(p,xx,y+40.62,ww,(mapq==1)&(fno==f),j,group='fold'+str(f))
            small(p,xx+ww/2,y+52.51,f'{nq[j,f]}/{nt[j,f]}',ink,True,fs=6.4)
            p.box(xx,y+54.61,ww,.78,wash(co,.21))
            p.box(xx,y+54.61,ww*nq[j,f]/nt[j,f],.78,co)
def render():
    check()
    p=Plate('A',66,H,'','')
    for obj in [*p.fig.texts,*p.fig.artists]:obj.remove()
    assert np.isclose(p.fig.get_figwidth()*25.4,width_mm)
    atlas(p)
    eligibility(p)
    ranks(p,Yc)
    local(p,Yd)
    from printlayout import typeset    
    typeset(p.fig)
    p.fig.canvas.draw()
    collect=lambda groups:[ids for ids in groups.values() if len(ids)>1]
    tag='FigureS1'
    require_matplotlib_panel_alignment(p.fig,row_groups=collect(p.rows),column_groups=collect(p.cols),
                   json_out=work/(tag+'_alignment.json'))
    p.fig.savefig(out/(tag+'.pdf'),dpi=600,metadata={'CreationDate':None,'Title':'Figure S1 | Qualifying groups and review order in the oral atlas'})
    plt.close(p.fig)

if __name__=="__main__":render()
