"""Integrated A08, B12 with B01 composition, C02. All coordinates in mm."""
from prepare import *
import markers
width_mm=163
height_mm=168.01538
plt.rcParams.update({'font.family':'Arial','pdf.fonttype':42,'svg.fonttype':'none',
                     'svg.hashsalt':'Fig2-review','xtick.direction':'in','ytick.direction':'in'})
major='#B9C3C8'
guide='#B8C5CD'
mx=[28.1,81.5,134.9]
def header(p,idx,y):
    p.text(3.13,y,'ABC'[idx],10,True,ha='left')
    p.text(7.84,y,heads[idx],9.45,True,ha='left')
    p.rule(3.13,y+3.37,159.87,y+3.37,major,.55)
def maps(p):
    header(p,0,4.77)
    p.key(104.8,4.77,'Other selected',other)
    p.key(134.3,4.77,'Background',pale)
    for j,x in enumerate(mx):
        p.text(x,11.38,atlas.tot[j],8.65,True,blue if j==1 else ink)
        atlas.amap(p,x-21.1,13.6,27.5,25.1,j,boxes=(3,1))
        for m,t in enumerate([3,1]):atlas.amap(p,x+8.6,13.6+m*13.13,12.05,12.05,j,atlas.focus[t])
        p.rule(x-24.65,39.97,x+24.65,39.97,pale,.47)
        p.dot(x-23.35,42.83,colors[j],4.95)
        p.text(x-20.9,42.83,names[j],8.35,True,ha='left')
        p.text(x+23.8,42.83,f'{atlas.N[0,j]} cells',col=mid,ha='right')
        for row in (1,2):
            yy=42.83+4.05*row;start=x-1.65
            p.text(x-24.25,yy,methods[row-1],8.1,row==1,blue if row==1 else ink,'left')
            p.rule(start,yy,start+16.8,yy,pale,2.9)
            p.rule(start,yy,start+16.8*atlas.N[row,j]/atlas.N[0,j],yy,colors[j],2.9)
            p.text(x+23.8,yy,atlas.N[row,j],8.2,True,ha='right')
    p.text(88.35,4.77,'UMAP',col=mid,ha='right')
    p.rule(94.0,6.50,94.0,4.55,mid,.65)
    p.rule(94.0,6.50,97.50,6.50,mid,.65)
    p.text(94.0,2.91,'2',col=mid)
    p.text(99.1,6.14,'1',col=mid)
def ranks(p):
    header(p,1,56.45)
    p.box(79.6,55.06,3.65,2.78,'#E2EDF6',guide,.4)
    p.text(84.45,56.45,'20% budget',ha='left')
    p.key(106,56.45,'First within budget',blue,'D',blue,3.75)
    p.key(135.55,56.45,'First after budget','white','D',mid,3.75)
    p.text(27.1,66.25,'Fold',ha='right',col=mid)
    p.text(27.1,71.38,'Target cells (%)',ha='right',bold=True)
    for j,label in enumerate(methods):
        p.text(27.1,78.1+5.16*j,label,8.15,not j,blue if j==0 else ink,'right')
    for t,fs in enumerate(blocks):
        xx=29.45+44.2*t
        span=41.8
        p.text(xx+span/2,62.35,names[t],8.65,True)
        p.rule(xx,64.34,xx+span,64.34,colors[t],.86)
        sw=span/len(fs)
        for f,(u,grp) in enumerate(fs):
            x=xx+sw*f+.58; w=sw-1.16
            p.text(x+w/2,66.54,u[-2:],col=mid)
            # Bar order is stable within each fold. Its x positions are categorical,
            # whereas x on the six step curves is the normalized review rank.
            cell=min(2.9,w/len(grp))
            left=x+(w-cell*len(grp))/2
            for ii,v in enumerate(grp.target_percent):
                h=5.12*v/100
                p.box(left+(ii+.105)*cell,73.96-h,.79*cell,h,colors[t])
            p.rule(x,73.96,x+w,73.96,guide,.45)
            for j,m in enumerate(methods):
                y=78.1+j*5.16; h=3.67
                l=y+h/2
                p.box(x,l-h-.17,w*k[u]/n[u],h+.34,'#E2EDF6')
                p.rule(x,l,x+w,l,guide,.43)
                vals=np.sort(grp[m].to_numpy())
                col=blue if j==0 else '#4D5B64'
                coords=x+w*vals/n[u]
                # Start at zero; the diamond lies at the top of the first jump.
                xs=np.r_[x,np.repeat(coords,2),x+w]
                ys=l-h*np.repeat(np.arange(len(vals)+1)/len(vals),2)
                p.fig.add_artist(Line2D(xs/width_mm,1-ys/height_mm,
                    transform=p.fig.transFigure,lw=.86 if j==0 else .7,
                    color=col,zorder=2,solid_joinstyle='miter',solid_capstyle='butt'))
                inside=vals[0]<=k[u]
                p.dot(coords[0],l-h/len(vals),blue if inside else 'white',3.42,'D',blue if inside else mid,.62)
    p.text(94.55,108.63,'Queue position (0–100% within each fold)',col=mid)
def genes_panel(p):
    header(p,2,113.1)
    for i,col in enumerate(colors):p.dot(88.25+2.1*i,113.1,col,4.55)
    p.text(94.55,113.1,'Target',ha='left')
    p.key(106.55,113.1,'Langerhans','white','^',mid,4.55)
    p.key(127.8,113.1,'Other','white','o',mid,4.55)
    p.key(141.3,113.1,'<2 markers','#AAB7BE')
    for t,x in enumerate(mx):
        v=markers.pop[t]
        join=x+[1.55,4.15,4.95][t]
        p.text(join-1.05,119.45,names[t],8.65,True,ha='right')
        p.text(join+1.05,119.45,markers.pos(v),8.2,col=mid,ha='left')
        x0=x-15.52; y0=125.75; w=34.3; h=16.35
        ax=p.ax(x0,y0,w,h,False)
        markers.dots(ax,v,t,5.75,True)
        ax.set_xticks([0,2,4,6]);ax.set_yticks([0,2,4,6])
        ax.tick_params(length=1.32,width=.5,direction='in',pad=1.35)
        ax.set_xlabel(genes[t][0],fontstyle='italic',labelpad=1.88,color=ink)
        ax.set_ylabel(genes[t][1],fontstyle='italic',labelpad=.35,color=ink)
        for vertical,arr in enumerate(markers.coords(v,t)):
            if vertical:axh=p.ax(x0+w+.7,y0,4.12,h)
            else:axh=p.ax(x0,y0-4.16,w,3.65)
            markers.hist(axh,arr,colors[t],vertical,'split')
        for f,(u,z) in enumerate(v.groupby('unit_id')):
            cx=x+(f-1.5)*12.25
            p.text(cx,151.75,u[-2:],8.1,True)
            ax=p.ax(cx-4.95,153.91,9.9,7.93,False,group=('fold',t))
            markers.dots(ax,z,t,3.05,True)
            ax.set_xticks([0,3,6]);ax.set_yticks([0,3,6])
            ax.tick_params(length=1.15,labelleft=False,labelbottom=False,direction='in',width=.48)
            p.text(cx,164.67,markers.pos(z))
def make():
    p=Board('A',8,height_mm,heads[0])
    for item in list(p.fig.texts)+list(p.fig.artists):item.remove()
    maps(p);ranks(p);genes_panel(p)
    from printlayout import typeset    
    typeset(p.fig)
    p.fig.canvas.draw()
    groups=lambda d:[v for v in d.values() if len(v)>1]
    require_matplotlib_panel_alignment(p.fig,row_groups=groups(p.rows),column_groups=groups(p.cols),
                                       json_out=checks/'layout.json')
    p.fig.savefig(work/'Figure2.pdf',dpi=600,metadata={'Title':'Figure 2. Review order in the oral atlas','CreationDate':None})
    plt.close(p.fig)

if __name__=="__main__":make()
