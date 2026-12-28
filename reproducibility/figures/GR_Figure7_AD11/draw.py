"""Figure 7, original graphic forms. See GR_Figure7_review/draw.py for the archived layout."""
from source import check, out, work, heads
from plate7 import *
plt.rcParams.update({'font.family':'Arial','font.size':7.1,'axes.labelsize':7.3,'axes.linewidth':.55,
 'xtick.labelsize':6.7,'ytick.labelsize':6.7,'xtick.major.size':2.2,'ytick.major.size':2.2,
 'pdf.fonttype':42,'ps.fonttype':42,'svg.fonttype':'none','axes.unicode_minus':False,
 'figure.dpi':115,'path.simplify':False,'figure.facecolor':'white','savefig.facecolor':'white'})
width_mm=163
H=220.5100467
Yb,Yc,Yd=57.0,114.5,165.2
after=terms.sum(1)
diff=terms[0]-terms[1]
def header(p,j,x,y,r):
    p.text(x,y+4.6,'ABCDE'[j],11.02,True,ha='left')
    p.text(x+4.7,y+4.65,heads[j],9.42,True,ha='left')
    p.rule(x,y+7.82,r,y+7.82,guide,.62)

def mark(p,x,y,col,lab,shape='o',ec='none',sz=4.1):
    p.dot(x,y,col,sz,shape,ec)
    p.text(x+1.93,y,lab,6.53,ha='left')
def grad(p,x,y,w,cmap,vals,names,log=False,h=1.75):
    ax=p.ax(x,y,w,h,group='scale')
    ax.imshow(np.linspace(0,1,256).reshape(1,-1),cmap=cmap,aspect='auto')
    for r,txt in zip(vals,names):
        z=np.log1p(r)/np.log1p(vals[-1]) if log else r/vals[-1]
        p.text(x+w*z,y+3.26,txt,6.22,col=mid)
def selection(p):
    header(p,0,L,0,R)
    p.text(79.99,4.7,'Global gain by class (mOU)',6.43,True,mid)
    for j,x in enumerate([101.9,123.8,144.9]):mark(p,x,4.65,terms_c[j],tnames[j],'s',sz=4.64)
    y=13.87;h=32.92
    # Row identity is shared by post-selection rank, class gains and the bar stack.
    x,u,w=3.1,47.5,105.2
    p.text(x,10.83,'Initial rank',7,True,ha='left')
    p.text(x+40,10.83,'After E07',7,True,ha='right')
    p.box(x+33.5,y,6.5,h,light)
    for i,name in enumerate(prior):
        yy=y+h*(i+.5)/12
        co=sky if name=='E11' else gold if name=='E04' else muted
        p.text(x+.12,yy,name,6.37,name in ids[:2],ha='left')
        if name=='E07':
            p.dot(x+7.06,yy,sky,4.18)
            continue
        r=ids.index(name)
        yy1=y+h*(r+.5)/11
        p.text(x+39.58,yy1,name,6.37,r<2,ha='right')
        p.rule(x+7.06,yy,x+32.66,yy1,co,1.24 if r<2 else .42,z=4 if r<2 else 2)
    for j in range(6):p.text(u+6.05+(j+.5)*45.7/6,10.83,'P'+str(j+1),6.58,True)
    cw=45.7/6
    for i,name in enumerate(ids):
        yy=y+(i+.5)*h/11
        p.text(u,yy,name,6.37,i<2,ha='left')
        for j,val in enumerate(classes[i]):
            xx=u+6.05+j*cw
            p.box(xx,yy-h/22-.092,cw-.13,h/11-.08,classmap(val/24))
            if val:p.text(xx+cw*.5,yy,num(val,1),6.24,i<2,'white' if val>=20 else ink)
    p.text(w,10.83,'Gain after E07 (mOU)',6.89,True,ha='left')
    p.text(w+54.69,10.83,'Total',6.6,True,ha='right')
    bx=w+6.51;bw=38.99
    for z in [0,10,20,30,40]:
        xx=bx+z*bw/40
        p.rule(xx,y-.12,xx,y+h,line if not z else pale,.45)
    for i,name in enumerate(ids):
        yy=y+(i+.5)*h/11
        p.text(w,yy,name,6.37,i<2,ha='left')
        xx=bx
        for j,val in enumerate(terms[i]):
            dx=val*bw/40
            p.box(xx,yy-.79,dx,1.58,terms_c[j],z=3);xx+=dx
        p.text(w+54.69,yy,num(after[i]),6.36,i<2,ha='right')
    # A compact step plot decomposes the contrast without adding a fourth rank list.
    p.rule(L,47.75,R,47.75,line,.46)
    path=np.r_[after[1],after[1]+np.cumsum(diff)]
    p.text(L,52.83,'Gain (mOU)',6.43,True,ha='left')
    for z in [30,40]:
        p.text(21.65,54.99-(z-30)*.432,str(z),6.22,col=mid,ha='right')
        p.rule(22.63,54.99-(z-30)*.432,23.91,54.99-(z-30)*.432,grey,.54)
    p.rule(23.91,50.67,23.91,54.99,grey,.54)
    for j,xx in enumerate([25.84,53.53,81.22,108.91,136.6]):
        c=[gold,*terms_c,sky][j];z0=30 if j in (0,4) else path[j-1];z=path[min(3,j)]
        y0=54.99-(z0-30)*.432;y1=54.99-(z-30)*.432
        p.rule(xx,y0,xx,y1,c,9.2,z=4)
        if j<4:p.rule(xx+1.62,y1,xx+26.07,y1,grey,.53,rule)
        tx=(['E04']+tnames+['E11'])[j]+'  '+num(z if j in (0,4) else z-z0,2,0<j<4)
        p.text(xx+3.07,49.63 if j in (0,1,3,4) else 54.32,tx,6.5,True,ha='left')


def budgets(p):
    y=Yb
    header(p,1,L,y,R)
    p.text(73.62,y+4.65,'Relative loss (%)',6.46,True,mid)
    mark(p,95.05,y+4.65,'white','Instance 01',ec=ink,sz=4.64)
    for j in range(3):
        mark(p,115.7+16.65*j,y+4.65,kc[j],num(loss[1,j])+'%',km[j])
    for j,(x,w) in enumerate(width_by(3)):
        p.box(x,y+9.04,w,4.48,wash(kc[j],.055))
        mark(p,x+1.94,y+11.28,kc[j],bms[j],km[j],sz=4.6)
        p.text(x+w*.505,y+11.28,'Mean  '+num(loss[:,j].mean())+'%',6.48,True)
        p.text(x+w-1.3,y+11.28,str(exact[:,j].sum())+'/50 exact',6.33,ha='right')
    def panel(x,z,w,h,xl,yl,xt,yt,role,xtitle,ytitle):
        ax=axis3(p,x,z,w,h,xl,yl,xt,yt,role)
        xtext(p,x+w/2,z+h+5.32,xtitle)
        p.text(x-(8.02 if role=='scores' else 5.62),z+h/2,ytitle,6.3,rotation=90,rotation_mode='anchor')
        return ax
    z=y+15.50;h=13.42
    geom=[(12.16+38.34*j,28.84) for j in range(3)]+[(127.18,31.84)]
    for kind,(x,w) in enumerate(geom):
        if kind<2:
            ax=panel(x,z,w,h,olims,olims if not kind else limits,ot,ot if not kind else ticks,
                     'scores' if not kind else 'loss','Optimal score (OU)','scRIVE (OU)' if not kind else 'Loss (%)')
            if not kind:ax.plot(olims,olims,c=grey,ls=rule,lw=.68)
            for i in range(3):
                a=opt[:,i];b0=(greedy if kind==0 else loss)[:,i]
                ax.scatter(a,b0,c=kc[i],marker=km[i],s=3.98,lw=.12,ec='white',alpha=.79)
                ax.scatter(a[1],b0[1],s=23.1,fc='none',ec=ink,lw=.58,zorder=5)
        if kind>=2:
            ax=panel(x,z,w,h,(.49,3.51) if kind==2 else (.81,3.19),limits,[1,2,3],ticks,'loss',
                     'Group budget' if kind==2 else 'Paired budgets','Loss (%)')
            ax.set_xticklabels(['2','4','6'])
            if kind==2:
                for i in range(3):rain(ax,i,0)
            else:
                for row in loss:ax.plot([1,2,3],row,c=muted,lw=.36,alpha=.55)
                ax.plot([1,2,3],loss[1],c=navy,lw=1.07,zorder=5)
                for i in range(3):ax.plot(i+1,loss[1,i],marker=km[i],ms=3.94,mfc=kc[i],mec=ink,mew=.57,zorder=6)
    z=y+37.49;h=13.46
    for j,(a,b1) in enumerate([(0,1),(0,2),(1,2)]):
        x,w=geom[j]
        ax=panel(x,z,w,h,limits,limits,ticks,ticks,'pairs','Loss at k = '+str(2*a+2)+' (%)','Loss at k = '+str(2*b1+2)+' (%)')
        pts,n=np.unique(np.round(loss[:,[a,b1]],10),axis=0,return_counts=True)
        ax.plot(limits,limits,color=grey,lw=.59,ls=rule)
        ax.scatter(*pts.T,c=sky,s=4.20*n,alpha=.83,ec='white',lw=.13,clip_on=False)
        ax.scatter(loss[1,a],loss[1,b1],s=27.68,ec=ink,fc='none',lw=.61,clip_on=False)
    # One column per instance for both the maximum and its three constituent losses.
    x=128.18;w=30.84
    ax=axis3(p,x,z,w,4.05,(0,51),(0,3.48),[],[0,3],'max')
    p.text(x-5.65,z+.34,'Max (%)',6.21,rotation=90,rotation_mode='anchor')
    ax.vlines(ix,0,worst[by_worst],colors=navy,lw=.6)
    ax.scatter(ix,worst[by_worst],s=1.81,c=sky,ec='none')
    ax.scatter(50,worst[1],s=24.81,ec=ink,fc='none',lw=.52,clip_on=False)
    hh=2.66
    for j in range(3):
        yy=z+5.72+j*hh
        p.text(x-1.18,yy+hh*.47,bms[j],6.2,True,klabel[j],ha='right')
        for i,val in enumerate(loss[by_worst,j]):
            p.box(x+w*(i+.5)/51,yy,w/51,hh-.16,wash(kc[j],.056+.94*val/3.2))
    p.box(x+49.5*w/51,z+5.68,w/51,hh*3.0,'none',ink,.48,5)
    for i in [1,25,50]:p.text(x+i*w/51,z+h+2.01,i,6.27,col=mid)
    xtext(p,x+w/2,z+h+5.19,'Rank by worst scRIVE loss')


levels=[0,.5,1,1.5,2,3,5]
stripcolors=[sky,gold,grey]
shade='#D6EAE6'
def outcome(p,x,y,s):
    if s==0:p.dot(x,y,'white',2.48)
    if s==2:p.rule(x-.48,y,x+.48,y,'white',.94,z=5)

def chains(p):
    y=Yc
    header(p,2,L,y,R)
    mark(p,63.43,y+4.65,sky,'scRIVE')
    mark(p,76.64,y+4.65,gold,'Best offline chain','D')
    p.rule(98.70,y+4.65,102.1,y+4.65,shared,1.03)
    p.text(103.10,y+4.65,'All-chain median',6.36,ha='left')
    p.box(123.20,y+3.7,3.52,1.93,shade)
    p.text(127.56,y+4.65,'All-chain IQR',6.36,ha='left')
    mark(p,145.28,y+4.65,'white','Instance 01',ec=ink,sz=4.64)
    left=right=0
    x=11.71+left;z=y+10.23;w=36.51;h=13.54
    ax=axis3(p,x,z,w,h,(-.07,3.36),(-4,105),[0,1,2,3],[0,50,100],'steps')
    ax.axvline(1,lw=.83,c=mid,ls=rule)
    for vals,col,mm in [(lo,gold,'D'),(hi,sky,'o')]:
        a1,n=np.unique(np.round(vals,10),return_counts=True)
        ax.step(np.r_[-.07,a1,3.35],np.r_[0,2*n.cumsum(),100],where='post',lw=.98,c=col)
        ax.plot(1,100*np.mean(vals<=1),mm,ms=4.21,mfc=col,mec='white',mew=.47)
    xtext(p,x+w*.5,z+h+5.08,'Permitted loss (%)')
    p.text(L+left+.37,z+h/2,'Instances (%)',6.38,rotation=90,rotation_mode='anchor')
    for i,(name,n) in enumerate(zip(['scRIVE within 1%','Attainable but missed','No chain within 1%'],np.bincount(flag))):
        yy=y+32.92+3.33*i
        mark(p,L+left+1.06,yy,stripcolors[i],name,'s',sz=5.38)
        outcome(p,L+left+1.06,yy,i)
        p.text(x+w,yy,f'{n}/50',6.49,True,ha='right')
    p.text(L+left,y+43.51,'Chains',6.27,True,ha='left')
    grad(p,L+left+10.6,y+42.03,33.66,qmap,[0,10,100,1000,10000,83160],['0','10','100','1k','10k','83k'],True,1.39)
    x=60.32+right;w=98.5
    ax=axis3(p,x,z,w,h,(.5,50.5),(-.79,10.45),[],[0,5,10],'nested')
    p.text(x-7.12,z+h/2,'Worst loss (%)',6.36,rotation=90,rotation_mode='anchor')
    a,b,c=[qt[col].values[order] for col in (.25,.5,.75)]
    ax.fill_between(ix,a,c,color=shade,lw=0)
    ax.plot(ix,b,c=shared,lw=.77)
    ax.scatter(ix,lo,marker='D',s=13.4,c=gold,lw=0,zorder=4,clip_on=False)
    ax.scatter(ix,hi,s=7.41,c=sky,lw=.27,ec='white',zorder=5)
    # The circled instance is selected by maximum scRIVE loss, not by the offline rank.
    ax.scatter(example,hi[example-1],s=25.25,fc='none',ec=ink,lw=.6,zorder=6)
    for i,s in enumerate(flag):
        p.box(x+i*w/50+.07,y+24.98,w/50-.14,2.04,stripcolors[s])
        outcome(p,x+(i+.5)*w/50,y+26.00,s)
    p.text(x-1.32,y+26.05,'1%',6.25,True,ha='right')
    z=y+27.58;hh=2.83
    counts=tab[levels].values[order].T
    for i,level in enumerate(levels):
        p.text(x-1.32,z+(i+.5)*hh,f'{level:g}',6.23,i==2,ha='right')
        for k,n in enumerate(counts[i]):
            p.box(x+w*k/50,z+i*hh,w/50+.013,hh+.013,qmap(np.log1p(n)/np.log1p(83160)))
    p.box(x+.05,z+2*hh,w-.1,hh,'none',mid,.56,3)
    p.text(x-7.12,z+3.5*hh,'Tolerance (%)',6.34,rotation=90,rotation_mode='anchor')
    for i in [1,10,40,50]:p.text(x+(i-.5)*w/50,z+7*hh+2.11,i,6.27,col=mid)
    p.text(x+w*.5,y+49.88,'Rank by best attainable loss',6.35,True)


grayset='#C2CFD7'
def endpoints(p):
    y=Yd
    header(p,3,L,y,R)
    p.text(67.10,y+4.65,'Instance 01, k = 4',6.29,True,mid)
    mark(p,79.00,y+4.65,grayset,'Excluded')
    mark(p,92.39,y+4.65,shared,'Feasible')
    mark(p,105.84,y+4.65,gold,'Best feasible','D')
    mark(p,123.26,y+4.65,sky,'scRIVE')
    mark(p,136.20,y+4.65,'white','Max. facility + global',ec=plum,sz=4.77)
    for j,(left,span) in enumerate(width_by(3)):
        xx=left+7.07;ww=span-7.98;z=y+13.44;h=15.12
        ok=legal[j];win=winners[j]
        p.text(left,y+10.76,['No fixed groups','E08 fixed','E08 + E10 fixed'][j],7.26,True,ha='left')
        p.text(left+span,y+10.76,f'{ok.sum()} sets',6.57,col=mid,ha='right')
        xl=(518,603);yl=(18.8,35.1)
        ax=axis3(p,xx,z,ww,h,xl,yl,[530,550,570,590],[20,24,28,32],'completed')
        ax.grid(False)
        for val in [570,590,610,630]:
            u=np.array([max(xl[0],val-yl[1]),min(xl[1],val-yl[0])])
            if u[1]>u[0]:ax.plot(u,val-u,color=line,ls=rule,lw=.52,zorder=0)
        ax.scatter(proj[~ok],don[~ok],s=1.90,c=grayset,lw=0,alpha=.62)
        ax.scatter(proj[ok],don[ok],s=2.13,c=shared,alpha=.8,lw=0)
        if j==2:ax.scatter(proj[rival],don[rival],s=39,fc='none',ec=plum,lw=.78,zorder=6)
        signs(ax,(proj[actual],don[actual]),(proj[win],don[win]),3.93 if j!=2 else 3.36)
        p.text(xx-6.58,z+h/2,'Donor (mOU)',6.29,rotation=90,rotation_mode='anchor')
        xtext(p,xx+ww/2,z+h+5.24,'Facility + global (mOU)')
        ax=p.ax(xx,y+34.82,ww,2.59,group='quantiles')
        ax.set(xlim=(550,635),ylim=(-1,1))
        medseg(ax,tot[ok],0,shared,2.92)
        signs(ax,(tot[actual],0),(tot[win],0),3.12)
        p.text(left+.1,y+36.10,'Total',6.31,True,ha='left')
        for s in [550,590,630]:p.text(xx+ww*(s-550)/85,y+39.10,s,6.22,col=mid)
    p.rule(L,y+40.89,R,y+40.89,line,.52)
    # All totals score completed four-group sets; the two right-hand rows share E08 and E10.
    def matrix(x,w,head,labels,values,cs,delta):
        step=3.30 if delta else 4.26
        p.text(x,y+42.67,head,6.49,True,ha='left')
        l=x+(21.8 if delta else 21.25)
        cell=(x+w-l)/4
        for j,col in enumerate(terms_c+[grey]):
            cx=l+cell*(j+.5)
            p.text(cx,y+42.67,((['ΔFacility','ΔGlobal','ΔDonor','Best'] if delta else tnames+['Total'])[j]),6.36,True,(term_labels+[ink])[j])
            for i,lab in enumerate(labels):
                yy=y+(45.95 if delta else 46.80)+i*step
                if not j:
                    if not delta:p.dot(x+1.09,yy,'none' if not i else sky,4.32,'o',plum if not i else 'none',.8)
                    p.text(x+(0 if delta else 3.32),yy,lab,6.25,True,cs[i],ha='left')
                val=values[i,j]
                tone=(.04+.27*abs(val)/17.2 if j<3 else .12) if delta else .082+i*.059
                p.box(cx-cell/2+.19,yy-step*.44,cell-.38,step*.88,wash(col,tone))
                tx=num(val,3,delta and i>0 and j!=3) if not (delta and i==0 and j!=3) else '0'
                p.text(cx,yy,tx,6.23,j==3)
    x0,x1=L,86.9
    m0=components[winners[:3]]
    matrix(x0,79.21,'Fixed groups', ['None','E08','E08 + E10'],np.c_[m0-m0[0],tot[winners[:3]]],[mid]*3,True)
    ix2=[rival,actual]
    matrix(x1,73.0,'Added pair',['E00 + E06','E00 + E01'],np.c_[components[ix2],tot[ix2]],[plum,sky],False)
def render():
    p=Plate('A',77,H,'','')
    assert np.isclose(p.fig.get_figwidth()*25.4,width_mm)
    for obj in [*p.fig.texts,*p.fig.artists]:obj.remove()
    selection(p)
    start=len(p.fig.texts)
    budgets(p)
    chains(p)
    endpoints(p)
    from printlayout import typeset    
    typeset(p.fig)
    for t in p.fig.texts[start:]:
        if t.get_fontsize()>8.1: continue
        x,y=t.get_position()
        h=(1-y)*H
        if Yb+8<h<Yc or Yc+8<h<Yd or h>Yd+8:
            t.set_fontsize(8.50 if h>Yd+41 else 8.35)
    for ax in p.fig.axes:
        if (1-ax.get_position().y1)*H>Yb:
            for t in ax.get_xticklabels()+ax.get_yticklabels():
                t.set_fontsize(8.30)
    p.fig.canvas.draw()
    collect=lambda groups:[ids for ids in groups.values() if len(ids)>1]
    tag='Figure7'
    dest=out
    require_matplotlib_panel_alignment(p.fig,row_groups=collect(p.rows),column_groups=collect(p.cols),
                   json_out=work/(tag+'_alignment.json'))
    p.fig.savefig(dest/(tag+'.pdf'),dpi=600,metadata={'CreationDate':None,'Title':'Figure 7 | Exact comparisons of the scRIVE objective'})
    plt.close(p.fig)

if __name__=="__main__":render()
