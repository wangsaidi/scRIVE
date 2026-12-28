"""Paired post hoc contrasts. Donor columns remain in the same order in both families."""
from sheet import *
from matplotlib.colors import LinearSegmentedColormap, AsinhNorm
domains=['Rare states','Common states']
cols=[sky,shared]
fd=raw('S5/fold_ablation_metrics.tsv.gz')
def main(p):
    head(p,0,0,sub='Oral atlas, post hoc')
    p.dot(87,4.66/Z,'white',4.5,'o',mid,.68)
    txt(p,89.3,4.66/Z,'Fold')
    key2(p,99.63,4.66/Z,ink,'Mean','D')
    for j,(x,w) in enumerate(width_by(2,3.1,5.22)):
        color=cols[j]; family=fam[j]
        f=fd.pivot(index='unit_id',columns='variant',values='macro_'+family+'_recall_auc')
        caption(p,x,12.66,w,domains[j],'Four folds')
        u=x+9.35; ww=40.05; at=lambda v:u+ww*(v+.04)/.14
        center(p,u+ww/2,18.27,'Full minus reduced AUC',mid,True,6.65)
        for k,tit in enumerate(['Full','Reduced']):center(p,x+55.69+12.85*k,18.27,tit,mid,True)
        for i,v in enumerate(variants):
            y=23.52+i*22.31
            p.box(x,y-1.92,w,3.84,light)
            txt(p,x+1.07,y,'Without '+terms[i].lower()+' term',ink,True)
            data=ft[(ft.family==family)&(ft.variant==v)].set_index('fold').loc[f.index].full_minus_variant_auc
            txt(p,x+w-1.12,y,f'{data.mean():+.3f}',color,True,'right',6.96)
            p.rule(at(0),y+2.15,at(0),y+18.79,line,.63,rule)
            p.rule(at(data.mean()),y+2.69,at(data.mean()),y+18.12,mid,.73)
            p.dot(at(data.mean()),y+10.42,ink,3.97,'D')
            for k,(name,delta0) in enumerate(data.items()):
                row=y+4.38+k*4.09
                txt(p,x+1,row,name[-2:],mid)
                p.rule(at(0),row,at(delta0),row,wash(color,.56),1.07)
                p.dot(at(delta0),row,'white',4.37,'o',color,.92)
                for c,vr in enumerate(['Full_scRIVE',v]):
                    center(p,x+55.69+c*12.85,row,f'{f.loc[name,vr]:.3f}',ink,fs=6.54)
        scale(p,u,88.03,ww,[-.04,0,.05,.10])
    center(p,81.5,96.12,'Difference in normalized recall AUC',ink,True,7.02)
def within(p):
    head(p,1,99.03,sub='Conditional 95% intervals')
    key2(p,100,99.03+4.64/Z,ink,'Mean','D')
    for j,(x,w) in enumerate(width_by(2,3.1,5.22)):
        family=fam[j];color=cols[j]
        c=ci[ci.family==family].set_index('variant').loc[variants]
        caption(p,x,111.88,w,domains[j],f'{int(c.n.iloc[0])} donors')
        u=x+22.26;ww=37.74;at=lambda v:u+(v+.05)*ww/.35
        p.rule(at(0),116.58,at(0),147.45,line,.73,rule)
        for i,v in enumerate(variants):
            row=c.loc[v]
            y=121.54+i*10.46
            txt(p,x,y,terms[i],ink,not i,fs=6.58)
            p.rule(at(row.lo95),y,at(row.hi95),y,color,1.38)
            for e in [row.lo95,row.hi95]:p.rule(at(e),y-1.12,at(e),y+1.12,color,.72)
            p.dot(at(row['mean']),y,color,5.7,'D','white',.42)
            txt(p,x+w,y,f"{row['mean']:+.3f}",color,True,'right',7.5)
        scale(p,u,147.59,ww,[-.05,0,.1,.2,.3])
    center(p,81.5,155.8,'Full minus reduced AUC within donors',ink,True,7.02)
def donorgrid(p):
    x=25.84;w=31.97;gap=1.83
    d=dt.pivot(index=['fold','donor'],columns=['family','variant'],values='full_minus_variant_auc').sort_index()
    assert len(d)==28 and d.index.get_level_values('donor').nunique()==28
    col=LinearSegmentedColormap.from_list('difference',[ochre,'#FFFFFE',sky],N=1025)
    norm=AsinhNorm(linear_width=.046,vmin=-.82,vmax=.82)
    for k,(fold,g) in enumerate(d.groupby('fold')):
        xx=x+k*(w+gap)
        center(p,xx+w/2,162.08,'Fold '+str(k+1),b=True,fs=7.24)
        p.rule(xx,164.32,xx+w,164.32,line)
        for i in range(7):center(p,xx+(i+.5)*w/7,167.01,str(i+1),mid,fs=6.31)
        for j,family in enumerate(fam):
            y=172.26+j*22.27
            grid=p.ax(xx,y+.66,w,15.03)
            grid.set(xlim=(0,w),ylim=(15.03,0))
            if k==0:
                txt(p,L,y-1.12,domains[j],cols[j],True,fs=6.92)
            for a,v in enumerate(variants):
                ypos=y+3.13+a*5.01
                if k==0:txt(p,L,ypos,terms[a],ink,fs=6.45)
                for i,val in enumerate(g[family][v]):
                    left=i*w/7; row=2.47+5.01*a
                    grid.add_patch(Rectangle((left,row-2.07),4.14,4.14,fc=pale if pd.isna(val) else col(norm(val)),ec=line,lw=.27,clip_on=False))
                    if pd.isna(val):
                        grid.plot([left+.5,left+3.64],[row+1.57,row-1.57],c=mid,lw=.69)
                    elif val<0:
                        grid.plot([left+1.06,left+3.08],[row,row],c=ink,lw=.83)
                    elif val==0:
                        grid.plot(left+2.07,row,'o',ms=1.93,c=mid,mew=0)
    txt(p,L,166.46,'Term removed',mid,True,fs=6.46)
    center(p,91.86,214.63,'Donor within fold',mid,True,6.7)
    x0=27.2; ww=67
    lo=norm(-.21);hi=norm(.82)
    ax=p.ax(x0,220.04,ww,2.88)
    ax.imshow(np.linspace(lo,hi,501)[None,:],aspect='auto',cmap=col,vmin=0,vmax=1,rasterized=True)
    for val in [-.20,-.05,0,.05,.20,.8]:
        a=x0+ww*(norm(val)-lo)/(hi-lo)
        p.rule(a,222.94,a,223.79,mid,.43)
        center(p,a,225.93,f'{val:g}',mid,fs=6.27)
    center(p,x0+ww/2,230.84,'Full minus reduced AUC',b=True,fs=6.75)
    p.box(105.67,219.78,3.4,3.4,'white',line,.43)
    p.dot(107.37,221.48,mid,2.35)
    txt(p,111,221.48,'No difference')
    p.box(131.4,219.78,3.4,3.4,col(norm(-.1)),line,.41)
    p.rule(132.02,221.48,134.18,221.48,ink,.83)
    txt(p,136.63,221.48,'Negative')
    p.box(105.67,226.25,3.4,3.4,pale)
    p.rule(106.2,229.12,108.54,226.78,mid,.72)
    txt(p,111,227.95,'No eligible state')
if __name__=='__main__':
    p=start(5)
    main(p);within(p);donorgrid(p);end(p)
