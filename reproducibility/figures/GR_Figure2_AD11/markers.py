"""Marker co-detection. All points are observed; zeros retain their coordinates."""
from common import *
title='Marker co-detection in groups prioritized by scRIVE'
pop=[c[c.case==t].copy() for t in case]
def classify(v,t):
    both=v.double_positive
    return [both&(v.label==case[t]),both&(v.label=='Langerhans cell'),both&~v.label.isin([case[t],'Langerhans cell']),~both]
def pos(v):return f'{v.double_positive.sum()}/{len(v)}'
def coords(v,t):
    return [v[g+'_log1p'].to_numpy() for g in genes[t]]
lims=(-.34,6.8)
def dots(ax,v,t,sz=7,distinguish=True):
    X,Y=coords(v,t)
    masks=classify(v,t)
    if not distinguish:
        masks[2]=masks[1]|masks[2]
        masks[1]=masks[1]&False
    opt=[(colors[t],'none','o',sz,0),('white',ink,'^',sz*1.25,.55),
         ('white',mid,'o',sz*1.05,.7),('#AAB7BE','none','o',sz*.84,0)]
    for j in [3,0,1,2]:
        fc,ec,m,ss,lw=opt[j];sel=masks[j]
        ax.scatter(X[sel],Y[sel],s=ss,c=fc,edgecolors=ec,marker=m,linewidths=lw,alpha=.9 if j==0 else 1)
    ax.set(xlim=lims,ylim=lims)
def hist(ax,values,col,vert,mode):
    bins=np.arange(-.2,7.2,.4)
    counts,bins=np.histogram(values,bins)
    assert counts.sum()==len(values)
    centers=bins[:-1]+.2
    if mode=='rug':
        for v in values:
            if vert:ax.plot([0,1],[v,v],lw=.46,c=col,alpha=.65)
            else:ax.plot([v,v],[0,1],lw=.46,c=col,alpha=.65)
    elif mode=='ecdf':
        vals=np.sort(values)
        yy=np.r_[0,np.arange(1,len(vals)+1)/len(vals),1]
        xx=np.r_[lims[0],vals,lims[1]]
        if vert:ax.step(yy,xx,where='pre',color=col,lw=1)
        else:ax.step(xx,yy,where='post',color=col,lw=1)
    elif mode=='step':
        ax.stairs(counts,bins,orientation='horizontal' if vert else 'vertical',fill=True,color=wash(col,.32))
        ax.stairs(counts,bins,orientation='horizontal' if vert else 'vertical',lw=.78,color=col)
    elif mode=='stem':
        for r,count in zip(centers,counts):
            if not count:continue
            if vert:ax.plot([0,count],[r,r],lw=.85,color=col,marker='o',ms=2.25,markevery=[1])
            else:ax.plot([r,r],[0,count],lw=.85,color=col,marker='o',ms=2.25,markevery=[1])
    elif mode=='split':
        if vert:ax.barh(centers,counts,.356,color=[grey]+[col]*(len(centers)-1))
        else:ax.bar(centers,counts,.356,color=[grey]+[col]*(len(centers)-1))
    elif vert:ax.barh(centers,counts,.35,color=col)
    else:ax.bar(centers,counts,.35,color=col)
    if vert:ax.set_ylim(*lims)
    else:ax.set_xlim(*lims)
def scatter(p,t,x,y,w,h,mode,split=True,annotate=True):
    v=pop[t];col=colors[t]
    ax=p.ax(x,y,w,h,False)
    dots(ax,v,t,7.5,split)
    ax.set_xticks([0,2,4,6]);ax.set_yticks([0,2,4,6])
    ax.set_xlabel(genes[t][0],fontstyle='italic',labelpad=.6,color=ink)
    ax.set_ylabel(genes[t][1],fontstyle='italic',labelpad=.38,color=ink)
    if mode:
        hh=2.1 if mode=='rug' else 4.8
        hist(p.ax(x,y-hh-.75,w,hh),coords(v,t)[0],col,False,mode)
        hist(p.ax(x+w+.7,y,hh,h),coords(v,t)[1],col,True,mode)
    if t==0 and annotate:
        z=int(((v.HDC_count==0)&(v.LTC4S_count==0)).sum())
        ax.annotate(str(z)+' at (0, 0)',(0,0),(3.45,5.87),fontsize=8.1,ha='center',va='center',color=mid)
    return ax
def minis(p,t,x,y,narrow=False,split=True):
    for f,(unit,v) in enumerate(pop[t].groupby('unit_id')):
        u=x+(f-1.5)*12.6
        p.text(u,y,unit[-2:],bold=True)
        ax=p.ax(u-5.1,y+2.4,10.2,9.65,False,group=('fold block',t))
        dots(ax,v,t,3.2,split)
        ax.set_xticks([0,3,6]);ax.set_yticks([0,3,6])
        ax.tick_params(length=1.2,labelleft=False,labelbottom=False,width=.42)
        p.text(u,y+15,pos(v))
def splitbars(p,x,y,w,h,t,v,denom='all'):
    masks=classify(v,t)
    div=len(v) if denom=='all' else int(v.double_positive.sum())
    for co,mask in zip([colors[t],mid,'#8999A3',pale],masks[:4 if denom=='all' else 3]):
        dx=w*mask.sum()/div
        if dx>0:p.box(x,y,dx,h,co)
        x+=dx
def folds(p,t,x,y,mode):
    col=colors[t]
    for f,(unit,v) in enumerate(pop[t].groupby('unit_id')):
        rate=v.double_positive.mean()
        if mode in [6,7,8,9,10,16,17]:
            yy=y+4.45*f
            p.text(x-24,yy,unit[-2:],bold=True,ha='left')
            u=x-17; w=27
            if mode in (6,16):
                p.rule(u,yy,u+w,yy,pale,2.5)
                p.rule(u,yy,u+w*rate,yy,col,2.5)
            elif mode in (7,17):
                p.rule(u,yy,u+w,yy,line,.65)
                p.rule(u,yy,u+w*rate,yy,col,.97)
                p.dot(u+w*rate,yy,col,4.8)
            elif mode==8:splitbars(p,u,yy-1.1,w,2.2,t,v)
            elif mode==9:
                xx=u
                for clr,mask in zip([col,grey,pale],[classify(v,t)[0],v.double_positive&(v.label!=case[t]),~v.double_positive]):
                    dx=w*mask.sum()/151;p.box(xx,yy-1.03,dx,2.06,clr);xx+=dx
            else:
                p.rule(u,yy,u+w,yy,pale,.56)
                lo=u+w*classify(v,t)[0].mean()
                hi=u+w*rate
                p.rule(lo,yy,hi,yy,mid,.85)
                p.dot(hi,yy,'white',5.6,'s',mid)
                p.dot(lo,yy,col,3.2)
            p.text(x+24.45,yy,pos(v),ha='right')
        else:
            u=x+(f-1.5)*12.28
            p.text(u,y+13.6,unit[-2:],bold=True)
            p.text(u,y+17.7,pos(v))
            if mode==11:
                p.box(u-3.7,y,7.4,10.8,pale)
                p.box(u-3.7,y+10.8*(1-rate),7.4,10.8*rate,col)
            if mode in (12,14):
                p.rule(u,y,u,y+10.8,pale,.75)
                p.rule(u,y+10.8,u,y+10.8*(1-rate),col,1.2)
                p.dot(u,y+10.8*(1-rate),col,5)
                if mode==14:
                    p.rule(u-5.55,y+10.8*(1-pop[t].double_positive.mean()),u+5.55,y+10.8*(1-pop[t].double_positive.mean()),mid,.65,'--')
            if mode in (13,15):
                yy=y+10.8
                for clr,m in zip([col,mid,'#8999A3',pale],classify(v,t)):
                    height=10.8*m.sum()/(len(v) if mode==13 else 151)
                    p.box(u-3.8,yy-height,7.6,height,clr)
                    yy-=height
def legend(p,y,v):
    if v in (8,13,15,18,19,20):
        for h,t in enumerate(colors):p.dot(2.5+h*2.2,y,t,4.55)
        p.text(9.2,y,'Both, target',ha='left')
        p.dot(35.3,y,'white',4.6,'^',ink)
        p.key(38.3,y,'Both, Langerhans',mid,'s')
        p.dot(75.6,y,'white',4.55,'o',mid)
        p.key(78.6,y,'Both, other','#8999A3','s')
        p.dot(107.6,y,'#AAB7BE',4.55)
        p.key(110.6,y,'One or both absent',pale,'s')
    else:
        for h,t in enumerate(colors):p.dot(2.4+h*2.25,y,t,4.6)
        p.text(9.3,y,'Both, target',ha='left')
        if v in (1,3,5,9,10):
            p.key(40,y,'Both, other annotation','white','o',mid)
            p.key(107,y,'One or both absent','#AAB7BE')
        else:
            p.key(41,y,'Both, Langerhans','white','^',mid,5)
            p.key(82,y,'Both, other','white','o',mid)
            p.key(115,y,'One or both absent','#AAB7BE')
def run(i):
    modes=['bar','split','step','rug','stem','bar','step','split','bar','rug',
           'bar','ecdf','step','split','bar',None,None,'bar','step','split']
    mode=modes[i-1]
    height=81 if i<=5 else 83 if i<=15 else 76 if i<=17 else 86
    band={6:'Double-positive fraction',7:'Double-positive fraction',8:'Cell fractions by fold',9:'Cell counts by fold',10:'Target and total fractions',11:'Double-positive fraction',12:'Double-positive fraction',13:'Cell fractions by fold',14:'Dashed line, pooled fraction',15:'Cell counts by fold',16:'Double-positive fraction',17:'Double-positive fraction'}
    band.update({10:'Total double-positive fraction',18:'Annotations among double positives',20:'Pooled and fold-specific fractions'})
    p=Board('C',i,height,title,band.get(i,'All four folds'))
    if i==10:p.dot(123,3.7,'white',5.45,'s',mid)
    split=i not in (1,3,5,9,10)
    for t,x in enumerate(centres):
        v=pop[t]
        p.text(x,10.9,names[t],8.8,True)
        p.text(x,15.05,pos(v)+' double-positive',col=mid)
        start=23 if mode else 18
        if mode=='rug':start=20.6
        ax=scatter(p,t,x-16.8,start,35.25 if mode else 39,24.3 if i!=17 else 25,mode,split,i not in (1,3,5))
        if i<=5:minis(p,t,x,57.5,split=split)
        elif i<=17:
            if i in (11,12,13,14,15):folds(p,t,x,58,i)
            else:folds(p,t,x,54.45 if not mode else 60,i)
        else:
            if i==18:
                splitbars(p,x-24,56.5,48,2.5,t,v,'both')
                minis(p,t,x,62.45)
            elif i==19:
                p.text(x,58,'Double-positive cells',bold=True)
                splitbars(p,x-23.7,61,47.4,3.25,t,v,'both')
                for z,mask in enumerate(classify(v,t)[:3]):
                    yy=67.9+4.2*z
                    p.key(x-21.7,yy,['Target','Langerhans','Other'][z],[colors[t],mid,'#8999A3'][z],'s',sz=4.4)
                    p.text(x+22,yy,int(mask.sum()),ha='right',bold=True)
            else:
                splitbars(p,x-24,56.3,48,2.25,t,v,'all')
                folds(p,t,x,62.5,8)
    legend(p,height-3.1,i)
    p.finish()
if __name__=='__main__':
    for i in args():run(i)
