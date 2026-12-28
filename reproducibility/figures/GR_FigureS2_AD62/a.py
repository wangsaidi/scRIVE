"""Two-queue rank comparisons on native axes. Enlargements never jitter the ranks."""
from style import *
pc=[shared,sky,grey,ochre]
pm='o^sD'
groupnames=['Both','scRIVE only','FacilityLocation only','Neither']
def scatter(p,x,y,w,h,xx=(0,874),yy=(0,874),mode=0,mask=None,tag='main',s=16):
    ax=p.ax(x,y,w,h,group=tag)
    full=xx==(0,874) and yy==(0,874)
    def ticks(l):
        if l==(0,874):return [0,175,500,874] if w>38 else [0,175,874]
        if l==(0,175):return [0,75,175] if w>38 else [0,175]
        return [l[0],l[1]]
    def limits(l):return l[0]-.036*(l[1]-l[0]),l[1]+.036*(l[1]-l[0])
    paper(ax,limits(xx),limits(yy),ticks(xx),ticks(yy))
    if full:
        ax.add_patch(Rectangle((0,0),175,874,fc=baseblue,lw=0))
        ax.add_patch(Rectangle((175,0),699,175,fc=light,lw=0))
        ax.add_patch(Rectangle((0,0),175,175,fc=wash(shared,.19),lw=0))
    for fn in [ax.axvline,ax.axhline]:
        if (fn==ax.axvline and xx[0]<=175<=xx[1]) or (fn==ax.axhline and yy[0]<=175<=yy[1]):
            fn(175,c=mid,lw=.53,ls=rule,zorder=1.7)
    low=max(xx[0],yy[0]);hi=min(xx[1],yy[1])
    if hi>low:ax.plot([low,hi],[low,hi],c=line,lw=.55,zorder=1.8)
    incl=(A[:,0]>=xx[0])&(A[:,0]<=xx[1])&(A[:,1]>=yy[0])&(A[:,1]<=yy[1])
    if mask is not None:incl&=mask
    for k in range(4):
        ok=incl&(nkey==k)
        if not ok.any():continue
        co=pc[k] if mode==0 else np.asarray(fcol)[fam[ok]]
        ax.scatter(*A[ok].T,c=co,s=s,edgecolors='white',linewidths=.38,marker=pm[k],zorder=3)
    if tag=='main':
        ax.set_xlabel('scRIVE rank',fontsize=7.01,labelpad=2.41)
        ax.set_ylabel('FacilityLocation rank',fontsize=7.01,labelpad=2.21)
    return ax
def zoom(p,x,y,w,h,box1=(0,175),box2=(0,175),lab='Both within budget',lineage=0,tag='sub'):
    caption(p,x,y,w,lab)
    scatter(p,x+6.45,y+5.01,w-7.96,h-10.83,box1,box2,lineage,tag=tag,s=10.44)
def linked(p,x,y,w,h,subset,axis='pair'):
    idx=np.flatnonzero(subset)
    idx=idx[np.lexsort((A[idx,0],nkey[idx]))]
    hi=175 if axis=='shared' else 874
    u=x+18.6;tw=w-19.84
    caption(p,x,y,w,'State', 'S  /  F    first ranks')
    p.box(u,y+3.8,tw*175/hi,h-9.5,baseblue)
    for i,j in enumerate(idx):
        yy=y+3.8+(i+.5)*(h-9.5)/len(idx)
        small(p,x,yy,IDs[j],ink,ha='left',fs=6.3)
        le,ri=u+tw*A[j]/hi
        p.rule(le,yy,ri,yy,line,.78)
        if le==ri:
            p.dot(le,yy,'white',4.73,'D',mid,.71)
        else:
            p.dot(ri,yy,grey,3.39,'D');p.dot(le,yy,sky,3.79)
    rankaxis(p,u,y+h-5.7,tw,hi)
def table(p,x,y,w,sel,dy,ttl):
    caption(p,x,y,w,ttl)
    for off,s0,co in zip([w-17.61,w-6.09],['S','F'],[sky,grey]):
        small(p,x+off,y+4.98,s0,co,True,fs=6.59)
    small(p,x,y+4.98,'State ID',mid,True,'left')
    rows=np.flatnonzero(sel)
    for i,j in enumerate(rows[np.argsort(A[rows,0])]):
        yy=y+8.01+i*dy
        small(p,x,yy,IDs[j],ink,ha='left',fs=6.42)
        for k in range(2):
            xx=x+[w-17.61,w-6.09][k]
            on=A[j,k]<=175
            p.box(xx-5.2,yy-dy*.416,10.4,dy*.832,mc[k] if on else light)
            small(p,xx,yy,A[j,k],'white' if on else ink,on,fs=6.41)
def render(i):
    k=i-61
    p=Plate('A',i,107.7 if k not in [5,8] else 114.6,titles[0],'45 states with qualifying groups')
    idskey(p,12.85)
    if k==5:
        scatter(p,14.9,21.7,63.7,64.4)
        for a,(xx,yy) in enumerate([((0,175),(176,874)),((176,874),(176,874)),((0,175),(0,175)),((176,874),(0,175))]):
            zoom(p,86+(a%2)*38.44,17.3+(a//2)*42.52,35.41,41.13,xx,yy,groupnames[[1,3,0,2][a]],1)
        families_key(p,109.75)
    elif k==8:
        scatter(p,13.5,19.56,66.8,66.8)
        for d0 in range(2):
            zoom(p,88,17.63+39.84*d0,71.6,38.16,[(0,175),(0,32)][d0],[(0,175),(0,32)][d0],['Within 175 groups','Within 32 groups'][d0],1)
        families_key(p,104.15)
        small(p,81.5,110.17,'Inset axes match the main plot',mid,fs=6.41)
    else:
        scatter(p,13.74,18.61,76.6,76.6,s=14.4)
        x,w=96.,63.56
        if k==0:
            zoom(p,x,18.2,w,41.01)
            zoom(p,x,61.7,w,41.01,(0,40),(0,40),'Within 40 groups')
        if k==1:
            linked(p,x,19.01,w,78.5,(nkey==1)|(nkey==2))
        if k==2:
            table(p,x,19,w,nkey==1,4.49,'scRIVE only in this pair')
            table(p,x,60.66,w,nkey==2,4.49,'FacilityLocation only in this pair')
        if k==3:
            linked(p,x,18.58,w,80.4,nkey==0,'shared')
        if k==4:
            zoom(p,x,18.2,w,46.16)
            table(p,x,66.5,w,(abs(A-175).min(1)<=30),3.44,'Within 30 ranks of the cutoff')
        if k==6:
            for j,name in enumerate(['scRIVE','FacilityLocation']):
                yy=19.13+j*39.75
                caption(p,x,yy,w,name,'First 175 groups')
                idx=np.argsort(A[:,j])
                idx=idx[A[idx,j]<=175]
                ax=p.ax(x+6.65,yy+4.91,w-7.6,26.5)
                paper(ax,(0,175),(0,30),[0,75,175],[0,15,29])
                for h,ii in enumerate(idx):
                    ax.vlines(A[ii,j],0,h+1,lw=.55,color=pc[nkey[ii]])
                    ax.scatter(A[ii,j],h+1,s=8,marker=pm[nkey[ii]],color=pc[nkey[ii]])
            small(p,x+w/2,99,'Group rank   /   cumulative states',mid,fs=6.58)
        if k==7:
            zoom(p,x,18.26,w,34.02)
            linked(p,x,54.25,w,45.39,(nkey==1)|(nkey==2))
        if k==9:
            for h in range(2):
                inds=np.flatnonzero(nkey==h+1)
                inds=inds[np.argsort(A[inds,h])]
                yy=18.35+39.45*h
                caption(p,x,yy,w,groupnames[h+1],'First rank')
                for j,a in enumerate(inds):
                    yy0=yy+5.21+j*4.78
                    small(p,x,yy0,IDs[a],ink,ha='left')
                    for t,co in enumerate(mc[:2]):
                        xx=x+17.11
                        y1=yy0+(-.8 if not t else .8)
                        p.rule(xx,y1,xx+44.62*A[a,t]/874,y1,co,2.15)
                rankaxis(p,x+17.11,yy+33.,44.62)
    if k in [1,2,3,4,7,9]:
        key(p,98,102.68,sky,'S   scRIVE','o')
        key(p,120.2,102.68,grey,'F   FacilityLocation','D')
        if k==3:
            p.dot(151.5,102.68,'white',4.4,'D',mid)
            small(p,154,102.68,'Tie',ha='left')
    p.finish()
if __name__=='__main__':
    for i in args():render(i)
