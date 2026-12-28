"""Coverage by budget. All steps, counts and event strips are deterministic summaries."""
from style import *
def event(p,x,y,w,j,mode,span):
    div=span/7
    for f in range(7):
        yy=y+div*(f+.5)
        co=fcol[f]
        rows=Rk[fam==f,j]
        if not mode:
            p.box(x,yy-div*.36,w,div*.72,light)
            for r in rows:
                xx=x+w*r/874
                p.rule(xx,yy-.38*div,xx,yy+.38*div,co,.92)
        elif mode==1:
            progress=np.arange(0,875)
            ct=(rows[:,None]<=progress[None,:]).sum(0)
            ax=p.ax(x,yy-.39*div,w,.78*div,group='traj'+str(f))
            ax.set(xlim=(0,874),ylim=(0,len(rows)))
            ax.fill_between(progress,0,ct,step='post',color=wash(co,.23),lw=0)
            ax.step(progress,ct,where='post',c=co,lw=.68)
            p.dot(x-.98,yy,co,3.14,'s')
        elif mode==2:
            a0=x
            for n in np.sort(rows):
                p.box(a0,yy-.34*div,w/15-.22,.68*div,co if n<=175 else wash(co,.16))
                a0+=w/15
            small(p,x+w+7.51,yy,f'{(rows<=175).sum()}/{len(rows)}',mid,ha='right',fs=6.25)
        else:
            for r in rows:p.dot(x+r*w/874,yy,co,2.85,'o','white',.26)
            p.rule(x,yy,x+w,yy,pale,.42)
    if mode!=2:p.rule(x+175*w/874,y,x+175*w/874,y+span,mid,.48,rule,z=5)
def step(p,x,y,w,h,j,end,kind,grp=''):
    ax=p.ax(x,y,w,h,group=grp)
    co=mc[j]
    ticks=[0,175,874] if end==874 else [0,88,175]
    paper(ax,(0,end),(0,47 if end==874 else 31),ticks,[0,15,30,45] if end==874 else [0,15,30])
    ax.grid(axis='y',lw=.37,c=pale)
    ax.set_axisbelow(True)
    if end==874:
        ax.axvspan(0,175,fc=baseblue,lw=0,zorder=-5)
        ax.axvline(175,c=mid,lw=.55,ls=rule)
    order=np.argsort(Rk[:,j])
    xx=np.r_[0,Rk[order,j],874];yy=np.r_[0:46,45]
    if kind==1:
        mat0=np.cumsum(fam[order][None,:]==np.arange(7)[:,None],1)
        for f in range(7):
            low=mat0[:f].sum(0);up=low+mat0[f]
            ax.fill_between(xx,np.r_[0,low,low[-1]],np.r_[0,up,up[-1]],step='post',lw=0,color=wash(fcol[f],.80))
    elif kind==2:
        use=xx[1:-1]<=end
        ax.scatter(xx[1:-1][use],yy[1:-1][use],s=7.11,c=np.asarray(fcol)[fam[order[use]]],ec='white',linewidths=.21,clip_on=False,zorder=3)
    elif kind==3:
        ax.fill_between(xx,yy,step='post',lw=0,color=wash(co,.12))
    elif kind==4:
        for im in range(6):
            if im!=j:ax.step(np.r_[0,np.sort(Rk[:,im]),874],yy,where='post',lw=.54,c='#B9C6CD')
    last=xx<=end
    ax.step(np.r_[xx[last],end],np.r_[yy[last],yy[last][-1]],where='post',c=co if kind!=1 else ink,lw=.62 if kind in [1,2] else 1.04)
    ax.plot(175,total[j],'D',ms=3.9,mfc=co,mec='white',mew=.46,zorder=5,clip_on=False)
def chart(p,x,y,w,j,k):
    w-=.05
    small(p,x,y,m[j],sky if not j else ink,True,'left',7.53)
    small(p,x+w,y,str(total[j])+' / 78',mid,True,'right',6.84)
    p.rule(x,y+2.52,x+w,y+2.52,line,.55)
    a=x+4.35;u=w-6.44
    if k in (0,2,3,6,7):
        step(p,a,y+5.93,u,22.24,j,874,[0,0,3,0,0,0,4,3][k])
        event(p,a,y+34.11,u if k!=7 else u-7.19,j,{0:0,2:3,3:1,6:0,7:2}[k],16.47 if k!=3 else 21.35)
    elif k==4:
        step(p,a,y+5.82,u,21.3,j,874,0)
        step(p,a,y+34.42,u,15.62,j,175,2,'early')
    elif k==8:
        step(p,a,y+6.0,u,23.1,j,874,2)
        # Contiguous strips partition all 874 positions. Tiles are true event counts.
        edges=np.array([0,44,88,132,175,262,349,436,524,611,698,785,874])
        for f in range(7):
            num=np.histogram(Rk[fam==f,j]-.5,bins=edges)[0]
            for t,b in enumerate(num):
                xx=a+u*edges[t]/874
                p.box(xx,y+34.61+f*2.41,u*np.diff(edges)[t]/874-.115,2.23,light if not b else wash(fcol[f],.30+.7*b/6))
                assert b<=6
        p.rule(a+u*175/874,y+34.35,a+u*175/874,y+51.54,mid,.61)
    elif k==9:
        step(p,a,y+5.89,u*.51,26.83,j,175,2,'early')
        step(p,a+u*.51+6.68,y+5.89,u*.49-6.68,26.83,j,874,0,'late')
        event(p,a,y+39.16,u,j,0,13.33)
    else:
        step(p,a,y+5.87,u,31.48,j,874,1 if k==1 else 2)
        code=np.argsort(Rk[:,j])
        for i,f in enumerate(fam[code]):
            p.box(a+u*i/45,y+43.64,u/45-.078,2.77,fcol[f])
        p.rule(a+u*total[j]/45,y+42.93,a+u*total[j]/45,y+47.26,ink,.74)
def render(i):
    k=i-61
    h=[133,128,147,145,140,128,133,142,141,139][k]
    p=Plate('B',i,h,titles[1],'175 of 874 groups')
    families_key(p,12.75)
    gap=[55.36,51.47,55.36,60.71,58.14,51.47,55.36,58.49,56.08,57.74][k]
    if k==2:
        for j in range(6):
            yy0=18.4+j*20.08
            small(p,L,yy0+4.16,m[j],sky if not j else ink,True,'left',6.78)
            small(p,L,yy0+9.36,str(total[j])+' / 78',mid,ha='left',fs=6.56)
            step(p,32.6,yy0,43.0,13.97,j,874,0)
            event(p,82.12,yy0,75.74,j,3,13.97)
            rankaxis(p,82.12,yy0+13.97,75.74)
    for j in range(6 if k!=2 else 0):
        x,w=width_by(3)[j%3]
        chart(p,x,18.12+gap*(j//3),w,j,k)
    desc=['First ranks by class','Stacked counts   /   arrival order','First ranks by class','Fraction reached within class (0-1)','Lower panels   /   first 175 groups','Strip   /   arrival order','Gray curves   /   other queues','Dark tiles   /   within budget','First ranks per bin','Early and full queues   /   first ranks'][k]
    yy=h-(8.35 if k in [7,8] else 3.75)
    small(p,L,yy,'States covered',ink,True,'left',6.7)
    small(p,57,yy,'Groups reviewed',ink,True,fs=6.7)
    p.dot(80.87,yy,sky,4.2,'D')
    small(p,83.09,yy,'At 175',ink,ha='left')
    small(p,R,yy,desc,mid,ha='right',fs=6.41)
    if k==8:
        small(p,90,yy+4.58,'States per bin',mid,ha='right')
        for v0 in range(7):
            xx=94+8*v0
            p.box(xx,yy+3.39,3,2.23,light if not v0 else wash(shared,.30+.7*v0/6))
            small(p,xx+5,yy+4.48,v0,mid)
    if k==7:small(p,81.5,yy+4.56,'Rows follow the class key   /   one tile per state with a qualifying group',mid)
    p.finish()
if __name__=='__main__':
    for i in args():render(i)
