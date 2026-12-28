"""Exact six-way intersections. No subset is labelled unique on a pairwise comparison."""
from style import *
def idx(h):
    return ordered[patterns[ordered]==h]
def patcol(h):return sky if h[0]=='1' else grey
def incidence(p,x,y,h,sz,vertical=True,style=0):
    co=patcol(h)
    on=np.array(list(h))=='1'
    t=np.flatnonzero(on)
    def pt(i):return (x,y+i*sz) if vertical else (x+i*sz,y)
    if style==0:
        p.rule(*pt(t.min()),*pt(t.max()),co,.82)
    for j,k in enumerate(on):
        xx,yy=pt(j)
        if style==1:
            p.box(xx-sz*.41,yy-sz*.395,sz*.82,sz*.79,co if k else light)
        elif style==2:
            p.dot(xx,yy,mc[j] if k else pale,4.75 if k else 2.85,'s' if k else 'o')
        else:p.dot(xx,yy,co if k else pale,4.82 if k else 2.97)
def linekey(p,y):
    key(p,4.4,y,sky,'Includes scRIVE','o',4.8)
    key(p,36.62,y,grey,'Excludes scRIVE','o',4.8)
    small(p,R,y,'T- denotes tumor   /   cutoff at 175 groups' if p.id in ['C62','C63','C64','C65','C67','C68','C70'] else 'First 175 of 874 groups',mid,ha='right',fs=6.61)
def vertical(p,k):
    pats=by_pattern[:]
    if k==4:pats.sort(key=lambda h:(['11','10','01','00'].index(h[:2]),-len(idx(h))))
    if k==7:pats.sort(key=lambda h:-h.count('1'))
    x=28.13;w=131.38;cw=w/18
    if k in [4,7]:
        fmt=lambda h:h[:2] if k==4 else h.count('1')
        groups=list(dict.fromkeys(map(fmt,pats)))
        last=0
        for g0 in groups:
            count=sum(fmt(h)==g0 for h in pats)
            x1=x+cw*last;x2=x1+count*cw
            cc={'11':shared,'10':sky,'01':grey,'00':ochre}.get(g0,mid)
            p.rule(x1+.39,21.42,x2-.39,21.42,cc,1.45)
            word={'11':'Both','10':'S only','01':'F only','00':'Neither'}.get(g0,str(g0))
            small(p,(x1+x2)/2,18.46,word,cc,True,fs=6.57)
            last+=count
        heading(p,L,18.55,'S vs F' if k==4 else 'Queues')
    bottom=55.61 if k in [4,7] else 48.63
    y=bottom+4.21;dy=4.17
    for j,lab in enumerate(m):
        yy=y+j*dy
        if j%2==0:p.box(x,yy-1.91,w,3.82,'#F5F8F9',z=-1)
        small(p,L,yy,lab,sky if not j else ink,not j,'left',6.61)
        small(p,x-2.43,yy,total[j],mid,True,'right',6.27)
    unit=4.18
    if k not in [1,5]:
        p.rule(x,bottom-6*unit,x,bottom,line,.5)
        for u0 in (0,3,6):
            small(p,x-1.51,bottom-u0*unit,u0,mid,ha='right')
            p.rule(x,bottom-u0*unit,x+w,bottom-u0*unit,pale,.36,z=-1)
    else:p.rule(x,bottom,x+w,bottom,line,.56)
    heading(p,L,bottom-19.5,'States')
    for i,h in enumerate(pats):
        ids=idx(h);count=len(ids);cx=x+cw*(i+.5);co=patcol(h)
        incidence(p,cx,y,h,dy,style=1 if k==5 else 0)
        small(p,cx,bottom-count*unit-2.05,count,ink,True,fs=6.65)
        if k in [4,7]:
            for a,j in enumerate(ids):p.box(cx-2.4,bottom-(a+1)*unit+.075,4.8,unit-.15,fcol[fam[j]])
        elif k==1:
            for a,j in enumerate(ids):p.dot(cx,bottom-(a+.5)*unit,fcol[fam[j]],8.1,'o')
        elif k==5:
            for a,j in enumerate(ids):p.box(cx-2.02,bottom-(a+1)*unit+.14,4.04,3.88,co)
        elif k in [0,9]:
            p.box(cx-2.33,bottom-count*unit,4.66,count*unit,co)
        if k==0:
            for a,j in enumerate(ids):
                p.dot(cx,y+25.96+a*3.28,fcol[fam[j]],3.28)
            small(p,cx,y+48.15,h.count('1'),mid,True)
    yy=y+26.5
    if k==0:
        heading(p,L,yy,'State class')
        small(p,L,yy+5.5,'One dot per state',mid,ha='left')
        heading(p,L,y+48.15,'Queues')
    elif k in (1,4,7):
        # A line of state labels for each pattern, in the same order as the columns.
        for j in range(2):
            xx=L+j*80.6
            caption(p,xx,yy,76.11,'','State IDs')
            for ii,code in enumerate(S):small(p,xx+1.28+3.36*ii,yy,code,ink,True,fs=6.22)
            for r0,h in enumerate(pats[9*j:9*j+9]):
                y0=yy+5.46+r0*4.18
                incidence(p,xx+1.28,y0,h,3.36,False,2)
                ids0=idx(h)
                tx=xx+21.
                for a in ids0:
                    small(p,tx,y0,IDs[a],fcol[fam[a]],True,'left',6.22)
                    tx+=len(IDs[a])*1.27+2.29
    elif k==5:
        for f,name in enumerate(families):
            y0=yy+f*4.76
            small(p,L,y0,name,mid,ha='left',fs=6.42)
            for i,h in enumerate(pats):
                num=sum(fam[idx(h)]==f)
                cx=x+(i+.5)*cw
                p.box(cx-cw*.47,y0-2.14,cw*.94,4.28,wash(fcol[f],.12+.19*num) if num else light)
                if num:small(p,cx,y0,num,'white' if num>2 else ink,True)
    else:
        for t,h0 in enumerate(['10','01']):
            xx=L+80.6*t
            caption(p,xx,yy,76.2,'scRIVE, not FacilityLocation' if not t else 'FacilityLocation, not scRIVE','Other queues')
            for r0,ii in enumerate([a for a in ordered if patterns[a].startswith(h0)]):
                y0=yy+5.71+r0*4.47
                p.dot(xx+1.23,y0,fcol[fam[ii]],4.56)
                small(p,xx+4,y0,IDs[ii],ink,True,'left')
                small(p,xx+18.42,y0,v.index[ii].split(' (')[-1][:-1],mid,ha='left')
                for j,code in enumerate('DEKG'):
                    px=xx+55.31+5.98*j
                    on=patterns[ii][j+2]=='1'
                    p.box(px-2.55,y0-1.84,5.1,3.68,shared if on else light)
                    small(p,px,y0,code,'white' if on else grey,on)
def horizontal(p,k):
    method_key(p,18.43)
    pats=by_pattern[:]
    if k==6:pats.sort(key=lambda h:(-h.count('1'),h))
    x=4.34;dx=5.16;yy=29.52
    for j,code in enumerate(S):small(p,x+j*dx,24.09,code,mc[j] if j==0 else ink,True,fs=6.85)
    for i,h in enumerate(pats):
        y=yy+i*5.03
        if i%2==0:p.box(L,y-2.32,R-L,4.64,'#F6F9FA',z=-1)
        incidence(p,x,y,h,dx,False,1 if k==6 else 0)
        ids=idx(h);co=patcol(h)
        if k==2:
            for a,b in enumerate(ids):p.box(35.52+4.48*a,y-1.65,4.33,3.3,fcol[fam[b]])
            small(p,65.07,y,len(ids),ink,True,fs=6.48)
            for a,b in enumerate(ids):small(p,70.83+15.31*a,y,IDs[b],fcol[fam[b]],True,'left',6.39)
        if k==6:
            for f in range(7):
                count=sum(fam[ids]==f);xx=38.54+6.48*f
                p.box(xx-2.99,y-2.22,5.98,4.44,light if not count else wash(fcol[f],.18+.16*count))
                if count:small(p,xx,y,count,ink,True)
            small(p,84.25,y,len(ids),ink,True)
            for a,b in enumerate(ids):small(p,90.64+a*11.67,y,IDs[b],ink,ha='left',fs=6.25)
        if k==8:
            p.rule(36.2,y,59.2,y,pale,.8)
            p.rule(36.2,y,36.2+len(ids)*3.8,y,co,2.1)
            p.dot(36.2+len(ids)*3.8,y,co,4.2)
            small(p,63,y,len(ids),ink,True)
            for j in range(6):
                positions=Rk[ids,j]
                assert np.all(positions<=175) or np.all(positions>175)
                xx=70.65+15.9*j
                p.box(xx,y-1.71,9.35,3.42,baseblue if h[j]=='1' else '#EDF1F3')
                if h[j]=='1':
                    for r0,b in enumerate(ids):
                        px=xx+Rk[b,j]*9.35/175
                        p.dot(px,y+(r0-(len(ids)-1)/2)*.63,fcol[fam[b]],2.22,'o','white',.18)
    if k==2:
        heading(p,35.41,24.15,'States by class')
        heading(p,70.79,24.15,'Cell-state IDs')
    if k==6:
        for f in range(7):p.dot(38.54+6.48*f,24.05,fcol[f],5.97,'s')
        small(p,84.25,24.15,'n',ink,True)
        heading(p,90.57,24.15,'Cell-state IDs')
    if k==8:
        heading(p,36.2,24.15,'States')
        for j in range(6):
            small(p,75.34+15.9*j,24.13,S[j],ink,True)
            scale(p,70.65+15.9*j,119.23,9.35,[0,175])
        small(p,L,121.56,'First rank within budget',mid,ha='left')
def allstates(p):
    method_key(p,18.29)
    for side,(xx,w) in enumerate(width_by(2)):
        a=by_pattern[:5] if not side else by_pattern[5:]
        tx=xx+1.59
        small(p,tx,24.2,'n',ink,True)
        for j in range(6):small(p,xx+8.56+j*4.52,24.15,S[j],mc[j] if not j else ink,True)
        heading(p,xx+36.47,24.12,'Cell state')
        y=29.24
        for h in a:
            ids=idx(h);rows=len(ids)
            midy=y+(rows-1)*2.35
            incidence(p,xx+8.56,midy,h,4.52,False)
            small(p,tx,midy,rows,ink,True)
            for ii in ids:
                p.box(xx+35.08,y-1.93,1.35,3.86,fcol[fam[ii]])
                small(p,xx+37.75,y,IDs[ii],ink,True,'left',6.25)
                name=v.index[ii].split(' (')[-1][:-1].replace('CD8+ CXCL13+ prolif','Cycling CD8+ CXCL13+')
                small(p,xx+50.6,y,name,mid,ha='left',fs=6.24)
                y+=4.7
            p.rule(xx,y-2.38,xx+w,y-2.38,pale,.46)
def render(i):
    k=i-61
    hh=[114,130,127,129,137,117,127,137,133,119][k]
    p=Plate('C',i,hh,titles[2],'39 states in 18 intersections')
    families_key(p,12.68)
    if k in [2,6,8]:horizontal(p,k)
    elif k==3:allstates(p)
    else:vertical(p,k)
    linekey(p,hh-3.72)
    p.finish()
if __name__=='__main__':
    for i in args():render(i)
