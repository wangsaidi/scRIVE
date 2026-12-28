"""A68, B68, C64 with C65 partitions and D69, reset at print scale."""
from sheet import *
from a import scatter
from b import step
from c import incidence,idx
from crc import map0,lateid,lateN,lateR,order0,sid,labels0,gcol
from verify import A,nkey,IDs,fam,families,HIT,total,by_pattern
def a(p):
    head(p,0,0,r=72.2)
    for x,co,s,mk in zip([4.27,18.63,35.11,53.47],[shared,sky,grey,ochre],['Both 23','S only 6','F only 6','Neither 10'],'o^sD'):
        key2(p,x,12.02,co,s,mk)
    ax=scatter(p,11.25,16.14,36.13,39.67,s=7.95,tag='full')
    ax.set_ylabel('FacilityLocation rank',fontsize=6.5,labelpad=1.78)
    ax.set_xlabel('scRIVE rank',fontsize=6.5,labelpad=1.58)
    center(p,61,19.45,'Shared',ink,True)
    scatter(p,53.22,23.18,18.04,26.68,(0,175),(0,175),s=6.27,tag='zoom')
    center(p,62,57.17,'Ranks 1-175',mid,fs=6.24)
    for j in range(2):
        x=L+j*35.69
        rows=np.flatnonzero(nkey==j+1)
        rows=rows[np.argsort(A[rows,j])]
        txt(p,x,68.34,['S only','F only'][j],mc[j],True)
        u=x+10.88;w=21.63
        p.box(u,70.61,w*175/874,24.03,baseblue)
        for i,r0 in enumerate(rows):
            yy=72.0+4.0*i
            txt(p,x,yy,IDs[r0],fs=6.22)
            aa,bb=u+w*A[r0]/874
            p.rule(aa,yy,bb,yy,line,.68)
            p.dot(aa,yy,sky,3.57);p.dot(bb,yy,grey,3.22,'D')
        scale(p,u,95.02,w,[0,874])
    key2(p,18.3,68.3,sky,'scRIVE')
    key2(p,50.2,68.3,grey,'FacilityLocation','D')
def b(p):
    head(p,1,0,x=76.6,sub='175 of 874 groups')
    for j in range(6):
        x=76.63+j%2*42.92;y=11.93+30.39*(j//2)
        txt(p,x,y,m[j],mc[j] if not j else ink,True,fs=6.94)
        txt(p,x+40.05,y,f'{total[j]} / 78',mid,True,'right',6.55)
        top=y+2.87
        step(p,x+3.61,top,16.64,14.84,j,874,3)
        for f in range(7):
            vals=HIT[fam==f,j]
            a=x+23.19
            for k in range(len(vals)):
                p.box(a+k*.695,top+f*3.35,.60,2.55,fcol[f] if k<vals.sum() else wash(fcol[f],.16))
            txt(p,x+40.35,top+f*3.35+1.28,f'{vals.sum()}/{len(vals)}',mid,ha='right',fs=6.22)
    txt(p,76.6,100.61,'States covered by group rank',mid,fs=6.35)
    txt(p,159.9,100.61,'By state class',mid,ha='right',fs=6.35)
def c(p):
    y=103.46
    head(p,2,y,sub='39 states in 18 intersections')
    for xx,lab,col in zip([4.15,25.74,43.08,72.42,86.71,110.32,131.07],families,fcol):key(p,xx,y+11.83,col,lab)
    for x,code,co,label in zip([L,42.99,83.34,123.33],['11','10','01','00'],[shared,sky,grey,ochre],['Both   23','S only   6','F only   6','Other queues   4']):
        w=36.31
        txt(p,x,y+16.16,label,co,True,fs=6.38)
        group=np.flatnonzero(np.array([s[:2]==code for s in s2.patterns])&HIT.any(1))
        for k,f in enumerate(np.sort(fam[group])):p.box(x+(21 if code=='00' else 13.64)+.956*k,y+15.1,.862,2.1,fcol[f])
    # Order intact intersections by S/F membership. A 19/20 split never breaks a set.
    pats=sorted(by_pattern,key=lambda h:['11','10','01','00'].index(h[:2]))
    assert sum(len(idx(q))for q in pats[:6])==20
    for col,(left,w) in enumerate(width_by(2)):
        x=left+.44
        center(p,x+1.36,y+20.39,'n',mid,True,6.3)
        for j in range(6):center(p,x+6.03+3.08*j,y+20.39,'SFDEKG'[j],mc[j],True,6.33)
        txt(p,x+25.85,y+20.39,'Cell state',ink,True,fs=6.49)
        yy=y+23.65
        for h in (pats[:6] if not col else pats[6:]):
            rows=idx(h);midy=yy+(len(rows)-1)*1.785
            center(p,x+1.36,midy,len(rows),ink,True,6.28)
            incidence(p,x+6.03,midy,h,3.08,False)
            for j in rows:
                p.box(x+23.45,yy-1.05,1.21,2.1,fcol[fam[j]])
                txt(p,x+25.87,yy,IDs[j],ink,True,fs=6.26)
                name=s2.v.index[j].split(' (')[-1][:-1].replace('CD8+ CXCL13+ prolif','Cycling CD8+ CXCL13+')
                txt(p,x+40.37,yy,name,mid,fs=6.26)
                yy+=3.57
            p.rule(x,yy-1.805,left+w,yy-1.805,pale,.42)
def d(p):
    y=199.65
    head(p,3,y,sub='Source t-SNE')
    for num,(x,w) in enumerate(width_by(6,gutter=2.42)):
        j=order0[num];cx=x+w/2
        center(p,cx,y+11.62,sid[j],gcol(j),True,6.93)
        map0(p,cx-9.41,y+13.27,18.82,[j],'all',boxes=True)
        n=map0(p,cx-5.31,y+33.00,10.62,[j],'window',focus=j)
        center(p,cx,y+45.98,f'{n}/{lateN[j]}',ink,True,6.28)
    x0=51.9;cw=(R-x0)/6
    txt(p,L,y+50.46,'Atlas annotation',ink,True)
    for j in range(6):
        center(p,x0+(j+.5)*cw,y+50.46,m[j],sky if j==0 else ink,True,6.21)
    for r,j in enumerate(order0):
        yy=y+54.34+3.43*r
        txt(p,L,yy,sid[j],gcol(j),True,fs=6.32)
        txt(p,17.5,yy,labels0[j].replace(' / ', '/'),fs=6.22)
        for a,v in enumerate(lateR[j]):
            best=v==min(lateR[j])
            p.box(x0+a*cw+.16,yy-1.66,cw-.32,3.32,mc[a] if best else wash(mc[a],.092))
            center(p,x0+(a+.5)*cw,yy,v,'white' if best else ink,best,6.41)
if __name__=='__main__':
    p=start(2)
    for fn in [a,b,c,d]:fn(p)
    end(p)
