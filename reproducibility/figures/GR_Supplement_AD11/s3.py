"""Kidney review. All plotted fractions retain their own type-specific denominators."""
from sheet import *
renalNames=['Podocytes','Parietal epithelial cells','Interstitial pericytes','Thin ascending limb','Thin descending limb','Papillary tip cells','B cells','Plasma cells','Conventional DCs','Mast cells','Neutrophils','Non-classical monocytes','Mononuclear phagocytes','Alt.-activated macrophages']
def upper(p):
    head(p,0,0,sub='133 of 663 groups')
    key2(p,102.44,4.62/Z,shared,'Renal')
    key2(p,117.9,4.62/Z,plum,'Immune','^')
    for j,method in enumerate(m):
        xx=13.23+50.54*(j%3);y=12.04+33.01*(j//3)
        block=renal[renal.method==method]
        txt(p,xx,y,method,sky if j==0 else ink,True,fs=7.57)
        txt(p,xx+43.84,y,str(sum(block.seen>0))+' / 14 encountered',mid,ha='right',fs=6.75)
        ax=p.ax(xx,y+3.27,43.87,22.89)
        paper(ax,(-5,90),(-4.8,50),[0,25,50,75],[0,25,50])
        ax.fill_between([0,50,90],0,[0,50,50],color=light,lw=0)
        ax.plot([0,50],[0,50],ls=rule,c=line,lw=.64)
        for f,col,mark in [('Renal',shared,'o'),('Immune',plum,'^')]:
            vals=block[block.family==f].groupby(['seen_pct','qualifying_pct']).size()
            ax.scatter(*np.array(list(vals.index)).T,s=11.24*vals.values,c=col,marker=mark,edgecolors='white',lw=.44,zorder=4,clip_on=False)
    p.text(3.49,43.29,'Targets in qualifying groups (%)',7.06,rotation=90,rotation_mode='anchor')
    center(p,84.5,78.94,'Target cells encountered (%)',b=True,fs=7.04)
def differences(p):
    y=81.16
    head(p,1,y,r=95.82)
    p.dot(5,y+12.42,'white',4.73,'o',mid,.69)
    txt(p,7.43,y+12.42,'Encountered',fs=6.5)
    key2(p,25.94,y+12.42,sky,'Qualifying','D')
    for j,lab in enumerate(m[:2]):center(p,70.9+16.65*j,y+12.42,lab,mc[j],True,6.37)
    start=35.02;w=28.11;top=y+15.74;dy=3.49
    at=lambda val:start+w*(val+60)/100
    for i in [6,7]:p.box(L,top+(i-.5)*dy,92.72,dy,baseblue)
    p.rule(at(0),top-1.56,at(0),top+dy*13.5,line,.61,rule)
    for i,row in enumerate(delta.itertuples()):
        yy=top+dy*i
        p.box(L,yy-1.21,.91,2.42,shared if i<6 else plum)
        txt(p,L+1.83,yy,renalNames[i],ink,i in [6,7],fs=6.31)
        a=at(row.seen_pct);b=at(row.qualifying_pct)
        p.rule(a,yy-.79,b,yy+.79,muted,.93)
        p.dot(a,yy-.79,'white',3.88,'o',mid,.56)
        p.dot(b,yy+.79,sky,3.1,'D')
        for j,method in enumerate(m[:2]):
            rec=renal[(renal.method==method)&(renal.author_label==row.author_label)].iloc[0]
            center(p,70.9+16.65*j,yy,f'{rec.qualifying_cells}/{rec.seen}',ink,i in [6,7],6.33)
    scale(p,start,top+dy*13.79,w,[-60,-20,0,40])
    center(p,33.99,y+70.52,'scRIVE minus FacilityLocation (pp)',mid)
    center(p,79.67,y+70.52,'Qualifying / seen',mid)
def recallplot(p):
    y=81.16;x=100.23
    head(p,2,y,x=x)
    key2(p,x+1.25,y+12.46,shared,'Rare (14)','s')
    key2(p,x+27.4,y+12.46,grey,'Common (10)','s')
    for j,n in enumerate(m):
        yy=y+17.28+j*8.19
        txt(p,x,yy+1.4,n,sky if not j else ink,not j,fs=6.34)
        for f,(nc,co) in enumerate([(14,shared),(10,grey)]):
            row=yy-.22+f*3.45;v=recall.iloc[j,f+1];k=round(v*nc)
            a=x+19.25
            for u in range(nc):
                wid=31.63/nc
                p.box(a+wid*u,row-1.06,wid-.21,2.12,co if u<k else wash(co,.14))
            txt(p,R,row,f'{k}/{nc}',ink,True,'right',6.28)
    scale(p,x+19.25,y+63.92,31.63,[0,50,100])
    center(p,x+33.1,y+70.52,'Cell types covered (%)',mid)
def maps(p):
    y=154.
    head(p,3,y,sub='Source UMAP')
    key2(p,77.87,y+4.65/Z,shared,'Qualifying')
    key2(p,94.73,y+4.65/Z,ochre,'Encounter only','^')
    key2(p,116.22,y+4.65/Z,grey,'Later')
    xy=kid[['x','y']].to_numpy()
    uv=(xy-xy.min(0))/np.ptp(xy,axis=0)
    basis=np.array([[23.9,-2.39],[5.02,8.33]])
    edge=np.array([[0,0],[1,0],[1,1],[0,1]])@basis
    txt(p,L,y+16.56,'Rank',ink,True)
    for i,lab in enumerate(['1-133','134-332','333-663']):
        txt(p,L,y+24.91+12.48*i,lab,mid,i==0,fs=6.27)
    for j,ct in enumerate(['B cell','plasma cell']):
        mask=kid.author_label.eq(ct).values
        midxy=np.median(xy[mask],axis=0)
        lo=midxy-1.66
        xx=17.32+72.74*j
        center(p,xx+34.51,y+11.72,('B cells' if not j else 'Plasma cells')+f'  (n = {mask.sum()})',b=True,fs=7.29)
        p.rule(xx,y+13.76,xx+69.13,y+13.76,line,.49)
        for k,met in enumerate(m[:2]):
            x=xx+k*35.38
            center(p,x+16.97,y+16.46,met,mc[k],True,6.82)
            pos=kid[met].to_numpy()
            q=kid.qualifies.to_numpy()
            a=p.ax(x,y+18.07,33.81,37.14,group='relief'+str(k))
            a.set(xlim=(-.44,33.36),ylim=(-2.51,34.81))
            origins=np.array([24.96,12.48,0])
            for e in edge[2:]:
                a.plot([e[0]]*3,e[1]+origins,ls=rule,color=line,lw=.45)
            for i,(l,h) in enumerate([(1,133),(134,332),(333,663)]):
                shift=[0,origins[i]]
                a.add_patch(Polygon(edge+shift,fc='#F8FAFB',ec=line,lw=.41))
                tx=uv@basis+shift
                a.scatter(*tx.T,s=.39,c=fog,lw=0,rasterized=True,zorder=2)
                sub=mask&(pos>=l)&(pos<=h)
                tags=[(sub,grey,'o')] if i else [(sub&~q,ochre,'^'),(sub&q,shared,'o')]
                for sel,col,mk in tags:
                    a.scatter(*tx[sel].T,s=4.22,c=col,marker=mk,edgecolors='white',lw=.14,zorder=3)
                txt(p,x+34.01,y+20.32+i*12.48,int(sub.sum()),ink,True,'right',6.31)
            crop=(xy>=lo).all(1)&(xy<lo+3.32).all(1)
            win=p.ax(x+.77,y+57.91,18.51,18.51,group='zoom'+str(k))
            win.set(xlim=(lo[0],lo[0]+3.32),ylim=(lo[1],lo[1]+3.32))
            win.scatter(*xy[crop].T,c=fog,s=1.58,lw=0)
            early=mask&(pos<=133)
            for sel,col,mk in [(early&~q,ochre,'^'),(early&q,shared,'o')]:
                win.scatter(*xy[sel&crop].T,c=col,s=7.03,marker=mk,lw=.24,edgecolors='white')
            p.box(x+.77,y+57.91,18.51,18.51,'none',line,.47,z=6)
            center(p,x+26.6,y+62.22,'By 133',mid,fs=6.25)
            center(p,x+26.6,y+67.02,f'{sum(early&q)}/{early.sum()}',ink,True,7.46)
            p.box(x+20.82,y+71.16,11.63,1.21,ochre)
            if sum(early&q):p.box(x+20.82,y+71.16,11.63*sum(early&q)/early.sum(),1.21,shared)
    center(p,86.25,y+79.39,'Qualifying / encountered cells',mid,fs=6.56)
if __name__=='__main__':
    p=start(3)
    upper(p);differences(p);recallplot(p);maps(p);end(p)
