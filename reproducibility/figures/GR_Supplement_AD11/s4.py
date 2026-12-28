"""Heart. A quadrant always refers to a fold, never to cell frequency."""
from sheet import *
def quarters(p,x,y,flags,col,r=1.48):
    for j,flag in enumerate(flags):
        a=np.linspace(j*np.pi/2,(j+1)*np.pi/2,17)-np.pi
        path=[p.tr(x,y)]+[p.tr(x+r*np.cos(u),y+r*np.sin(u)/Z) for u in a]
        p.fig.add_artist(Polygon(path,fc=col if flag else '#DFE6EA',ec='white',lw=.26,
                                transform=p.fig.transFigure,zorder=1))
def matrix(p):
    head(p,0,0,sub='20% group budget')
    for i in range(4):
        quarters(p,85+10.24*i,4.63/Z,np.arange(4)==i,sky,1.68)
        txt(p,87.6+10.24*i,4.63/Z,'F'+str(i+1))
    families=[[('Lymphoid',['Lymphoid']),('Myeloid',['Myeloid'])],
              [('Myocardial',['Atrial_Cardiomyocyte','Ventricular_Cardiomyocyte']),
               ('Vascular',['Endothelial','Pericytes','Smooth_muscle_cells']),
               ('Stromal and neural',['Adipocytes','Fibroblast','Neuronal'])]]
    shown=[]
    for j,(x,w) in enumerate(width_by(2,3.1,5.24)):
        dx=9.04
        for k,s in enumerate('SFDEKG'):
            center(p,x+26.13+k*dx,12.17,s,mc[k],True,6.97)
        yy=12.17
        for g,(title,lines) in enumerate(families[j]):
            if g:yy+=4.47
            txt(p,x,yy,title,teal,True,fs=6.86)
            if g:p.rule(x+24,yy,x+w,yy,line,.48)
            for ln in lines:
                for state in sorted(heart.loc[heart.lineage==ln,'state'].unique()):
                    shown.append(state)
                    yy+=4.01 if not j else 4.21
                    emph=state==mp.state.iloc[0]
                    if emph:p.box(x,yy-1.96,w,3.92,baseblue)
                    txt(p,x+1,yy,state.replace('Ø','P').replace('_',' '),ink,emph,fs=6.41)
                    for k,method in enumerate(m):
                        quarters(p,x+26.13+dx*k,yy,hf[method].loc[state,folds],mc[k])
    assert len(shown)==33 and set(shown)==set(hf.index)
    method_key(p,94.54)
def omissions(p):
    y=97.36;head(p,1,y)
    p.dot(100,y+4.63/Z,'white',4.41,'o',mid,.61)
    txt(p,102.47,y+4.63/Z,'All four folds')
    key2(p,124.67,y+4.63/Z,shared,'Three retained folds','D')
    left=26.2
    for j,f in enumerate(folds):
        x=left+34.26*j;w=28.13
        center(p,x+w/2,y+12.58,'Omit F'+str(j+1),b=True,fs=7.11)
        for n in [0,2,4,6,8]:p.rule(x+w*n/8,y+15.92,x+w*n/8,y+45.07,pale,.48)
        for k,method in enumerate(m):
            z=omit[(omit.omitted==f)&(omit.method==method)].iloc[0]
            yy=y+18.21+4.92*k
            if not j:txt(p,L,yy,method,sky if k==0 else ink,not k,fs=6.49)
            a=x+w*z.all_four/8;b=x+w*z.all_three_retained/8
            p.rule(a,yy-.86,b,yy+.86,mid,.73)
            p.dot(a,yy-.86,'white',3.87,'o',mid,.62)
            p.dot(b,yy+.86,shared,3.66,'D')
        scale(p,x,y+45.24,w,[0,2,4,6,8])
    center(p,90.8,y+52.67,'States covered in every retained fold (of 33)',b=True,fs=7.01)
def cellmaps(p):
    y=153.3
    head(p,2,y)
    for x,c,lab,mk in [(86,shared,'Qualifying','o'),(104,ochre,'Encounter only','^'),(126,grey,'Outside budget','s')]:
        key2(p,x,y+4.64/Z,c,lab,mk)
    xx=(-17,-11);yy=(-14.3,-8.3)
    for k,(x,w) in enumerate(width_by(4,3.1,4.15)):
        f=folds[k]
        d=mp[mp.unit==f];bg=heartbg[heartbg.unit==f]
        assert d.x.between(*xx).all() and d.y.between(*yy).all()
        n=int(d.S.sum());qual=int((d.qualifies&d.S).sum())
        caption(p,x,y+12.19,w,'Fold '+str(k+1),str(len(d))+' cells')
        marks=[(~d.S,grey,'s'),(d.S&~d.qualifies,ochre,'^'),(d.S&d.qualifies,shared,'o')]
        for z,(lx,ly,side) in enumerate([((-18.25,14.4),(-15.8,16.85),30.2),(xx,yy,22.38)]):
            h=y+(15.6 if not z else 47.01)
            a=p.ax(x+(w-side)/2,h,side,side)
            a.set(xlim=lx,ylim=ly)
            bg0=bg[bg.x.between(*lx)&bg.y.between(*ly)]
            a.scatter(bg0.x,bg0.y,s=[.41,1.41][z],c=fog,lw=0,rasterized=True)
            for mask,col,mk in marks:
                a.scatter(d.x[mask],d.y[mask],s=[2.22,9.36][z],c=col,edgecolor='white',lw=[.09,.28][z],marker=mk)
            if z:p.box(x+(w-side)/2,h,side,side,'none',line,.48,z=4)
            else:
                a.add_patch(Rectangle((xx[0],yy[0]),6,6,fc='none',ec=mid,lw=.59,zorder=4))
                for u in range(2):
                    p.rule(x+(w-side*Z)/2+side*Z*(xx[u]-lx[0])/32.65,h+side*(ly[1]-yy[0])/32.65,
                           x+(w-22.38*Z)/2+22.38*Z*u,y+47.01,line,.49,rule)
        a=x+1.52
        for sel,col,mk in marks[::-1]:
            b=(w-3.04)*sum(sel)/len(d)
            if b:p.box(a,y+72.02,b,1.93,col)
            a+=b
        center(p,x+w/2,y+77.34,f'{qual}/{n} qualifying',ink,True,7.03)
if __name__=='__main__':
    p=start(4)
    matrix(p);omissions(p);cellmaps(p);end(p)
