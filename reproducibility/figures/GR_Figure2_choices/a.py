"""Oral atlas panels. Every layer uses the archived embedding, never a fitted layout."""
from style import *
X,Y=a.umap1.to_numpy(),a.umap2.to_numpy()
T=np.stack([(a.label==s).to_numpy() for s in case])
S=np.stack([np.ones(len(X),bool),a.early_scRIVE,a.early_FacilityLocation]).astype(bool)
N=(T[None,:,:]&S[:,None,:]).sum(axis=2)
tot=['All query cells','scRIVE','FacilityLocation']
caps=['32,000 cells   /   28 donors','235 groups   /   4,956 cells','235 groups   /   4,294 cells']
focus=[(3.8,8.3,12.6,18.5),(16,22,-2.6,3.5),(.6,3.5,11,15)]
focus+=[(.32,8.6,10.8,18.65)]
limits=(-12.5,26,-17.1,19.5)
def amap(p,x,y,w,h,j,area=limits,only=None,boxes=(),ticks=False,label=False,mask=None):
    ax=p.ax(x,y,w,h,not ticks,group=area)
    use=S[j] if mask is None else mask
    u,v,r,s=area
    ax.set(xlim=(u,v),ylim=(r,s),aspect='equal')
    crop=(X>=u)&(X<=v)&(Y>=r)&(Y<=s)
    if ticks:
        ax.set_xticks([-10,0,10,20]); ax.set_yticks([-10,0,10])
        if j:ax.set_yticklabels([])
        else:ax.set_ylabel('UMAP 2',labelpad=1)
        ax.set_xlabel('UMAP 1',labelpad=1)
    def layer(sub,size,clr,z):
        ii=crop&sub
        ax.scatter(X[ii],Y[ii],s=size,c=clr,linewidths=0,rasterized=True,zorder=z)
    scale=(min(w,h)/36)**1.2 if area==limits else min(4,h/5)
    layer(crop,.72*scale,'#D8DFE3',1)
    if j>0 or mask is not None:layer(use&~(T.any(0) if only is None else T[only]),1.12*scale,'#818D95',2)
    for t in range(3) if only is None else [only]:
        layer(T[t]&use,2.0*scale,colors[t],3)
    for g in boxes:
        xx,xx2,yy,yy2=focus[g]
        ax.add_patch(Rectangle((xx,yy),xx2-xx,yy2-yy,facecolor='none',edgecolor=mid,linewidth=.57,zorder=5))
    if area!=limits:
        ax.add_patch(Rectangle((u,r),v-u,s-r,facecolor='none',edgecolor=line,lw=.7,zorder=5))
    if label:
        for t,at,xy,side in [(0,(7.45,16),(10.8,16.1),'left'),(1,(20,-1),(23,-9),'right'),(2,(1.2,13),(-.6,10.8),'right')]:
            ax.annotate(['Mast','DC','Mel'][t],at,xy,color=colors[t],weight='bold',ha=side,va='center',
                        fontsize=6.8,arrowprops=dict(arrowstyle='-',lw=.62,color=colors[t],shrinkA=.8,shrinkB=0),zorder=9)
def headings(p,centres,y):
    for j,x in enumerate(centres):
        p.text(x,y,tot[j],8.1,True,navy if j==1 else ink)
        p.text(x,y+4,caps[j],6.9,col=mid)
def keyline(p,y,short=False):
    for i,(x,lab,col) in enumerate(zip([4,31,66,98,134],
        ['Mast cells','Dendritic cells','Melanocytes','Other reviewed','Background'],colors+['#818D95','#D8DFE3'])):
        if short and i<3:lab=['Mast cells','Dendritic (DC)','Melanocytes'][i]
        p.dot(x,y,col,4.7)
        p.text(x+2,y,lab,6.85,ha='left')
def compass(p,x,y):
    p.rule(x,y,x+4,y,mid,.65)
    p.rule(x,y,x,y-4,mid,.65)
    p.text(x+4.7,y,'1',6.4,col=mid,ha='left')
    p.text(x,y-5.4,'2',6.4,col=mid)
    p.text(x+3.2,y+3,'UMAP',6.2,col=mid)
def panel(i):
    H=[0,71,63,71,83,85,84,82,83,80,84,83,83,82,90,91,87,92,88,85,88][i]
    p=Plate('A',i,H,'Oral cell populations at a 20% review budget','Four query folds')
    cx=[27.5,81.5,135.5]
    headings(p,cx,11.25)
    if i==14:
        for t in range(3):
            y=18+21*t
            for j,x in enumerate(cx):
                amap(p,x-10.7,y,21.4,20,j,only=t)
                p.text(x+11.6,y+9,N[j,t],7.3,True,colors[t],'left')
                p.rule(x-14,y+2,x-14,y+17,colors[t],1.25)
        keyline(p,H-3.3)
        return p.finish()
    if i==15:
        for j,x in enumerate(cx):
            amap(p,x-16.5,18,33,31,j,boxes=(3,1))
            for t,g in enumerate([3,1]):
                u,v,r,s=focus[g]
                amap(p,x-23+24*t,55,22,21,j,focus[g])
                p.text(x-11.6+24*t,52,['Mast / Mel','DC'][t],6.8,True)
            p.text(x,79.7,'  /  '.join(str(x) for x in N[j]),7.3,True)
        keyline(p,86.9,True)
        return p.finish()
    if i==17:
        for x,j in zip(cx,range(3)):
            amap(p,x-14,17.3,28,26.5,j,boxes=(3,1))
            for l,g in enumerate([3,1]):
                amap(p,x-20+21*l,47,19,18,j,focus[g])
            for t in range(3):
                ypos=69+t*4.8
                p.text(x-20,ypos,names[t],6.65,ha='left')
                p.rule(x+.5,ypos,x+12.5,ypos,pale,2.1)
                p.rule(x+.5,ypos,x+.5+12*N[j,t]/N[0,t],ypos,colors[t],2.1)
                p.text(x+20,ypos,N[j,t],7.0,True,ha='right')
        compass(p,3.6,38.6)
        p.text(81.5,83.6,'Annotated cells   /   bars scaled to each query total',6.7,col=mid)
        keyline(p,88.8)
        return p.finish()
    h={1:34,2:38,3:36,4:36,5:36,6:36,7:36,8:35,9:36,10:35,11:35,12:34,13:35,16:33,18:35,19:35,20:35}.get(i,35)
    boxset={4:(2,),5:(3,),6:(1,),7:(0,1,2),20:(0,1,2)}.get(i,())
    for j,x in enumerate(cx):
        amap(p,x-h*.53,18,h*1.06,h,j,boxes=boxset,ticks=i==1,label=(j==0 and i in [2,3,8,10,13,16,18,19]))
    if i!=1:compass(p,2 if i==2 else 3.6,18+h-4)
    if i in [1,2]:
        keyline(p,H-3.6)
    elif i==3:
        for j,x in enumerate(cx):
            for t in range(3):
                u=x-16+16*t
                p.dot(u-3.8,58.8,colors[t],4.5)
                p.text(u-1.7,58.8,N[j,t],7.5,True,ha='left')
        keyline(p,67)
    elif i==6:
        for j,x in enumerate(cx):
            amap(p,x-21,55.6,17,17,j,focus[1])
            p.text(x+10,58,'Dendritic cells',6.85,True,colors[1])
            p.text(x+10,63.2,f'{N[j,1]} of {N[0,1]}',7.4,True)
            for u,uid in enumerate(n.index):
                mask=T[1]&(a.unit_id==uid).to_numpy()
                frac=(mask&S[j]).sum()/mask.sum()
                pos=x+.5+6.6*u
                p.rule(pos,68,pos+4.9,68,pale,3.2)
                p.rule(pos,68,pos+4.9*frac,68,colors[1],3.2)
                p.text(pos+2.45,72.3,'F'+str(u+1),6.3)
        keyline(p,H-4)
    elif i in (4,5):
        g=boxset[0]
        for j,x in enumerate(cx):
            amap(p,x-19,56,17,16,j,focus[g])
            for l,t in enumerate([0,2] if g==3 else [g]):
                y=61+l*5 if g==3 else 64
                p.text(x+.5,y,['Mast','DC','Mel'][t] if g==3 else names[t],6.8,True,colors[t],'left')
                p.text(x+23.6,y,N[j,t],7.3,True,ha='right')
        keyline(p,H-4)
    elif i in (7,20):
        for j,x in enumerate(cx):
            for t in range(3):
                u=x-16+16*t
                amap(p,u-7,56,14,13.7,j,focus[t])
                p.text(u,73.3,N[j,t],7.3,True,colors[t])
                if i==20:
                    p.rule(u-6,78,u+6,78,pale,2.8)
                    p.rule(u-6,78,u-6+12*N[j,t]/N[0,t],78,colors[t],2.8)
        keyline(p,H-3.2)
    elif i==9:
        for t,x in enumerate(cx):
            p.text(x,57,names[t],7.1,True,colors[t])
            for j in [1,2]:
                fr=N[j,t]/N[0,t]
                s=1 if j==2 else -1
                p.rule(x,62,x+s*21,62,pale,.66)
                p.rule(x,62,x+s*21*fr,62,colors[t],1.2)
                p.dot(x+s*21*fr,62,colors[t],4,'o' if j==1 else 's')
                p.text(x+12*s,66.2,N[j,t],7.1,True)
            p.rule(x,60.5,x,63.5,mid,.5)
        p.text(81.5,71.5,'Left, scRIVE      /      Right, FacilityLocation      /      Length relative to the query total',6.65,col=mid)
        keyline(p,H-3.3)
    elif i in (8,10,11):
        for j,x in enumerate(cx):
            for t in range(3):
                y=56.5+4.85*t
                value=N[j,t]
                if i==11:
                    value=a.loc[T[t]&S[j],'donor_id'].nunique()
                p.text(x-22,y,names[t],6.6,ha='left')
                left=x-3; frac=value/(N[0,t] if i!=11 else 28)
                p.rule(left,y,left+14,y,pale,3.1 if i!=9 else .7)
                if i==9:
                    p.rule(left,y,left+14*frac,y,colors[t],.95)
                    p.dot(left+14*frac,y,colors[t],3.7)
                else:p.rule(left,y,left+14*frac,y,colors[t],3.1)
                p.text(x+22,y, f'{100*frac:.1f}%' if i==10 else value,7,True,ha='right')
        p.text(81.5,71.9,'Donors with annotated cells  /  28' if i==11 else 'Fraction of all query cells of each type' if i==10 else 'Annotated cells   /   bars scaled to each query total',6.7,col=mid)
        keyline(p,H-3.4)
    elif i in (12,13):
        for j,x in enumerate(cx):
            for u in range(4):
                p.text(x-9+9*u,54.3,'F'+str(u+1),6.6,True)
            for t in range(3):
                y=59+t*4.8
                p.text(x-23,y,['Mast','DC','Mel'][t],6.6,True,colors[t],'left')
                for u,uid in enumerate(n.index):
                    fold=T[t]&(a.unit_id==uid).to_numpy()
                    num=(fold&S[j]).sum()
                    u0=x-9+u*9
                    if i==12:
                        p.box(u0-4.2,y-2,8.4,4,wash(colors[t],.06+.38*num/max(fold.sum(),1)))
                        p.text(u0,y,num,6.6)
                    else:
                        p.rule(u0-3.6,y,u0+3.6,y,pale,3)
                        p.rule(u0-3.6,y,u0-3.6+7.2*num/max(fold.sum(),1),y,colors[t],3)
        p.text(81.5,73.5,'Annotated cells by query fold' if i==12 else 'Share of each type per fold  (0 to 100%)',6.7,col=mid)
        keyline(p,H-3.2,True)
    elif i==16:
        pieces=[S[1]&~S[2],S[1]&S[2],S[2]&~S[1]]
        for mask,x,title in zip(pieces,cx,['scRIVE only','Both queues','FacilityLocation only']):
            p.text(x,54,title,7.2,True)
            amap(p,x-11,56,22,21,1,mask=mask)
            p.text(x+13,66,f'{mask.sum():,}',7.1,True,ha='left')
        keyline(p,83.5)
    elif i in (18,19):
        for t,x in enumerate(cx):
            p.text(x,57,names[t],7.3,True,colors[t])
            if i==18:
                masks=[S[1]&~S[2],S[1]&S[2],S[2]&~S[1]]
                for z,mask in enumerate(masks):
                    left=x-15+15*z
                    p.text(left,62,['S only','Both','F only'][z],6.6)
                    ct=(T[t]&mask).sum()
                    p.text(left,71,ct,7.4,True)
                    p.rule(left-6.8,66.3,left+6.8,66.3,pale,3)
                    p.rule(left-6.8,66.3,left-6.8+13.6*ct/N[:,t].max(),66.3,colors[t],3)
            else:
                for j,l in enumerate(['scRIVE','FacilityLocation'],1):
                    y=59.7+j*5
                    p.text(x-24,y,l,6.7,j==1,ha='left')
                    p.rule(x-4,y,x+14,y,pale,2.7)
                    p.rule(x-4,y,x-4+18*N[j,t]/N[0,t],y,colors[t],2.7)
                    p.text(x+23,y,N[j,t],7,True,ha='right')
        p.text(81.5,H-9,'Cells in selected groups   /   S, scRIVE     F, FacilityLocation' if i==18 else 'Annotated cells in selected groups   /   scale relative to each query total',6.8,col=mid)
        keyline(p,H-3.3)
    p.finish()
if __name__=='__main__':
    for i in args():panel(i)
