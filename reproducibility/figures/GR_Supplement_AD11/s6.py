"""Numerical and timing checks, not biological evaluation."""
from sheet import *
from matplotlib.colors import LinearSegmentedColormap
def efficiency_key(p,y):
    key2(p,78.21,y+4.66/Z,grey,'Dense','s')
    key2(p,95.62,y+4.66/Z,sky,'Sparse')
def axes(p,x,y,w,h,limits,logticks,loglabs,lab):
    a=p.ax(x,y,w,h)
    a.set_yscale('log')
    paper(a,(72,952),limits,list(graph.group_count),logticks)
    a.set_yticklabels(loglabs)
    a.minorticks_off()
    a.grid(axis='y',lw=.41,c=pale)
    a.set_ylabel(lab,labelpad=2.5,fontsize=6.86)
    a.set_xlabel('Review groups',labelpad=2.69,fontsize=6.82)
    return a
def storage(p):
    head(p,0,0,sub='32 neighbors per group')
    efficiency_key(p,0)
    caption(p,L,12.68,51.7,'Kidney graph','663 groups')
    low=blocks.pivot(index='query_block',columns='candidate_block',values='retained_pct').sort_index()
    cmap=LinearSegmentedColormap.from_list('slots',['#F5F8F9','#A1D6CE',shared,'#084357'])
    a=p.ax(13.49,17.79,34.29,34.29)
    paper(a,(.5,21.5),(21.5,.5),[1,6,11,16,21],[1,6,11,16,21])
    a.imshow(low.to_numpy(),cmap=cmap,vmin=0,vmax=26,extent=(.5,21.5,21.5,.5),interpolation='nearest',rasterized=True)
    a.set_ylabel('Query block',labelpad=1.69,fontsize=6.7)
    a.set_xlabel('Candidate block',labelpad=1.86,fontsize=6.7)
    cb=p.ax(6.62,62.55,18.39,1.89)
    cb.imshow(np.linspace(0,26,300)[None,:],vmin=0,vmax=26,cmap=cmap,aspect='auto')
    txt(p,5.79,63.5,'0',mid,ha='right')
    txt(p,25.88,63.5,'26',mid)
    txt(p,30.84,63.5,'Retained slots (%)',mid)
    caption(p,59,12.68,58.72,'Calculated array storage')
    a=axes(p,71.64,17.79,43.83,37.33,(.045,9),[.0625,.25,1,4],['1/16','1/4','1','4'],'Size (MiB)')
    for k,name in enumerate(['dense_similarity_bytes','sparse_neighbor_bytes']):
        a.plot(graph.group_count,graph[name]/2**20,marker='so'[k],color=[grey,sky][k],ms=4.27,lw=.92,mec='white',mew=.24)
    x=122.07
    caption(p,x,12.68,R-x,'Dense / sparse')
    for i,g in enumerate(graph.itertuples()):
        y=21.18+8.08*i
        txt(p,x,y,str(g.group_count),mid)
        for n in range(14):
            p.box(x+6.61+n*1.64,y-1.43,1.32,2.86,shared if n<g.analytical_storage_reduction else pale)
        txt(p,R,y,f'{g.analytical_storage_reduction:d}×',ink,True,'right',6.79)
    center(p,x+(R-x)/2,61.68,'Storage ratio by size',mid)
def pairs(p):
    y=67.29
    head(p,1,y,sub='Three pairs per size')
    efficiency_key(p,y)
    caption(p,L,y+12.55,75.9,'Runtime per input')
    caption(p,83.6,y+12.55,R-83.6,'Runtime ratio')
    a=axes(p,16.03,y+18.66,60.48,37.99,(.008,7),[.01,.1,1,5],['0.01','0.1','1','5'],'Time (s)')
    b=axes(p,96.45,y+18.66,60.48,37.99,(.77,32),[1,2,4,8,16],['1','2','4','8','16'],'Dense / sparse')
    b.axhline(1,c=mid,lw=.67,ls=rule)
    med=tim.groupby('group_count').speedup.median()
    b.plot(med.index,med,c=shared,lw=.97)
    for n,df in tim.groupby('group_count'):
        for i,r0 in enumerate(df.sort_values('seed').itertuples()):
            xpos=n+35*(i-1)
            a.plot([xpos-7.6,xpos+7.6],[r0.frozen_seconds,r0.sparse_seconds],color=line,lw=.71)
            for j,v in enumerate([r0.frozen_seconds,r0.sparse_seconds]):
                a.plot(xpos+7.6*(2*j-1),v,marker='so'[j],c=[grey,sky][j],ms=[2.87,2.89][j],mec='white',mew=.24)
            b.plot(n+[-39,-21,23][i],r0.speedup,marker='o',mfc='white',mec=mid,mew=.51,ms=2.86)
        b.plot(n,med[n],marker='D',mfc=shared,mec='white',mew=.34,ms=3.9)
        b.text(n-(34 if n==256 else 0),1.47 if n<=256 else med[n]*1.35,f'{med[n]:.2f}',size=6.36,color=ink,va='bottom',ha='center',weight='bold',clip_on=False)
    p.dot(131.36,y+12.55,'white',4.3,'o',mid,.65)
    txt(p,133.63,y+12.55,'Pair')
    key2(p,146.26,y+12.55,shared,'Median','D',4.01)
def preserved(p):
    y=135.18
    head(p,2,y,r=89.36)
    head(p,3,y,x=94.38)
    txt(p,L,y+13.29,'Input',ink,True)
    center(p,24.97,y+13.29,'Groups',ink,True)
    key2(p,37.63,y+13.29,grey,'Dense','s')
    key2(p,55.09,y+13.29,sky,'Sparse')
    center(p,83.57,y+13.29,'Ratio',ink,True)
    key2(p,97.01,y+13.29,sky,'Marginal gain')
    key2(p,119.61,y+13.29,grey,'Objective','D')
    txt(p,R,y+4.58/Z,'11/11 orders matched',teal,True,'right',6.57)
    x=33.33;w=41.67
    seconds=lambda z:x+w*(np.log10(z/.03)/np.log10(10/.03))
    er=lambda z:96.55+62.14*z/2.4
    names=['Oral F'+str(i+1) for i in range(4)]+['Heart F'+str(i+1) for i in range(4)]+['Kidney','Muscle','Colorectal']
    dy=6.44;yy=y+19.62
    for x0,x1 in [(L,89.36),(94.38,R)]:
        p.box(x0,yy+3.5*dy,x1-x0,4*dy,light)
    times=[.05,.1,.5,1,5]
    errs=[0,.5,1,1.5,2]
    for u in [*[seconds(v) for v in times],*[er(v) for v in errs]]:
        p.rule(u,yy-2.97,u,yy+10.5*dy,pale,.52)
    for i,g in enumerate(real.itertuples()):
        row=yy+i*dy
        txt(p,L,row,names[i],ink,fs=6.62)
        center(p,24.97,row,g.group_count,mid)
        a=seconds(g.frozen_seconds);b=seconds(g.sparse_seconds)
        p.rule(a,row,b,row,line,1.22)
        p.dot(a,row,grey,4.61,'s')
        p.dot(b,row,sky,4.87,'o')
        txt(p,89.02,row,f'{g.speedup:.2f}×',ink,True,'right',6.63)
        p.dot(er(g.marginal_error*1e16),row-.96,sky,4.81)
        p.dot(er(g.objective_error*1e16),row+.96,grey,4.24,'D')
    for f,vs,left,right in [(seconds,times,x,x+w),(er,errs,er(0),er(2.4))]:
        y1=yy+10.5*dy
        p.rule(left,y1,right,y1,line)
        for v in vs:
            p.rule(f(v),y1,f(v),y1+.82,mid)
            center(p,f(v),y1+2.98,str(v),mid,fs=6.33)
    center(p,x+w/2,230.69,'Time (s)',ink,True,6.79)
    txt(p,142.07,230.79,'Maximum absolute difference (×10',ink,True,'right',6.92)
    txt(p,142.21,229.62,'−16',ink,True,fs=6.25)
    txt(p,146.25,230.79,')',ink,True,fs=6.92)
if __name__=='__main__':
    for source,columns in [(tim,['frozen_seconds','sparse_seconds','speedup']),
                           (real,['frozen_seconds','sparse_seconds','speedup']),
                           (graph,['dense_similarity_bytes','sparse_neighbor_bytes'])]:
        vals=source[columns].to_numpy()
        if np.any(vals<=0) or not np.isfinite(vals).all():
            raise ValueError('All log-scale values must be finite and strictly positive.')
    p=start(6)
    storage(p);pairs(p);preserved(p);end(p)
