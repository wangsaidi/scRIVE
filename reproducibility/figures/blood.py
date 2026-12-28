"""Figure S7. Render the archived blood comparison; never estimate missing labels."""
from checks import *
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from printlayout import require_matplotlib_panel_alignment
mpl.rcParams.update({'font.family':['Arial','DejaVu Sans'],'font.size':8.1,'axes.linewidth':.5,'pdf.fonttype':42,'axes.spines.top':False,'axes.spines.right':False,'xtick.major.width':.5,'ytick.major.width':.5})
m,s,p=audit(Path(sys.argv[1]))
dark='#151515';slate='#38464F';line='#CFDAE1';blue='#3170A5';grey='#65747D';green='#388E42';purple='#974F9F'
cols=[blue,grey,green,purple]
keys=[S,F,G,R];names=['scRIVE','FacilityLocation','Facility + global','Class rotation'];marks=['o','D','s','^']
H=201;w=163
fig=plt.figure(figsize=(w/25.4,H/25.4),facecolor='white')
def label(x,y,t,b=False,c=dark,ha='left',fs=8.1):fig.text(x/w,1-y/H,t,weight='bold' if b else 'normal',color=c,ha=ha,va='center',fontsize=fs)
def title(y,ch,t):
    label(3,y,ch,True,fs=12);label(8,y,t,True,fs=9.45)
    fig.add_artist(plt.Line2D([3/w,160/w],[1-(y+3.3)/H]*2,lw=.58,color=line,transform=fig.transFigure))
def axes(x,y,width,height):
    a=fig.add_axes([x/w,1-(y+height)/H,width/w,height/H])
    a.set_gid('ax'+str(len(fig.axes)))
    a.spines[['bottom','left']].set_color(grey);a.tick_params(length=2,pad=2,colors=slate)
    return a
def mark(ax,x,y,j):
    ax.plot(x,y,markersize=5.9,marker=marks[j],mfc=cols[j],mec='white',mew=.55,ls='none',zorder=4)
title(4.4,'A','Blood cohort at the prespecified replication thresholds')
label(159.5,4.4,'GSE206265',True,slate,'right')
delta=m.loc[S]-m.loc[F]
for j,k in enumerate(['rare_auc','common_auc']):
    a=axes(16+j*79,15.2,63,23.5)
    label(47.5+79*j,11.3,['Rare states','Common states'][j],True,ha='center')
    a.set(xlim=(-9.2,12.3),ylim=(4.6,.4),yticks=[1,2,3,4],yticklabels=['F1','F2','F3','F4'],xticks=[-6,-3,0,3,6,9])
    cutoff=-2*j
    a.axvspan(-9.2,cutoff,color='#F8EFF8')
    if j:a.axvline(0,color=line,lw=.65)
    a.axvline(cutoff,color=purple,ls='--',lw=.78)
    for fold,val in (delta[k]*100).items():
        bad=val<0 if not j else val<=-2
        a.plot([0,val],[fold]*2,lw=1.1,color=purple if bad else blue)
        mark(a,val,fold,3 if bad else 0)
        a.text(val+(-.53 if bad else .55),fold,f'{val:+.2f}',va='center',ha='right' if bad else 'left',color=dark)
label(82,47.6,'Recall AUC difference in points (scRIVE minus FacilityLocation)',ha='center')
title(54.8,'B','Coverage across group budgets')
for j,k in enumerate(['rare_auc','two_donor_auc','common_auc']):
    a=axes(36+j*42,65,37,36)
    label(54.5+42*j,61.5,['Rare states','Rare states in two donors','Common states'][j],True,ha='center')
    a.set(ylim=(3.79,-.34),yticks=[],xlim=[(.1,.55),(.1,.55),(.8,1)][j],xticks=[[.1,.2,.3,.4,.5],[.1,.2,.3,.4,.5],[.8,.85,.9,.95,1]][j])
    a.spines['left'].set_visible(False)
    for i,key in enumerate(keys):
        vals=m.loc[key,k]
        if not j:a.text(-.055,i,names[i],transform=a.get_yaxis_transform(),va='center',ha='right',color=cols[i],weight='bold' if not i else 'normal')
        a.axhline(i,color=line,lw=.42)
        a.plot([vals.min(),vals.max()],[i,i],color=cols[i],lw=1.1)
        # Vertical offsets identify F1 to F4 even when two values are identical.
        yy=i+np.array([.208,.362,.516,.67])
        a.plot(vals.to_numpy(),yy,marker='|',mec=cols[i],ms=2.84,mew=1.01,ls='none')
        mark(a,vals.mean(),i,i)
label(96,109.8,'Recall AUC',ha='center')
title(116.5,'C','First and second donors for two dendritic cell states')
for j,(fold,state) in enumerate([(3,'cDC'),(4,'pDC')]):
    a=axes(14+j*79,128.1,64.6,20.7)
    stop=int(m.loc[(S,fold),'slots'])
    label(46+79*j,124.2,f'{state}   Fold {fold}   (budget {stop})',True,ha='center')
    a.set(xlim=(0,270),ylim=(1.43,-.57),yticks=[0,1],yticklabels=['S','F'],xticks=[0,90,180,270])
    a.axvspan(0,stop,color='#E2EDF6')
    a.axvline(stop,lw=.65,ls='--',color=grey)
    for i,key in enumerate(keys[:2]):
        first,second=s.loc[(s.fold==fold)&(s.state==state)&(s.method==key),['first','second']].values[0]
        a.plot([first,second],[i]*2,color=cols[i],lw=1)
        a.plot(first,i,marker=marks[i],ms=5.3,mfc='white',mec=cols[i])
        mark(a,second,i,i)
        for num in (first,second):a.text(num-9 if abs(num-stop)<6 else num,i-.30,str(int(num)),color=slate,ha='center',va='center')
label(82,157.2,'Group rank',ha='center')
title(163.7,'D','Protein-supported rare states at the 20% group budget')
label(159.5,163.7,'38 evaluable state–fold pairs',ha='right',c=slate)
for j,fold in enumerate(range(1,5)):
    x=4+j*39.55
    label(x+17.5,170.5,'Fold '+str(fold),True,ha='center')
    ref=p[(p.fold==fold)&p.method.eq(S)].sort_values('state')
    order=ref.state.tolist()
    for i,key in enumerate(keys[:2]):
        lab=p[(p.fold==fold)&p.method.eq(key)].set_index('state').loc[order]
        a=axes(x+4,174.2+i*7.4,24.8,5.7)
        a.set(xlim=(0,11),ylim=(0,1));a.set_axis_off()
        for z,f in enumerate(lab.supported20):a.add_patch(plt.Rectangle((z+.065,.18),.88,.64,fc=cols[i] if f else '#DFE6EA',lw=0))
        label(x+.18,177.1+i*7.4,'SF'[i],True,cols[i])
        label(x+36,177.1+i*7.4,f'{lab.supported20.sum()}/{len(lab)}',ha='right')
for x,c,txt in [(21,blue,'scRIVE'),(53,grey,'FacilityLocation'),(98,'#DFE6EA','No supported hit in budget')]:
    fig.add_artist(plt.Rectangle((x/w,1-197.7/H),2.4/w,2.4/H,fc=c,transform=fig.transFigure))
    label(x+3.8,196.5,txt)
fig.canvas.draw()
rows=[[f'ax{i}' for i in ids] for ids in [(1,2),(3,4,5),(6,7),(8,10,12,14),(9,11,13,15)]]
require_matplotlib_panel_alignment(fig,rows,[[f'ax{i}',f'ax{i+1}'] for i in (8,10,12,14)],here/'output/alignment.json')
fig.savefig(here/'output/FigureS7.pdf',metadata={'CreationDate':None,'Title':'Figure S7. Blood cohort'})
plt.close(fig)
