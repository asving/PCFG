from spans_report import *
from barrier_report import fetch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'axes.titlelocation':'left','axes.titleweight':'bold','axes.labelcolor':'#253850','text.color':'#152b43','axes.edgecolor':'#bec9d3','axes.titlesize':12,'pdf.fonttype':42})
colors=['#517788','#b86e23','#ae3952','#2675ae','#148365','#7550a4']
labels=['Two paths','One doubleton','Two doubletons','Many doubletons','Visible','Branching']
def save(fig,name):
    for ext in ['png','pdf']: fig.savefig('runs/'+name+'.'+ext,dpi=130)
def spans():
    fig,ax=plt.subplots(2,2,figsize=(11,7.8))
    fig.subplots_adjust(left=.085,right=.97,bottom=.115,top=.88,hspace=.53,wspace=.27)
    fig.suptitle('Which token belongs to this constituent?',x=.055,y=.98,ha='left',fontsize=18,fontweight='bold')
    fig.text(.055,.923,'Hidden boundaries  /  next-token training  /  two seeds per condition',color='#47647b',fontsize=11)
    a=ax[0,0]
    for k,c,name in zip(KINDS[:5],colors,labels):
        a.plot([12,24,36],[np.mean([fit(k,n,6,s)['6000']['target'] for s in (0,1)]) for n in [12,24,36]],'o-',color=c,label=name)
    a.plot([12,24,36],[np.mean([read(f'shard{i}',f'n{n}L6s{s}/stats.json','delay')['records']['6000']['target'] for s in (0,1)]) for i,n in enumerate([12,24,36])],'o--',color=colors[5],label='Delayed')
    a.set(xlabel='Source length',ylabel='Excess (mnat / answer)',xticks=[12,24,36],yscale='log',ylim=(.03,34))
    a.set_title('A    Tiling loss at 6,000 updates',pad=10)
    a.legend(frameon=False,fontsize=8,ncol=2,loc='center left',bbox_to_anchor=(0,.39),columnspacing=1)
    a=ax[0,1]
    a.set_title('B    Which beliefs can a probe read?',pad=10)
    for k,sty,name in [('many','-','Tiling'),('catalan','--','Branching')]:
        rows=[read(k,f'route{s}.json','longsp')['24000']['probe'] for s in (0,1)]
        for field,c,what in [('item',colors[3],'source'),('route',colors[2],'query')]:
            a.plot(range(7),np.mean([[z[field]['pooled'] for z in v] for v in rows],0),sty,color=c,marker='.',label=name+' '+what)
    a.set(xlabel='Residual after block',ylabel='Held-out R²',xticks=range(7),ylim=(-.05,1))
    a.legend(frameon=False,fontsize=8,loc='lower right')
    for a,k,title,names in [(ax[1,0],'many','C    Change only candidate marks',['Candidate tokens','Prior queries','Current query']),
                             (ax[1,1],'catalan','D    Preserve counts and all candidates',['Changed sites','Later non-candidates','Current query'])]:
        if k=='many':
            vals=[read(k,f'route{s}.json','longsp')['24000']['isolate'] for s in (0,1)]
            ids=[1,3,4]
        else:
            vals=[read(k,f'shuffle{s}.json','shuffle')['24000'] for s in (0,1)]
            ids=[0,3,4]
        a.set_title(title,pad=10)
        for i,name,c in zip(ids,names,[colors[3],colors[1],colors[4]]):
            a.plot(vals[0]['cuts'],np.mean([v['shap'] for v in vals],0)[:,i],'o-',label=name,color=c)
        a.set(xticks=vals[0]['cuts'],xlabel='Patch after block',ylabel='Effect relative to Bayes',ylim=(-.07,1.04))
        a.legend(frameon=False,fontsize=8,loc='upper center',ncol=1)
    for a in ax.flat: a.grid(axis='y',alpha=.14)
    fig.text(.085,.028,'B–D    24 source tokens and 24,000 updates. C–D show selected Shapley contributions to the paired prediction change.',fontsize=9)
    save(fig,'spans')
def learn():
    fig,ax=plt.subplots(1,2,figsize=(11,4.35))
    fig.subplots_adjust(left=.085,right=.975,bottom=.2,top=.765,wspace=.27)
    fig.suptitle('Learning depends on the order of the examples',x=.055,y=.98,ha='left',fontsize=17,fontweight='bold')
    fig.text(.055,.858,'Four-layer transformers  /  16 input tokens  /  8,000 updates',color='#47647b',fontsize=11)
    a=ax[0]
    a.set_title('A    Accuracy on the dense task',pad=10)
    for mode,c,name in zip(['dense','witness','staged'],colors[2:5],['Dense only','20% singletons','Increasing active count']):
        v=[np.mean([fetch('barrier',i,f'{mode}{s}')['records']['8000']['acc'] for s in range(2)]) for i in range(1,6)]
        a.plot([2,4,6,8,16],v,'o-',label=name,color=c)
    a.set(xticks=[2,4,6,8,16],ylim=(.44,1.04),xlabel='Relevant tokens',ylabel='Final-token accuracy')
    a.legend(frameon=False,fontsize=8,loc='center right')
    a=ax[1]
    a.set_title('B    All 16 tokens relevant',pad=10)
    from matplotlib.colors import LinearSegmentedColormap
    rows=[fetch('counttest',idx,f'{mode}g{g}s{s}')['bycount'] for idx,mode in [(4,'staged'),(5,'shuffled')] for g in (0,1) for s in (0,1)]
    cmap=LinearSegmentedColormap.from_list('acc',['#a53753','#f5eee4','#137c6b'])
    im=a.imshow(rows,aspect='auto',cmap=cmap,vmin=0,vmax=1)
    a.set_yticks([1.5,5.5],['Ordered','Shuffled'])
    a.axhline(3.5,color='white',linewidth=3)
    a.set(xticks=range(0,17,2),xlabel='Number of selected bits equal to 1')
    a.tick_params(axis='y',length=0)
    ax[0].grid(axis='y',alpha=.16)
    fig.text(.085,.028,'A    Two paired trials.     B    Each row is one fit. Color gives accuracy at that count.',fontsize=9)
    cb=fig.colorbar(im,cax=fig.add_axes([.79,.047,.18,.019]),orientation='horizontal',ticks=[0,.5,1])
    cb.ax.tick_params(labelsize=8,length=2,pad=1)
    save(fig,'barrier')
if __name__=='__main__': spans(); learn()
