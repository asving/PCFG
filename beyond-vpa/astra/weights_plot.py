"""Generate token-by-frame maps and learning curves from the 108 primary runs."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from weights_report import *
from matplotlib.colors import LinearSegmentedColormap
plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'axes.titlelocation':'left','axes.titleweight':'bold','axes.labelcolor':'#253850','text.color':'#152b43','axes.edgecolor':'#bec9d3','axes.titlesize':12,'pdf.fonttype':42})
colors=['#517788','#b86e23','#ae3952','#2675ae','#148365','#7550a4']
labels=['Constant','One switch','Two switches','Markov','Independent','Locally revealed']
fig,ax=plt.subplots(2,2,figsize=(11.4,7.65),gridspec_kw={'hspace':.55,'wspace':.28,'height_ratios':[1,1.08]})
fig.subplots_adjust(left=.085,right=.97,bottom=.115,top=.886)
fig.suptitle('Where does the evidence for a parse travel?',ha='left',x=.05,y=.978,fontsize=18,fontweight='bold')
fig.text(.05,.926,'16 frames  /  6 layers  /  two training seeds  /  next-token prediction',color='#47647b',fontsize=11)
a=ax[0,0]
a.set_title('A    Learning the reverse predictions',pad=10)
for k,name,color in zip(KINDS,labels,colors):
    rows=[fit(k,16,6,s) for s in range(2)]
    steps=[t for t in rows[0] if int(t)>0]
    a.plot(np.array(steps,int),np.mean([[d[t]['ret'] for t in steps] for d in rows],0),'.-',lw=1.9,c=color,label=name)
a.set(xscale='log',yscale='log',ylabel='Excess (mnat / return)',xlabel='Training updates',ylim=(.02,600))
a.set_xticks([100,250,500,1000,2000,4000,6000],['100','250','500','1k','2k','4k','6k'])
a.legend(ncol=1,frameon=False,fontsize=8,loc='lower left',handlelength=1.8,borderpad=0)
a.grid(axis='y',alpha=.15)
a=ax[0,1]
a.set_title('B    Effect of resampling earlier votes',pad=10)
p=np.mean([read('markov',f'patch{s}.json')['L6_6000_past']['shap'] for s in range(2)],0)
for vals,name,color in zip([p[:,0],p[:,1],p[:,2]+p[:,3],p[:,4]],['Earlier votes','Queried frame','Other positions','Current query'],['#647d9a','#ae3952','#ba7c29','#148365']):
    a.plot([1,2,3,5],vals,'o-',lw=2.1,ms=5,c=color,label=name)
a.legend(loc='center right',fontsize=8,frameon=False)
a.set(xticks=[1,2,3,5],xlabel='Patch after block',ylabel='Contribution to Bayes response',ylim=(-.045,1.05))
a.grid(axis='y',alpha=.15)
a.text(.98,.78,'Markov',ha='right',transform=a.transAxes,color='#536777',fontsize=9)
cmap=LinearSegmentedColormap.from_list('weights',['#f6f7f9','#cedee7','#79b6ba','#157d83','#103658'])
for a,k,title in zip(ax[1],['iid','markov'],['C    Independent attachments','D    Markov attachments']):
    probes=[read(k,f'probe{s}.json')['L6_6000'][3] for s in range(2)]
    v=np.mean([r['smooth_map'] for r in probes],0)[1:].T
    im=a.imshow(v,aspect='auto',origin='lower',cmap=cmap,vmin=0,vmax=1,extent=[.5,64.5,.5,16.5],interpolation='nearest')
    a.axvline(48.5,c='#ba604a',lw=1.3)
    a.set_title(title,pad=11)
    a.set_yticks([1,4,8,12,16])
    a.set_xticks([1,12,24,36,48,56,64],['1','12','24','36','48','8','16'])
    a.set_ylabel('Frame whose belief is probed')
    a.text(.37,-.2,'Vote token',ha='center',transform=a.transAxes)
    a.text(.875,-.2,'Query',ha='center',transform=a.transAxes)
fig.text(.085,.021,'C–D     Linear probe R² for each frame’s belief given all votes, read from each token after block 3.',fontsize=9,color='#47647b')
cb=fig.colorbar(im,cax=fig.add_axes([.78,.033,.18,.012]),orientation='horizontal',ticks=[0,.5,1])
cb.ax.tick_params(labelsize=8,length=2,pad=1)
for ext in ['png','pdf']: fig.savefig('runs/weights.'+ext,dpi=140)
