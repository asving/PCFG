import matplotlib
matplotlib.use("Agg")
from compose_report import *
import matplotlib.pyplot as plt
plt.rcParams.update({'font.size':10,'axes.spines.right':False,'axes.spines.top':False,
                     'axes.titleweight':'bold','axes.titlepad':11,'pdf.fonttype':42})
blue,green,orange,grey='#345b9b','#14816e','#b74e23','#667486'
fig,axs=plt.subplots(2,2,figsize=(11.4,7.5))
fig.subplots_adjust(left=.085,right=.97,bottom=.095,top=.89,hspace=.58,wspace=.31)
fig.suptitle('Bracket routing and recursive label prediction',x=.04,ha='left',size=17,weight='bold')
ax=axs[0,0]
a=crossing(data('compose',0)); b=crossing(data('compose',1),kind='same')
for v,c,l,m in [(a,blue,'Fixed','o'),(a+150,grey,'Fixed + routing','s'),(b,green,'Variable','o')]:
    ax.plot(range(1,5),np.median(v,0),marker=m,c=c,label=l,ls='--' if c==grey else '-')
ax.set(xticks=range(1,5),xlabel='Ancestor distance',ylabel='Steps to sustained 0.8 gain',ylim=(0,1750))
ax.set_title('A   Plain rules on identical test strings',loc='left')
ax.legend(frameon=False)
ax=axs[0,1]
for v,c,l in [(3,blue,'Fixed'),(4,orange,'Variable')]:
    f=data('longkey',v)
    t=np.array(list(f[0]))
    y=curve(f,'gain','same' if v==4 else 'all')[:,:,3]
    for r in y: ax.plot(t/1000,r,c=c,lw=.9,alpha=.29)
    ax.plot(t/1000,np.median(y,axis=0),color=c,label=l,lw=2.2)
ax.axhline(.8,color=grey,ls=':',lw=1)
ax.set(xlabel='Thousands of steps',ylabel='Fourth ancestor gain',ylim=(-.08,1.08))
ax.legend(frameon=False,loc='lower right')
ax.set_title('B   Opening tags select the rule',loc='left')
ax=axs[1,0]
for j,t in enumerate(['12000','32000']):
    rows=[]
    for mode in MODES:
        f=read('strata/'+mode+'/effects.json')[t]
        h=np.argmin(np.array(f['val']['ab'])[:,0])
        rows.append(np.array(f['test']['base'])-f['test']['cut'][h])
    p=np.arange(3)+j*.34-.17
    ax.bar(p,np.median(rows,0),.32,label=t[:-3]+'k steps',color=[blue,orange][j],alpha=.85)
    ax.scatter((p[:,None]+np.linspace(-.08,.08,6)).ravel(),np.array(rows).T.ravel(),s=10,c='#142b36',zorder=4)
ax.set(xticks=range(3),xticklabels=['1','2','3 (leaf pair)'],ylabel='Drop in tag-flip gain',ylim=(-.04,1.25),xlabel='Parent depth from root')
ax.legend(ncol=2,frameon=False,loc='upper left')
ax.set_title('C   Blocking the main echo head',loc='left')
ax=axs[1,1]
z=[r[0] for r in data('sibling',1)]
w=np.mean([r['shares'] for r in z],0)
for i,(c,l) in enumerate([(blue,'Left before close'),(orange,'Close'),(green,'Right opening tokens')]):
    ax.plot(range(7),w[:,i],color=c,marker='o',label=l)
ax.plot(range(7),np.mean([np.array(r['r2'])[:,2] for r in z],0),ls='--',c=orange,label='Close probe R²')
ax.set(xticks=range(7),xlabel='Residual stream after block',ylabel='Effect share or probe R²',ylim=(-.05,1.37))
ax.legend(ncol=2,frameon=False,loc='upper center',fontsize=9)
ax.set_title('D   Where the left subtree affects prediction',loc='left')
for ax in axs.ravel():
    ax.grid(axis='y',alpha=.16)
    ax.set_axisbelow(True)
for ext in ['png','pdf']: fig.savefig('runs/compose.'+ext,dpi=150)
