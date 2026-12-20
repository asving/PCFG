"""Replot conditional response and posterior tests from cluster outputs."""
from pathlib import Path
import numpy as np
import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
root=Path('cluster/out')
def read(p):
    return json.loads(p.read_text())
steps=[1000,2000,4000,8000,16000,24000,32000,48000]
records=[[read(p/f'path{s}.json') for p in sorted((root/'longmix').glob('balanced*'))] for s in steps]
a=np.array([[[r['tag']]+[g[0] for g in r['gains']] for r in rows] for rows in records])
fig,axes=plt.subplots(1,2,figsize=(11.6,4.7),gridspec_kw={'width_ratios':[1.32,1]})
fig.subplots_adjust(left=.075,right=.975,bottom=.18,top=.76,wspace=.31)
ink='#142d42'
for ax in axes:
    ax.spines[['top','right']].set_visible(False)
    ax.spines[['bottom','left']].set_color('#9caab5')
    ax.tick_params(colors=ink,labelsize=9)
    ax.grid(axis='y',color='#e5ebee')
    ax.set_axisbelow(True)
    ax.set_ylim(-.04,1.08)
ax=axes[0]
ax.set_title('A    A leaf’s influence arrives in stages',loc='left',fontweight='bold',color=ink,pad=30)
ax.text(0,1.048,'Same tree height, span and sequence length',transform=ax.transAxes,color=ink,fontsize=10)
ax.set_xscale('log',base=2)
ax.set_xlim(900,84000)
ax.set_xticks(steps,['1','2','4','8','16','24','32','48'])
ax.set_xlabel('Training updates (thousands)')
ax.set_ylabel('Response relative to Bayes')
colors=['#b83c36','#123455','#165d80','#1987a4','#299c8f','#639a54','#b58b2a','#9a5621']
for j,c in enumerate(colors):
    z=a[:,:,j].mean(1)
    ax.plot(steps,z,'o-',ms=3.5,lw=2,color=c)
    ax.text(51000,z[-1],['tag','1 rule','2','3','4','5','6','7'][j],color=c,fontsize=9,va='center',weight='bold')
ax=axes[1]
ax.set_title('B    Evidence shifts the parse weights',loc='left',fontweight='bold',color=ink,pad=30)
ax.text(0,1.048,'Label-dependent cues, all 16,384 prefixes',transform=ax.transAxes,color=ink,fontsize=10)
ax.plot([0,1],[0,1],'--',lw=1.5,color='#84929c',label='Bayes')
for step,c in zip(['1000','4000','12000'],['#b58b2a','#299c8f','#123455']):
    x,y=np.mean([read(p)['records'][step]['groups'] for p in sorted((root/'attachment').glob('coupled*/stats.json'))],axis=0).T
    ax.plot(x,y,'o-',ms=4,lw=1.8,color=c,label=f'{int(step)//1000}k')
ax.legend(frameon=False,loc='upper left',fontsize=9)
ax.set_xlabel('Posterior probability of the left grouping')
ax.set_ylabel('Effective prediction weight')
fig.text(.075,.025,'Means over three grammars and two training seeds. Panel A uses conditional leaf replacements. Panel B uses a separate grammar.',fontsize=9,color=ink)
for ext in ('pdf','png'):
    fig.savefig('runs/decomposition.'+ext,dpi=130)
