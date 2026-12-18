"""Replot the paired late losses from scale.py."""
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

z = np.load('runs/scale_losses.npz')
def late(group,l,steps=12000,cue='hid'):
    data = np.stack([z[f'{group}_{cue}_{l}_{seed}_{steps}'] for seed in range(3)])
    return data[:,:,data.shape[2]//2:].mean(2)

fig,axes=plt.subplots(1,3,figsize=(13,4.2),gridspec_kw={'width_ratios':[1.25,1,1]})
fig.subplots_adjust(left=.133,bottom=.22,right=.98,top=.75,wspace=.50)
colors=['#126866','#ce5415','#4f54aa']
panels=[
 ('A   More steps or width',[
 ('2 layers · 12k',late('anchor',2)),('2 wide · 12k',late('wide',2)),('2 layers · 36k',late('long',2,36000)),
 ('4 layers · 12k',late('anchor',4)),('4 layers · 18k',late('long',4,18000)),('6 layers · 12k',late('anchor',6))],(0,68)),
 ('B   Queue minus stack',[(f'{l} layers',late('fifo',l)-late('anchor',l)) for l in (2,4,6)],(-33,8)),
 ('C   64 items',[(f'{l} layers',late('length64',l)) for l in (2,4,6)],(0,140))]
for ax,(title,rows,lim) in zip(axes,panels):
    ax.set_title(title,loc='left',fontsize=12,weight='bold',pad=13)
    for i,(_,a) in enumerate(rows):
        for s in range(3):
            ax.errorbar(a[s].mean(),i+(s-1)*.17,xerr=1.96*a[s].std(ddof=1)/np.sqrt(a.shape[1]),
                        marker='o',ms=5,color=colors[s],lw=1.2,capsize=2)
    ax.set_yticks(range(len(rows)),[r[0] for r in rows])
    ax.set_xlim(lim)
    ax.set_ylim(len(rows)-.45,-.55)
    ax.grid(axis='x',color='#d9dee4',lw=.8)
    ax.set_axisbelow(True)
    ax.tick_params(length=0,pad=6)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.set_xlabel('mnat per read',labelpad=7,color='#424953')
axes[1].axvline(0,color='#222b34',lw=1)
fig.text(.032,.93,'Hidden pops   /   Excess over Bayes in the second half of reads',fontsize=15,weight='bold')
fig.legend([Line2D([],[],color=c,marker='o',ls='none') for c in colors],['Seed 0','Seed 1','Seed 2'],
           loc='upper right',bbox_to_anchor=(.975,.99),frameon=False,ncol=3,handletextpad=.1,columnspacing=1.2)
fig.text(.032,.035,'A and B use 32 items. B and C use 12k updates. Bars show ±1.96 standard errors over 2,048 paired sequences.',fontsize=10,color='#424953')
fig.savefig('runs/scale.png',dpi=145)
fig.savefig('runs/scale.pdf')
