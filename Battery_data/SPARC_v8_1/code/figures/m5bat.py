"""Generate three views of the observations after meter_evidence and check_revision."""
from pathlib import Path
import json
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
root=Path(__file__).resolve().parents[1]/'results'
data=json.loads((root/'m5bat.json').read_text())
d=pd.read_csv(root/'m5bat_days.csv')
from print_style import style
style()
fig=plt.figure(figsize=(7.16,2.13))
a,b,c=[fig.add_axes([(0.49+i*2.39)/7.16,.41/2.13,1.81/7.16,1.215/2.13]) for i in range(3)]
blue,red,gray='#066C8B','#B6698C','#BCC3CA'
a.bar(d.day,d.any_h,color=gray,width=.86,edgecolor='#555555',linewidth=.25,label='Any inverter ≥ 200 kvar')
a.bar(d.day,d.joint_h,color=blue,width=.86,edgecolor='#123B49',linewidth=.23,label='Also grid ≤ 25 kvar')
a.set(xlim=(0,31),ylim=(0,24),yticks=[0,6,12,18,24],xticks=[1,10,20,30],xlabel='Day in April 2023',ylabel='Hours per day')
meters=[data['BESS.csv']]+[data[f'Batt{i}.csv'] for i in range(1,11)]
pct=[r['Q_increment_pct'] for r in meters]
b.bar(range(11),pct,color=[blue]+[gray]*8+[red,gray],edgecolor='#232323',linewidth=.42,width=.75)
b.set(xticks=range(11),xticklabels=['G']+list(range(1,11)),xlabel='Grid (G) and inverter number',ylabel='Rise in loading term (%)',ylim=(0,165),yticks=[0,50,100,150],xlim=(-.70,10.7))
b.tick_params(axis='x',labelsize=7.6,length=0)
b.grid(axis='x',visible=False)
for i in [0,9]:
    b.text(i+.1,pct[i]+4,(f'{pct[i]:.2f}' if pct[i]<1 else f'{pct[i]:.0f}'),color='black',ha='center',fontsize=7.4)
# (c) share of the one-second loading term kept after averaging: inverter range as a band, grid and unit 9 as
# lines, and the grid energy throughput for comparison
X=np.arange(4)
keys=('1','60','900','3600')
def kept(r,q='mean_S_power_2p1'):
    return np.array([100*r[k][q]/r['1'][q] for k in keys])
inv=np.array([kept(meters[i]) for i in range(1,11) if i!=9])    # the other nine inverters
c.fill_between(X,inv.min(axis=0),inv.max(axis=0),color='#DDE1E4',lw=0,zorder=1)
c.plot(X,inv.min(axis=0),color='#939BA0',lw=.5,zorder=2)
c.plot(X,inv.max(axis=0),color='#939BA0',lw=.5,zorder=2)
ge=kept(meters[0],'abs_active_MWh')
c.plot(X,ge,':',color=blue,lw=1.15,marker='s',ms=3.8,mfc='white',mec=blue,mew=.8,zorder=3)
c.plot(X,kept(meters[9]),'-',color=red,lw=1.28,marker='D',ms=4,mec='black',mew=.45,zorder=4,label='Unit 9')
c.plot(X,kept(meters[0]),'-',color=blue,lw=1.28,marker='s',ms=4,mec='black',mew=.45,zorder=5,label='Grid')
c.set(xticks=X,xticklabels=['1 s','1 min','15 min','1 h'],xlim=(-.25,3.25),ylim=(0,108),xlabel='Averaging interval',
      ylabel='Share retained (%)')
c.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
c.annotate('grid energy',xy=(2.55,ge[2]+.55*(ge[3]-ge[2])+1.5),xytext=(2.62,92),color=blue,fontsize=7.4,ha='center',
           va='center',style='italic',arrowprops=dict(arrowstyle='-',lw=.5,color=blue,shrinkA=1,shrinkB=1))
for ax,letter in zip([a,b,c],'abc'):
    ax.text(0,1.045,'('+letter+')',ha='left',va='bottom',transform=ax.transAxes,fontsize=9)
    ax.yaxis.set_minor_locator(matplotlib.ticker.AutoMinorLocator(2))
    ax.tick_params(which='minor',direction='in',right=True)
from matplotlib.patches import Patch
h1,l1=a.get_legend_handles_labels()
h2,l2=c.get_legend_handles_labels()
h3=[Patch(facecolor='#DDE1E4',edgecolor='#939BA0',lw=.5,label='Other inverters')]
fig.legend(h1+h3+h2[::-1],l1+['Other inverters']+l2[::-1],loc='upper center',ncols=5,handlelength=1.6,columnspacing=1.2,bbox_to_anchor=(.5,1.015))
for ext in ('pdf','png'):fig.savefig(root/'figures'/('m5bat.'+ext),dpi=600)
fig.savefig(Path(__file__).resolve().parents[2]/'manuscript'/'figures'/'m5bat.pdf')   # the copy used by the paper
fig.savefig('/tmp/m5bat_preview.png',dpi=200)
