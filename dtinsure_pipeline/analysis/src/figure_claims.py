"""Plot the finite-claims comparison from saved replication results."""
import json
from pathlib import Path
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np

root=Path(__file__).resolve().parents[1]
d=json.loads((root/'out/claims_benchmarks.json').read_text())
figdir=root/'figures_v2';figdir.mkdir(exist_ok=True)
mpl.rcParams.update({'font.family':'Liberation Serif','mathtext.fontset':'stix','font.size':8,
                     'axes.labelsize':8,'axes.titlesize':8.5,'xtick.labelsize':7.5,'ytick.labelsize':7.5,
                     'axes.spines.top':False,'axes.spines.right':False,'axes.linewidth':.5,'pdf.fonttype':42})
fig,axes=plt.subplots(1,3,figsize=(7.22,2.1),layout='constrained')
glms=['glm_energy','glm_flex','glm_energy_temp','glm_hybrid']
x=np.array(d['years'])
for ax,name,title in zip(axes,['reference','age_only','fan_TRH'],
                         ['(a) Reference process','(b) Age-only process','(c) Fan process']):
    p=d['processes'][name]
    best=[min(glms,key=lambda k:p['mean'][k][i]) for i in range(len(x))]
    vals=np.array([p['mean'][k][i] for i,k in enumerate(best)])*100
    lo=np.array([p['p05'][k][i] for i,k in enumerate(best)])*100
    hi=np.array([p['p95'][k][i] for i,k in enumerate(best)])*100
    ax.fill_between(x,lo,hi,color='#c9c7c0',alpha=.5,lw=0)
    ax.plot(x,vals,'o-',color='#52514e',lw=1,ms=3,label='best Poisson GLM')
    ax.plot(x,np.array(p['mean']['dt_mmr'])*100,'o-',color='#1f5fad',ms=3,lw=1.2,label=r'DT, $\alpha=0.55$')
    ax.plot(x,np.array(p['mean']['class'])*100,'--',color='#8a8984',lw=.8,label='class rate')
    ax.set_title(title);ax.set_xlabel('Information-equivalent portfolio-years')
    ax.set_xticks(x);ax.set_ylim(0,30);ax.grid(axis='y',color='#e9e8e4',lw=.5)
    if ax is axes[0]:ax.set_ylabel('Allocation error (%)')
axes[0].legend(loc='upper right',fontsize=7,frameon=False)
import figcheck
issues=figcheck.check(fig)
(root/'out/claims_figure_layout.json').write_text(json.dumps({'issues':issues},indent=2))
print('Claims figure layout issues:',issues)
fig.savefig(figdir/'figF1_claims.pdf')
fig.savefig(figdir/'figF1_claims.png',dpi=220)
print('Saved claims figure.')
