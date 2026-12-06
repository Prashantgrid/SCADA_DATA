"""Regenerate revised thermal and credibility figures from the included numerical results."""
from pathlib import Path
import ast
import json
import shutil
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
PAPER=ROOT.parent/'paper/figures'
sys.path.insert(0,str(HERE))
import figures as F

tree=ast.parse((HERE/'figures.py').read_text())
node=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='fig_twin')
src=ast.get_source_segment((HERE/'figures.py').read_text(),node)
a='''    base = ho["naive_rmse_excl_worst"]
    ax2.axvline(base, color=MUTED, lw=0.9, ls=(0, (3, 2)))
    ax2.text(base + 0.1, 1.0, "same twin without\\nits load term", color=INK2, fontsize=7.3, va="center")'''
b='''    ax2.axvline(ho["rmse"], color=BLUE, lw=1.0, ls="--")
    ax2.axvline(ho["naive_rmse"], color=MUTED, lw=1.0, ls=":")
    ax2.legend([mpl.lines.Line2D([], [], color=BLUE, ls="--"),
                mpl.lines.Line2D([], [], color=MUTED, ls=":")],
               [f"Fleet DT: {ho['rmse']:.1f} K", f"Without load: {ho['naive_rmse']:.1f} K"],
               loc="lower right", fontsize=6.6)'''
assert a in src
src=src.replace(a,b).replace('Error on days not used for fitting, RMSE (K)','Held-out temperature error, RMSE (K)')
exec(compile(src,str(HERE/'final_figures.py'),'exec'),F.__dict__)
F.fig_twin()

J=json.loads((ROOT/'out/learning.json').read_text())
D=json.loads((ROOT/'out/dynamic.json').read_text())['credibility']
A=np.load(ROOT/'out/learning_arrays.npz')
years=A['years'];procs=list(J['processes']);schemes=list(A['schemes'])
fig,axs=plt.subplots(1,3,figsize=(7.22,2.55),gridspec_kw={'width_ratios':[0.9,1.05,1.2]},layout='constrained')
ax=axs[0]
curves=np.array(list(D['error'].values()))
reg=(curves-curves.min(axis=1,keepdims=True)).max(axis=0)*100
alpha=np.array(D['alpha'])
ax.plot(alpha,reg,color=F.BLUE)
amin=D['minimax_regret_alpha'];imin=int(np.argmin(abs(alpha-amin)))
ax.scatter([amin],[reg[imin]],color=F.ORANGE,zorder=4,s=22)
ax.axvline(amin,color=F.ORANGE,ls='--',lw=.8)
ax.text(.04,.95,r'$\alpha^\dagger=0.55$',transform=ax.transAxes,va='top',fontsize=7.5)
ax.set(xlabel=r'Initial DT weight $\alpha$',ylabel='Worst-case regret (pp)',xlim=(0,1),ylim=(0,None))
ax.set_title('a  Initial blending weight',fontsize=8.2)
ax=axs[1]
for p,label,col in [('reference','reference',F.BLUE),('age_only','age only',F.ORANGE),('energy_throughput','energy throughput',F.AQUA),('threshold','threshold',F.VIOLET)]:
    ax.plot(years,A[f'G_MMR_{p}'][:,:,0].mean(axis=1),color=col,label=label,lw=1.4)
ax.axhline(.55,color=F.MUTED,ls='--',lw=.8)
ax.axhline(0,color=F.MUTED,lw=.6)
ax.set(xlabel='Years of portfolio claims',ylabel=r'Posterior mean $\gamma$',ylim=(-.1,2),xlim=(0,20))
ax.legend(fontsize=6.0,loc='upper left',ncol=1)
ax.set_title('b  Claims update frequency elasticity',fontsize=8.2)
vals=[]
for row in ['best_glm','dt_mmr','dt_bayes','dt_bayes_mmr']:
    v=[]
    for iy in range(len(years)):
        M=np.array([[A[f'E_{p}_{s}'][iy].mean() for s in schemes] for p in procs])
        best=M.min(axis=1)
        if row=='best_glm':
            e=M[:,[schemes.index(s) for s in ['glm_energy','glm_flex','glm_energy_temp','glm_hybrid']]].min(axis=1)
        else:e=M[:,schemes.index(row)]
        v.append(float((e-best).max()*100))
    vals.append(v)
vals=np.array(vals);ax=axs[2]
ax.imshow(vals,cmap='Blues',aspect='auto',vmin=0,vmax=12)
ax.set_xticks(range(len(years)),years)
ax.set_yticks(range(4),['Best GLM',r'Fixed $\alpha=0.55$',r'Bayes $\gamma_0=1$',r'Bayes $\gamma_0=0.55$'],fontsize=6.2)
ax.set_xlabel('Years of portfolio claims')
ax.set_title('c  Worst-case regret (pp)',fontsize=8.2)
ax.grid(False)
for i in range(4):
    for k in range(len(years)):
        ax.text(k,i,f'{vals[i,k]:.1f}',ha='center',va='center',fontsize=6.8,color='white' if vals[i,k]>7 else F.INK)
for k in range(len(years)):
    i=int(np.argmin(vals[:,k]));ax.add_patch(plt.Rectangle((k-.48,i-.46),.96,.92,fill=False,lw=1,color=F.ORANGE))
F.save(fig,'fig7_credibility')
for name in ['fig3_twin','fig7_credibility']:
    shutil.copy2(ROOT/f'figures/{name}.pdf',PAPER/f'{name}.pdf')
    shutil.copy2(ROOT/f'figures/{name}.png',PAPER/f'{name}.png')
print('Updated manuscript figures 3 and 7 from the included results')
