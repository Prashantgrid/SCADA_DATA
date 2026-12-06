"""Export manuscript tables and prose directly from the saved numerical results."""
import json
from pathlib import Path
import numpy as np

root=Path(__file__).resolve().parents[1]
out=root/'out'
paper=root.parent/'paper'
paper.mkdir(exist_ok=True)
rolling=json.loads((out/'rolling_validation.json').read_text())
tab=r'''\begin{table}[t]
\centering\footnotesize
\caption{Rolling-origin thermal validation. Every origin refits the converter-loss model and selects the time
constant using only its training days. Test windows cover the following six days. Errors include all available units.}
\label{tab:rolling}
\begin{tabular}{@{}rrrr@{}}
\toprule
Last training day & $\tau$ (min) & DT RMSE (K) & No-load RMSE (K)\\
\midrule
'''
for row in rolling:
    tab+=f"{row['origin_day']} & {row['tau_min']} & {row['rmse']:.2f} & {row['benchmark_rmse']:.2f} "+r'\\'+'\n'
tab+=r'\bottomrule'+'\n'+r'\end{tabular}'+'\n'+r'\end{table}'+'\n'
(paper/'rolling_table.tex').write_text(tab)

labels={'reference':'Reference','age_only':'Age only','energy_throughput':'Energy throughput',
        'threshold':r'Threshold, $\times3$ above $A=1.3$','attenuated':r'Attenuated, $A^{0.3}$',
        'hidden_frailty':'Hidden frailty','fan_TRH':'Fan temperature--humidity law','mixed_thermal_fan':'Mixed thermal/fan'}
dyn=json.loads((out/'dynamic.json').read_text())
cred=dyn['credibility']
extra=dyn['benchmarks_extra']['processes_refitted']
tab=r'''\begin{table*}[t]
\centering\footnotesize
\caption{Allocation error (\%) under alternative risk-generating processes. DT columns use the fixed reference
signal. Best DT selects the weight separately for each process. Regression plans are fitted to that process's
expected losses and serve as oracle benchmarks. Hidden frailty is averaged over 200 draws; other rows use one
fixed thermal-estimation draw. The reference DT error therefore differs slightly from the main parameter study.}
\label{tab:processes}
\setlength{\tabcolsep}{4pt}
\begin{tabularx}{\textwidth}{@{}>{\raggedright\arraybackslash}Xrrrrrrr@{}}
\toprule
Process & \makecell{DT\\$\alpha=1$} & \makecell{DT\\$\alpha=0.55$} & \makecell{Best DT\\($\alpha^*$)} &
\makecell{Reg.\\energy} & \makecell{Reg.\\flex. energy} & \makecell{Reg.\\energy + temp.} & \makecell{Class\\rate}\\
\midrule
'''
for name,label in labels.items():
    a=cred['best_alpha'][name]
    vals=[100*cred['error_at_one'][name],100*cred['error_at_minimax'][name]]
    line=label+' & '+' & '.join(f'{v:.1f}' for v in vals)
    line+=f" & {100*cred['best_error'][name]:.1f} ({a:g})"
    for k in ['energy_loglinear','yield_cubic','production_temperature']:
        line+=f" & {100*extra[name][k]:.1f}"
    line+=f" & {100*cred['error_at_zero'][name]:.1f} "+r'\\'+'\n'
    tab+=line
tab+=r'\bottomrule'+'\n'+r'\end{tabularx}'+'\n'+r'\end{table*}'+'\n'
(paper/'structural_table.tex').write_text(tab)

d=json.loads((out/'claims_benchmarks.json').read_text())
proc=d['processes']
yrs=d['years']
best=lambda p,i:min(p['mean'][k][i] for k in ['glm_energy','glm_flex','glm_energy_temp','glm_hybrid'])
ref=proc['reference'];fan=proc['fan_TRH'];age=proc['age_only'];thr=proc['threshold']
summary=(
f"At the common calibration, the portfolio produces {d['expected_claims_per_portfolio_year']:.1f} expected claims per year. "
f"Under the reference process, the best claims-fitted GLM by process-level mean error gives {100*best(ref,0):.1f}\\% "
f"after one year and {100*best(ref,2):.1f}\\% after ten years; the fixed DT tariff at $\\alpha=0.55$ gives "
f"{100*ref['mean']['dt_mmr'][0]:.1f}\\%. The conclusion changes with the risk process. After ten years under "
f"age-only risk, the best claims-fitted GLM gives {100*best(age,2):.1f}\\% against "
f"{100*age['mean']['dt_mmr'][2]:.1f}\\% for the fixed partial-weight DT tariff; under the fan law, "
f"the corresponding errors are {100*best(fan,2):.1f}\\% and {100*fan['mean']['dt_mmr'][2]:.1f}\\%. "
"These results make the trade-off explicit: an engineering allocation can reduce estimation error with sparse claims, "
"while a statistical plan can improve as claims accumulate when the assumed physical relationship is misspecified.\n")
(paper/'claims_summary.tex').write_text(summary)

appendix=r'''\section{Rating with finite simulated claims}\label{app:claims}

\paragraph{Risk-process shapes} The structural analysis uses the reference failure intensity; a constant
intensity; an energy-proportional intensity; a factor of three above $A_k^{(0)}=1.3$; an
$(A_k^{(0)})^{0.3}$ intensity; reference intensity times $\exp(0.5z_k-0.125)$ with independent
$z_k\sim\mathcal N(0,1)$; a cooling-fan-inspired shape; and an equal mixture of the reference and fan shapes.
Here $A_k^{(0)}$ excludes the introduced cooling anomaly. The fan shape is inherited from each measured parent
$j$, using its annualised cabinet-temperature histogram $h_{j,b}$:
\begin{equation}
\begin{split}
f_j&=\sum_b h_{j,b}\exp\!\left[-\frac{0.86}{k_B(T_b+273.15)}\right]u(T_b)^{-3.06},\\
u(T)&=\exp\!\left(\frac{17.62T}{243.12+T}\right).
\end{split}
\end{equation}
In this expression $k_B$ is in eV/K and $T_b$ is in degrees Celsius. The vapour-pressure proxy supplies an assumed
joint temperature and humidity profile for structural sensitivity, motivated by the fan stress model
\cite{wang2026fan}; humidity is not measured in the inverter export. It is an alternative risk shape rather than
a fitted fan-failure model. Normalising premiums makes the allocation metric insensitive to a common process
scale.

\paragraph{Design} This experiment fits rating models to claims rather than to known expected losses. It uses
the same 500-unit synthetic population and eight risk-process shapes as the structural analysis. Each process's
unit frequencies are normalised to the reference portfolio's mean frequency before claim generation. This
holds expected claim volume fixed and separates the effect of risk structure from the amount of information.
Hidden frailty is independently redrawn in each replication and then normalised.

For exposure $Y\in\{1,5,10\}$ portfolio-years, unit counts are
\begin{equation}
N_k\sim\operatorname{Poisson}(Yq_c\bar m\Lambda_k^{(p)}).
\label{eq:claims}
\end{equation}
Here $q_c=0.9193$ is the probability that a failure generates a positive insured payment. It is calculated from
the severity mixture, assuming independent property damage and downtime within severity class. This independence
assumption affects the count-to-claim conversion; the expected sum of property and BI payments itself only needs
their marginal distributions. All units have positive generation, so $q_c$ is common under the selected terms.

Every Poisson GLM receives the same count vector in a replication, with offset $\log(Yq_c)$ and a log link.
The four covariate sets are log energy; a cubic in log energy; log energy plus mean cabinet temperature; and
log condition factor, thermal offset, thermal resistance and log energy. Covariates are standardised. A fixed
ridge penalty of $10^{-6}$ applies to slopes only, and damped Newton iterations fit the models. The code uses a
numerical exponent floor of $-700$ to avoid underflow; an empty claim history receives a constant frequency
estimate. The hybrid model uses the same noisy thermal features as the DT tariff.

For all schemes, conditional mean severity is treated as known from the specified policy and severity model.
Estimated frequency times this conditional mean gives the tariff, subsequently scaled to the generating total
expected loss. Ageing during the exposure is held fixed to isolate the information in a given number of claims;
the exposure labels are information-equivalent portfolio-years. Four hundred replications use paired claims
and paired thermal-estimation draws across methods.

\paragraph{Evaluation} Allocation error is calculated against the generating expected losses of the same fixed
population. It measures estimation and specification error. The experiment is not a test of transfer to unseen
sites. The best GLM in Table~\ref{tab:claims-short} is chosen by its mean error within each process and horizon;
this after-the-fact choice favours the statistical benchmark. The computational supplement gives every model's
mean and 90\% simulation range.

\begin{table*}[t]
\centering\footnotesize
\caption{Mean allocation error (\%) over 400 replications with equal expected claim volume. Fixed DT columns
use the same noisy condition signal at each horizon. The best of four Poisson GLMs is selected by process-level
mean error separately at each horizon. These results vary claim estimation while holding physical and severity
parameters at their central values; the 2{,}000-scenario study additionally varies those parameters.}
\label{tab:claims-short}
\begin{tabularx}{\textwidth}{@{}>{\raggedright\arraybackslash}Xrrrrrr@{}}
\toprule
Process & Class & DT, $\alpha=1$ & DT, $\alpha=0.55$ & \makecell{Best GLM\\1 year} &
\makecell{Best GLM\\5 years} & \makecell{Best GLM\\10 years}\\
\midrule
'''
for name,label in labels.items():
    p=proc[name]
    v=[p['mean']['class'][0],p['mean']['dt_full'][0],p['mean']['dt_mmr'][0]]+[best(p,i) for i in range(len(yrs))]
    appendix+=label+' & '+' & '.join(f'{100*x:.1f}' for x in v)+' '+r'\\'+'\n'
appendix+=r'''\bottomrule
\end{tabularx}
\end{table*}

\begin{figure*}[t]
\centering
\includegraphics[width=\textwidth]{figures/figF1_claims.pdf}
\caption{Sparse-claims comparison at a common expected portfolio failure frequency. Curves show mean allocation
error over 400 replications. The best Poisson GLM is selected by process-level mean error at each horizon.
The fixed partial-weight DT tariff is the horizontal reference. Bands show the 90\% simulation range of the
selected GLM across replications.}
\label{fig:claims}
\end{figure*}
'''
# Every model and its simulation range are also exported as a flat CSV.
import csv
with (out/'claims_benchmarks_summary.csv').open('w',newline='') as f:
    writer=csv.writer(f)
    writer.writerow(['process','portfolio_years','model','mean_error_pct','median_error_pct','p05_error_pct','p95_error_pct'])
    for name in labels:
        for i,Y in enumerate(yrs):
            for key in ['class','dt_full','dt_mmr','glm_energy','glm_flex','glm_energy_temp','glm_hybrid']:
                writer.writerow([name,Y,key,*[100*proc[name][metric][key][i] for metric in ['mean','median','p05','p95']]])
# Queue the full-width table and figure at the start of the appendix so the text can fill both columns.
float_start=appendix.index(r'\begin{table*}[t]')
heading_end=appendix.index('\n')
appendix=appendix[:heading_end+1]+'\n'+appendix[float_start:]+'\n'+appendix[heading_end+1:float_start]
(paper/'claims_appendix.tex').write_text(appendix)
print('Exported rolling, structural and claims tables and summary.')
