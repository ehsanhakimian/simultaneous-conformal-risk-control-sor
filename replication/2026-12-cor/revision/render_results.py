"""Build the December tables and figures from archived numerical results."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
ROOT=Path(__file__).resolve().parents[1]; D=ROOT/'results'/'december_revision'; F=ROOT/'results'/'publication_figures'; T=ROOT/'manuscript'/'tables'; T.mkdir(exist_ok=True)
plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'axes.labelsize':10,'figure.dpi':150,'savefig.dpi':600,'pdf.fonttype':42,'ps.fonttype':42,'legend.frameon':False})
colors=['#23618b','#b8652b','#40816d','#78568c']

def save(fig,name):
    for ext in ['pdf','eps','png']:
        fig.savefig(F/f'{name}.{ext}',bbox_inches='tight',pad_inches=.10,dpi=600)
    plt.close(fig)

def rows(name,seq):
    (T/name).write_text('\n'.join(' & '.join(map(str,row))+r' \\' for row in seq)+'\n'+r'\bottomrule'+'\n')

def main():
    s=pd.read_csv(D/'policy_summary.csv'); e=pd.read_csv(D/'paired_effects.csv'); d=pd.read_csv(D/'certificate_diagnostics.csv'); a=pd.read_csv(D/'adaptive_summary_by_seed.csv'); g=pd.read_csv(D/'beta_lambda_grid.csv'); h=pd.read_csv(D/'capacity_haircut.csv')
    policies=['Calibrated','Diagonal','Shrinkage','Fragility']; rows('policies.tex',[(r.side,r.policy,f'{r.mean:.5f}',f'{r.sd:.5f}',f'{r.cvar:.5f}',f'{100*r.max_share:.2f}',f'{100*r.churn:.2f}',f'{r.regret:.5f}') for r in s.itertuples(index=False) if r.side=='upper'])
    rows('coverage.tex',[(r.side,f'{r.width:.4f}',f'{100*r.coverage:.2f}',f'{100*r.upper_coverage:.2f}',f'{100*r.route_upper_violation:.2f}') for r in s.itertuples(index=False) if r.policy=='Calibrated'])
    rows('certificates.tex',[(k,f'{x.regret.mean():.4f}',f'{x.exact.mean():.4f}',f'{x.curvature.mean():.4f}',f'{x.legacy.mean():.4f}',str(len(x)),str(int((x.regret>x.exact+1e-8).sum())) ) for k in policies for x in [d[(d.policy==k)&d.covered]]])
    aa=a[a.rule=='unprojected'].groupby('scenario').mean(numeric_only=True)
    rows('adaptive.tex',[(k,f'{100*r.fixed_coverage:.2f}',f'{100*r.coverage:.2f}',f'{100*r.finite_fraction:.2f}',f'{100*r.finite_coverage:.2f}',f'{100*r.miscoverage_gap:.3f}') for k,r in aa.iterrows()])
    rows('haircuts.tex',[(f'{k:.1f}',f'{100*v:.2f}') for k,v in h.groupby('haircut').feasible.mean().items()])
    fig,axs=plt.subplots(2,2,figsize=(7.1,5.1),layout='constrained'); names=[('mean','Mean cost difference (bps)',1),('sd','Cost SD difference (milli-bps)',1000),('max_share','Maximum share difference (pp)',100),('churn','Churn difference (pp)',100)]
    for ax,(metric,label,scale) in zip(axs.flat,names):
        x=e[(e.side=='upper')&(e.metric==metric)].set_index('policy').loc[policies[1:]]
        for i,(k,r) in enumerate(x.iterrows()):
            ax.errorbar(scale*r['mean'],i,xerr=[[scale*(r['mean']-r.lo)],[scale*(r.hi-r['mean'])]],fmt='o',color=colors[i],capsize=3)
        ax.axvline(0,color='.55',lw=.8,ls='--'); ax.set_yticks(range(3),x.index); ax.invert_yaxis(); ax.set_xlabel(label); ax.xaxis.set_major_locator(MaxNLocator(4)); ax.grid(axis='x',alpha=.2)
    save(fig,'fig15_december_paired_effects')
    fig,ax=plt.subplots(figsize=(7.0,3.8),layout='constrained'); covered=d[d.covered]; x=np.arange(4); width=.19
    for i,(col,label) in enumerate([('regret','Observed loss'),('exact','Exact box certificate'),('curvature','Contrast bound'),('legacy','Legacy bound')]):
        z=covered.groupby('policy')[col].mean().loc[policies]; ax.bar(x+(i-1.5)*width,z,width,color=colors[i],label=label)
    ax.set_xticks(x,policies); ax.set_ylabel('Mean proxy loss / bound (bps)'); ax.legend(ncol=2,loc='upper center',bbox_to_anchor=(.5,1.18)); ax.grid(axis='y',alpha=.2); save(fig,'fig16_december_certificates')
    fig,axs=plt.subplots(1,2,figsize=(7.1,3.5),layout='constrained'); data=g[(g.side=='upper')&(g.policy=='Shrinkage')].groupby(['beta','lam']).mean(numeric_only=True).reset_index()
    for b,col in zip(sorted(data.beta.unique()),colors):
        z=data[data.beta==b]; axs[0].plot(z.lam,z['mean'],marker='o',color=col,label=fr'$\beta={b:g}$'); axs[1].plot(z.lam,100*z.churn,marker='o',color=col)
    for ax in axs: ax.set_xlabel(r'PSD uncertainty price $\lambda$'); ax.grid(alpha=.2); ax.xaxis.set_major_locator(MaxNLocator(4))
    axs[0].set_ylabel('Mean cost (bps)'); axs[1].set_ylabel('Allocation churn (%)'); axs[0].legend(ncol=2,fontsize=8); save(fig,'fig17_december_beta_lambda')
    fig,ax=plt.subplots(figsize=(7,3.4),layout='constrained'); x=np.arange(len(aa)); ax.bar(x-.18,100*aa.fixed_coverage,.36,label='Fixed',color=colors[0]); ax.bar(x+.18,100*aa.coverage,.36,label='Adaptive',color=colors[2]); ax.axhline(90,color='.4',ls='--',lw=1,label='Target'); ax.set_xticks(x,aa.index); ax.set_ylim(0,104); ax.set_ylabel('Upper-vector coverage (%)'); ax.legend(ncol=3,loc='upper center',bbox_to_anchor=(.5,1.17)); save(fig,'fig18_december_adaptive')
    sel=pd.read_csv(D/'certified_selection_seed_metrics.csv').groupby('policy').mean(numeric_only=True)
    rows('selection.tex',[(k,f'{r["mean"]:.5f}',f'{r.sd:.5f}',f'{r.cvar:.5f}',f'{100*r.max_share:.2f}',f'{100*r.churn:.2f}',f'{r.certificate:.4f}') for k,r in sel.iterrows()])
    p0,p1=sel.loc['Calibrated'],sel.loc['Certified']
    dec=pd.read_csv(D/'certified_selection_decisions.csv')
    cert_drop=100*(1-p1.certificate/p0.certificate); churn_drop=100*(1-p1.churn/p0.churn)
    n=len(dec); ncover=int(dec.covered.sum())
    breaches=int((dec.certificate>dec.baseline_certificate+1e-8).sum()); share_breaches=int((dec.max_share>dec.baseline_max_share+1e-8).sum()); violations=int(((dec.regret>dec.certificate+1e-8)&dec.covered).sum())
    (T/'selection_text.tex').write_text(
        f'With zero certificate slack, the mean certificate falls from {p0.certificate:.4f} to {p1.certificate:.4f} bps ({cert_drop:.1f}\\%). '
        f'Maximum share falls from {100*p0.max_share:.2f}\\% to {100*p1.max_share:.2f}\\%, and churn from {100*p0.churn:.2f}\\% to {100*p1.churn:.2f}\\% ({churn_drop:.1f}\\% relative reduction). '
        f'The mean-cost premium is {p1["mean"]-p0["mean"]:.5f} bps. Across {n} decisions, the certificate and share constraints have {breaches} and {share_breaches} violations, respectively, within numerical tolerance; among {ncover} covered decisions, {violations} losses exceed the computed certificate. '
        'Table~\\ref{tab:selection} reports the corresponding cost and allocation statistics.\n')
    # The previously reported figure uses the same archived data, with a corrected label.
    print('Tables and four figure sets written.')
if __name__=='__main__': main()
