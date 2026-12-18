"""Build the two refinement tables and the scalability figure from CSV outputs."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from render_results import rows,save,ROOT,F


def main():
    d=ROOT/'results'/'refinement'
    a=pd.read_csv(d/'asymmetric_summary.csv'); b=pd.read_csv(d/'scalability_summary.csv')
    rows('asymmetric.tex',[(r.score,f'{r.lower_width:.4f}',f'{r.upper_width:.4f}',f'{100*r.coverage:.2f}',f'{r.certificate:.4f}',f'{r.mean_cost:.5f}') for r in a.itertuples(index=False)])
    def fmt(x,n=4): return '--' if not np.isfinite(x) else f'{x:.{n}f}'
    rows('scaling.tex',[(r.m,int(r.subset_vertices),fmt(r.lower),fmt(r.upper),fmt(r.exact_upper),fmt(r.bracket_ms,2),fmt(r.exact_ms,2)) for r in b.itertuples(index=False)])
    fig,ax=plt.subplots(1,2,figsize=(7.1,3.3),layout='constrained')
    ax[0].fill_between(b.m,b.lower,b.upper,color='#dce7f0',label='Mean bracket')
    ax[0].plot(b.m,b.lower,'o-',color='#23618b',lw=1,label='Subset lower')
    ax[0].plot(b.m,b.upper,'s-',color='#b8652b',lw=1,label='Relaxed upper')
    ax[0].plot(b.m,b.exact_upper,'D',color='#303030',label='Full enumeration')
    ax[0].set_ylabel('Mean regret bound (bps)'); ax[0].legend(fontsize=7.5)
    ax[1].plot(b.m,b.bracket_ms,'o-',color='#23618b',label='Bracket')
    ax[1].plot(b.m,b.exact_ms,'D-',color='#303030',label='Full enumeration')
    ax[1].set_yscale('log'); ax[1].set_ylabel('Mean computation time (ms)'); ax[1].legend(fontsize=8)
    for a in ax:
        a.set_xlabel('Venue count'); a.set_xticks(b.m); a.grid(color='#e2e2e2')
    save(fig,'fig19_certificate_scaling')
    import shutil
    shutil.copy2(F/'fig19_certificate_scaling.png',ROOT/'pictures'/'fig19_certificate_scaling.png')
if __name__=='__main__': main()
