"""Validate the returned aggregate market outputs and render manuscript assets.

The input archive contains day-level statistics and per-file metadata only.
No raw snapshots, route histories, or synthetic stand-ins are used here.
"""
from pathlib import Path
import json
import re
import shutil
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from market_proxy import DATES, VENUES, url

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'results' / 'market_proxy'
TABLES = ROOT / 'manuscript' / 'tables'
FIGURES = ROOT / 'results' / 'publication_figures'
SIDES = {'two': 'Symmetric', 'upper': 'Upper only', 'asymmetric': 'Asymmetric'}
POLICIES = {'Calibrated': 'Reference', 'Diagonal:0.2': 'Diagonal',
            'Shrinkage:0.2': 'Shrinkage', 'Fragility:0.2': 'Fragility',
            'Certified': 'Certified'}

def verify():
    m = pd.read_csv(DATA / 'market_proxy_day_metrics.csv')
    b = pd.read_csv(DATA / 'market_proxy_book_summary.csv')
    f = pd.read_csv(DATA / 'market_proxy_feasibility.csv')
    d = json.loads((DATA / 'market_proxy_design.json').read_text())
    p = pd.DataFrame(json.loads((DATA / 'input_provenance.json').read_text()))
    keys = {(day, venue) for day in DATES for venue in VENUES}
    assert d['dates'] == DATES and len(p) == len(b) == len(keys)
    assert set(zip(p.date, p.venue)) == set(zip(b.date, b.venue)) == keys
    assert all(r.url == url(r.venue, r.date) for r in p.itertuples())
    assert all(re.fullmatch(r'[0-9a-f]{64}', value) for value in p.sha256)
    assert (p.rows > 0).all() and (p.invalid >= 0).all() and (p.invalid <= p.rows).all()
    counts = b.groupby('date').aligned
    assert counts.nunique().eq(1).all()
    n = counts.first()
    assert [int(n.loc[dates].sum()) for dates in (DATES[:5], DATES[5:7], DATES[7:8], DATES[8:])] == [d[k] for k in ('train','cal','validation','test')]
    assert set(f.date) == set(DATES[-2:]) and f.feasible.sum() == d['feasible_test']
    assert all(r.aligned == n[r.date] and 0 < r.feasible <= r.aligned for r in f.itertuples())
    assert len(m) == 28 and not m.duplicated(['date','side','policy']).any()
    assert set(m.date) == set(DATES[-2:])
    assert all(set(g.policy) == set(POLICIES) - ({'Certified'} if side == 'upper' else set()) for (day,side),g in m.groupby(['date','side']))
    assert all(r.n == f.set_index('date').loc[r.date,'feasible'] for r in m.itertuples())
    for col in ('coverage','upper_coverage','route_upper_misses','max_share','churn'):
        assert m[col].between(0,1).all()
    assert (m.coverage <= m.upper_coverage + 1e-12).all()
    assert m.loc[m.side.eq('upper'), ['certificate','covered_violations']].isna().all().all()
    finite = m[~m.side.eq('upper')]
    assert finite.certificate.ge(0).all() and finite.covered_violations.eq(0).all()
    for (day, side), g in finite.groupby(['date','side']):
        g = g.set_index('policy')
        assert g.loc['Certified','certificate'] <= g.loc['Calibrated','certificate'] + 1e-10
        assert g.loc['Certified','max_share'] <= g.loc['Calibrated','max_share'] + 1e-10
    print(f"Verified aggregate consistency: {int(p.rows.sum()):,} source records; {int(n.sum()):,} aligned; {int(f.feasible.sum()):,} feasible test decisions.")
    return m, b, f, d, p, n

def tex_rows(name, rows):
    (TABLES / name).write_text(''.join(' & '.join(map(str,row)) + r' \\' + '\n' for row in rows) + '\\bottomrule\n')

def main():
    m,b,f,d,p,n = verify()
    ref = m[m.policy.eq('Calibrated')]
    tex_rows('market_coverage.tex', [
        (r.date[5:], SIDES[r.side], f'{100*r.coverage:.2f}', f'{100*r.upper_coverage:.2f}',
         f'{100*r.route_upper_misses:.2f}', f'{r.mean_width:.3f}')
        for r in ref.sort_values(['date','side']).itertuples()])
    two = m[(m.side=='two') & m.policy.isin(['Calibrated','Certified'])]
    tex_rows('market_selection.tex', [
        (r.date[5:], POLICIES[r.policy], f'{r.mean:.3f}', f'{r.regret:.3f}',
         f'{r.certificate:.3f}', f'{100*r.max_share:.1f}', f'{100*r.churn:.1f}')
        for r in two.sort_values(['date','policy']).itertuples()])
    tex_rows('market_counts.tex', [
        (day, f'{int(p[p.date.eq(day)].rows.sum()):,}', f'{int(n[day]):,}',
         next((k.title() for k,days in d['split_days'].items() if day in days)),
         f'{int(f.set_index("date").loc[day,"feasible"]):,}' if day in set(f.date) else '--')
        for day in DATES])
    for day in DATES[-2:]:
        sub=m[m.date.eq(day)]
        tex_rows('market_all_'+day[5:7]+'.tex',[
            (SIDES[r.side],POLICIES[r.policy],f'{r.mean:.3f}',f'{r.sd:.3f}',f'{r.tail_mean:.3f}',
             f'{100*r.max_share:.1f}',f'{100*r.churn:.1f}',f'{r.regret:.3f}',
             f'{r.certificate:.3f}' if np.isfinite(r.certificate) else '--',
             str(int(r.covered_violations)) if np.isfinite(r.covered_violations) else '--')
            for r in sub.itertuples()])
    plt.rcParams.update({'font.family':'DejaVu Serif','font.size':9,'axes.spines.top':False,
                         'axes.spines.right':False,'pdf.fonttype':42,'ps.fonttype':42})
    fig,ax=plt.subplots(1,2,figsize=(7.1,3.2),layout='constrained')
    xs=np.arange(2); colors=['#23618b','#b8652b','#53806e']
    for side,color,marker,offset in zip(SIDES,colors,['o','s','D'],[-.05,0,.05]):
        r=ref[ref.side.eq(side)].sort_values('date')
        ax[0].plot(xs+offset,100*r.coverage,marker=marker,color=color,label=SIDES[side],lw=1.3,markersize=5)
    ax[0].axhline(90,color='#555555',ls='--',lw=1,label='Nominal 90%')
    ax[0].set(xticks=xs,xticklabels=['1 Nov','1 Dec'],xlim=(-.13,1.13),ylim=(65,102),ylabel='Empirical set coverage (%)',title='(a) Coverage by score')
    ax[0].legend(frameon=False,fontsize=7.5,loc='lower left')
    for j,(day,r) in enumerate(two.groupby('date')):
        g=r.set_index('policy')
        a=g.loc['Calibrated']; c=g.loc['Certified']
        for k,key in enumerate(['churn','max_share','certificate']):
            reduction=100*(1-c[key]/a[key])
            ax[1].bar(k+(j-.5)*.32,reduction,.3,color=colors[j],label=['1 Nov','1 Dec'][j] if k==0 else '')
            ax[1].text(k+(j-.5)*.32,reduction+1,f'{reduction:.0f}',ha='center',fontsize=8)
    ax[1].set(xticks=range(3),xticklabels=['Churn','Max share','Certificate'],ylim=(0,64),ylabel='Reduction from reference (%)',title='(b) Symmetric certified selector')
    ax[1].legend(frameon=False,fontsize=8,loc='upper right')
    for a in ax: a.grid(axis='y',color='#e3e3e3',lw=.6); a.set_axisbelow(True)
    for ext in ('pdf','eps','png'):
        path=FIGURES / f'fig20_market_coverage_stability.{ext}'
        fig.savefig(path,dpi=600 if ext=='png' else 300,bbox_inches='tight')
    shutil.copy2(FIGURES/'fig20_market_coverage_stability.png',ROOT/'pictures'/'fig20_market_coverage_stability.png')
    plt.close(fig)

if __name__ == '__main__':
    main()
