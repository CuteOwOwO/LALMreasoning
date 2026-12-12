"""Draw the source-level cross-table reproducibility plot."""
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
summary = json.loads((HERE/'summary.json').read_text())
sources = summary['recordings']
a = np.array([r['a'] for r in sources])
b = np.array([r['b'] for r in sources])
concepts = np.array([r['concept'] for r in sources])
for key in np.unique(concepts):
    sel = concepts == key
    a[sel] -= a[sel].mean()
    b[sel] -= b[sel].mean()
fig, ax = plt.subplots(figsize=(6.6,4.9),layout='constrained')
ax.axhline(0,color='#CED5DB',lw=.9)
ax.axvline(0,color='#CED5DB',lw=.9)
ax.scatter(a,b,s=26,color='#00748A',alpha=.63,edgecolors='white',linewidths=.4)
ax.set(xlabel='Answer margin on table set A\n(centered within event category)',
       ylabel='Answer margin on table set B\n(centered within event category)',
       title='Do the same recordings work better on new rule tables?')
s=summary['recognized']
lo,hi=s['pearson_ci']
ax.text(.03,.95,f"{s['n']} recordings  |  Pearson r = {s['pearson']:.2f}\n95% interval [{lo:.2f}, {hi:.2f}]",
        transform=ax.transAxes,va='top',color='#233444',
        bbox=dict(facecolor='white',edgecolor='none',alpha=.92))
ax.spines[['top','right']].set_visible(False)
for suffix in ('png','pdf'):
    fig.savefig(HERE/f'recording_retest.{suffix}',dpi=180)
