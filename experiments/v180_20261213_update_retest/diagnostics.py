"""Exploratory variance diagnostics, conditional on the same animals and question sets."""
from stats import *
source=json.loads((ROOT/'recordings.json').read_bytes())
rows=[r for r in source['fp'] if r['mode']=='sound']
good=[r for r in rows if r['old_min']>=np.log(9) and r['Rbase']==1]
checks={}
for key,subset,ctrl in [('prior_adjusted',rows,BASE+['old_utility','A0','B0']),
                        ('high_adjusted',good,BASE)]:
    checks[key]=describe(subset,controls=ctrl,boot=True)
for kind in ['A','B']:
    # Did animals that scored higher for rule changes move away from the usual answer on conflicts?
    checks[kind+'_conflict']=describe(rows,kind+'S',kind+'conflictmargin')
    checks[kind+'_agree']=describe(rows,kind+'S',kind+'agreemargin')
for key,z in checks.items():
    print(key,z['n'],z['r'],z.get('ci'))
write_once('diagnostics.json',checks)
