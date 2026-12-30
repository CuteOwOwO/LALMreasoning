"""Written before any v284 answer was read. Usage: analyze.py MODEL. Rules are in README.md. Only sentences written down identically at all three speeds count."""
import json, re, sys
from pathlib import Path
import numpy as np
sys.stdout.reconfigure(encoding='utf-8'); H = Path(__file__).resolve().parent; model = sys.argv[1]; M = json.loads((H/'manifest.json').read_text()); A = {r['id']: r['answers'] for r in json.loads((H/f'{model}.json').read_text())['rows']}; rng = np.random.default_rng(284)
W = {w: i for i, w in enumerate('zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen twenty'.split())}
def num(s): m = re.search(r'\d+(\.\d+)?|'+'|'.join(sorted(W, key=len, reverse=True)), s.lower()); return np.nan if not m else float(W.get(m[0], m[0]) if m[0] in W else m[0])
norm = lambda s: re.sub(r"[^a-z' ]", ' ', s.lower().replace('’', "'")).split(); U = list(dict.fromkeys(x['utt'] for x in M['inputs'])); X = {(x['utt'], x['cond']): x for x in M['inputs']}; C = ('slow', 'normal', 'fast', 'silence', 'typed'); K = ('count0', 'count1', 'count2')
cnt = {c: np.array([[num(A[X[u, c]['id']][k]) for k in K] for u in U]) for c in C}; sec = {c: np.array([num(A[X[u, c]['id']]['seconds']) for u in U]) for c in C[:4]}; words = np.array([X[u, 'normal']['words'] for u in U])
script = {u: [norm(A[X[u, c]['id']]['transcript']) for c in C[:3]] for u in U}; same = np.array([script[u][0] == script[u][1] == script[u][2] for u in U]); right = np.array([script[u][1] == norm(X[u, 'normal']['sentence']) for u in U]); own = np.array([len(script[u][1]) for u in U])
ok = same & np.all([np.isfinite(cnt[c]).all(1) & (cnt[c] > 0).all(1) for c in C], 0); mean = {c: cnt[c].mean(1) for c in C}; rd = lambda v: round(float(v), 3)
def ratio(a, b, ix): d = np.log(mean[a][ix]/mean[b][ix]); b_ = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(4000)]; return [rd(np.exp(v)) for v in (d.mean(), *np.percentile(b_, [2.5, 97.5]))]
ix = np.flatnonzero(ok); o = dict(model=model, sentences=len(U), same_transcript_at_all_speeds=int(same.sum()), also_matches_reference=int((same & right).sum()), used=len(ix), answers_that_are_numbers=rd(np.mean([np.isfinite(cnt[c]).mean() for c in C])))
if len(ix) > 5:
    o['mean_count'] = {c: rd(mean[c][ix].mean()) for c in C}; o['words_in_own_transcript'] = rd(own[ix].mean()); o['mean_seconds_said'] = {c: rd(np.nanmean(sec[c][ix])) for c in C[:4]}; o['true_seconds'] = {c: rd(np.mean([X[U[i], c]['seconds'] for i in ix])) for c in C[:4]}
    o['ratio_slow_fast'] = ratio('slow', 'fast', ix); o['ratio_silence_normal'] = ratio('silence', 'normal', ix); o['ratio_slow_normal'] = ratio('slow', 'normal', ix); o['slow_fast_by_wording'] = {k: rd(np.exp(np.log(cnt['slow'][ix, j]/cnt['fast'][ix, j]).mean())) for j, k in enumerate(K)}; o['slow_higher_equal_lower'] = [int((mean['slow'][ix] > mean['fast'][ix]).sum()), int((mean['slow'][ix] == mean['fast'][ix]).sum()), int((mean['slow'][ix] < mean['fast'][ix]).sum())]
    o['count_follows_words'] = {c: rd(np.corrcoef(mean[c][ix], own[ix])[0, 1]) for c in C}; o['exactly_right'] = {c: rd(np.mean(cnt[c][ix] == own[ix][:, None])) for c in C}
    r, s = o['ratio_slow_fast'], o['ratio_silence_normal']; o['keep'] = dict(enough=len(ix) >= 20, slow_gets_more=r[0] >= 1.15 and r[1] > 1, not_just_length=np.log(s[0]) < np.log(o['ratio_slow_normal'][0])/2, can_count_typed=o['count_follows_words']['typed'] >= .7); o['keep'] = {k: bool(v) for k, v in o['keep'].items()}; o['keep']['all'] = all(o['keep'].values())
print(json.dumps(o, indent=1, ensure_ascii=False)); (H/f'summary_{model}.json').write_text(json.dumps(o, indent=1)+'\n', encoding='utf-8', newline='\n')
