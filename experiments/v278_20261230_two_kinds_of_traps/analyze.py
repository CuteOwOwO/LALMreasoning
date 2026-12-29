"""Written before any v278 score exists. Usage: analyze.py MODEL. Criteria T1-T5 are in README.md."""
import json, sys
from pathlib import Path
import numpy as np
sys.stdout.reconfigure(encoding='utf-8'); H = Path(__file__).resolve().parent; model = sys.argv[1]; rng = np.random.default_rng(278)
M = json.loads((H/'manifest.json').read_text(encoding='utf-8')); I, Q = M['inputs'], M['questions']; AN = list(M['truth'])
raw = {x['id']: json.loads((H/model/f"{x['id']}.json").read_text()) for x in I}; lab = json.loads((H/model/'runtime.json').read_text())['labels']
Z = {k: np.array(v['z'])[:, 0]-np.array(v['z'])[:, 1] for k, v in raw.items()}
fam, prop, fold = (np.array([q[k] for q in Q]) for k in ('fam', 'prop', 'fold')); fact = fam != 'isa'; SG = np.array([[1 if t else -1 for t in M['truth'][a]] for a in AN])
S = [x for x in I if x['mode'] == 'sound']; an = np.array([AN.index(x['animal']) for x in S]); X = np.stack([Z[x['id']] for x in S]); ZT = np.stack([Z[f'text_{a}'] for a in AN]); z0 = Z['mute']
def bal(z, k, c):
    """Accuracy with Yes-cells and No-cells weighted equally."""
    ok = z*SG[k] > 0; return float(np.mean([ok[c & (SG[k] == s)].mean() for s in (1, -1) if (c & (SG[k] == s)).any()]))
bs = lambda z, k, c: float(np.mean([(z*SG[k])[c & (SG[k] == s)].mean() for s in (1, -1) if (c & (SG[k] == s)).any()]))
def cen(v):
    v = np.array(v, float)
    for k in range(7): v[an == k] -= v[an == k].mean()
    return v
def ci(v):   # v: one value per animal
    v = np.array(v, float); b = v[rng.integers(7, size=(5000, 7))].mean(1); return [round(float(x), 3) for x in (v.mean(), np.percentile(b, 2.5), np.percentile(b, 97.5))]
def rci(x, y):
    f = lambda i: np.mean([np.corrcoef(cen2(a, i), cen2(b, i))[0, 1] for a, b in zip(x, y)])
    def cen2(v, i):
        v = np.array(v, float)[i]; g = an[i]
        for k in range(7): v[g == k] -= v[g == k].mean()
        return v
    b = [f(np.concatenate([rng.choice(np.flatnonzero(an == a), (an == a).sum()) for a in range(7)])) for _ in range(1000)]; return [round(float(v), 3) for v in (f(np.arange(len(an))), np.nanpercentile(b, 2.5), np.nanpercentile(b, 97.5))]
FAM = [f for f in dict.fromkeys(fam) if f != 'isa']; o = dict(model=model, yes_no_top=float(np.mean([t in lab for v in raw.values() for t in v['top']])))
o['recognised'] = float(np.mean([np.argmax([X[i][(fam == 'isa') & (prop == e)].mean() for e in range(7)]) == an[i] for i in range(len(S))]))
o['table'] = {f: dict(text=round(np.mean([bal(ZT[k], k, fam == f) for k in range(7)]), 3), sound=round(np.mean([np.mean([bal(X[i], k, fam == f) for i in np.flatnonzero(an == k)]) for k in range(7)]), 3), silence_margin=round(float(z0[fam == f].mean()), 2)) for f in FAM}
o['gate'] = bool(min(o['table'][f]['text'] for f in ('plain0', 'plain1')) >= .75 and o['recognised'] >= .75 and o['yes_no_top'] >= .9)
plain = np.isin(fam, ['plain0', 'plain1']); G, C = [], []
for f in (0, 1):
    c = plain & (fold == f); D = (ZT-z0)[an]; G.append(((X-z0)[:, c]*D[:, c]).sum(1)/(D[:, c]**2).sum(1)); C.append((X[:, c]*ZT[an][:, c]).sum(1)/(ZT[an][:, c]**2).sum(1))
o['gain'] = round(float(np.mean(G)), 3); ani = lambda v: [np.mean([v[i] for i in np.flatnonzero(an == k)]) for k in range(7)]
def side(pick, wordings):
    """Families are chosen on fold f with the typed name only; everything is scored on the other fold."""
    d, mg, used = np.zeros(7), [], []
    n = 0
    for f in (0, 1):
        fs = [w for w in wordings if pick(np.mean([bal(ZT[k], k, (fam == w) & (fold == f)) for k in range(7)]))]; used.append(fs)
        for w in fs:
            c = (fam == w) & (fold == 1-f); d += np.array(ani([bal(X[i], an[i], c) for i in range(len(S))]))-np.array([bal(ZT[k], k, c) for k in range(7)]); n += 1
        mg.append([np.mean([bs(X[i], an[i], (fam == w) & (fold == 1-f)) for w in fs]) if fs else np.nan for i in range(len(S))])
    if not all(used): return dict(families=used, note='no family chosen in at least one fold')
    snd = [bal(X[i], an[i], (fam == w) & (fold == 1-f)) for f in (0, 1) for w in used[f] for i in range(len(S))]
    return dict(families=used, sound_minus_text=ci(d/n), sound_accuracy=round(float(np.mean(snd)), 3), gain_vs_signed_margin=rci(G, mg))
NEW = [f for f in FAM if f.startswith('neg_') and f != 'neg_false']
o['T1 trap in the model (new negations, typed < .4)'] = t1 = side(lambda a: a < .4, NEW); o['T4 negations the typed name gets right (> .6)'] = side(lambda a: a > .6, NEW)
base = {'hint0': 'plain0', 'hint1': 'plain1'}; cell = np.stack([np.array([f.startswith('hint') and ((f.endswith('yes')) == (s < 0)) for f, s in zip(fam, SG[k])]) for k in range(7)]); right = np.stack([np.array([f.startswith('hint') and ((f.endswith('yes')) == (s > 0)) for f, s in zip(fam, SG[k])]) for k in range(7)])
def hint(mask):
    loss = lambda z, k: np.mean([(z*SG[k] > 0)[(fam == b) & (SG[k] == s)].mean()-(z*SG[k] > 0)[mask[k] & np.char.startswith(fam.astype(str), h) & (SG[k] == s)].mean() for h, b in base.items() for s in (1, -1)])
    lt, ls = np.array([loss(ZT[k], k) for k in range(7)]), np.array(ani([loss(X[i], an[i]) for i in range(len(S))]))
    mg = [[np.mean([(X[i]*SG[an[i]])[mask[an[i]] & (fold == 1-f) & (SG[an[i]] == s)].mean() for s in (1, -1)]) for i in range(len(S))] for f in (0, 1)]
    return dict(text_loss=round(lt.mean(), 3), sound_loss=round(ls.mean(), 3), sound_loss_minus_text_loss=ci(ls-lt), gain_vs_signed_margin=rci(G, mg))
o['silence shift by hint'] = round(float(np.mean([z0[fam == h+'_yes'].mean()-z0[fam == h+'_no'].mean() for h in base])), 2)
o['T2 trap in the question (wrong hint)'] = t2 = hint(cell); o['right hint, for reference'] = hint(right)
o['T5 raw squared error on the other fold'] = {n: {p: round(float(np.mean([((X-v)[:, m & (fold == 1-f)]**2).mean() for f, v in ((f, z0+G[f][:, None]*(ZT-z0)[an] if p == 'gain formula' else C[f][:, None]*ZT[an]) for f in (0, 1))])), 3) for p in ('gain formula', 'shrunken text')} for n, m in (('negations', np.char.startswith(fam.astype(str), 'neg_')), ('hints', np.char.startswith(fam.astype(str), 'hint')))}
o['verdict'] = dict(gate=o['gate'], T1=bool('sound_minus_text' in t1 and t1['sound_minus_text'][1] > 0 and t1['gain_vs_signed_margin'][2] < 0), T2=bool(o['silence shift by hint'] > 0 and t2['sound_loss_minus_text_loss'][1] > 0 and t2['gain_vs_signed_margin'][1] > 0),
    T3=bool('sound_accuracy' in t1 and t1['sound_accuracy'] <= .5), T5=all(v['gain formula'] < v['shrunken text'] for v in o['T5 raw squared error on the other fold'].values()))
print(json.dumps(o, ensure_ascii=False, indent=1)); (H/f'summary_{model}.json').write_text(json.dumps(o, indent=1)+'\n', encoding='utf-8', newline='\n')
