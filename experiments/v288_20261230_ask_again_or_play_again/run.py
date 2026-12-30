"""Usage: run.py MODEL [--smoke]. Loads a model once, finds the noise level where one listen and one question are worth about .70 (first 4 clips per word), then runs the test clips at that level: ask twice, ask three times, play twice, or add other text of the same length.
Scoring as in v285 run.py: 16 kHz, no padding, one recording per batch, checked against single native runs."""
from functools import lru_cache
import importlib.util, json, platform, random, string, sys, time, wave
from pathlib import Path
import librosa, numpy as np, torch, transformers
HERE = Path(__file__).resolve().parent; TMP = Path('/mnt/local/i_Angus/lalm_reasoning/v288'); SEED, SR, NOISE, SLOT = 2881230, 16000, .03, 2.0
def module(name, path): s = importlib.util.spec_from_file_location(name, path); m = importlib.util.module_from_spec(s); s.loader.exec_module(m); return m
NAME = dict(speech={w: w for w in ('stop', 'nine', 'zero', 'three', 'left', 'right', 'yes', 'four')},
 sound=dict(pig='a pig grunting', frog='a frog croaking', hen='a hen clucking', sheep='a sheep bleating', crow='a crow cawing', helicopter='a helicopter flying', train='a train passing', door_wood_knock='someone knocking on a door'),
 typed={w: w for w in ('water', 'chair', 'light', 'stone', 'paper', 'bread', 'clock', 'grass')})
ASK = dict(speech='One word is said in the recording. Which word is it?', sound='One kind of sound is heard in the recording. Which is it?', typed='One word was written down badly in the recording. Which word is it?')
OTHER = 'One shape is printed on the card. Which shape is it?\nA. {}\nB. {}\nReply with just A or B.\n'; LISTEN = 'Please pay close attention to the recording above, because the question that follows is about it. Take your time.\n'
GRID = dict(speech=[6, 3, 0, -3, -6, -9, -12], sound=[6, 3, 0, -3, -6, -9, -12], typed=[.3, .45, .6, .7, .8]); EASIER = dict(speech=3, sound=3, typed=-.15)
STYLE = ('ask1', 'ask2', 'ask3', 'other_question', 'please_listen')   # what follows the recording
def pink(n, rng): f = np.fft.rfftfreq(n, 1/SR); s = np.fft.rfft(rng.standard_normal(n)); s *= np.r_[0, 1/np.sqrt(np.maximum(f[1:], 50))]; x = np.fft.irfft(s, n); return x/np.sqrt((x**2).mean())*NOISE
def active(x): e = np.sqrt((librosa.util.frame(np.pad(x, (0, 400)), frame_length=400, hop_length=400)**2).mean(0)); return np.sqrt((e[e > e.max()*.1]**2).mean())
def pairs(m, t):
    """Own word against three others, both orders. Every pair of words is asked from both sides, so a fixed taste for one word cancels in the AUC."""
    L = list(NAME[m]); i = L.index(t); return [(t, L[(i+d) % 8], s) for d in (1, 7, 4) for s in (0, 1)]
def prompt(m, a, b, s, style='ask1'):
    x, y = (b, a) if s else (a, b); q = f'{ASK[m]}\nA. {NAME[m][x]}\nB. {NAME[m][y]}\nReply with just A or B.\n'; o = OTHER.format(*(('square', 'circle') if s else ('circle', 'square')))
    return dict(ask1=q, ask2=q*2, ask3=q*3, other_question=o+q, please_listen=LISTEN+q)[style]
def garble(w, p, rng): return ''.join(rng.choice(string.ascii_lowercase) if rng.random() < p else c for c in w)
def clean(item):
    x = librosa.load(TMP/item['file'], sr=SR)[0]; N = int(SLOT*SR)
    if item['material'] == 'sound': x = np.pad(x, (0, max(0, N-len(x)))); e = np.convolve(x**2, np.ones(N), 'valid'); j = int(e.argmax()); x = x[j:j+N]
    x = x*np.minimum(1, np.minimum(np.arange(len(x)), np.arange(len(x))[::-1])/160); x = x/active(x)*NOISE; a = (N-len(x))//2; return np.pad(x, (a, N-len(x)-a))
def versions(item, level, main):
    """name -> (recording or typed line, what follows it). play2 is the very same noisy recording twice; easier is the same noise 3 dB lower."""
    m = item['material']
    if m == 'typed':
        r = random.Random(f"{SEED}-{item['n']}-{main}"); g = garble(item['thing'], level, r); v = {k: (g, k) for k in STYLE}
        return {'ask1': v['ask1']} if not main else dict(v, play2=(f'{g}, {g}', 'ask1'), easier=(garble(item['thing'], level+EASIER[m], random.Random(f"{SEED}-{item['n']}-{main}")), 'ask1'), clean=(item['thing'], 'ask1'))
    y = clean(item); n = pink(int(SLOT*SR), np.random.default_rng([SEED, item['n'], int(main)])); x = y*10**(level/20)+n; v = {k: (x, k) for k in STYLE}
    return {'ask1': v['ask1']} if not main else dict(v, play2=(np.tile(x, 2), 'ask1'), easier=(y*10**(level/20)+n*10**(-EASIER[m]/20), 'ask1'), clean=(y, 'ask1'))
def auc(p, n): p, n = np.asarray(p)[:, None], np.asarray(n)[None]; return float(((p > n)+.5*(p == n)).mean())
def pair_auc(rows, m, key):
    z = {}
    for r in rows: z.setdefault((r['thing'], key(r)), []).append(r['margin'])
    L = list(NAME[m]); v = []
    for i, a in enumerate(L):
        for d in (1, 4):
            b = L[(i+d) % 8]
            if d == 4 and i >= 4: continue
            pa = [r['margin'][b] for r in rows if r['thing'] == a]; pb = [-r['margin'][a] for r in rows if r['thing'] == b]; v.append(auc(pa, pb))
    return float(np.mean(v))

@torch.inference_mode()
def main():
    model, smoke = sys.argv[1], '--smoke' in sys.argv; kind = 'omni' if model.startswith('omni') else model
    four = module('four', next(HERE.parent.glob('v248_*'))/'measure.py'); base, sha = four.base, four.base.p.sha; src = (next(HERE.parent.glob('v275_*'))/'score16.py').read_text(encoding='utf-8'); a, b = src.index('def one_encode'), src.index('@torch.inference_mode()'); space = dict(torch=torch, np=np, base=base); exec('import torch\n'+src[a:b], space)
    gpu, weights, net, proc, rev = four.load(model); tok = proc.tokenizer
    if kind != 'omni': space['one_encode'](net)
    base.p.qwen_wave = lru_cache(maxsize=2)(base.p.qwen_wave); proc.feature_extractor = cache = space['FeatureCache'](proc.feature_extractor); lab = [tok.encode(w, add_special_tokens=False) for w in 'AB']; assert all(len(t) == 1 for t in lab); lab = [t[0] for t in lab]; size = 1 if kind == 'audio_flamingo3' else 6
    items = json.loads((HERE/'items.json').read_text()); wav = TMP/f'now_{model}.wav'; t0 = time.time(); seen = {}; worst = 0.; count = 0
    def run(P, audio):
        b = base.make_inputs(proc, kind, P, [str(wav)]*len(P), 'audio' if audio else 'text'); m = b.get('attention_mask'); assert m is None or bool(m.all()), 'padding found'; y = net(**b.to('cuda'), use_cache=False).logits[:, -1].float(); return (y[:, lab[0]]-y[:, lab[1]]).tolist(), [int(t) in lab for t in y.argmax(-1)]
    def ask(item, name, x, style):
        nonlocal worst, count
        m = item['material']; audio = m != 'typed'; cache.entries.clear(); base.p.qwen_wave.cache_clear(); pre = '' if audio else f'Recording: {x}\n'; Q = pairs(m, item['thing']); P = [dict(prompt=pre+prompt(m, *q, style)) for q in Q]; clip = 0
        if audio:
            clip = int((np.abs(x) > 1).sum())
            with wave.open(str(wav), 'wb') as h: h.setnchannels(1); h.setsampwidth(2); h.setframerate(SR); h.writeframes((np.clip(x, -1, 1)*32767).astype('<i2').tobytes())
        L = [len(tok.encode(p['prompt'])) for p in P]; z, top = [None]*len(P), [None]*len(P)
        for n in sorted(set(L)):
            g = [i for i in range(len(P)) if L[i] == n]
            for j in range(0, len(g), size):
                k = g[j:j+size]
                for i, v, t in zip(k, *run([P[i] for i in k], audio)): z[i], top[i] = v, t
        if (m, name) not in seen or count % 200 == 0:
            i = count % len(P); cache.entries.clear(); seen[m, name] = 1; e = abs(run([P[i]], audio)[0][0]-z[i]); worst = max(worst, e); assert e < .75, (item, name, e)
        count += 1; mg = {o: (z[2*j]-z[2*j+1])/2 for j, o in enumerate(q[1] for q in Q[::2])}; return dict(item=item['n'], material=m, thing=item['thing'], look=name, margin=mg, z=z, top=float(np.mean(top)), clipped=clip)
    dev, test = [x for x in items if x['use'] == 'level'], [x for x in items if x['use'] == 'test']
    if smoke:
        for m in NAME:
            x = next(x for x in test if x['material'] == m)
            for k, v in versions(x, GRID[m][1], True).items(): r = ask(x, k, *v); v = v[0]; print(m, x['thing'], k, {a: round(c, 2) for a, c in r['margin'].items()}, 'on top', r['top'], v if isinstance(v, str) else round(len(v)/SR, 1), flush=True)
        print('DONE smoke, largest gap to single runs', worst, round(time.time()-t0, 1)); return
    level, curve = {}, {}; out = (HERE/f'{model}.jsonl').open('x')
    for m in NAME:
        curve[m] = {}
        for g in GRID[m]: rows = [ask(x, 'ask1', *versions(x, g, False)['ask1']) for x in dev if x['material'] == m]; curve[m][g] = pair_auc(rows, m, lambda r: 0)
        level[m] = min(GRID[m], key=lambda g: abs(curve[m][g]-.70)); print(m, {g: round(v, 3) for g, v in curve[m].items()}, 'level', level[m], round(time.time()-t0, 1), flush=True)
    for x in test:
        for k, v in versions(x, level[x['material']], True).items(): out.write(json.dumps(ask(x, k, *v))+'\n')
        out.flush()
        if x['n'] % 16 == 0: print(x['material'], x['thing'], x['n'], round(time.time()-t0, 1), flush=True)
    out.close(); (HERE/f'{model}.runtime.json').write_text(json.dumps(dict(host=platform.node(), gpu=gpu, weights=weights, revision=rev, torch=torch.__version__, transformers=transformers.__version__, items=sha(HERE/'items.json'), script=sha(Path(__file__)), level=level, curve=curve, largest_gap_to_single_runs=worst), indent=1)+'\n'); print('DONE', count, round(time.time()-t0, 1), 'gap', worst, flush=True)
if __name__ == '__main__': main()
