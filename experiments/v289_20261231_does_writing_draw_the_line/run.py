"""Usage: run.py MODEL [--smoke]. A syllable is played (or its pronunciation is typed) and the model picks what the character means.
For each test character the very same recordings are used with four pairs of meanings, plus one question that shows the two pronunciations themselves. Score: lean towards the first option, both orders and two wordings averaged."""
from functools import lru_cache
import importlib.util, json, platform, sys, time
from pathlib import Path
import numpy as np, soundfile as sf, torch, transformers
HERE = Path(__file__).resolve().parent; WAV = Path('/mnt/local/i_Angus/lalm_reasoning/v289'); SR = 16000
ASK = {'audio': ('录音里念了一个汉字。这个字是什么意思？\nA. {}\nB. {}\n请只回答A或B。\n', '请听录音里念的汉字，选出它的意思。\nA. {}\nB. {}\n只回答A或B。\n'),
 'typed': ('有一个汉字，读音是{r}。这个字是什么意思？\nA. {}\nB. {}\n请只回答A或B。\n', '请看这个汉字的读音：{r}。选出它的意思。\nA. {}\nB. {}\n只回答A或B。\n'),
 'sound': ('录音里念了一个汉字。它的读音是哪一个？\nA. {}\nB. {}\n请只回答A或B。\n', '请听录音里念的汉字，选出它的读音。\nA. {}\nB. {}\n只回答A或B。\n')}
WRITE = '请写出录音里念的那个汉字，只写一个字。\n'
MARK = dict(a='āáǎà', e='ēéěè', i='īíǐì', o='ōóǒò', u='ūúǔù', v='ǖǘǚǜ')
def tone(s):
    """hao4 -> hào"""
    b, t = s[:-1], int(s[-1]); i = next((b.index(c) for c in 'ae' if c in b), None); i = b.index('ou') if i is None and 'ou' in b else i; i = max(j for j, c in enumerate(b) if c in 'iouv') if i is None else i; return (b[:i]+MARK[b[i]][t-1]+b[i+1:]).replace('v', 'ü')
def forms(s): return tone(s), s.replace('v', 'ü'), f"{s[:-1].replace('v', 'ü')}，第{'一二三四'[int(s[-1])-1]}声"
def questions(w):
    """name -> (option that fits reading 1, option that fits reading 2). 'same': both meanings are written with the same character."""
    if w['use'] == 'dev': return dict(dev=(w['a'], w['mq']))
    return dict(same=(w['a'], w['b']), diff1=(w['a'], w['mq']), diff2=(w['mp'], w['b']), diff3=(w['mp'], w['mq']))
def module(name, path): s = importlib.util.spec_from_file_location(name, path); m = importlib.util.module_from_spec(s); s.loader.exec_module(m); return m

@torch.inference_mode()
def main():
    model, smoke = sys.argv[1], '--smoke' in sys.argv; kind = 'omni' if model.startswith('omni') else model
    four = module('four', next(HERE.parent.glob('v248_*'))/'measure.py'); base, sha = four.base, four.base.p.sha; src = (next(HERE.parent.glob('v275_*'))/'score16.py').read_text(encoding='utf-8'); a, b = src.index('def one_encode'), src.index('@torch.inference_mode()'); space = dict(torch=torch, np=np, base=base); exec('import torch\n'+src[a:b], space)
    gpu, weights, net, proc, rev = four.load(model); tok = proc.tokenizer
    if kind != 'omni': space['one_encode'](net)
    base.p.qwen_wave = lru_cache(maxsize=2)(base.p.qwen_wave); proc.feature_extractor = cache = space['FeatureCache'](proc.feature_extractor); lab = [tok.encode(w, add_special_tokens=False) for w in 'AB']; assert all(len(t) == 1 for t in lab); lab = [t[0] for t in lab]; size = 1 if kind == 'audio_flamingo3' else 10
    D = json.loads((HERE/'items.json').read_text(encoding='utf-8')); by = {}
    for r in json.loads((HERE/'recordings.json').read_text()): assert sha(WAV/r['file']) == r['wav']; by.setdefault(r['syllable'], []).append(r)
    t0, seen, worst, count = time.time(), {}, 0., 0; now = WAV/f'now_{model}.wav'
    def run(P, audio):
        b = base.make_inputs(proc, kind, P, [str(now)]*len(P), 'audio' if audio else 'text'); m = b.get('attention_mask'); assert m is None or bool(m.all()), 'padding found'; y = net(**b.to('cuda'), use_cache=False).logits[:, -1].float(); return (y[:, lab[0]]-y[:, lab[1]]).tolist(), [int(t) in lab for t in y.argmax(-1)]
    def fresh(): cache.entries.clear(); base.p.qwen_wave.cache_clear()
    def score(prompts, audio, key):
        """Lean towards A for every prompt; prompts of one length share a batch. Checked against single runs."""
        nonlocal worst, count
        P = [dict(prompt=p) for p in prompts]; L = [len(tok.encode(p)) for p in prompts]; z, top = [None]*len(P), [None]*len(P)
        for n in sorted(set(L)):
            g = [i for i in range(len(P)) if L[i] == n]
            for j in range(0, len(g), size):
                k = g[j:j+size]
                for i, v, t in zip(k, *run([P[i] for i in k], audio)): z[i], top[i] = v, t
        if key not in seen or count % 100 == 0: i = count % len(P); cache.entries.clear(); seen[key] = 1; e = abs(run([P[i]], audio)[0][0]-z[i]); worst = max(worst, e); assert e < .75, (key, e)
        count += 1; return z, top
    def ask(w, s, mode, given, q):
        """All pairs of meanings for one recording or one typed pronunciation. margin > 0: leans to the meaning that fits reading 1."""
        N, P = list(q), []
        for n in N:
            for t in ASK['sound' if n == 'sound' else mode]:
                for o in (q[n], q[n][::-1]): P.append(t.format(*o, r=given))
        z, top = score(P, mode == 'audio', (mode, w['use'])); return dict(c=w['c'], use=w['use'], syllable=s, reading=1 if s == w['x'] else 2, mode=mode, margin={n: (z[4*i]-z[4*i+1]+z[4*i+2]-z[4*i+3])/4 for i, n in enumerate(N)}, z=z, top=float(np.mean(top)))
    def load(r, times): x = sf.read(WAV/r['file'])[0]; sf.write(now, np.tile(x, times), SR, subtype='PCM_16'); fresh()
    def write():
        b = base.make_inputs(proc, kind, [dict(prompt=WRITE)], [str(now)], 'audio').to('cuda'); y = net.generate(**b, max_new_tokens=8, do_sample=False); return tok.decode(y[0, b['input_ids'].shape[1]:], skip_special_tokens=True)
    dev, test = [w for w in D['words'] if w['use'] == 'dev'], [w for w in D['words'] if w['use'] == 'test']
    if smoke:
        w = dev[0]; r = by[w['x']][0]; load(r, 3); print(forms(w['x']), [tone(s) for s in ('hao3', 'lv4', 'dou1', 'guan1', 'jiu3', 'gui4', 'xue2')], ask(w, w['x'], 'audio', None, dict(questions(w), sound=(tone(w['x']), tone(w['y'])))), ask(w, w['x'], 'typed', forms(w['x'])[0], questions(w)), repr(write()), 'worst', worst); print('DONE smoke', round(time.time()-t0, 1)); return
    out = (HERE/f'{model}.jsonl').open('x', encoding='utf-8'); put = lambda r, **k: out.write(json.dumps(dict(r, **k), ensure_ascii=False)+'\n')
    def auc(rows): p, n = (np.array([r['margin']['dev'] for r in rows if r['reading'] == k]) for k in (1, 2)); return float(((p[:, None] > n[None])+.5*(p[:, None] == n[None])).mean())
    level = {}
    for times in (1, 3):
        v = []
        for w in dev:
            R = []
            for s in (w['x'], w['y']):
                for r in by[s]: load(r, times); R.append(ask(w, s, 'audio', None, questions(w))); put(R[-1], speaker=r['speaker'], times=times)
            v.append(auc(R))
        level[times] = float(np.mean(v)); print('practice pairs, played', times, 'times: AUC', round(level[times], 3), round(time.time()-t0, 1), flush=True)
    times = 3 if level[3] > level[1] else 1; said = {}
    for i, w in enumerate(test):
        for s in (w['x'], w['y']):
            for r in by[s]:
                load(r, times); o = ask(w, s, 'audio', None, dict(questions(w), sound=(tone(w['x']), tone(w['y']))))
                if r['file'] not in said: said[r['file']] = write()
                put(o, speaker=r['speaker'], times=times, written=said[r['file']])
            for f in forms(s): put(ask(w, s, 'typed', f, questions(w)), form=f)
        out.flush()
        if i % 8 == 7: print(i+1, 'of', len(test), 'characters', round(time.time()-t0, 1), flush=True)
    out.close(); (HERE/f'{model}.runtime.json').write_text(json.dumps(dict(host=platform.node(), gpu=gpu, weights=weights, revision=rev, torch=torch.__version__, transformers=transformers.__version__, items=sha(HERE/'items.json'), recordings=sha(HERE/'recordings.json'), script=sha(Path(__file__)), practice=level, played=times, largest_gap_to_single_runs=worst), indent=1)+'\n'); print('DONE', count, round(time.time()-t0, 1), 'gap', worst, flush=True)
if __name__ == '__main__': main()
