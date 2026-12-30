"""Usage: run.py MODEL [--smoke]. SAKURA items, greedy generation. Same recording, eight ways of asking (see README.md). Writes MODEL.jsonl with the full answers."""
import gc, importlib.util, json, platform, random, re, sys, time
from pathlib import Path
import torch, transformers
HERE = Path(__file__).resolve().parent; DATA = Path('/mnt/local/i_Angus/mai-sakura/data'); SEED = 2901231; SIZE = dict(Animal=500, Gender=200, Emotion=200, Language=200)
HEAR = dict(Animal='which animal you hear', Gender='what gender the speaker is', Emotion='which emotion you hear', Language='which language you hear')
CAPTION = dict(Animal='The animal making the sound is {}.', Gender='The gender of the speaker is {}.', Emotion='The emotion of the speaker is {}.', Language='The language spoken by the speaker is {}.')   # wording of SAKURA section 4.2
STEP = '\nThink step by step, then finish with "Answer: (x)".'; NAME = '\nFirst say {}. Then think step by step, and finish with "Answer: (x)".'
LONG = dict(single=96, open=48, direct=96, cot=320, name_first=320, foreign=96, text_direct=96, text_cot=320)
def items():
    out = []
    for t, n in SIZE.items():
        d = json.loads((DATA/t/'metadata.json').read_text(encoding='utf-8')); rng = random.Random(f'{SEED}-{t}'); by = {}
        for k in sorted(d): by.setdefault(d[k]['attribute_label'], []).append(k)
        for v in by.values(): rng.shuffle(v)
        pick = [k for row in zip(*[v+[None]*(500-len(v)) for v in by.values()]) for k in row if k][:n]
        for k in pick:
            other = rng.choice([q for q in sorted(d) if d[q]['attribute_label'] != d[k]['attribute_label']]); out.append(dict(track=t, file=k, label=d[k]['attribute_label'], single=d[k]['single_instruction'], single_gold=d[k]['single_answer'].strip(), multi=d[k]['multi_instruction'], multi_gold=d[k]['multi_answer'].strip(), foreign=d[other]['multi_instruction'], foreign_label=d[other]['attribute_label']))
    return out
def prompt(x, way):
    t = x['track']; name = NAME.format(HEAR[t]); cap = CAPTION[t].format(x['label'])+'\n'
    return dict(single=x['single'], open=f'Say {HEAR[t]}.', direct=x['multi'], cot=x['multi']+STEP, name_first=x['multi']+name, foreign=x['foreign']+name, text_direct=cap+x['multi'], text_cot=cap+x['multi']+STEP)[way]
@torch.inference_mode()
def main():
    model, smoke = sys.argv[1], '--smoke' in sys.argv; kind = 'omni' if model.startswith('omni') else model
    s = importlib.util.spec_from_file_location('four', next(HERE.parent.glob('v248_*'))/'measure.py'); four = importlib.util.module_from_spec(s); s.loader.exec_module(four); base = four.base; sha = base.p.sha
    gpu, weights, net, proc, rev = four.load(model); tok = proc.tokenizer; tok.padding_side = 'left'; t0 = time.time(); script = sha(Path(__file__)); X = items(); stop = sorted({i for i in (tok.convert_tokens_to_ids('<|im_end|>'), tok.convert_tokens_to_ids('<|endoftext|>'), tok.eos_token_id) if isinstance(i, int) and i >= 0}); pad = tok.pad_token_id if tok.pad_token_id is not None else stop[0]
    def answer(rows, way):
        b = base.make_inputs(proc, kind, [dict(prompt=prompt(x, way)) for x in rows], [str(DATA/x['track']/'audio'/Path(x['file']).name) for x in rows], 'text' if way.startswith('text') else 'audio').to('cuda'); n = b['input_ids'].shape[1]
        y = net.generate(**b, max_new_tokens=LONG[way], do_sample=False, eos_token_id=stop, pad_token_id=pad)[:, n:]
        return [dict(text=re.split(r'\n(?:Human|User|Assistant):', tok.decode(v, skip_special_tokens=True))[0].strip(), full=not any(int(i) in stop for i in v)) for v in y]
    size = {w: 8 if model == 'qwen2_audio' else 24 if LONG[w] < 100 else 16 for w in LONG}; full = dict(size)
    def safe(rows, way):   # a batch that does not fit is split in two, and later batches of that way stay small
        try: return answer(rows, way)
        except torch.OutOfMemoryError:
            if len(rows) == 1: raise
        gc.collect(); torch.cuda.empty_cache(); h = (len(rows)+1)//2; size[way] = min(size[way], h); print('split', way, h, flush=True); return safe(rows[:h], way)+safe(rows[h:], way)
    f = HERE/'items.json'; s = json.dumps(X, ensure_ascii=False, indent=0)+'\n'; assert not f.exists() or f.read_text(encoding='utf-8') == s
    if not f.exists(): f.write_text(s, encoding='utf-8')
    if smoke:
        R = [next(x for x in X if x['track'] == t) for t in SIZE]+X[100:104]
        for way in LONG:
            a = answer(R, way); b = [answer([x], way)[0] for x in R[:4]]; print('##', way, 'same as one by one:', sum(p['text'] == q['text'] for p, q in zip(a, b)), 'of 4', round(time.time()-t0, 1))
            for x, p in list(zip(R, a))[:3]: print('  ', x['label'], '|', prompt(x, way)[:160].replace('\n', ' / ') if way in ('open', 'name_first', 'text_cot') else '', '->', repr(p['text'][:330]), 'cut' if p['full'] else '')
        print('DONE smoke', round(time.time()-t0, 1)); return
    with (HERE/f'{model}.jsonl').open('x', encoding='utf-8') as out:
        for way in LONG:
            order = sorted(range(len(X)), key=lambda i: (X[i]['track'], len(prompt(X[i], way)))); j = 0
            while j < len(order):
                g = order[j:j+size[way]]; j += len(g)
                for i, a in zip(g, safe([X[i] for i in g], way)): out.write(json.dumps(dict(n=i, way=way, **a), ensure_ascii=False)+'\n')
            out.flush(); print(way, round(time.time()-t0, 1), flush=True)
    (HERE/f'{model}.runtime.json').write_text(json.dumps(dict(host=platform.node(), gpu=gpu, weights=weights, revision=rev, torch=torch.__version__, transformers=transformers.__version__, script=script, batch_start=full, batch_end=size, metadata={t: sha(DATA/t/'metadata.json') for t in SIZE}), indent=1)+'\n'); print('DONE', round(time.time()-t0, 1), flush=True)
if __name__ == '__main__': main()
