"""Usage: run.py MODEL [--smoke]. Two parts (see README.md). Gender: 300 SAKURA items never used in v290, five openings. Animal: the 500 items, the animal is given in words; where it is written x whether the recording is there.
Audio Flamingo 3 runs one recording at a time (mixed batches misalign its audio, v231 and v290). Writes MODEL.jsonl and MODEL.runtime.json."""
import gc, importlib.util, json, platform, re, sys, time
from pathlib import Path
import torch, transformers
HERE = Path(__file__).resolve().parent; OLD = next(HERE.parent.glob('v290_*')); DATA = Path('/mnt/local/i_Angus/mai-sakura/data')
END = ' and finish with "Answer:" and the letter of the option you choose.'
OPEN = dict(cot='Think step by step,', name_first='First say what gender the speaker is. Then think step by step,', count_first='First say how many options there are. Then think step by step,', words_first='First write down the words the speaker says. Then think step by step,')
CAPTION = 'The animal making the sound is {}.'
GENDER = ('single', *OPEN); ANIMAL = ('question_sound', 'question_nosound', 'reply_sound', 'reply_nosound')   # where the animal is written, and whether the recording is there
LONG = {w: 96 if w == 'single' else 320 for w in GENDER+ANIMAL}
def items():
    old = json.loads((OLD/'items.json').read_text(encoding='utf-8')); d = json.loads((DATA/'Gender'/'metadata.json').read_text(encoding='utf-8')); used = {x['file'] for x in old if x['track'] == 'Gender'}
    new = [dict(track='Gender', file=k, label=v['attribute_label'], single=v['single_instruction'], single_gold=v['single_answer'].strip(), multi=v['multi_instruction'], multi_gold=v['multi_answer'].strip()) for k, v in sorted(d.items()) if k not in used]
    return new+[{k: x[k] for k in ('track', 'file', 'label', 'single', 'single_gold', 'multi', 'multi_gold')} for x in old if x['track'] == 'Animal']
def prompt(x, way):
    """Question, and the words the reply is made to start with."""
    if way == 'single': return x['single'], ''
    if way in OPEN: return x['multi']+'\n'+OPEN[way]+END, ''
    cap = CAPTION.format(x['label']); body = x['multi']+'\n'+OPEN['cot']+END; return (cap+'\n'+body, 'Step 1:') if way.startswith('question') else (body, cap+'\nStep 1:')
@torch.inference_mode()
def main():
    model, smoke = sys.argv[1], '--smoke' in sys.argv; kind = 'omni' if model.startswith('omni') else model
    s = importlib.util.spec_from_file_location('four', next(HERE.parent.glob('v248_*'))/'measure.py'); four = importlib.util.module_from_spec(s); s.loader.exec_module(four); base = four.base; sha = base.p.sha; script = sha(Path(__file__))
    gpu, weights, net, proc, rev = four.load(model); tok = proc.tokenizer; tok.padding_side = 'left'; t0 = time.time(); X = items(); stop = sorted({i for i in (tok.convert_tokens_to_ids('<|im_end|>'), tok.convert_tokens_to_ids('<|endoftext|>'), tok.eos_token_id) if isinstance(i, int) and i >= 0}); pad = tok.pad_token_id if tok.pad_token_id is not None else stop[0]
    def answer(rows, way, show=False):
        P = [prompt(x, way) for x in rows]; b = base.make_inputs(proc, kind, [dict(prompt=q) for q, _ in P], [str(DATA/x['track']/'audio'/Path(x['file']).name) for x in rows], 'text' if way.endswith('nosound') else 'audio')
        if model == 'audio_flamingo3': assert len(rows) == 1
        extra = [tok.encode(a, add_special_tokens=False) for _, a in P]; m = b.get('attention_mask'); m = torch.ones_like(b['input_ids']) if m is None else m; assert bool(m[:, -1].all()), 'padding on the right'
        if any(extra):   # the reply is made to start with these words; shorter ones are padded on the left
            L = max(int(k.sum())+len(e) for k, e in zip(m, extra)); I = torch.full((len(rows), L), pad); M = torch.zeros((len(rows), L), dtype=m.dtype)
            for r, (ids, k, e) in enumerate(zip(b['input_ids'], m, extra)): v = torch.cat([ids[k.bool()], torch.tensor(e, dtype=ids.dtype)]); I[r, L-len(v):] = v; M[r, L-len(v):] = 1
            b['input_ids'], m = I, M
        b['attention_mask'] = m; b = b.to('cuda'); n = b['input_ids'].shape[1]
        if show: print('   >>', repr(tok.decode(b['input_ids'][0][-60:])))
        y = net.generate(**b, max_new_tokens=LONG[way], do_sample=False, eos_token_id=stop, pad_token_id=pad)[:, n:]
        return [dict(text=re.split(r'\n(?:Human|User|Assistant):', tok.decode(v, skip_special_tokens=True))[0].strip(), full=not any(int(i) in stop for i in v)) for v in y]
    start = {'audio_flamingo3': 1, 'qwen2_audio': 8}.get(model, 16); size = {w: start for w in LONG}
    def safe(rows, way):
        try: return answer(rows, way)
        except torch.OutOfMemoryError:
            if len(rows) == 1: raise
        gc.collect(); torch.cuda.empty_cache(); h = (len(rows)+1)//2; size[way] = min(size[way], h); print('split', way, h, flush=True); return safe(rows[:h], way)+safe(rows[h:], way)
    f = HERE/'items.json'; s = json.dumps(X, ensure_ascii=False, indent=0)+'\n'; assert not f.exists() or f.read_text(encoding='utf-8') == s
    if not f.exists(): f.write_text(s, encoding='utf-8')
    if smoke:
        for way in LONG:
            R = [x for x in X if x['track'] == ('Gender' if way in GENDER else 'Animal')][:4]; one = [answer([x], way, show=k == 0)[0] for k, x in enumerate(R)]; a = one if model == 'audio_flamingo3' else answer(R, way); print('##', way, 'same as one by one:', sum(p['text'] == q['text'] for p, q in zip(a, one)), 'of 4', round(time.time()-t0, 1))
            for x, p in list(zip(R, one))[:2]: print('  ', x['label'], x['multi_gold'], '->', repr(p['text'][:260]), 'cut' if p['full'] else '')
        print('DONE smoke', round(time.time()-t0, 1)); return
    with (HERE/f'{model}.jsonl').open('x', encoding='utf-8') as out:
        for way in LONG:
            order = sorted((i for i, x in enumerate(X) if x['track'] == ('Gender' if way in GENDER else 'Animal')), key=lambda i: len(prompt(X[i], way)[0])); j = 0
            while j < len(order):
                g = order[j:j+size[way]]; j += len(g)
                for i, a in zip(g, safe([X[i] for i in g], way)): out.write(json.dumps(dict(n=i, way=way, **a), ensure_ascii=False)+'\n')
            out.flush(); print(way, round(time.time()-t0, 1), flush=True)
    (HERE/f'{model}.runtime.json').write_text(json.dumps(dict(host=platform.node(), gpu=gpu, weights=weights, revision=rev, torch=torch.__version__, transformers=transformers.__version__, script=script, batch_start=start, batch_end=size, v290_items=sha(OLD/'items.json'), metadata=sha(DATA/'Gender'/'metadata.json')), indent=1)+'\n'); print('DONE', round(time.time()-t0, 1), flush=True)
if __name__ == '__main__': main()
