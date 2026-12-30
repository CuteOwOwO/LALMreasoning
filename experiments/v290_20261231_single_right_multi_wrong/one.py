"""Usage: one.py MODEL PART OF | one.py MODEL --check. Same items, prompts and limits as run.py, but one recording at a time (no batches, no padding).
PART OF writes MODEL.partPART.jsonl (all eight ways); --check writes MODEL.check.jsonl (first 30 items of each track, five ways) to compare with the batched answers."""
import importlib.util, json, platform, re, sys, time
from pathlib import Path
import torch, transformers
HERE = Path(__file__).resolve().parent; _s = importlib.util.spec_from_file_location('v290_run', HERE/'run.py'); _m = importlib.util.module_from_spec(_s); _s.loader.exec_module(_m)   # older versions import another module called run
DATA, LONG, SIZE, items, prompt = _m.DATA, _m.LONG, _m.SIZE, _m.items, _m.prompt
@torch.inference_mode()
def main():
    model, check = sys.argv[1], '--check' in sys.argv; kind = 'omni' if model.startswith('omni') else model
    s = importlib.util.spec_from_file_location('four', next(HERE.parent.glob('v248_*'))/'measure.py'); four = importlib.util.module_from_spec(s); s.loader.exec_module(four); base = four.base; sha = base.p.sha; script = sha(Path(__file__))
    gpu, weights, net, proc, rev = four.load(model); tok = proc.tokenizer; tok.padding_side = 'left'; t0 = time.time(); X = items(); stop = sorted({i for i in (tok.convert_tokens_to_ids('<|im_end|>'), tok.convert_tokens_to_ids('<|endoftext|>'), tok.eos_token_id) if isinstance(i, int) and i >= 0}); pad = tok.pad_token_id if tok.pad_token_id is not None else stop[0]
    assert json.dumps(X, ensure_ascii=False, indent=0)+'\n' == (HERE/'items.json').read_text(encoding='utf-8')
    if check: ways = ('single', 'open', 'direct', 'cot', 'name_first'); I = [i for t in SIZE for i in [i for i, x in enumerate(X) if x['track'] == t][:30]]; name = f'{model}.check'
    else: part, of = int(sys.argv[2]), int(sys.argv[3]); ways = tuple(LONG); I = list(range(part, len(X), of)); name = f'{model}.part{part}'
    with (HERE/f'{name}.jsonl').open('x', encoding='utf-8') as out:
        for way in ways:
            for c, i in enumerate(I):
                x = X[i]; b = base.make_inputs(proc, kind, [dict(prompt=prompt(x, way))], [str(DATA/x['track']/'audio'/Path(x['file']).name)], 'text' if way.startswith('text') else 'audio').to('cuda'); m = b.get('attention_mask'); assert m is None or bool(m.all()), 'padding found'
                y = net.generate(**b, max_new_tokens=LONG[way], do_sample=False, eos_token_id=stop, pad_token_id=pad)[0, b['input_ids'].shape[1]:]
                out.write(json.dumps(dict(n=i, way=way, text=re.split(r'\n(?:Human|User|Assistant):', tok.decode(y, skip_special_tokens=True))[0].strip(), full=not any(int(v) in stop for v in y)), ensure_ascii=False)+'\n')
                if c % 50 == 49: out.flush()
            out.flush(); print(way, round(time.time()-t0, 1), flush=True)
    (HERE/f'{name}.runtime.json').write_text(json.dumps(dict(host=platform.node(), gpu=gpu, weights=weights, revision=rev, torch=torch.__version__, transformers=transformers.__version__, script=script), indent=1)+'\n'); print('DONE', round(time.time()-t0, 1), flush=True)
if __name__ == '__main__': main()
