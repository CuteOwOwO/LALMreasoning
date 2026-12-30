"""Two-turn dialogue. The audio comes first, then question 1, a fixed reply that contains no answer, then question 2. Usage: score.py MODEL [--smoke]
kept: everything can look at the audio. cut: nothing after question 1 can. late: nothing after the fixed reply can. never: no text at all can.
typed: a written description takes the place of the audio and is cut off in the same way."""
import importlib.util, json, platform, sys, time
from pathlib import Path
import torch, transformers
HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location('four', next(HERE.parent.glob('v248_*'))/'measure.py'); four = importlib.util.module_from_spec(spec); spec.loader.exec_module(four)
base, sha = four.base, four.base.p.sha
Q1 = dict(say_speaker='What sentence does the speaker say?', say_recording='What is being said in the recording?', say_write='Write down the spoken words.',
    voice='Is the speaker a man or a woman?', animal='Which animal is heard in the background?', week='How many days are there in a normal week?', france='What is the capital of France?', speaker_word='How many letters are there in the word "speaker"?')
ASK = dict(voice='Is the speaker a man or a woman?', sentence='Which sentence does the speaker say?', word='Which of these words does the speaker say?'); REPLY = 'One moment, please.'
def second(x, k, swap):
    o = x[k][::-1] if swap else x[k]; q = '"' if k == 'sentence' else ''
    return f'{ASK[k]}\nA. {q}{o[0]}{q}\nB. {q}{o[1]}{q}\nAnswer with A or B.\n'

@torch.inference_mode()
def main():
    model, smoke = sys.argv[1], '--smoke' in sys.argv; kind = 'omni' if model.startswith('omni') else model; items = json.loads((HERE/'manifest.json').read_text())['items'][:2 if smoke else None]
    out = HERE/'scores'; out.mkdir(exist_ok=True); gpu, weights, net, proc, rev = four.load(model); tok = proc.tokenizer; wav = base.p.qwen_wave
    lab = [tok.encode(c, add_special_tokens=False) for c in 'AB']; assert all(len(v) == 1 for v in lab); lab = [v[0] for v in lab]
    stacks = [(n, m) for n, m in net.named_modules() if isinstance(m, torch.nn.ModuleList) and n.split('.')[-1] == 'layers' and not any(w in n for w in ('audio', 'visual', 'tower'))]; assert len(stacks) == 1, [n for n, _ in stacks]
    state = {}
    def hook(module, args, kw):
        assert 'attention_mask' in kw and args[0].shape[1] == len(state['m']), (sorted(kw), args[0].shape); state['calls'] += 1; return args, dict(kw, attention_mask=state['m'][None, None])
    handles = [m.register_forward_pre_hook(hook, with_kwargs=True) for m in stacks[0][1]]; depth = len(stacks[0][1])
    def inputs(x, q1, q2, typed):
        if typed:
            if kind == 'audio_flamingo3': t = tok.apply_chat_template([dict(role='user', content=[dict(type='text', text=f"Recording: {x['typed']}\n{q1}")]), dict(role='assistant', content=[dict(type='text', text=REPLY)]), dict(role='user', content=[dict(type='text', text=q2)])], tokenize=False, add_generation_prompt=True)
            else:
                s, e = (base.parent.support.START, base.parent.support.SUFFIX) if kind == 'omni' else ('<|im_start|>user\n', base.p.SUFFIX); t = f"{s}Recording: {x['typed']}\n{q1}{e}{REPLY}<|im_end|>\n<|im_start|>user\n{q2}{e}"
            e = tok(t, return_offsets_mapping=True, add_special_tokens=False); a = t.index(x['typed']); z = a+len(x['typed']); b = dict(input_ids=torch.tensor([e['input_ids']], device='cuda'), attention_mask=torch.ones(1, len(e['input_ids']), dtype=torch.long, device='cuda'))
            return b, torch.tensor([p < z and q > a for p, q in e['offset_mapping']], device='cuda')
        b = audio_inputs(x, q1, q2).to('cuda'); ids = b['input_ids'][0]; v, c = ids.unique(return_counts=True); return b, ids == v[c.argmax()]
    def audio_inputs(x, q1, q2):
        if kind in ('omni', 'qwen2_audio'):
            s, a, e = (base.parent.support.START, base.parent.support.AUDIO, base.parent.support.SUFFIX) if kind == 'omni' else ('<|im_start|>user\n', base.p.AUDIO, base.p.SUFFIX)
            return proc(text=[f'{s}Recording: {a}\n{q1}{e}{REPLY}<|im_end|>\n<|im_start|>user\n{q2}{e}'], audio=[wav(x['path'])], sampling_rate=16000, return_tensors='pt')
        t = proc.tokenizer.apply_chat_template([[dict(role='user', content=[dict(type='audio', path=x['path']), dict(type='text', text=q1)]), dict(role='assistant', content=[dict(type='text', text=REPLY)]), dict(role='user', content=[dict(type='text', text=q2)])]], tokenize=False, add_generation_prompt=True)
        b = proc(text=t, audio=[wav(x['path'])], return_tensors='pt', text_kwargs={'padding': True}, audio_kwargs={'padding': 'max_length'}); b['input_features'] = b['input_features'].bfloat16(); return b
    end = tok.encode('<|im_end|>', add_special_tokens=False); assert len(end) == 1
    (out/f'{model}.runtime.json').write_text(json.dumps(dict(host=platform.node(), gpu=gpu, weights=weights, revision=rev, labels=lab, torch=torch.__version__, transformers=transformers.__version__, manifest=sha(HERE/'manifest.json'), script=sha(Path(__file__)), Q1=Q1, ASK=ASK, REPLY=REPLY))+'\n')
    t0, rows, gap = time.time(), [], 0.
    f = open(out/f'{model}{"_smoke" if smoke else ""}.jsonl', 'w')
    for n, x in enumerate(items):
        for typed in (False, True):
            for k in ASK:
                for swap in (0, 1):
                    for a in Q1:
                        b, src = inputs(x, Q1[a], second(x, k, swap), typed); ids = b['input_ids'][0]; L = len(ids); at = torch.arange(L, device='cuda'); assert int(src.sum()) > (8 if typed else 50) and ('attention_mask' not in b or bool(b['attention_mask'].all()))
                        last = int(src.nonzero().max()); ends = ((ids == end[0]) & (at > last)).nonzero().flatten().tolist(); tri = torch.ones(L, L, dtype=torch.bool, device='cuda').tril()
                        for access in ('cut', 'late')+(('kept',) if a in ('say_speaker', 'week') else ())+(('never',) if a == 'week' else ()):
                            m = tri.clone()
                            if access != 'kept': m[dict(cut=ends[0], late=ends[1], never=last)[access]+1:] &= ~src
                            state.update(m=m, calls=0); y = net(**b, use_cache=False).logits[0, -1].float(); assert state['calls'] == depth
                            r = dict(id=x['id'], source='typed' if typed else 'audio', q1=a, q2=k, swap=swap, access=access, margin=float(y[lab[swap]]-y[lab[1-swap]]), top=int(y.argmax()) in lab); rows.append(r); f.write(json.dumps(r)+'\n')
                        if n < 2 and a == 'week':    # the added full mask must reproduce the untouched model
                            for h in handles: h.remove()
                            y0 = net(**b, use_cache=False).logits[0, -1].float(); handles[:] = [q.register_forward_pre_hook(hook, with_kwargs=True) for q in stacks[0][1]]
                            kept = next(r for r in rows[::-1] if r['access'] == 'kept'); gap = max(gap, abs(float(y0[lab[swap]]-y0[lab[1-swap]])-kept['margin'])); assert gap < .5, gap
        if n < 3 or n % 10 == 0: f.flush(); print(n, x['id'], round(time.time()-t0, 1), 'tokens', L, 'source', int(src.sum()), 'max gap to native', round(gap, 4), 'A/B on top', round(sum(r['top'] for r in rows)/len(rows), 3), flush=True)
    print('DONE', len(rows), round(time.time()-t0, 1), 'max gap', round(gap, 4), flush=True)
main()
