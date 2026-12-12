import json
import os
import platform
import sys
from pathlib import Path

import torch
import transformers
from transformers import AutoProcessor, Qwen2AudioForConditionalGeneration

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(next(HERE.parent.glob('v084_*'))))
from run import SUFFIX, ensure_gpu_idle, sha, waveform, write

REV = '0a095220c30b7b31434169c3086508ef3ea5bf0a'
MODEL = Path('/mnt/local/i_Angus/hf-mai/hub/models--Qwen--Qwen2-Audio-7B-Instruct/snapshots') / REV


@torch.inference_mode()
def main():
    resource = ensure_gpu_idle()
    torch.manual_seed(961212)
    proc = AutoProcessor.from_pretrained(MODEL, local_files_only=True)
    proc.tokenizer.padding_side = 'left'
    net = Qwen2AudioForConditionalGeneration.from_pretrained(
        MODEL, dtype=torch.bfloat16, attn_implementation='sdpa', local_files_only=True
    ).to('cuda').eval()
    manifest = HERE/'jobs.json'
    jobs = json.loads(manifest.read_text())['jobs']
    digest = sha(manifest)
    hashes = {p.name:sha(p) for p in sorted(MODEL.glob('*.safetensors'))}
    write(HERE/'runtime.json', dict(resource=resource, hostname=platform.node(), revision=REV, weights=hashes,
                                    torch=torch.__version__, transformers=transformers.__version__, seed=961212,
                                    manifest=digest, script=sha(__file__), dtype='bfloat16', batch_size=4))
    base = proc.tokenizer.encode(SUFFIX, add_special_tokens=False)
    label_ids = {}
    for word in {word for j in jobs for word in j['labels']}:
        ids = proc.tokenizer.encode(SUFFIX + word, add_special_tokens=False)
        assert ids[:-1] == base
        label_ids[word] = ids[-1]
    indices = sorted(range(len(jobs)), key=lambda i:len(jobs[i]['waves']))
    for block, start in enumerate(range(0,len(indices),64)):
        output = HERE/f'block_{block:03}.json'
        block_indices = indices[start:start+64]
        if output.exists():
            cached = json.loads(output.read_text())
            assert cached['manifest'] == digest and [r['id'] for r in cached['rows']] == block_indices
            continue
        rows = []
        for off in range(0,len(block_indices),4):
            batch = block_indices[off:off+4]
            prompts = [jobs[i]['prefix'] + jobs[i]['question'] + SUFFIX for i in batch]
            waves = [waveform(ref['path'],ref['sha']) for i in batch for ref in jobs[i]['waves']]
            args = dict(audio=waves, sampling_rate=16000) if waves else {}
            inp = proc(text=prompts, padding=True, return_tensors='pt', **args).to('cuda')
            assert inp.attention_mask[:, -1].all()
            mask = inp.input_ids == net.config.audio_token_index
            assert ((mask & ~mask.roll(1,dims=1)).sum(1).tolist() == [len(jobs[i]['waves']) for i in batch])
            logits = net(**inp, use_cache=False).logits[:, -1].float()
            probs = logits.softmax(-1)
            for k,i in enumerate(batch):
                ids = [label_ids[w] for w in jobs[i]['labels']]
                rows.append(dict(id=i, logits=logits[k,ids].tolist(), probs=probs[k,ids].tolist(),
                                 top=proc.tokenizer.decode([logits[k].argmax().item()])))
        write(output,dict(manifest=digest,rows=rows))
        print(block, len(rows), flush=True)


if __name__ == '__main__':
    main()
