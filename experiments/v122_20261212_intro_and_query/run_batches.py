"""Run a physical-GPU shard and preserve each completed block."""
import json
import platform
import sys
import time
from pathlib import Path

import numpy as np
import torch
import transformers
from transformers import AutoProcessor, Qwen2AudioForConditionalGeneration

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(next(HERE.parent.glob('v084_*'))))
from run import SUFFIX, ensure_gpu_idle, sha, waveform, write
from cached_worker import ExtractorCache

REV = '0a095220c30b7b31434169c3086508ef3ea5bf0a'
MODEL = Path('/mnt/local/i_Angus/hf-mai/hub/models--Qwen--Qwen2-Audio-7B-Instruct/snapshots') / REV
ZERO = np.zeros(80000, dtype='float32')
BATCH = 4


@torch.inference_mode()
def main(directory, model_kind, shard, shards):
    directory = Path(directory).resolve()
    resource = ensure_gpu_idle()
    started = time.time()
    manifest = directory / 'manifest.json'
    data = json.loads(manifest.read_text())
    digest = sha(manifest)
    torch.manual_seed(data['seed'])
    if model_kind == 'omni':
        from run import Runner, MODEL as omni_model, REVISION
        runner = Runner()
        proc, net, weights, revision = runner.proc, runner.net, omni_model, REVISION
        score_batch_size = 1
    else:
        proc = AutoProcessor.from_pretrained(MODEL, local_files_only=True)
        net = Qwen2AudioForConditionalGeneration.from_pretrained(
            MODEL, dtype=torch.bfloat16, attn_implementation='sdpa', local_files_only=True
        ).to('cuda').eval()
        weights, revision, score_batch_size = MODEL, REV, BATCH
    proc.tokenizer.padding_side = 'left'
    proc.feature_extractor = cache = ExtractorCache(proc.feature_extractor)
    base = proc.tokenizer.encode(SUFFIX, add_special_tokens=False)
    label_ids = {}
    for word in sorted({word for block in data['blocks'] for job in block['jobs'] for word in job['labels']}):
        ids = proc.tokenizer.encode(SUFFIX + word, add_special_tokens=False)
        assert len(ids) == len(base) + 1 and ids[:-1] == base, (word, ids, base)
        label_ids[word] = ids[-1]
    runtime = directory / f'runtime_{model_kind}_{shard}_{int(started)}.json'
    write(runtime, dict(resource=resource, host=platform.node(), revision=revision, labels=label_ids,
                        weights={p.name: sha(p) for p in sorted(weights.glob('*.safetensors'))},
                        torch=torch.__version__, transformers=transformers.__version__, seed=data['seed'],
                        manifest=digest, script=sha(__file__), dtype='bfloat16', batch_size=score_batch_size, started=started))
    for block in data['blocks']:
        if block['id'] % shards != shard:
            continue
        output = directory / f"{model_kind}_block_{block['id']:03}.json"
        jobs = block['jobs']
        if output.exists():
            old = json.loads(output.read_text())
            assert old['manifest'] == digest and len(old['rows']) == len(jobs)
            continue
        cache.entries.clear()
        rows = [None] * len(jobs)
        for mode in ('text', 'tts', 'sound', 'silence'):
            indices = [i for i, j in enumerate(jobs) if j['mode'] == mode]
            for off in range(0, len(indices), score_batch_size):
                batch = indices[off:off+score_batch_size]
                prompts = [jobs[i]['prefix'] + SUFFIX for i in batch]
                waves = [waveform(r['path'], r['sha']) for i in batch for r in jobs[i]['waves']]
                if mode == 'silence':
                    waves = [ZERO] * len(batch)
                args = dict(audio=waves, sampling_rate=16000) if waves else {}
                inp = proc(text=prompts, padding=True, return_tensors='pt', **args).to('cuda')
                assert inp.attention_mask[:, -1].all()
                mask = inp.input_ids == net.config.audio_token_index
                assert ((mask & ~mask.roll(1, dims=1)).sum(1) == bool(waves)).all()
                logits = net(**inp, use_cache=False).logits[:, -1].float()
                probs = logits.softmax(-1)
                for k, i in enumerate(batch):
                    ids = [label_ids[word] for word in jobs[i]['labels']]
                    rows[i] = dict(logits=logits[k, ids].tolist(), probs=probs[k, ids].tolist(),
                                   top=proc.tokenizer.decode([logits[k].argmax().item()]))
        assert all(row is not None for row in rows)
        write(output, dict(manifest=digest, rows=rows))
        print('finished', block['id'], flush=True)
    print('seconds', round(time.time() - started, 1), 'peak allocated', torch.cuda.max_memory_allocated(), flush=True)


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]))
