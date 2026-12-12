"""Greedy event phrases from the same frozen audio model."""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(next(HERE.parent.glob('v122_*'))))
from run_batches import MODEL, REV, ensure_gpu_idle, sha, waveform, write, SUFFIX
import torch
import transformers
from transformers import AutoProcessor, Qwen2AudioForConditionalGeneration


@torch.inference_mode()
def main():
    resources = ensure_gpu_idle()
    path = HERE/'templates.json'
    data = json.loads(path.read_text())
    torch.manual_seed(data['seed'])
    proc = AutoProcessor.from_pretrained(MODEL, local_files_only=True)
    proc.tokenizer.padding_side = 'left'
    model = Qwen2AudioForConditionalGeneration.from_pretrained(
        MODEL, dtype=torch.bfloat16, attn_implementation='sdpa', local_files_only=True).to('cuda').eval()
    captions = [j for b in data['blocks'] for j in b['captions']]
    output = {}
    for start in range(0,len(captions),8):
        batch = captions[start:start+8]
        waves = [waveform(r['path'],r['sha']) for j in batch for r in j['waves']]
        prompts = [j['prefix']+SUFFIX for j in batch]
        x = proc(text=prompts,audio=waves,sampling_rate=16000,padding=True,return_tensors='pt').to('cuda')
        pred = model.generate(**x,max_new_tokens=16,do_sample=False)
        for j, tokens in zip(batch,pred[:,x.input_ids.shape[1]:],strict=True):
            raw = proc.tokenizer.decode(tokens,skip_special_tokens=True)
            lines = raw.strip().splitlines()
            phrase = lines[0].strip().rstrip('.!?') if lines else ''
            output[j['source']] = dict(raw=raw, phrase=phrase, tokens=tokens.tolist())
        print(start,flush=True)
    write(HERE/'captions.json',dict(templates=sha(path),script=sha(__file__), revision=REV,
                                  resource=resources, torch=torch.__version__, transformers=transformers.__version__,
                                  predictions=output))


if __name__ == '__main__':
    main()
