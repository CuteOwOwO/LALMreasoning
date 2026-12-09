#!/usr/bin/env python3
"""Small exploratory matched-input / last-prompt-token patching experiment.

Run offline with CUDA_VISIBLE_DEVICES=2 and the research venv; see REPORT.md.
Each example has its own rules and options, identical across modalities.
"""
import csv
import hashlib
import json
import os
import random
import re
import subprocess
import time
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf
import torch
import transformers
from transformers import AutoProcessor, Qwen2AudioForConditionalGeneration

ROOT = Path(__file__).resolve().parent
MODEL = Path('/mnt/local/i_Angus/hf-mai/hub/models--Qwen--Qwen2-Audio-7B-Instruct/snapshots/0a095220c30b7b31434169c3086508ef3ea5bf0a')
SAKURA = Path('/mnt/local/i_Angus/mai-sakura/data/Animal')
CONCEPTS = ['cat', 'dog', 'rooster']
SEED = 20261209
LAYERS = (8, 16, 24)  # block outputs, 1-indexed
SYSTEM = re.compile(r'\A<\|im_start\|>system\n.*?<\|im_end\|>\n', re.S)


def data():
    rng = random.Random(SEED)
    rows = list(csv.DictReader((SAKURA / 'metadata.csv').open()))
    manifest = []
    for concept in CONCEPTS:
        row = next(r for r in rows if r['attribute_label'] == concept)
        path = SAKURA / 'audio' / row['file']
        speech = ROOT / 'tts' / (concept + '.wav')
        phrase = f'The animal is a {concept}.'
        subprocess.run(['ffmpeg', '-y', '-loglevel', 'error', '-f', 'lavfi', '-i',
                        f'flite=voice=slt:text={phrase}', '-ar', '16000', str(speech)], check=True)
        for typ in ('identify', 'one_rule', 'two_rules'):
            colors = ['red', 'blue', 'green']; rng.shuffle(colors)
            shapes = ['circle', 'square', 'triangle']; rng.shuffle(shapes)
            mapping = dict(zip(CONCEPTS, colors)); second = dict(zip(colors, shapes))
            if typ == 'identify':
                choices = CONCEPTS.copy(); gold = concept
                task = 'Which animal is represented by the input?'
            else:
                rules = '; '.join(f'{a} maps to {b}' for a, b in mapping.items())
                if typ == 'one_rule':
                    choices = colors.copy(); gold = mapping[concept]
                    task = f'Use these arbitrary rules: {rules}. Which color maps from the animal in the input?'
                else:
                    rules2 = '; '.join(f'{a} maps to {b}' for a, b in second.items())
                    choices = shapes.copy(); gold = second[mapping[concept]]
                    task = f'Use these arbitrary rules: {rules}. Then {rules2}. Which shape maps from the animal in the input?'
            rng.shuffle(choices); gold_letter = 'ABC'[choices.index(gold)]
            question = task + '\n' + '  '.join(f'({x}) {c}' for x, c in zip('ABC', choices)) + '\nAnswer with only the letter A, B, or C.'
            manifest.append(dict(sample_id=f'{concept}_{typ}', concept=concept, question_type=typ,
                                 source='SAKURA Animal (pre-existing benchmark)',
                                 audio_path=str(path), audio_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                                 speech_path=str(speech), speech_sha256=hashlib.sha256(speech.read_bytes()).hexdigest(),
                                 text=phrase, question=question, choices=choices, gold=gold_letter,
                                 split='exploratory_smoke'))
    (ROOT/'manifest.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in manifest))
    return manifest


def main():
    started = time.monotonic()
    rows = data()
    processor = AutoProcessor.from_pretrained(MODEL, local_files_only=True)
    tok = processor.tokenizer
    ids = [tok.encode(x, add_special_tokens=False) for x in 'ABC']
    assert all(len(x)==1 for x in ids), ids
    ids = [x[0] for x in ids]
    model = Qwen2AudioForConditionalGeneration.from_pretrained(MODEL, dtype=torch.bfloat16,
                 attn_implementation='sdpa', local_files_only=True).to('cuda:0').eval()
    blocks = model.language_model.model.layers
    cache = {}
    def prepare(row, mode, wrong=False):
        if mode == 'text':
            concept = CONCEPTS[(CONCEPTS.index(row['concept'])+1)%3] if wrong else row['concept']
            content = [{'type':'text','text':f'The animal is a {concept}.\n'+row['question']}]
            audio = None
        else:
            if mode == 'sound_mismatch':
                other=CONCEPTS[(CONCEPTS.index(row['concept'])+1)%3]
                path=next(r['audio_path'] for r in rows if r['concept']==other)
            else:
                path = row['audio_path'] if mode in ('sound','sound_silence') else row['speech_path']
            content = [{'type':'audio','audio_url':path}, {'type':'text','text':row['question']}]
            if path not in cache: cache[path] = librosa.load(path, sr=processor.feature_extractor.sampling_rate)[0]
            audio = np.zeros_like(cache[path]) if mode == 'sound_silence' else cache[path]
        prompt = SYSTEM.sub('', processor.apply_chat_template([{'role':'user','content':content}],
                           add_generation_prompt=True, tokenize=False), count=1)
        kw = dict(text=prompt, return_tensors='pt', padding=True)
        if audio is not None: kw.update(audio=[audio], sampling_rate=processor.feature_extractor.sampling_rate)
        return processor(**kw).to('cuda:0')

    def forward(inputs, donor=None, layer=None, capture=False):
        handles=[]; states={}
        for number in LAYERS:
            if capture:
                def save(mod, args, out, n=number):
                    t=out[0] if isinstance(out,tuple) else out
                    states[n]=t[0,-1,:].detach().clone()
                handles.append(blocks[number-1].register_forward_hook(save))
        if donor is not None:
            def patch(mod,args,out):
                h=out[0] if isinstance(out,tuple) else out
                h=h.clone(); h[0,-1,:]=donor.to(h.device,h.dtype)
                return (h,*out[1:]) if isinstance(out,tuple) else h
            handles.append(blocks[layer-1].register_forward_hook(patch))
        try:
            with torch.inference_mode(): out=model(**inputs, use_cache=False)
            logits=out.logits[0,-1].float()
            values=logits[ids].cpu().tolist()
            top=torch.topk(logits, 5)
            return dict(choice_logits=values, pred='ABC'[int(np.argmax(values))],
                        greedy_token=tok.decode([int(top.indices[0])]),
                        top_tokens=[tok.decode([int(i)]) for i in top.indices],
                        input_tokens=int(inputs['input_ids'].shape[1])), states
        finally:
            for handle in handles: handle.remove()

    # Inspect text controls before consuming audio and running interventions.
    text_controls={}
    for row in rows:
        right, states=forward(prepare(row,'text'),capture=True)
        wrong, wrong_states=forward(prepare(row,'text',wrong=True),capture=True)
        text_controls[row['sample_id']]=(right,states,wrong,wrong_states)
    text_summary={r['sample_id']:{'pred':text_controls[r['sample_id']][0]['pred'],
                                  'gold':r['gold'],
                                  'greedy_token':text_controls[r['sample_id']][0]['greedy_token']}
                  for r in rows}
    (ROOT/'text_controls.json').write_text(json.dumps(text_summary,indent=2)+'\n')
    print('text controls',json.dumps(text_summary),flush=True)
    outpath=ROOT/'predictions.jsonl'
    with outpath.open('w') as out:
        for row in rows:
            print('run',row['sample_id'],flush=True)
            right, states, wrong, wrong_states=text_controls[row['sample_id']]
            results={'text':right,'wrong_text_donor':wrong}
            for mode in ('speech','sound'):
                inputs=prepare(row,mode)
                baseline,audio_states=forward(inputs,capture=True)
                results[mode]=baseline
                if mode=='sound':
                    results['sound_mismatch'],_=forward(prepare(row,'sound_mismatch'))
                    results['sound_silence'],_=forward(prepare(row,'sound_silence'))
                    for layer in LAYERS:
                        for tag,donor in [('matched_text',states),('wrong_text',wrong_states)]:
                            results[f'{mode}_L{layer}_{tag}'],_=forward(inputs,donor[layer],layer)
                    results['sound_L16_identity'],_=forward(inputs,audio_states[16],16)
            record={'sample_id':row['sample_id'],'concept':row['concept'],
                    'question_type':row['question_type'],'gold':row['gold'],'results':results}
            out.write(json.dumps(record)+'\n');out.flush()
            print('  ',{k:v['pred'] for k,v in results.items()},'gold',row['gold'],flush=True)
    meta={'model':'Qwen/Qwen2-Audio-7B-Instruct','revision':MODEL.name,'seed':SEED,
          'torch':torch.__version__,'transformers':transformers.__version__,
          'gpu':torch.cuda.get_device_name(0),'dtype':'bfloat16','layers_block_output_1_indexed':LAYERS,
          'patch':'replace final prompt token after selected block; one donor per forward',
          'score':'argmax over logits for tokenizer single-token A/B/C at the final prompt position',
          'candidate_token_ids':ids,'peak_allocated_bytes':torch.cuda.max_memory_allocated(),
          'elapsed_seconds':round(time.monotonic()-started,1)}
    (ROOT/'metadata.json').write_text(json.dumps(meta,indent=2)+'\n')
    print(json.dumps(meta),flush=True)

if __name__=='__main__': main()
