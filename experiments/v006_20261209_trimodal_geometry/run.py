#!/usr/bin/env python3
"""Question-free three-modality features. Prepare first; extract is resumable."""
import argparse, csv, hashlib, json, os, random, re, socket, subprocess, time
from pathlib import Path

ROOT=Path(__file__).resolve().parent
ASSETS=Path('/mnt/local/i_Angus/lalm_reasoning/v006')
MODEL=Path('/mnt/local/i_Angus/hf-mai/hub/models--Qwen--Qwen2-Audio-7B-Instruct/snapshots/0a095220c30b7b31434169c3086508ef3ea5bf0a')
SOURCE=Path('/mnt/local/i_Angus/mai-sakura/data/Animal')
CONCEPTS=['cat','cow','crow','dog','frog','hen','pig','rooster','sheep']
SEED=20261209
ANCHOR='Input complete.'

def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def prepare():
    if (ROOT/'manifest.jsonl').exists():
        print('Manifest exists; refusing to replace it.');return
    (ASSETS/'tts').mkdir(parents=True,exist_ok=True)
    source=list(csv.DictReader((SOURCE/'metadata.csv').open()))
    prefixes=['The animal is a','The animal making this sound is a','This example represents a',
              'The identified animal is a','The creature is a','The sound comes from a',
              'Here the animal is a','This is a','The described animal is a',
              'The source animal is a','The animal in this example is a','The animal being represented is a']
    suffixes=['.',', according to this description.',', as stated in this example.']
    templates=[p+' {concept}'+s for p in prefixes for s in suffixes]
    random.Random(SEED).shuffle(templates)
    manifest=[]; pairs=[]
    for ci,c in enumerate(CONCEPTS):
        candidates=[r for r in source if r['attribute_label']==c]
        random.Random(SEED+ci).shuffle(candidates)
        unique=[];seen=set()
        for r in candidates:
            path=SOURCE/'audio'/r['file'];h=sha(path)
            if h in seen:continue
            seen.add(h);unique.append((r,path,h))
            if len(unique)==36:break
        assert len(unique)==36,(c,len(unique))
        for i,(r,path,h) in enumerate(unique):
            split='train' if i<24 else 'validation' if i<30 else 'test'
            voice=('slt' if i%2==0 else 'rms') if split=='train' else 'awb' if split=='validation' else 'kal16'
            text=templates[i].format(concept=c); pair_id=f'{c}_{i:02d}'
            phrase=ASSETS/'tts'/f'{pair_id}.txt'; wav=phrase.with_suffix('.wav')
            phrase.write_text(text)
            subprocess.run(['ffmpeg','-y','-loglevel','error','-f','lavfi','-i',
                            f'flite=textfile={phrase}:voice={voice}','-ar','16000',str(wav)],check=True)
            pair=dict(pair_id=pair_id,concept=c,concept_id=ci,item=i,split=split,
                      source_file=r['file'],source_sha256=h,audio_path=str(path),text=text,
                      template_id=i,voice=voice,tts_path=str(wav),tts_sha256=sha(wav),
                      sakura_single_instruction=r['single_instruction'],sakura_single_answer=r['single_answer'],
                      sakura_multi_instruction=r['multi_instruction'],sakura_multi_answer=r['multi_answer'])
            pairs.append(pair)
            for mi,mode in enumerate(['sound','text','tts']):
                manifest.append(dict(pair,sample_id=pair_id+'_'+mode,modality=mode,modality_id=mi,
                                     waveform_path=str(path) if mode=='sound' else str(wav) if mode=='tts' else None))
    (ROOT/'pairs.jsonl').write_text(''.join(json.dumps(p)+'\n' for p in pairs))
    (ROOT/'manifest.jsonl').write_text(''.join(json.dumps(p)+'\n' for p in manifest))
    (ROOT/'config.json').write_text(json.dumps(dict(seed=SEED,model=str(MODEL),anchor=ANCHOR,
        concepts=CONCEPTS,assets=str(ASSETS),templates=templates,
        split_counts_per_concept={'train':24,'validation':6,'test':6}),indent=2)+'\n')
    print('Prepared',len(pairs),'paired concepts,',len(manifest),'inputs',flush=True)

def extract(limit=0):
    import numpy as np
    import librosa
    import torch
    import transformers
    from transformers import AutoProcessor,Qwen2AudioForConditionalGeneration
    rows=list(map(json.loads,(ROOT/'manifest.jsonl').read_text().splitlines()))
    if limit:rows=rows[:limit]
    gpu=subprocess.check_output(['nvidia-smi','--query-gpu=index,name,memory.total,memory.used,utilization.gpu',
                                 '--format=csv,noheader'],text=True)
    visible=os.environ.get('CUDA_VISIBLE_DEVICES','')
    assert visible.isdigit(),'Set one CUDA_VISIBLE_DEVICES GPU'
    props=torch.cuda.get_device_properties(0)
    free,total=torch.cuda.mem_get_info(0)
    assert free>19.2*1024**3,f'Need >19.2 GiB free; got {free/1024**3:.2f}'
    torch.cuda.set_per_process_memory_fraction(18.5*1024**3/total,0)
    processor=AutoProcessor.from_pretrained(MODEL,local_files_only=True)
    model=Qwen2AudioForConditionalGeneration.from_pretrained(MODEL,dtype=torch.bfloat16,
                attn_implementation='sdpa',local_files_only=True).to('cuda:0').eval()
    model.requires_grad_(False)
    core=model.language_model.model;tok=processor.tokenizer
    directory=ASSETS/'features';directory.mkdir(exist_ok=True)
    meta=dict(host=socket.gethostname(),cuda_visible_devices=visible,gpu_info=gpu,
              model='Qwen/Qwen2-Audio-7B-Instruct',revision=MODEL.name,seed=SEED,
              torch=torch.__version__,transformers=transformers.__version__,dtype='bf16',
              layers=['merged_input']+[f'block_{i}' for i in range(1,len(core.layers)+1)]+['final_norm'],
              views=['anchor','content_mean'],hidden_size=core.embed_tokens.embedding_dim,
              script_sha256=sha(__file__),anchor=ANCHOR,started_unix=time.time(),status='running')
    (ROOT/'extraction_metadata.json').write_text(json.dumps(meta,indent=2)+'\n')
    start=time.monotonic();completed=[]
    for n,row in enumerate(rows):
        dst=directory/(row['sample_id']+'.npy');record=dst.with_suffix('.json')
        if dst.exists() and record.exists():
            completed.append(json.loads(record.read_text()));continue
        if row['modality']=='text':content=[{'type':'text','text':row['text']+'\n'+ANCHOR}]
        else:content=[{'type':'audio','audio_url':'input.wav'},{'type':'text','text':'\n'+ANCHOR}]
        raw=processor.apply_chat_template([{'role':'user','content':content}],
                                          add_generation_prompt=False,tokenize=False)
        raw=re.sub(r'\A<\|im_start\|>system\n.*?<\|im_end\|>\n','',raw,count=1,flags=re.S)
        cut=raw.index(ANCHOR)+len(ANCHOR);raw=raw[:cut]
        assert raw.endswith(ANCHOR) and '<|im_start|>assistant' not in raw
        kw=dict(text=raw,return_tensors='pt',padding=True);duration=0.0
        if row['waveform_path']:
            wave=librosa.load(row['waveform_path'],sr=processor.feature_extractor.sampling_rate)[0]
            duration=len(wave)/processor.feature_extractor.sampling_rate
            assert duration<=30,(row['sample_id'],duration)
            kw.update(audio=[wave],sampling_rate=processor.feature_extractor.sampling_rate)
        inputs=processor(**kw).to('cuda:0');input_ids=inputs['input_ids'][0]
        if row['modality']!='text':positions=torch.where(input_ids==model.config.audio_token_index)[0]
        else:
            enc=tok(raw,add_special_tokens=False,return_offsets_mapping=True)
            assert enc['input_ids']==input_ids.tolist()
            a=raw.index(row['text']);b=a+len(row['text'])
            positions=torch.tensor([i for i,(l,r) in enumerate(enc['offset_mapping']) if l<b and r>a],device='cuda:0')
        assert len(positions)>0
        states={};handles=[]
        def save(i,h):
            assert h.shape[1]==len(input_ids),(h.shape,len(input_ids))
            v=torch.stack([h[0,-1,:].float(),h[0,positions,:].float().mean(0)])
            states[i]=v.detach().half().cpu().numpy()
        handles.append(core.register_forward_pre_hook(lambda m,a,k:save(0,k['inputs_embeds']),with_kwargs=True))
        for i,block in enumerate(core.layers,1):
            handles.append(block.register_forward_hook(lambda m,a,o,i=i:save(i,o[0] if isinstance(o,tuple) else o)))
        handles.append(core.norm.register_forward_hook(lambda m,a,o:save(len(core.layers)+1,o)))
        try:
            with torch.inference_mode():
                # Calling core through the full model preserves the audio merge.
                output=model(**inputs,use_cache=False)
            del output
        finally:
            for handle in handles:handle.remove()
        array=np.stack([states[i] for i in range(len(core.layers)+2)])
        assert np.isfinite(array).all()
        tmp=dst.with_suffix('.tmp.npy');np.save(tmp,array);os.replace(tmp,dst)
        info=dict(sample_id=row['sample_id'],shape=list(array.shape),input_tokens=len(input_ids),
                  content_tokens=len(positions),audio_seconds=duration,feature_path=str(dst),feature_sha256=sha(dst))
        record.write_text(json.dumps(info)+'\n');completed.append(info)
        if n%12==0:print('extract',n+1,'/',len(rows),row['sample_id'],array.shape,flush=True)
    (ROOT/'features_index.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in completed))
    meta.update(status='complete' if len(rows)==972 else 'limited_run',count=len(completed),
                elapsed_seconds=round(time.monotonic()-start,2),peak_allocated_bytes=torch.cuda.max_memory_allocated())
    (ROOT/'extraction_metadata.json').write_text(json.dumps(meta,indent=2)+'\n')
    print(json.dumps(meta),flush=True)

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('stage',choices=['prepare','extract']);ap.add_argument('--limit',type=int,default=0)
    args=ap.parse_args()
    prepare() if args.stage=='prepare' else extract(args.limit)
