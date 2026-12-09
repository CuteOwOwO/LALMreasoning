#!/usr/bin/env python3
"""Verify source identity, observable-only prompts, parser, reuse and row counts."""
import hashlib,importlib.util,json,re
from pathlib import Path
from collections import Counter
ROOT=Path(__file__).resolve().parent
V7=ROOT.parent/'v007_20261209_trimodal_reasoning'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):return json.loads(Path(p).read_text())
def rows(p):return list(map(json.loads,Path(p).read_text().splitlines()))
def main():
    from transformers import AutoProcessor
    spec=importlib.util.spec_from_file_location('v7_frozen',V7/'run.py');v7=importlib.util.module_from_spec(spec);spec.loader.exec_module(v7)
    meta=read(ROOT/'metadata.json');assert meta['status']=='complete';assert sha(ROOT/'run.py')==meta['script_sha256']
    for p,digest in meta['source_hashes'].items():assert sha(p)==digest,p
    rec={r['sample_id']:r['recognition'] for r in rows(V7/'predictions.jsonl')}
    manifest=rows(ROOT/'manifest.jsonl');pred=rows(ROOT/'predictions.jsonl');assert len(manifest)==len(pred)==2160
    source={r['case_id']:r for r in manifest};assert len(source)==2160
    assert all(n==432 for n in Counter(r['condition'] for r in pred).values())
    p=AutoProcessor.from_pretrained(v7.MODEL,local_files_only=True);newkeys=set();waves={};rendered=0;cache_reused=0
    for r in pred:
        c=source[r['case_id']];stage1=rec[r['sample_id']];letter=v7.parse_answer(stage1['response'],'abcdefghi')
        name=v7.CLASSES[ord(letter)-97] if letter is not None else None
        rotated=v7.CLASSES[(ord(letter)-97+1)%9] if letter is not None else None
        assert c['stage1_prediction']==letter and c['inferred_concept']==name and c['rotated_concept']==rotated
        assert v7.parse_answer(r['response'],'abcd')==r['prediction'] and r['correct']==(r['prediction']==r['gold'])
        assert r==read(ROOT/'records'/(r['case_id']+'.json'))
        waves[c['waveform_path']]=c['source_sha256'] if c['modality']=='sound' else c['tts_sha256']
        if c['condition']=='direct':assert c['stage2_text']=='' and r['copied_from_v012'];continue
        expected='The target animal is an animal.' if c['condition']=='audio_generic' or name is None else f'The target animal is a {rotated if c["condition"]=="audio_rotated" else name}.'
        assert c['stage2_text']==r['stage2_text']==expected
        assert c['attach_audio']==(c['condition']!='self_text')
        query=v7.ANCHOR+' '+v7.PREAMBLE+c['question']+v7.FORMAT
        content=[{'type':'audio','audio_url':'input.wav'},{'type':'text','text':'\n'+expected+'\n'+query}] if c['attach_audio'] else [{'type':'text','text':expected+'\n'+query}]
        raw=p.apply_chat_template([{'role':'user','content':content}],add_generation_prompt=True,tokenize=False)
        raw=re.sub(r'\A<\|im_start\|>system\n.*?<\|im_end\|>\n','',raw,count=1,flags=re.S)
        assert hashlib.sha256(raw.encode()).hexdigest()==r['rendered_prompt_sha256']
        assert r['input_tokens']>0
        if r['cache_reused']:assert r['generated_key'] in newkeys;cache_reused+=1
        else:newkeys.add(r['generated_key'])
        rendered+=1
    for path,digest in waves.items():assert sha(path)==digest,path
    assert len(newkeys)==meta['new_generation_count_excluding_parity']
    parity=read(ROOT/'parity_audit.json');assert len(parity)==36 and all(r['correctness_equal'] for r in parity)
    status=dict(status='passed',predictions=len(pred),source_audio_wave_hashes_verified=len(waves),nonbaseline_prompts_reconstructed=rendered,
        distinct_new_generation_keys=len(newkeys),cache_reuses=cache_reused,parity_conditions=len(parity),source_and_run_hashes_verified=True,
        parser_recomputed=True,raw_record_parity=True,name_from_prediction_not_gold=True,
        note='Gold remains evaluation metadata; reconstructed generation content uses stage1 prediction or fixed generic/rotated label only.',script_sha256=sha(__file__))
    (ROOT/'audit.json').write_text(json.dumps(status,indent=2)+'\n');print(json.dumps(status,indent=2))
if __name__=='__main__':main()
