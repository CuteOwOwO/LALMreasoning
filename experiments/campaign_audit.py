#!/usr/bin/env python3
"""Integrity audit of completed campaign, without model inference."""
import hashlib,importlib.util,json,time
from collections import Counter
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parent
OUT=ROOT.parent/'MD/campaign_audit_20261209.json'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def rows(p):return list(map(json.loads,Path(p).read_text().splitlines()))
def folder(n):return next(ROOT.glob(f'v{n:03d}_*'))
def main():
    start=time.monotonic();result=dict(date='2026-12-09',checks={},code={})
    v6=folder(6);m=rows(v6/'manifest.jsonl');pairs=rows(v6/'pairs.jsonl');assert len(m)==972 and len(pairs)==324
    assert len({r['source_sha256'] for r in pairs})==324
    assert all(v==3 for v in Counter(r['pair_id'] for r in m).values())
    for c in range(9):
        for split,n in [('train',24),('validation',6),('test',6)]:assert sum(r['concept_id']==c and r['split']==split for r in pairs)==n
    for split in ['train','validation','test']:
        ts={r['text'].replace(r['concept'],'{concept}') for r in pairs if r['split']==split}
        for other in ['train','validation','test']:
            if other!=split:assert not ts & {r['text'].replace(r['concept'],'{concept}') for r in pairs if r['split']==other}
    for r in pairs:
        assert sha(r['audio_path'])==r['source_sha256'];assert sha(r['tts_path'])==r['tts_sha256']
    result['checks']['paired_source_hashes_and_splits']=True
    spec=importlib.util.spec_from_file_location('v7_parser',folder(7)/'run.py');v7=importlib.util.module_from_spec(spec);spec.loader.exec_module(v7)
    for n in [6,8,13]:
        root=folder(n);idx=rows(root/'features_index.jsonl');assert len(idx)==972
        assert {r['sample_id'] for r in idx}=={r['sample_id'] for r in m}
        shapes=set()
        for r in idx:
            path=Path(r['feature_path']);assert sha(path)==r['feature_sha256'],path
            x=np.load(path);assert list(x.shape)==r['shape'] and np.isfinite(x).all();shapes.add(tuple(x.shape))
        result['checks'][f'v{n:03d}_features']=dict(n=len(idx),shapes=sorted(shapes),sha_verified=True,finite=True)
    old={r['sample_id']:r for r in rows(v6/'features_index.jsonl')};pad=rows(folder(8)/'features_index.jsonl')
    assert all(r['feature_sha256']==old[r['sample_id']]['feature_sha256'] for r in pad if r['sample_id'].endswith('_text'))
    assert len({(r['input_tokens'],r['content_tokens'],r['audio_seconds']) for r in pad if not r['sample_id'].endswith('_text')})==1
    result['checks']['padding_text_exact_audio_lengths_equal']=True
    expected={7:972,9:1512,10:972,11:729,12:864,13:(1026 if json.loads((folder(13)/'metadata.json').read_text())['smoke_text_gate'] else 162)}
    for n,count in expected.items():
        root=folder(n);pred=(rows(root/'validation.jsonl')+rows(root/'test.jsonl')) if n==9 else rows(root/'predictions.jsonl')
        # v009 predictions include validation + test, v011 uses custom YES/NO parser.
        assert len(pred)==count,(n,len(pred),count)
        if n!=11:
            for r in pred:
                if n==7:
                    for k,letters in [('recognition','abcdefghi'),('direct_reasoning','abcd'),('self_recoded_reasoning','abcd')]:
                        rr=r[k]
                        if 'response' not in rr:continue
                        assert v7.parse_answer(rr['response'],letters)==rr['prediction'];assert rr['correct']==(rr['prediction']==rr['gold'])
                else:
                    letters='abcdefghi' if r['task']=='recognition' else 'abcd';assert v7.parse_answer(r['response'],letters)==r['prediction'];assert r['correct']==(r['prediction']==r['gold'])
        if n==11:
            spec=importlib.util.spec_from_file_location('v11_parser',root/'run.py');v11=importlib.util.module_from_spec(spec);spec.loader.exec_module(v11)
            for r in pred:
                assert v11.parse(r['response'])==r['prediction'];assert r['correct']==(r['prediction']==r['gold'])
        result['checks'][f'v{n:03d}_predictions']=dict(n=len(pred),parser_recomputed=True)
    for n in [6,7,8,9,10,11,12,13]:
        root=folder(n);assert (root/'README.md').exists() and (root/'REPORT.md').exists()
        meta=json.loads((root/('extraction_metadata.json' if n in [6,8] else 'metadata.json')).read_text());assert meta['status']=='complete'
        owner=folder(6)/'run.py' if n==8 else folder(10)/'run.py' if n==12 else root/'run.py'
        assert meta['script_sha256']==sha(owner),(n,owner)
        result['code'][f'v{n:03d}']=dict(recorded_engine=str(owner.relative_to(ROOT)),script_sha256=sha(owner),wrapper_sha256=sha(root/'run.py'))
    for n in [10,12]:
        for r in rows(folder(n)/'manifest.jsonl'):
            if r['variant'].startswith('rot'):
                # Gold index must select the rotated original gold content.
                import re
                gold=re.search(r'\(([a-d])\)',r['sakura_multi_answer'])[1]
                assert r['options'][ord(r['gold'])-97]==r['original_options'][ord(gold)-97]
    result['checks']['rotation_gold_content_preserved']=True
    result.update(status='passed',elapsed_seconds=round(time.monotonic()-start,2),script_sha256=sha(__file__))
    OUT.write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))
if __name__=='__main__':main()
