#!/usr/bin/env python3
"""Descriptive token-format audit, not a measure of reasoning steps."""
import importlib.util,json
from pathlib import Path
import numpy as np
from transformers import AutoTokenizer

ROOT=Path(__file__).resolve().parent
V7=ROOT/'v007_20261209_trimodal_reasoning'
spec=importlib.util.spec_from_file_location('fixed_parser',V7/'run.py');base=importlib.util.module_from_spec(spec);spec.loader.exec_module(base)
if __name__=='__main__':
    tok=AutoTokenizer.from_pretrained(base.MODEL,local_files_only=True)
    rows=list(map(json.loads,(V7/'predictions.jsonl').read_text().splitlines()))
    summary={}
    for mode in ['sound','text','tts']:
        subset=[r for r in rows if r['modality']==mode];positions=[];lengths=[]
        for row in subset:
            r=row['direct_reasoning'];ids=r['output_token_ids'];lengths.append(len(ids))
            if r['prediction'] is None:continue
            for k in range(1,len(ids)+1):
                prefix=tok.decode(ids[:k],skip_special_tokens=True,clean_up_tokenization_spaces=False)
                if base.parse_answer(prefix,'abcd')==r['prediction']:
                    positions.append(k);break
        summary[mode]=dict(n=len(subset),parsed_first_occurrence_n=len(positions),
            total_tokens_mean=float(np.mean(lengths)),total_tokens_median=float(np.median(lengths)),
            tokens_to_first_marker_equal_final_parsed_answer_mean=float(np.mean(positions)),
            tokens_to_first_marker_equal_final_parsed_answer_median=float(np.median(positions)))
    (V7/'answer_length_audit.json').write_text(json.dumps(summary,indent=2)+'\n')
    print(json.dumps(summary,indent=2))
