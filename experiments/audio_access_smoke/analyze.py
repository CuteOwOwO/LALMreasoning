#!/usr/bin/env python3
"""Summarize this smoke test; the paired items are not independent recordings."""
import json
import re
from pathlib import Path

ROOT=Path(__file__).resolve().parent
manifest={r['sample_id']:r for r in map(json.loads,(ROOT/'manifest.jsonl').read_text().splitlines())}
rows=list(map(json.loads,(ROOT/'predictions.jsonl').read_text().splitlines()))
assert len(rows)==len(manifest)==9
concepts=['cat','dog','rooster']
summary={}
for typ in ['identify','one_rule','two_rules']:
    items=[r for r in rows if r['question_type']==typ]
    table=[]
    for r in items:
        m=manifest[r['sample_id']]; d=r['results']
        other=concepts[(concepts.index(r['concept'])+1)%3]
        mapping=dict(re.findall(r'(\w+) maps to (\w+)',m['question']))
        target=other if typ=='identify' else mapping[other]
        if typ=='two_rules': target=mapping[target]
        other_gold='ABC'[m['choices'].index(target)]
        table.append(dict(id=r['sample_id'],gold=r['gold'],mismatch_concept=other,
                          mismatch_gold=other_gold,
                          predictions={k:v['pred'] for k,v in d.items()},
                          greedy={k:v['greedy_token'] for k,v in d.items()},
                          identity_max_abs_logit_diff=max(abs(a-b) for a,b in zip(
                              d['sound']['choice_logits'],d['sound_L16_identity']['choice_logits']))))
    summary[typ]={'items':table,
                  'correct':{mode:sum(r['results'][mode]['pred']==r['gold'] for r in items)
                             for mode in ['text','speech','sound','sound_silence']},
                  'sound_mismatch_correct_for_new_concept':sum(
                      x['predictions']['sound_mismatch']==x['mismatch_gold'] for x in table),
                  'mismatch_changed':sum(x['predictions']['sound_mismatch']!=x['predictions']['sound'] for x in table)}
(ROOT/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
for typ, group in summary.items():
    print(typ, group['correct'], 'mismatch_answered_new_concept',group['sound_mismatch_correct_for_new_concept'],
          'mismatch_changed',group['mismatch_changed'])
    for x in group['items']:
        print(' ',x['id'],'gold',x['gold'],'mismatch gold',x['mismatch_gold'],
              {k:x['predictions'][k] for k in ['text','wrong_text_donor','speech','sound',
                                                'sound_mismatch','sound_silence','sound_L24_wrong_text']})
