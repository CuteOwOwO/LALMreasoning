#!/usr/bin/env python3
"""Re-analyze existing T1 Animal judgments as paired, exploratory evidence.

These are model-judge labels, not new experiments or human-verified truth.
"""
import csv, json
from pathlib import Path

ROOT=Path(__file__).resolve().parent
SRC=Path('/home/i_Angus/angus_MAI/2026_MAI_Final_Project/results/T1/judgements')
META=Path('/mnt/local/i_Angus/mai-sakura/data/Animal/metadata.csv')
adjudications=json.loads((SRC.parent/'human-adjudications.json').read_text())
overrides={(r['source'],r['file']):r['decision'].strip().lower()=='correct' for r in adjudications}
sets={}
for kind in ('single_audio','multi_audio','multi_text'):
    sets[kind]=json.loads((SRC/f'Animal_{kind}_judgements.json').read_text())['results']
ids=set(sets['single_audio']);assert len(ids)==500 and all(set(x)==ids for x in sets.values())
info={r['file']:r for r in csv.DictReader(META.open())};assert ids.issubset(info)
def judge(row):
    v=row['Judgement'].strip().lower()
    assert v.startswith('correct') or v.startswith('incorrect'),v
    return v.startswith('correct')
rows=[]
for sid in sorted(ids):
    a={k:overrides.get(('Animal_'+k,sid),judge(v[sid])) for k,v in sets.items()}
    rows.append(dict(sample_id=sid,concept=info[sid]['attribute_label'],**a,
                     audio_response=sets['multi_audio'][sid]['model_response'],
                     text_response=sets['multi_text'][sid]['model_response'],
                     question=sets['multi_audio'][sid]['instruction'],
                     gold=sets['multi_audio'][sid]['label']))
def counts(sub):
    return {'n':len(sub),'single_audio_correct':sum(r['single_audio'] for r in sub),
            'multi_audio_correct':sum(r['multi_audio'] for r in sub),
            'multi_text_correct':sum(r['multi_text'] for r in sub),
            'paired':{f'text_{int(t)}_audio_{int(a)}':sum(r['multi_text']==t and r['multi_audio']==a for r in sub)
                      for t in (False,True) for a in (False,True)}}
summary={'source':'existing T1 14B model judge labels plus final human adjudications, case-insensitive Judgement prefix',
         'all':counts(rows),'single_correct':counts([r for r in rows if r['single_audio']]),
         'by_concept':{c:counts([r for r in rows if r['single_audio'] and r['concept']==c]) for c in sorted(set(r['concept'] for r in rows))}}
(ROOT/'sakura_existing_counts.json').write_text(json.dumps(summary,indent=2)+'\n')
(ROOT/'sakura_existing_pairs.jsonl').write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in rows))
print(json.dumps(summary,indent=2))
