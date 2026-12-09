#!/usr/bin/env python3
"""Descriptive paired counts, with a text-counterfactual question check."""
import collections, json
from pathlib import Path

ROOT=Path(__file__).resolve().parent
manifest={x['sample_id']:x for x in map(json.loads,(ROOT/'manifest.jsonl').read_text().splitlines())}
pred={x['sample_id']:x['results'] for x in map(json.loads,(ROOT/'predictions.jsonl').read_text().splitlines())}
assert set(manifest)==set(pred) and len(pred)==81
questions=json.loads((ROOT/'questions.json').read_text())
concepts=['cat','dog','rooster']; modes=['text','speech','sound','silence']

def isok(sample_id,mode):return pred[sample_id][mode]['pred']==manifest[sample_id]['gold']

valid={q['qid']:all(isok(f"{q['qid']}_{c}_0",'text') and
                    pred[f"{q['qid']}_{c}_0"]['text']['greedy_token']==q['gold_by_concept'][c]
                    for c in concepts) for q in questions}
recog={(c,i):all(isok(f'identify_{c}_{i}',m) for m in ['text','speech','sound'])
       for c in concepts for i in range(3)}
def aggregate(samples):
    answer={'n':len(samples),'correct':{m:sum(isok(s,m) for s in samples) for m in modes},
            'non_letter_greedy':{m:sum(pred[s][m]['greedy_token'] not in 'ABC' or
                                    len(pred[s][m]['greedy_token'])!=1 for s in samples) for m in modes}}
    for m in ['speech','sound']:
        answer['paired_text_vs_'+m]={
            'text_correct_other_wrong':sum(isok(s,'text') and not isok(s,m) for s in samples),
            'text_wrong_other_correct':sum(not isok(s,'text') and isok(s,m) for s in samples)}
    return answer
summary={'valid_text_questions':valid,'recognition_pass_by_clip':{f'{c}_{i}':v for (c,i),v in recog.items()},'by_type':{}}
for typ in ['identify','one_rule','two_rules']:
    ids=[s for s,r in manifest.items() if r['question_type']==typ]
    passed=[s for s in ids if valid[manifest[s]['question_id']] and recog[(manifest[s]['concept'],manifest[s]['clip_number'])]]
    summary['by_type'][typ]={'all':aggregate(ids),'text_and_recognition_pass':aggregate(passed)}
    print(typ,'all',summary['by_type'][typ]['all'],'qualified',summary['by_type'][typ]['text_and_recognition_pass'])
print('text valid',valid,'recognition',recog)
(ROOT/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
