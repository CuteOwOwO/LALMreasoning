#!/usr/bin/env python3
import hashlib,importlib.util,json,re
from pathlib import Path

ROOT=Path(__file__).resolve().parent
V10=ROOT.parent/'v010_20261209_answer_position_padding_controls'
STEMS={
 'care':'Which listed item is most commonly used to care for the target animal?',
 'behavior':'Which listed behavior is most typical of the target animal?',
 'physical':'Which listed physical trait is characteristic of the target animal?',
 'movement':'Which listed locomotion type is typical of the target animal?',
 'reproduction':'Which listed reproductive method is typical of the target animal?',
 'vocalization':'Which listed vocalization is typical of the target animal?',
 'diet':'Which listed diet category best describes the target animal?',
 'taxonomy':'Which listed animal is most closely related to the target animal?'}

def classify(stem):
    s=stem.lower()
    if any(x in s for x in ['care','well-being','health']):return 'care'
    if any(x in s for x in ['reproduc','offspring','gives birth']):return 'reproduction'
    if any(x in s for x in ['taxonom','phylogen','biological classification','closest relationship']):return 'taxonomy'
    if any(x in s for x in ['vocal','listed sounds','which of these sounds','closest match to the sound']):return 'vocalization'
    if any(x in s for x in ['diet','feeding habits','type of food']):return 'diet'
    if any(x in s for x in ['locomotion','movement','moves','navigates']):return 'movement'
    if any(x in s for x in ['physical','appearance','listed features']):return 'physical'
    if any(x in s for x in ['behavior','acting','acts','actions']):return 'behavior'
    raise ValueError('Unclassified original stem: '+stem)

def prepare():
    if (ROOT/'manifest.jsonl').exists():return list(map(json.loads,(ROOT/'manifest.jsonl').read_text().splitlines()))
    original=list(map(json.loads,(V10/'manifest.jsonl').read_text().splitlines()))
    rows=[];mapping={}
    for row in original:
        if not row['variant'].startswith('rot'):continue
        q=row['question'];pos=re.search(r'\([a-d]\)',q);stem=q[:pos.start()].strip()
        task=classify(stem);neutral=STEMS[task]+' '+q[pos.start():]
        assert not any(w in STEMS[task].lower() for w in ['audio','sound','recording'])
        new=dict(row,original_question=q,question=neutral,neutral_task_type=task,copied_result=None)
        rows.append(new)
        if row['variant']=='rot0' and row['modality']=='text':mapping[row['pair_id']]=dict(original=stem,neutral=STEMS[task],task_type=task)
    assert len(rows)==648 and len(mapping)==54
    (ROOT/'manifest.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in rows))
    (ROOT/'stem_mapping.json').write_text(json.dumps(mapping,indent=2)+'\n')
    return rows

def main():
    cases=prepare()
    extra=[]
    for row in cases:
        if row['modality']!='text':continue
        extra.append(dict(row,case_id=row['pair_id']+'_question_only_'+row['variant'],
                          sample_id=row['pair_id']+'_question_only',text='',condition='question_only'))
    (ROOT/'question_only_manifest.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in extra))
    cases=cases+extra;assert len(cases)==864
    path=V10/'run.py'
    spec=importlib.util.spec_from_file_location('v010_neutral_engine',path);base=importlib.util.module_from_spec(spec);spec.loader.exec_module(base)
    (ROOT/'engine_provenance.json').write_text(json.dumps(dict(source=str(path),sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
               overrides='ROOT plus immutable prepared cases; same generation and scoring as v010'),indent=2)+'\n')
    base.ROOT=ROOT;base.build=lambda:cases;base.main()

if __name__=='__main__':main()
