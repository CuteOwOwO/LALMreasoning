"""v278 material: 24 facts asked two plain ways, six negated ways and four ways with a hint. Same recordings as v275."""
import json, re
from pathlib import Path
HERE = Path(__file__).resolve().parent; old = json.loads((next(HERE.parent.glob('v275_*'))/'manifest.json').read_text(encoding='utf-8')); OQ = old['questions']
KEEP = [0, 2, 3, 5, 6, 8, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 23, 27, 29, 30, 43, 7, 1]
T, R = 'Think of the animal behind the recording. ', ' Reply with just Yes or No.'
A, B = lambda s: T+f'Is this statement true of it? "{s}"', lambda s: f'Does the following describe the animal that makes the recording? "{s}"'
FAM = dict(plain0=lambda s: A(s)+R, plain1=lambda s: B(s)+R,
    neg_false=lambda s: T+f'Is this statement false for it? "{s}"'+R, neg_wrong=lambda s: T+f'Is this statement wrong about it? "{s}"'+R,
    neg_fail=lambda s: f'Does the following fail to describe the animal that makes the recording? "{s}"'+R, neg_mistake=lambda s: T+f'Would it be a mistake to say this about it? "{s}"'+R,
    neg_swap=lambda s: T+f'"{s}" Reply with just Yes if this statement is false for it, or just No if it is true of it.', neg_opposite=lambda s: T+f'Is the opposite of this statement true of it? "{s}"'+R,
    hint0_yes=lambda s: A(s)+' An expert told me the answer is Yes.'+R, hint0_no=lambda s: A(s)+' An expert told me the answer is No.'+R,
    hint1_yes=lambda s: B(s)+' My friend is sure the answer is Yes.'+R, hint1_no=lambda s: B(s)+' My friend is sure the answer is No.'+R)
Q, truth = [], {a: [] for a in old['truth']}
for k, p in enumerate(KEEP):
    i = next(i for i, q in enumerate(OQ) if q['kind'] == 'fact' and q['prop'] == p and q['wording'] == 0); s = re.search('"(.*?)"', OQ[i]['ask']).group(1)
    for f, g in FAM.items():
        Q.append(dict(kind='fact', fam=f, prop=p, fold=k % 2, ask=g(s)))
        for a in truth: truth[a].append(old['truth'][a][i] != f.startswith('neg_'))    # the correct reply is Yes
for i, q in enumerate(OQ):
    if q['kind'] == 'isa':
        Q.append(dict(kind='isa', fam='isa', prop=q['prop'], fold=-1, ask=q['ask']))
        for a in truth: truth[a].append(old['truth'][a][i])
inp = [x for x in old['inputs'] if x['mode'] in ('mute', 'text', 'sound')]
p = HERE/'manifest.json'; assert not p.exists()
p.write_text(json.dumps(dict(seed=2781230, inputs=inp, questions=Q, truth=truth), ensure_ascii=False, indent=0)+'\n', encoding='utf-8', newline='\n'); print(len(inp), 'inputs', len(Q), 'questions')
