from pathlib import Path
import hashlib
import json
import sys
from itertools import product

ROOT=Path(__file__).resolve().parent
OLD=next(ROOT.parent.glob('v177_*'))
SOURCE='27b708a206a99d762606a9c7e2e8b0287c7398cf6bfd5737b70776071cecc963'
SEED=1791213
BABIES=(('puppy','kitten'),('calf','lamb'),('piglet','tadpole'))
START='<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n<|im_start|>user\n'
AUDIO='<|audio_bos|><|AUDIO|><|audio_eos|>'
BITS=(0,1)


def sha(p):
    with open(p,'rb') as f:
        h=hashlib.sha256()
        for chunk in iter(lambda:f.read(1<<20),b''):
            h.update(chunk)
        return h.hexdigest()


def save(name,obj):
    with (ROOT/name).open('x') as f:
        f.write(json.dumps(obj,separators=(',',':'))+'\n')


def build():
    assert sha(OLD/'manifest.json')==SOURCE
    blocks=[]
    for b in json.loads((OLD/'manifest.json').read_bytes())['blocks']:
        if 'clips' not in b:
            continue
        babies=BABIES[b['pair']]
        name,alias=b['tags']['name'],b['tags']['novel']
        rows=[]
        for arm in ('name','novel'):
            tags=b['tags'][arm]
            for visible in BITS:
                head=START+'Use the vocabulary of this fictional game. The names for baby animals may differ from normal English.\n'
                if visible:
                    for a,x in zip(name,alias):
                        head+=f'In this game, {a} and {x} refer to the same animal.\n'
                for query in (('name','novel','sound') if visible else (arm,)):
                    for facts in [None,*product(BITS,repeat=2)]:
                        prefix=head
                        for i in (b['order'],1-b['order']):
                            val='unspecified' if facts is None else babies[facts[i]]
                            prefix+=f'Game word for a baby {tags[i]}: {val}.\n'
                        for t,flip in product(BITS,repeat=2):
                            audio=query=='sound'
                            waves=[]
                            if audio:
                                c=b['clips'][t]
                                waves=[dict(path=c['path'],sha=c['sha'])]
                            target=AUDIO if audio else b['tags'][query][t]
                            prompt=prefix+f'Target animal: {target}\nIn this game, what is the word for a baby of the target animal?\nA: {babies[flip]}. B: {babies[1-flip]}. Reply with just A or B.\n'
                            rows.append(dict(arm=arm,query=query,visible=visible,facts=list(facts) if facts else None,
                                target=t,flip=flip,waves=waves,prompt=prompt,usual='AB'[t^flip],
                                gold=None if facts is None else 'AB'[facts[t]^flip]))
        assert len(rows)==160
        blocks.append(dict(id=b['id'],clips=b['clips'],rows=rows))
    assert len(blocks)==12
    return blocks


if __name__=='__main__':
    blocks=build()
    if sys.argv[1]=='prepare':
        save('manifest.json',blocks)
    assert json.loads((ROOT/'manifest.json').read_bytes())==blocks
    print(sha(ROOT/'manifest.json'),sum(len(b['rows']) for b in blocks))
