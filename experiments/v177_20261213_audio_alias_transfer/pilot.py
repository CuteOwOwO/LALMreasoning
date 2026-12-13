"""Build immutable v177 stimuli and audit the factorial design. No model imports."""
from collections import Counter
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
import sys
import wave

HERE = Path(__file__).resolve().parent
PARENT = next(HERE.parent.glob('v081_*/manifest.json'))
SEED = 1771213
DATA = '1fcebc8f1846a823ba29fb90b79450f25e6607004a7579dc930af15951281a09'
REV = 'f75b40e3da2003cdd6e1829b1f420ca70797c34e'
START = '<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n<|im_start|>user\n'
AUDIO = '<|audio_bos|><|AUDIO|><|audio_eos|>'
PAIRS = [('dog','cat'),('cow','sheep'),('pig','frog')]
YOUNG = [('puppy','kitten'),('calf','lamb'),('piglet','tadpole')]
SIGNALS = ('bell','flute')
DOORS = ('blue','yellow')
ARMS = ('name','novel','borrowed')
QUERIES = ('sound','name','novel','borrowed','silence')
BITS = (0,1)
FACTS = [(-1,-1), *product(BITS,repeat=2)]
TESTS = (('direct',0),('gate',0),('gate',1),('recognize',0),('keep',0))


def sha(p):
    return sha256(p.read_bytes()).hexdigest()


def suffix(q, words, flip):
    return f"{q}\nA: {words[flip]}. B: {words[1-flip]}. Reply with just A or B.\n"


def rule(inv):
    return (f"Anyone assigned the bell must enter the {DOORS[inv]} door. "
            f"Anyone assigned the flute must enter the {DOORS[1-inv]} door.\n")


def generate():
    assert sha(PARENT) == DATA
    rows = sorted(json.loads(PARENT.read_bytes()),key=lambda r:r['id'])
    used = set()
    blocks = []
    for pair, names in enumerate(PAIRS):
        for repeat in range(4):
            order, swap = divmod(repeat,2)
            tags = dict(name=names,novel=('dax','wug')[::1-2*swap],
                        borrowed=('apple','orange')[::1-2*swap])
            clips = []
            for name in names:
                item=next(r for r in rows if r['category']==name and r['source'] not in used)
                used.add(item['source'])
                clips.append(dict(source=item['source'],esc=item['esc'],category=name,
                                  path=item['paths']['sound'],sha=item['sha']['sound']))
            header = START + 'In this game each animal has two nicknames.\n'
            for i in BITS:
                header += f"The {names[i]} is also called {tags['novel'][i]} and {tags['borrowed'][i]}.\n"
            jobs=[]
            for arm, facts in product(ARMS,FACTS):
                writing = header
                for i in (order,1-order):
                    signal = 'not specified' if facts[i]<0 else SIGNALS[facts[i]]
                    writing += f"Signal assigned to {tags[arm][i]}: {signal}.\n"
                for query, target in product(QUERIES,BITS):
                    waves=[]
                    if query in ('sound','silence'):
                        c=clips[target]
                        waves=[dict(path=c['path'],sha=c['sha'],gain=float(query=='sound'))]
                        subject=AUDIO
                    else:
                        subject=tags[query][target]
                    prefix=writing+f'Target: {subject}\n'
                    signal=facts[target]
                    for (task, inv), flip in product(TESTS,BITS):
                        if task=='recognize':
                            q, choices, y = 'Which animal is the target?', names, target
                        elif task=='keep':
                            q, choices, y = 'What is the usual name for a baby of the target animal?', YOUNG[pair], target
                        elif task=='direct':
                            q, choices, y = 'Which signal is assigned to the target?', SIGNALS, signal
                        else:
                            q=rule(inv)+'Which door must the target enter?'
                            choices, y = DOORS, (signal ^ inv if signal>=0 else -1)
                        jobs.append(dict(arm=arm,query=query,target=target,facts=facts,task=task,
                                         inv=inv,flip=flip,gold=y^flip if y>=0 else None,
                                         labels=['A','B'],prompt=prefix+suffix(q,choices,flip),waves=waves))
            blocks.append(dict(id=len(blocks),pair=pair,order=order,swap=swap,tags=tags,
                               clips=clips,jobs=jobs))
    jobs=[]
    for s,inv,flip in product(BITS,repeat=3):
        prompt=START+f"The target has been assigned the {SIGNALS[s]}.\n"+rule(inv)
        jobs.append(dict(arm='oracle',task='oracle',inv=inv,flip=flip,signal=s,
                         prompt=prompt+suffix('Which door must the target enter?',DOORS,flip),
                         waves=[],labels=['A','B'],gold=s^inv^flip))
    blocks.insert(0,dict(id=len(blocks),jobs=jobs))
    return dict(seed=SEED,parent=DATA,revision=REV,blocks=blocks)


def audit(data,check_files=False):
    sources=set()
    hashes=set()
    hist=Counter()
    unique=set()
    for b in data['blocks']:
        if 'clips' in b:
            assert len(b['jobs'])==1500
            for c in b['clips']:
                sources.add(c['source'])
                hashes.add(c['sha'])
                if check_files:
                    assert sha(Path(c['path']))==c['sha']
                    with wave.open(c['path']) as wav:
                        assert wav.getnframes()==220500 and wav.getframerate()==44100
                        assert wav.getnchannels()==1
        seen=set()
        for j in b['jobs']:
            assert j['prompt'].count(AUDIO)==len(j['waves'])
            task=j['task']
            hist[task]+=1
            unique.add((j['prompt'],tuple(w['sha'] if w['gain'] else 'zero' for w in j['waves'])))
            if task=='oracle':
                bit=j['signal']
            else:
                key=tuple(j[k] for k in ('arm','query','target','task','inv','flip'))+tuple(j['facts'])
                assert key not in seen
                seen.add(key)
                bit=j['target']
                if task in ('gate','direct'):
                    bit=j['facts'][bit]
                if j['query']=='sound':
                    assert j['waves'][0]['sha']==b['clips'][j['target']]['sha']
            gold=(bit+j['inv']+j['flip'])%2 if bit>=0 else None
            assert j['gold']==gold
    assert len(sources)==len(hashes)==24 and sum(hist.values())==18008
    return dict(episodes=12,sources=len(sources),jobs=dict(hist),total=sum(hist.values()),
                unique_model_inputs=len(unique),parent=data['parent'])


def main(cmd):
    path=HERE/'manifest.json'
    data=generate()
    summary=audit(data,cmd=='assets')
    raw=(json.dumps(data,separators=(',',':'))+'\n').encode()
    if cmd=='prepare':
        with path.open('xb') as f:
            f.write(raw)
    elif cmd in ('check','assets'):
        assert path.read_bytes()==raw
    else:
        raise ValueError(cmd)
    summary['manifest']=sha(path)
    print(json.dumps(summary,indent=2))
    if cmd=='prepare':
        with (HERE/'design.json').open('x') as f:
            json.dump(summary,f,indent=2)
            f.write('\n')


if __name__=='__main__':
    main(sys.argv[1])
