import concurrent.futures
from collections import Counter, defaultdict
import json
import subprocess
import pyarrow.parquet as pq
from common import *

def main():
    if (HERE/'prepared.json').exists():
        print('Already prepared; verifying manifest assets',flush=True)
        rows=json.loads((HERE/'manifest.json').read_text())
        for r in rows:
            for m in ('sound','tts'): assert sha(r['paths'][m])==r['sha'][m]
        return
    media=ASSETS/'stimuli';media.mkdir(parents=True,exist_ok=True)
    groups=defaultdict(list); raw_hashes={}
    for path in sorted((OLD/'audio').glob('*.parquet')):
        raw_hashes[str(path)]=sha(path)
        for batch in pq.ParquetFile(path).iter_batches(batch_size=64):
            for r in batch.to_pylist():
                if r['category'] in KEYS: groups[r['category']].append(r)
    starts=['The main event is {d}.','This example represents {d}.','The source of this sound is {d}.',
            'The sound can be described as {d}.','What is represented here is {d}.',
            'This recording is of {d}.','The event being presented is {d}.','The input depicts {d}.']
    endings=['',' This is the event being identified.',' This describes the main source.',
             ' That is the source represented here.',' This is the category of the event.']
    templates=[a+b for a in starts for b in endings]
    rows=[]
    for ci,key in enumerate(KEYS):
        selected=sorted(groups[key],key=lambda x:(x['fold'],x['filename']))
        assert len(selected)==40,(key,len(selected))
        for i,r in enumerate(selected):
            ident=f'{ci:02d}_{i:02d}'; text=templates[i].format(d=DESCRIPTIONS[key])
            sound=media/f'{ident}_sound.wav'; tts=media/f'{ident}_tts.wav'; txt=media/f'{ident}.txt'
            if sound.exists(): assert sound.read_bytes()==r['audio']['bytes']
            else: sound.write_bytes(r['audio']['bytes'])
            if txt.exists(): assert txt.read_text()==text
            else:txt.write_text(text)
            voice=('slt','rms','awb','kal16')[(i+ci)%4]
            rows.append(dict(id=ident,category=key,concept_index=ci,fold=r['fold'],source=str(r['src_file']),
                  esc=r['filename'],phrase=text,template=i,voice=voice,held_concept=ci in (4,9,14,19,24),
                  paths=dict(sound=str(sound),tts=str(tts)),textfile=str(txt)))
    assert len(rows)==1000 and len({r['esc'] for r in rows})==1000
    splits=defaultdict(set)
    for r in rows: splits[r['source']].add('train' if r['fold']<=3 else str(r['fold']))
    assert max(map(len,splits.values()))==1,'source leakage'
    def synth(r):
        if not Path(r['paths']['tts']).exists():
            subprocess.run(['ffmpeg','-nostdin','-loglevel','error','-n','-f','lavfi','-i',
               f'flite=textfile={r["textfile"]}:voice={r["voice"]}','-ar','16000',r['paths']['tts']],check=True)
        r['sha']={m:sha(p) for m,p in r['paths'].items()}
        r['text_sha256']=hashlib.sha256(r['phrase'].encode()).hexdigest()
        return r
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
        rows=list(pool.map(synth,rows))
    write(HERE/'manifest.json',rows)
    write(HERE/'tasks.json',{k:bank(k) for k in KEYS})
    write(HERE/'prepared.json',dict(n=len(rows),independent_sources=len(splits),
          unique_captions=len({r['phrase'] for r in rows}),folds=dict(Counter(r['fold'] for r in rows)),
          data_revision='e3e2a63ffff66b9a9735524551e3818e96af03ee',raw_hashes=raw_hashes,
          manifest_sha256=sha(HERE/'manifest.json'),script_sha256=sha(__file__)))
    print(json.loads((HERE/'prepared.json').read_text()),flush=True)

if __name__=='__main__':main()
