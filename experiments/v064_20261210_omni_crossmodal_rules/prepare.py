from collections import defaultdict
import random
import subprocess
import textwrap
import pyarrow.parquet as pq
from PIL import Image, ImageDraw, ImageFont
from design import ASSETS, ANIMALS, HERE, SEED, sha, write


def rows(paths):
    for path in paths:
        for batch in pq.ParquetFile(path).iter_batches(batch_size=32):
            yield from batch.to_pylist()


def main():
    out=ASSETS/'stimuli'
    out.mkdir(exist_ok=True)
    groups=defaultdict(list)
    for r in rows(sorted((ASSETS/'audio').glob('*.parquet'))):
        a={'chirping_birds':'bird'}.get(r['category'],r['category'])
        if a in ANIMALS:
            groups[a,r['fold']].append(r)
    images=defaultdict(list)
    for i,r in enumerate(rows((ASSETS/'image').glob('*.parquet'))):
        images[r['label']].append((i,r['img']['bytes']))
    prefixes=('This is a','The animal is a','The example depicts a','Here is a','The subject is a',
              'The creature is a','The example represents a','The animal shown here is a')
    endings=('.', ', as described.', ' in this example.', ', according to the description.', ' in this case.')
    templates=[p+' {a}'+s for p in prefixes for s in endings]
    random.Random(SEED).shuffle(templates)
    manifest=[]
    for ci,a in enumerate(ANIMALS):
        chosen=random.Random(SEED+ci).sample(images[[5,3,6,2][ci]],40)
        for fold in range(1,6):
            clips=sorted(groups[a,fold],key=lambda z:z['filename'])
            assert len(clips)==8
            for j,r in enumerate(clips):
                n=8*(fold-1)+j
                ident=f'{a}_{n:02}'
                phrase=templates[n].format(a=a)
                path={m:out/(ident+s) for m,s in [('sound','.wav'),('photo','.img'),('tts','_tts.wav'),('print','_text.png')]}
                path['sound'].write_bytes(r['audio']['bytes'])
                ix,img=chosen[n]
                path['photo'].write_bytes(img)
                script=out/(ident+'.txt')
                script.write_text(phrase)
                voice=('slt','rms','awb','kal16','slt')[fold-1]
                subprocess.run(['ffmpeg','-loglevel','error','-y','-f','lavfi','-i',f'flite=textfile={script}:voice={voice}','-ar','16000',str(path['tts'])],check=True)
                im=Image.new('RGB',(448,168),'white')
                fontpath='/usr/share/fonts/truetype/dejavu/'+('DejaVuSans.ttf','DejaVuSerif.ttf')[j%2]
                font=ImageFont.truetype(fontpath,24)
                ImageDraw.Draw(im).multiline_text((12,30),'\n'.join(textwrap.wrap(phrase,28)),fill='black',font=font)
                im.save(path['print'])
                manifest.append(dict(id=ident,animal=a,fold=fold,source=r['src_file'],esc=r['filename'],cifar_index=ix,
                                     phrase=phrase,voice=voice,font=fontpath,paths={k:str(p) for k,p in path.items()},
                                     sha={k:sha(p) for k,p in path.items()}))
    assert len(manifest)==160
    for a in ANIMALS:
        for r in manifest:
            if r['animal']==a: assert all(t['fold']==r['fold'] for t in manifest if t['source']==r['source'])
    write(HERE/'manifest.json',manifest)
    write(HERE/'data_hashes.json',{p.name:sha(p) for d in ('audio','image') for p in (ASSETS/d).glob('*.parquet')})
if __name__=='__main__': main()
