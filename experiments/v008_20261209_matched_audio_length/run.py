#!/usr/bin/env python3
import argparse,hashlib,importlib.util,json,math,os
from pathlib import Path
import numpy as np
import soundfile as sf

ROOT=Path(__file__).resolve().parent
PARENT=ROOT.parent/'v006_20261209_trimodal_geometry'
ASSETS=Path('/mnt/local/i_Angus/lalm_reasoning/v008')
BASE_SHA='92ce1a2cf5a63cefe0ec5cac387272bcdf448b6b844b4ecd9a7a4ef8349984ae'

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def prepare():
    assert not (ROOT/'manifest.jsonl').exists(),'Do not overwrite manifest'
    rows=list(map(json.loads,(PARENT/'manifest.jsonl').read_text().splitlines()))
    original={r['sample_id']:r for r in map(json.loads,(PARENT/'features_index.jsonl').read_text().splitlines())}
    lengths=[sf.info(r['waveform_path']).duration for r in rows if r['waveform_path']]
    duration=max(10,math.ceil(max(lengths)))
    assert duration<=30
    (ASSETS/'audio').mkdir(parents=True,exist_ok=True);(ASSETS/'features').mkdir(exist_ok=True)
    for row in rows:
        if row['modality']=='text':
            src=original[row['sample_id']];dst=ASSETS/'features'/(row['sample_id']+'.npy')
            if not dst.exists():os.link(src['feature_path'],dst)
            record=dict(src,feature_path=str(dst),reused_from_v006=src['feature_path'])
            dst.with_suffix('.json').write_text(json.dumps(record)+'\n')
        else:
            wave,sr=sf.read(row['waveform_path'],dtype='float32');assert sr==16000 and wave.ndim==1
            out=np.pad(wave,(0,int(duration*sr)-len(wave)))
            dest=ASSETS/'audio'/(row['sample_id']+'.wav');sf.write(dest,out,sr,subtype='PCM_16')
            row.update(original_waveform_path=row['waveform_path'],waveform_path=str(dest),
                       padded_sha256=sha(dest),original_seconds=len(wave)/sr,padded_seconds=duration)
    (ROOT/'manifest.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in rows))
    (ROOT/'padding_config.json').write_text(json.dumps(dict(target_seconds=duration,source_manifest_sha256=sha(PARENT/'manifest.jsonl'),
              n_total=len(rows),audio_recomputed=648,text_features_reused=324,operation='trailing zeros, PCM16, no truncation'),indent=2)+'\n')
    print('Prepared',len(rows),'inputs at',duration,'seconds for all audio',flush=True)

def extract():
    path=PARENT/'run.py';assert sha(path)==BASE_SHA,'Parent implementation changed'
    spec=importlib.util.spec_from_file_location('v006_frozen_extract',path);base=importlib.util.module_from_spec(spec);spec.loader.exec_module(base)
    base.ROOT=ROOT;base.ASSETS=ASSETS;base.extract()

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('stage',choices=['prepare','extract']);args=ap.parse_args()
    prepare() if args.stage=='prepare' else extract()
