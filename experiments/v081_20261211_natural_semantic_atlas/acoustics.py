"""Read-only media measurements for a stronger non-hidden-state baseline."""
import json
import numpy as np
import soundfile as sf
from common import *

def main():
    rows=json.loads((HERE/'manifest.json').read_text());out={}
    for r in rows:
        for mode in MODES:
            voice=[float(mode=='tts' and r['voice']==v) for v in ('slt','rms','awb','kal16')]
            # Caption prefix family is observed metadata; unseen families have
            # no trained coefficient, and are not learned from validation/test.
            style=[float(mode!='sound' and r['template']//5==i) for i in range(8)]
            feats=[0.]*5
            if mode!='text':
                x,sr=sf.read(r['paths'][mode],dtype='float32')
                if x.ndim==2:x=x.mean(1)
                power=np.abs(np.fft.rfft(x))**2;freq=np.fft.rfftfreq(len(x),1/sr)
                total=max(float(power.sum()),1e-20)
                centroid=float((power*freq).sum()/total)
                feats=[len(x)/sr,float(np.sqrt(np.mean(x*x))),float(np.mean(np.diff(np.signbit(x))!=0)),
                    centroid,float(np.sqrt((power*(freq-centroid)**2).sum()/total))]
            out[r['id']+'_'+mode]=feats+voice+style
    write(HERE/'acoustic_style_features.json',out)
    write(HERE/'acoustic_provenance.json',dict(hash=sha(HERE/'acoustic_style_features.json'),
         script_sha256=sha(__file__),features=['duration','rms','zero_crossing','spectral_centroid','spectral_spread',
                                             'voice_onehot_4','caption_family_onehot_8']))
    print(len(out),'metadata feature vectors',flush=True)

if __name__=='__main__':main()
