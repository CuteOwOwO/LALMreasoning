"""Run once on RLG00. 48 real sentences from v280, each at three speeds with pitch kept, plus normal speed followed by silence. Usage: build.py"""
import hashlib, json, random, subprocess, wave
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent; OUT = Path('/mnt/local/i_Angus/lalm_reasoning/v284'); SPEECH = next(HERE.parent.glob('v280_*'))/'audio'; SEED = 2841230
SPEED = dict(slow=2/3, normal=1., fast=1.5)
ASK = dict(count0='How many words does the speaker say in the recording? Reply with just a number.', count1='Count the words spoken in the recording. Reply with just a number.', count2='What is the total number of words in what the speaker says? Reply with just a number.', seconds='How many seconds long is the recording? Reply with just a number.', transcript='Write down exactly what the speaker says. Reply with just the words.')
if __name__ == '__main__':
    out = HERE/'manifest.json'; assert not out.exists(), 'manifest is frozen'; items = [x for x in json.loads((next(HERE.parent.glob('v280_*'))/'speech.json').read_text())['items'] if 6 <= len(x['sentence'].split()) <= 13]
    OUT.mkdir(exist_ok=True); rng = random.Random(SEED); rng.shuffle(items); take = []; seen = {}
    for x in items:
        if seen.get(x['speaker'], 0) < 2 and len(take) < 48: take.append(x); seen[x['speaker']] = seen.get(x['speaker'], 0)+1
    assert len(take) == 48; I = []
    for x in sorted(take, key=lambda v: v['utt']):
        src = SPEECH/f"{x['utt']}.wav"; assert hashlib.sha256(src.read_bytes()).hexdigest() == x['sha']; n = len(x['sentence'].split()); meta = dict(utt=x['utt'], speaker=x['speaker'], sentence=x['sentence'], words=n)
        for c, v in SPEED.items():
            f = OUT/f"{x['utt']}_{c}.wav"; subprocess.run(['ffmpeg', '-nostdin', '-y', '-loglevel', 'error', '-i', src, '-af', f'atempo={v:.6f}', '-ar', '16000', '-ac', '1', '-c:a', 'pcm_s16le', '-bitexact', f], check=True)
            with wave.open(str(f)) as h: L = h.getnframes()
            I.append(dict(id=f"{x['utt']}_{c}", mode='sound', cond=c, path=str(f), seconds=L/16000, sha=hashlib.sha256(f.read_bytes()).hexdigest(), **meta))
        with wave.open(str(OUT/f"{x['utt']}_normal.wav")) as h: y = np.frombuffer(h.readframes(h.getnframes()), '<i2')
        f = OUT/f"{x['utt']}_silence.wav"; L = round(I[-3]['seconds']*16000); y = np.r_[y, np.zeros(max(0, L-len(y)), '<i2')]
        with wave.open(str(f), 'wb') as h: h.setnchannels(1); h.setsampwidth(2); h.setframerate(16000); h.writeframes(y.astype('<i2').tobytes())
        I.append(dict(id=f"{x['utt']}_silence", mode='sound', cond='silence', path=str(f), seconds=len(y)/16000, sha=hashlib.sha256(f.read_bytes()).hexdigest(), **meta)); I.append(dict(id=f"{x['utt']}_typed", mode='text', cond='typed', name=x['sentence'], **meta))
    out.write_text(json.dumps(dict(seed=SEED, ask=ASK, inputs=I), indent=0)+'\n'); print(len(I), 'inputs', {c: round(float(np.mean([x['seconds'] for x in I if x['cond'] == c])), 2) for c in ('slow', 'normal', 'fast', 'silence')}, 'mean words', np.mean([x['words'] for x in I]))
