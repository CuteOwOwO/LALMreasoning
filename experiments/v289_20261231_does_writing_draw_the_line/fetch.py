"""Run once on RLG00. Downloads the recordings listed in items.json, removes everything below 70 Hz (one speaker has a strong rumble under 40 Hz), cuts the silence around the syllable, sets one loudness, leaves .3 s of silence on both sides."""
import hashlib, json, sys, urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import librosa, numpy as np, soundfile as sf
from scipy.signal import butter, sosfiltfilt
HERE = Path(__file__).resolve().parent; OUT = Path('/mnt/local/i_Angus/lalm_reasoning/v289'); (OUT/'mp3').mkdir(parents=True, exist_ok=True); D = json.loads((HERE/'items.json').read_text(encoding='utf-8'))
def get(r):
    f = OUT/'mp3'/(r['file'][:-4]+'.mp3')
    if not f.exists(): f.write_bytes(urllib.request.urlopen(r['url'], timeout=30).read())
    x = sosfiltfilt(butter(4, 70, 'high', fs=16000, output='sos'), librosa.load(f, sr=16000)[0]); y, (a, b) = librosa.effects.trim(x, top_db=25, frame_length=400, hop_length=100); y = y/np.sqrt((y**2).mean())*.06; y = y*min(1, .98/np.abs(y).max()); z = np.zeros(4800); sf.write(OUT/r['file'], np.r_[z, y, z], 16000, subtype='PCM_16')
    return dict(r, mp3=hashlib.sha256(f.read_bytes()).hexdigest(), wav=hashlib.sha256((OUT/r['file']).read_bytes()).hexdigest(), seconds=round(len(y)/16000, 2))
with ThreadPoolExecutor(6) as p: R = list(p.map(get, D['recordings']))
(HERE/'recordings.json').write_text(json.dumps(R, indent=0)+'\n'); s = np.array([r['seconds'] for r in R]); print(len(R), 'recordings, seconds min/median/max', s.min(), np.median(s), s.max(), [(r['file'], r['seconds']) for r in R if r['seconds'] < .15 or r['seconds'] > 1.2])
