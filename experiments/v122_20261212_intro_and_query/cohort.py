"""Read v121 recognition gates and verify stored blocks."""
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
V121 = next(ROOT.glob('v121_*'))
SOURCES = V121/'manifest.json'


def load(directory, model=None, filename='manifest.json'):
    path = directory/filename
    raw = path.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    prefix = f'{model}_' if model else ''
    data = json.loads(raw)
    for b in data['blocks']:
        out = json.loads((directory/f"{prefix}block_{b['id']:03}.json").read_text())
        assert out['manifest'] == digest
        yield b, list(zip(b['jobs'], out['rows'], strict=True))


def confidence(job, row):
    g = job['gold']
    return row['logits'][g] - row['logits'][1-g]


def recognition(items, event):
    margins = {(j['mode'], j['reverse']):confidence(j,p) for j,p in items
               if j['task']=='recognition' and j['event']==event}
    assert len(margins)==6
    return margins


def read_v121():
    import math
    for b, items in load(V121):
        for e, t in enumerate(b['targets']):
            margins = recognition(items,e)
            if min(margins.values()) >= math.log(9):
                sigmoid = lambda z: 1/(1+math.exp(-z))
                delta = max(abs(sigmoid(margins['sound',r])-sigmoid(margins['text',r])) for r in (0,1))
                yield b, items, e, t, min(margins['sound',r] for r in (0,1)), delta
