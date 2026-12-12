import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(next(HERE.parent.glob('v081_*'))))
from common import sha

templates = HERE/'templates.json'
caption_file = HERE/'captions.json'
data = json.loads(templates.read_text())
captions = json.loads(caption_file.read_text())
assert captions['templates']==sha(templates)
expected = {j['source'] for b in data['blocks'] for j in b['captions']}
assert expected==captions['predictions'].keys()
for b in data['blocks']:
    for j in b['jobs']:
        if j['hint']=='self':
            predicted = captions['predictions'][j['source']]['phrase']
            j['prefix'] = j['prefix'].replace('[EVENT_DESCRIPTION_TO_INSERT]',predicted)
data['captions_sha256'] = sha(caption_file)
with (HERE/'manifest.json').open('x') as f:
    json.dump(data,f,separators=(',',':'))
