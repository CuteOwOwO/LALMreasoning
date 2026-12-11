"""Analysis-only portable I/O; measurement common.py remains immutable."""
from pathlib import Path
import json
import numpy as np
from common import HERE,sha

def load_vectors(record, archives, prefer_portable=False):
    path=Path(record['vector'])
    if path.exists() and not prefer_portable:
        with np.load(path) as f:return {k:f[k].copy() for k in f.files}
    mode=record['mode']
    if mode not in archives:
        metadata=json.loads((HERE/'portable_features.json').read_text())
        source=HERE/f'features_{mode}.npz'
        assert sha(source)==metadata['archives'][source.name]['sha256']
        with np.load(source) as f:archive={k:f[k] for k in f.files}
        lookup={str(k):i for i,k in enumerate(archive['ids'])}
        archives[mode]=(archive,lookup)
    archive,lookup=archives[mode];i=lookup[record['id']+'_'+mode]
    assert str(archive['original_npz_sha256'][i])==record['vector_sha256']
    return {k:archive[k][i].copy() for k in ('entrance','spread','middle','final','final_content','tokens')}
