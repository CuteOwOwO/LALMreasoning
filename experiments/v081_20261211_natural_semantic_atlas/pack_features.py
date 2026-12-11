"""Lossless portable backup of measured feature arrays; originals remain intact."""
from collections import defaultdict
import json
import numpy as np
from common import *

def main():
    data={p.stem:json.loads(p.read_text()) for p in HERE.glob('shard*/*.json')
          if p.stem not in ('runtime','progress','complete','pilot_complete')}
    assert len(data)==3000
    archive={}
    for mode in MODES:
        records=sorted((k,d) for k,d in data.items() if d['mode']==mode);assert len(records)==1000
        arrays=defaultdict(list)
        for key,d in records:
            assert sha(d['vector'])==d['vector_sha256']
            with np.load(d['vector']) as f:
                for field in f.files:arrays[field].append(f[field].copy())
        path=HERE/f'features_{mode}.npz'
        values={k:np.stack(v) for k,v in arrays.items()}
        if not path.exists():
            np.savez_compressed(path,ids=np.array([k for k,d in records]),
                 original_npz_sha256=np.array([d['vector_sha256'] for k,d in records]),**values)
        with np.load(path) as f:packed={k:f[k] for k in f.files}
        assert packed['ids'].tolist()==[k for k,d in records]
        assert packed['original_npz_sha256'].tolist()==[d['vector_sha256'] for k,d in records]
        assert all(np.array_equal(packed[k],v) for k,v in values.items())
        archive[path.name]=dict(sha256=sha(path),bytes=path.stat().st_size,n=1000,all_arrays_bitwise_verified=True)
        print(mode,path.stat().st_size,flush=True)
    write(HERE/'portable_features.json',dict(archives=archive,script_sha256=sha(__file__),
              manifest_sha256=sha(HERE/'manifest.json'),lossless=True))

if __name__=='__main__':main()
