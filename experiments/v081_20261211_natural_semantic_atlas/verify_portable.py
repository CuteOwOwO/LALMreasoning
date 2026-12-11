import json
import numpy as np
from common import *
from portable import load_vectors

def main():
    original=json.loads((HERE/'summary_before_portable_verification.json').read_text())
    portable=json.loads((HERE/'summary.json').read_text())
    assert original==portable,'Portable recomputation changed numerical results'
    archives=json.loads((HERE/'portable_features.json').read_text())
    for name,v in archives['archives'].items():assert sha(HERE/name)==v['sha256']
    cache={};samples=0
    for ident in ('00_00','24_39'):
        for mode in MODES:
            r=json.loads((HERE/'shard0'/f'{ident}_{mode}.json').read_text())
            a=load_vectors(r,{},False);b=load_vectors(r,cache,True)
            assert all(np.array_equal(a[k],b[k]) for k in a);samples+=1
    runtime=json.loads((HERE/'shard0/runtime.json').read_text())
    immutable={}
    for name in ('common.py','measure.py'):
        path=HERE/name;actual=sha(path)
        expected=runtime['hashes'][str(path.relative_to(ROOT))]
        assert actual==expected;immutable[name]=actual
    write(HERE/'portable_verification.json',dict(complete=True,full_summary_exactly_equal=True,
        original_summary_sha256=sha(HERE/'summary_before_portable_verification.json'),
        portable_summary_sha256=sha(HERE/'summary.json'),
        script_sha256=sha(__file__),archives=archives['archives'],portable_loader_samples_verified=samples,
        immutable_measurement_hashes=immutable,
        analysis_command='OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python analyze.py --portable'))
    print('All archived features and complete recomputed results verified')

if __name__=='__main__':main()
