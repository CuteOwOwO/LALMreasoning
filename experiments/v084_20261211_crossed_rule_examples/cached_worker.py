"""Apply the same native feature extractor once per identical tuple of audio files."""
import json
import socket
from pathlib import Path

import numpy as np
import torch

import run


class ExtractorCache:
    def __init__(self, extractor):
        self.extractor = extractor
        self.entries = {}

    def __getattr__(self, name):
        return getattr(self.extractor, name)

    def __call__(self, waves, **kwargs):
        # waveform() keeps every array alive for this worker. processor renames
        # feature keys in place, so return a new mapping at each invocation.
        key = tuple(map(id, waves)), repr(sorted(kwargs.items()))
        if key not in self.entries:
            self.entries[key] = dict(self.extractor(waves, **kwargs))
        return self.entries[key].copy()


def main():
    resource = run.ensure_gpu_idle()
    torch.manual_seed(run.SEED)
    np.random.seed(run.SEED)
    model = run.Runner()
    cache = ExtractorCache(model.proc.feature_extractor)
    model.proc.feature_extractor = cache
    blocks = list(run.blocks())
    runtime = dict(host=socket.gethostname(), resource=resource, seed=run.SEED,
                   hashes={str(p):run.sha(p) for p in (Path(__file__), Path(run.__file__))})
    run.write(run.HERE / "cached_runtime.json", runtime)
    pair, rep, ex, ts = blocks[0]
    ref = json.loads((run.HERE / "block_00_0.json").read_text())["results"]
    assert json.loads(json.dumps(run.evaluate(model, ex, ts))) == ref, "Cache equivalence failed"
    print("all 64 reference predictions identical", flush=True)
    # Disjoint tail. The original ascending worker verifies then skips completed files.
    for pair, rep, ex, ts in blocks[10:]:
        path = run.HERE / f"block_{pair:02d}_{rep}.json"
        if path.exists():
            continue
        cache.entries.clear()
        results = run.evaluate(model, ex, ts)
        assert len(results) == 64 and not path.exists()
        run.write(path, dict(pair=pair, rep=rep, examples=ex, targets=ts, results=results))
        print("complete", pair, rep, flush=True)


if __name__ == "__main__":
    main()
