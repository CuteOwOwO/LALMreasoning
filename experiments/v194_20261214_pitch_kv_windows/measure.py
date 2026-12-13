"""Exchange audio projections within equal-width windows, with clean X outside."""
import importlib.util
import json
from pathlib import Path
import platform
import sys
import time
import torch

ROOT = Path(__file__).resolve().parent
PARENT = next(ROOT.parent.glob("v188_*"))
spec = importlib.util.spec_from_file_location("v188_pitch_kv_switch", PARENT/"measure.py")
parent = importlib.util.module_from_spec(spec)
spec.loader.exec_module(parent)


class WindowReplay(parent.Replay):
    def hook(self, i):
        plain = super().hook(i)

        def transform(module, args, output):
            if self.mode != "window":
                return plain(module, args, output)
            assert i not in self.seen
            self.seen.add(i)
            assert output.ndim == 3 and output.shape[0] == self.batch
            bank = self.donor if i//2 in self.layers_to_replace and i%2 in self.projections else self.clean_bank
            replacement = bank[i]
            assert tuple(replacement.shape) == (self.batch, len(self.indices), output.shape[-1])
            new = output.clone()
            new.index_copy_(1, self.indices, replacement)
            return new
        return transform

    def window(self, items, clean_bank, donor, layers, projections):
        self.clean_bank, self.layers_to_replace, self.projections = clean_bank, frozenset(layers), projections
        return self.forward(items, "window", donor)


def join_ref(rows):
    return (torch.tensor([r["logits"] for r in rows]), torch.tensor([r["top"] for r in rows]))


@torch.no_grad()
def main():
    # The v188 audit was completed before selecting this version's windows.
    plan = json.loads((ROOT/"windows.json").read_text())
    audit = json.loads((PARENT/"audit.json").read_text())
    p_runtime = json.loads((PARENT/"runtime_recover.json").read_text())
    assert plan["summary_sha"] == parent.v182.path_sha(PARENT/"summary.json")
    assert p_runtime["manifest"] == parent.v182.path_sha(parent.PARENT/"manifest.json")
    weights = {p.name: parent.v182.path_sha(p) for p in parent.v182.MODEL.glob("*.safetensors")}
    assert weights == p_runtime["weights"]
    idle = parent.v182.ensure_gpu_idle()
    torch.manual_seed(p_runtime["seed"])
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    study = parent.v182.Study()
    assert not study.net.training and study.ids == p_runtime["answer_ids"]
    model = WindowReplay(study)
    L = len(model.layers)
    decode = study.runner.proc.tokenizer.decode
    reference = {(r["source"], r["order"], r["mapping"], r["donor"]):r
                 for r in parent.load_jsonl(PARENT/"clean.jsonl")}
    shard = int(sys.argv[1])
    parts = int(sys.argv[2])
    assert 0 <= shard < parts
    output = ROOT/f"results_{shard}"
    output.mkdir()
    parent.v182.write(ROOT/f"runtime_{shard}.json", dict(
        resource=idle, host=platform.node(), model=p_runtime, parts=parts,
        code=parent.v182.path_sha(ROOT/"measure.py"), windows=parent.v182.path_sha(ROOT/"windows.json")))
    for block in range(shard, 32, parts):
        start = time.monotonic()
        path = PARENT/"inputs"/f"{block:03}.pt"
        assert parent.v182.path_sha(path) == audit["test"][block]["input_sha"]
        dat = torch.load(path,map_location="cpu",weights_only=True)
        groups, meta = dat["groups"], dat["metadata"]
        rows = []
        with model.armed():
            donor = {}
            for c, cases in groups.items():
                cand, top, data = model.forward(cases,"capture")
                expected = join_ref([reference[r["source"],r["order"],r["mapping"],c] for r in meta])
                parent.compare(expected,(cand,top),0.)
                donor[c] = data
            x = join_ref([reference[r["source"],r["order"],r["mapping"],"X"] for r in meta])
            before = model.window(groups["X"], donor["X"], donor["X"], range(L), (0,1))
            end_at_y = model.window(groups["X"], donor["X"], donor["Y"], range(L), (0,1))
            y = join_ref([reference[r["source"],r["order"],r["mapping"],"Y"] for r in meta])
            parent.compare(x,before,0.)
            parent.compare(y,end_at_y,0.)
            for arm in plan["arms"]:
                case = model.window(groups["X"], donor["X"], donor[arm["donor"]],
                                    arm["layers"], tuple(arm["projections"]))
                for r in parent.result_rows(*case[:2],meta,arm["donor"],-1,decode):
                    r.pop("k")
                    rows.append(dict(r, arm=arm["name"]))
        parent.jsonl(output/f"{block:03}.jsonl",rows)
        print("verified and swept block",block,round(time.monotonic()-start,1),flush=True)


if __name__ == "__main__":
    main()
