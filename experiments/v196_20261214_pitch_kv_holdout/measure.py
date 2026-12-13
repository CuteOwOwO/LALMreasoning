"""Confirm preselected K/V windows on source-disjoint words and speakers."""
import importlib.util
import json
from pathlib import Path
import platform
import sys
import time
import torch

ROOT = Path(__file__).resolve().parent
WINDOW = next(ROOT.parent.glob("v194_*"))
spec = importlib.util.spec_from_file_location("v194_pitch_kv_windows", WINDOW/"measure.py")
windows = importlib.util.module_from_spec(spec)
spec.loader.exec_module(windows)
parent = windows.parent


def sources():
    material = json.loads((parent.PARENT/"manifest.json").read_text())["data"]
    old_train = [m for m in material if m["split"] == "train"]
    old_test = [m for m in material if m["split"] == "test"]
    excluded = {m["id"] for m in old_train[:4]}
    used = []
    for word in ("down","up"):
        same = sorted((r for r in old_train if r["word"] == word and r["id"] not in excluded),
                      key=lambda r: r["id"])
        assert len(same) >= 16
        used.extend(same[:16])
    assert len({r["speaker"] for r in used}) == 32
    assert not {r["speaker"] for r in used} & {r["speaker"] for r in old_test+old_train[:4]}
    return used, sorted(excluded)


@torch.no_grad()
def main():
    prehash = parent.v182.ensure_gpu_idle()
    used, excluded = sources()
    saved = json.loads((parent.ROOT/"runtime_recover.json").read_text())
    weights = {p.name: parent.v182.path_sha(p) for p in parent.v182.MODEL.glob("*.safetensors")}
    assert weights == saved["weights"] and parent.v182.REVISION == saved["revision"]
    afterhash = parent.v182.ensure_gpu_idle()
    torch.manual_seed(1961214)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    study = parent.v182.Study()
    replay = windows.WindowReplay(study)
    depth = len(replay.layers)
    assert not study.net.training and study.ids == saved["answer_ids"] and depth == saved["layers"]
    conditions = json.loads((WINDOW/"windows.json").read_text())["arms"]
    keep = {"early","mid","late","three"}
    arms = [a for a in conditions if a["name"].split("_",1)[1] in keep]
    assert len(arms) == 8
    out = ROOT/"results"
    out.mkdir()
    parent.v182.write(ROOT/"runtime.json", dict(
        before_hash=prehash, resource=afterhash, host=platform.node(), seed=1961214,
        model=saved, code=parent.v182.path_sha(Path(__file__)), plan=parent.v182.path_sha(ROOT/"PLAN.md"),
        windows=parent.v182.path_sha(WINDOW/"windows.json"), arms=arms, depth=depth))
    parent.v182.write(ROOT/"sources.json", dict(
        ids=[r["id"] for r in used], excluded=excluded,
        rows=[{k:r[k] for k in ("id","speaker","word","clips")} for r in used]))
    decode = study.runner.proc.tokenizer.decode
    for i in range(0, len(used), 2):
        now = time.monotonic()
        d = parent.prepare(study, used[i:i+2])
        groups, meta = d["groups"], d["metadata"]
        rows = []
        errors = {}
        with replay.armed():
            clean = {c: replay.forward(cases, "capture") for c,cases in groups.items()}
            initial = clean["X"][2]
            for c, ref in clean.items():
                expected = replay.forward(groups[c])
                tol = float((ref[0]-expected[0]).abs().max())
                assert torch.equal(ref[1],expected[1])
                patched = replay.window(groups["X"], initial, ref[2], range(depth), (0,1))
                errors[c] = parent.compare(ref,patched,tol)
                rows.extend(dict(r,arm=f"clean_{c}") for r in
                            parent.result_rows(*ref[:2],meta,c,depth,decode))
            for arm in arms:
                donor = arm["donor"]
                case = replay.window(groups["X"],initial,clean[donor][2],arm["layers"],tuple(arm["projections"]))
                rows.extend(dict(r,arm=arm["name"]) for r in
                            parent.result_rows(*case[:2],meta,donor,-1,decode))
        parent.v182.write(out/f"{i//2:03}.json",dict(rows=rows,errors=errors))
        print("verified and tested block",i//2,round(time.monotonic()-now,1),flush=True)


if __name__ == "__main__":
    main()
