"""Paired analysis of trajectories and last-position replays."""
from pathlib import Path
import json

import numpy as np

ROOT = Path(__file__).resolve().parent


def main():
    files = sorted((ROOT / "results").glob("*.json"))
    assert len(files) == 32
    batches = [json.loads(p.read_text()) for p in files]
    assert all(max(b["checks"].values()) == 0 for b in batches)
    meta = [m for b in batches for m in b["meta"]]
    assert len({(m["source"], m["order"], m["mapping"]) for m in meta}) == 256
    direction = (-1) ** np.array([m["order"] + m["mapping"] for m in meta])
    def lens(arm):
        vals = np.concatenate([b["lens"][arm] for b in batches], axis=1)
        return (vals[..., 0] - vals[..., 1]) * direction
    x, y = lens("X"), lens("Y")
    trajectories = {}
    for arm in ("answer", "after_audio"):
        vals = lens(arm)
        dot, norm, ref = [np.concatenate([b["states"][arm][key] for b in batches], axis=1)
                          for key in ("dot", "norm", "ref_norm")]
        trajectories[arm] = [
            dict(layer=j, toward_y=float(np.mean(x[j] - vals[j])), median_abs_shift=float(np.median(np.abs(x[j] - vals[j]))),
                 projection=float(dot[j].sum() / np.square(ref[j]).sum()) if np.any(ref[j]) else 0.,
                 relative_norm=float(np.sqrt(np.square(norm[j]).sum() / np.square(ref[j]).sum())) if np.any(ref[j]) else 0.)
            for j in range(len(x))]
    rows = [r for b in batches for r in b["patches"]]
    patches = {}
    for arm in ("Y", "answer"):
        for layer in (18, 23, 28, 34, 35):
            relevant = [r for r in rows if r["donor"] == arm and r["layer"] == layer]
            assert len(relevant) == 256
            assert all(tuple(r[k] for k in ("source", "order", "mapping")) ==
                       tuple(m[k] for k in ("source", "order", "mapping")) for r, m in zip(relevant, meta, strict=True))
            logits = np.array([r["logits"] for r in relevant])
            score = (logits[:, 0] - logits[:, 1]) * direction
            eligible = (x[-1] > 0) & (y[-1] < 0)
            tops = np.array([r["top"] for r in relevant])
            assert (tops == np.where(logits[:, 0] > logits[:, 1], 32, 33)).all()
            patches[f"{arm}_{layer}"] = dict(toward_y=float(np.mean(x[-1] - score)),
                                             flips=int(((score < 0) & eligible).sum()), eligible=int(eligible.sum()))
    with (ROOT / "summary.json").open("x") as out:
        json.dump(dict(trajectories=trajectories, patches=patches), out, indent=2)
        out.write("\n")
    for arm, info in trajectories.items():
        print(arm, [info[j] for j in (18, 19, 23, 24, 28, 35)])
    print(patches)


if __name__ == "__main__":
    main()
