"""Compute speaker-pair contrasts for model-specific variants of the same intervention."""
from collections import defaultdict
import json
from pathlib import Path
import re
import sys

import numpy as np

ROOT = Path(__file__).resolve().parent
MODELS = ("omni", "voxtral", "qwen2_audio")


def load(folder):
    files = sorted(folder.glob("[0-9][0-9].json"))
    assert len(files) == 16, (folder, len(files))
    groups = defaultdict(dict)
    for path in files:
        payload = json.loads(path.read_text())
        assert all(v == 0 for v in payload.get("checks", []))
        for row in payload["rows"]:
            key = row["source"], row["order"], row["mapping"]
            assert key not in groups[row["arm"]]
            groups[row["arm"]][key] = row
    keys = sorted(groups["X"])
    assert len(keys) == 64 and all(len(r) == 64 and sorted(r) == keys for r in groups.values())
    return groups, keys


def analysis(root, model):
    folder = root / model
    runtime = json.loads((folder / "runtime.json").read_text())
    rows, keys = load(folder)
    sign = np.array([(-1)**(order+mapping) for _, order, mapping in keys])
    full_choice = {arm: np.array([items[k]["top"] for k in keys]) for arm, items in rows.items()}
    logits = {arm: np.array([items[k]["logits"] for k in keys]) for arm, items in rows.items()}
    scores = {arm: (x[:, 0]-x[:, 1])*sign for arm, x in logits.items()}
    base = scores["X"]
    selected = runtime["chosen"]
    rng = np.random.default_rng(2711215)
    draws = rng.integers(16, size=(5000, 16))
    gold_x, gold_y = np.where(sign > 0, "A", "B"), np.where(sign > 0, "B", "A")
    eligible = (full_choice["X"] == gold_x) & (full_choice["Y"] == gold_y)

    def resample(value):
        return value.reshape(16, 4).mean(1)[draws].mean(1)

    def stats(value):
        return dict(mean=float(value.mean()), ci=np.quantile(resample(value), [.025, .975]).tolist())

    def ratio(value, total):
        denominator = resample(total)
        if total.mean() <= 0 or np.quantile(denominator, .025) <= 0:
            return None
        return dict(mean=float(value.mean()/total.mean()),
            ci=np.quantile(resample(value)/denominator, [.025, .975]).tolist())

    effects = {name: base-value for name, value in scores.items()}
    stats_by_arm = {name: dict(effect=stats(v), choice_coverage=int(np.isin(full_choice[name], ["A","B"]).sum()),
                             flips=int(np.sum(eligible & (full_choice[name] == gold_y))))
                    for name, v in effects.items()}
    for name in ("sham_KV", "sham_Q", "route_000"):
        assert np.array_equal(logits[name], logits["X"])
        assert np.array_equal(full_choice[name], full_choice["X"])

    parity = {}
    if root == ROOT:
        previous, previous_keys = load(next(ROOT.parent.glob("v267_*")) / model)
        assert keys == previous_keys
        for name, ref in (("X", "X"), ("Y", "Y"), ("route_010", "window"), ("route_111", "all"),
                          (f"four_{min(selected)-4}", "earlier"), (f"four_{max(selected)+1}", "later")):
            expected = np.array([previous[ref][k]["logits"] for k in keys])
            parity[name] = float(np.abs(logits[name] - expected).max())
            assert parity[name] == 0 and np.array_equal(full_choice[name], [previous[ref][k]["top"] for k in keys])
    total = effects["route_111"]
    q_loss = {name: effects["window_V"] - effects[f"window_V_clamp_{name}"]
              for name in ("within", "after", "both")}
    pairs, joint = {}, {}
    for arm in effects:
        match = re.fullmatch(r"V_(\d+)_clamp_(\d+)", arm)
        if match:
            i, j = map(int, match.groups())
            q_delta = effects[f"V_{i}"] - effects[arm]
            pairs[f"{i}_{j}"] = dict(loss=stats(q_delta), loss_over_total=ratio(q_delta, total),
                                      V=stats(effects[f"V_{i}"]), fixed=stats(effects[arm]), in_window=j in selected)
            if j in selected:
                vk = f"V_{i}_K_{j}"
                joint[f"{i}_{j}"] = dict(
                    effect=stats(effects[vk]), loss=stats(effects[vk]-effects[vk+"_clamp"]),
                    interaction=stats(effects[vk]-effects[f"V_{i}"]-effects[f"K_{j}"]))
    singles = sorted((int(name.split("_")[1]) for name in effects if name.startswith("single_")))
    fours = sorted(int(name.split("_")[1]) for name in effects if name.startswith("four_"))
    best = max(fours, key=lambda j: stats_by_arm[f"four_{j}"]["effect"]["mean"])
    summary = dict(chosen=selected, depth=runtime["depth"], n_pairs=16, eligible=int(eligible.sum()),
        clean_correct={name:int((full_choice[name] == gold).sum()) for name, gold in (("X", gold_x), ("Y", gold_y))},
        old_parity_max_error=parity, conditions=stats_by_arm,
        window_share=ratio(effects["route_010"], total),
        outside_share=ratio(effects["route_101"], total),
        interaction_window_outside=stats(total-effects["route_010"]-effects["route_101"]),
        interaction_before_after=stats(effects["route_101"]-effects["route_100"]-effects["route_001"]),
        conditional_outside_timing={name: stats(effects[arm]-effects["route_010"])
                                    for name, arm in (("before", "route_110"), ("after", "route_011"))},
        q_loss={k:stats(v) for k,v in q_loss.items()}, q_loss_over_total=ratio(q_loss["both"], total),
        q_loss_over_v=ratio(q_loss["both"], effects["window_V"]),
        pairs=pairs, vk_joint=joint, best_four_start=best,
        best_single=max(singles,key=lambda j:stats_by_arm[f"single_{j}"]["effect"]["mean"]) if singles else None,
        all_four_shares={str(j):ratio(effects[f"four_{j}"], effects[f"four_{best}"]) for j in fours})
    final = folder / "summary.json"
    with final.open("x") as file:
        json.dump(summary, file, indent=2)
        file.write("\n")
    return summary


if __name__ == "__main__":
    analysis(Path(sys.argv[2]).resolve() if len(sys.argv) == 3 else ROOT, sys.argv[1])
