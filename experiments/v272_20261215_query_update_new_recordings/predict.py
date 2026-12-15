"""Freeze prospective layer and causal-role predictions for the new recordings."""
from datetime import datetime
import hashlib
import itertools
import json
from pathlib import Path
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parent
PARENT = next(ROOT.parent.glob("v271_*"))
MODELS = ("omni", "voxtral", "qwen2_audio")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def budgeted_window(result):
    last = result["depth"] - 4
    coarse = set(range(0, last+1, 4)) | {last}

    def effect(i):
        return result["conditions"][f"four_{i}"]["effect"]["mean"]

    anchors = sorted(coarse, key=lambda j: (-effect(j), j))[:2]
    tested = coarse | {j for i in anchors for j in range(max(0, i-2), min(last, i+2)+1)}
    return max(sorted(tested), key=effect), sorted(tested)


def main():
    files = {model: PARENT / model / "summary.json" for model in MODELS}
    discovery = {model: json.loads(file.read_text()) for model, file in files.items()}
    predictions = {}
    offsets = list(itertools.combinations(range(4), 2))
    wider = offsets + list(itertools.product(range(4), range(4, 8)))

    def pair_fraction(result, pair):
        i, j = (result["chosen"][0]+offset for offset in pair)
        entry = result["pairs"][f"{i}_{j}"]
        assert entry["loss_over_total"] is not None
        return entry["loss_over_total"]["mean"]

    for model, result in discovery.items():
        others = [peer for name, peer in discovery.items() if name != model]
        mean_depth = sum(peer["best_four_start"]/(peer["depth"]-4) for peer in others)/len(others)
        best_single = result["best_single"]
        eligible = range(max(0, best_single-3), min(best_single, result["depth"]-4)+1)

        def sum_single(start):
            return sum(result["conditions"][f"single_{j}"]["effect"]["mean"] for j in range(start, start+4))

        across = max(offsets, key=lambda pair: sum(pair_fraction(r, pair) for r in others))
        own = max(offsets, key=lambda pair: pair_fraction(result, pair))
        across_wide = max(wider, key=lambda pair: sum(pair_fraction(r, pair) for r in others))
        own_wide = max(wider, key=lambda pair: pair_fraction(result, pair))
        budgeted_start, tested = budgeted_window(result)
        predictions[model] = dict(
            four_start=dict(normalized_depth=round(mean_depth*(result["depth"]-4)),
                            functional=min(result["chosen"]), target_singles=max(eligible,key=sum_single),
                            budgeted=budgeted_start),
            budgeted_tested=tested, possible_four_windows=result["depth"]-3,
            v_q_pair=dict(cross_model=[result["chosen"][i] for i in across],
                          target=[result["chosen"][i] for i in own],
                          cross_model_extended=[result["chosen"][0]+i for i in across_wide],
                          target_extended=[result["chosen"][0]+i for i in own_wide]),
            q_window_expected_direction="positive" if result["q_loss"]["both"]["ci"][0] > 0 else "open",
            discovery_best_four_start=result["best_four_start"])
    with (ROOT / "predictions.json").open("x") as file:
        json.dump(dict(predictions=predictions, sealed_at=datetime.now(ZoneInfo("Asia/Taipei")).isoformat(),
                       discovery_sha={k:sha(v) for k,v in files.items()},
                       material_sha=sha(ROOT/"manifest.json"), plan_sha=sha(ROOT/"PLAN.md"),
                       analysis_sha=sha(PARENT/"analyze.py"), inference_sha=sha(PARENT/"measure.py"),
                       selector_sha=sha(Path(__file__))), file, indent=2)
        file.write("\n")


if __name__ == "__main__":
    main()
