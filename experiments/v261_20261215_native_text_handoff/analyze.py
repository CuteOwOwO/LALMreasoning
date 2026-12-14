"""Summarize paired intervention contrasts at the speaker level."""
from collections import defaultdict
import json
from pathlib import Path
import sys

import numpy as np


def load(root):
    conditions = defaultdict(dict)
    files = sorted((root / "results").glob("*.json"))
    assert len(files) == 16, len(files)
    for file in files:
        for row in json.loads(file.read_text())["rows"]:
            key = (row["source"], row["order"], row["mapping"])
            group = conditions[row["donor"]]
            assert key not in group
            group[key] = row
    keys = sorted(next(iter(conditions.values())))
    assert all(sorted(rows) == keys for rows in conditions.values())
    return conditions, keys


def analyze(root, mode):
    conditions, keys = load(root)
    signs = np.array([(-1)**(order + mapping) for _, order, mapping in keys])
    speakers = sorted({source for source, _, _ in keys})
    assert len(speakers) == 32
    per_speaker = lambda x: x.reshape(len(speakers), -1).mean(axis=1)
    rng = np.random.default_rng(2611215)
    draws = rng.integers(len(speakers), size=(5000, len(speakers)))

    def stats(x):
        values = per_speaker(x)
        return dict(mean=float(values.mean()), ci=np.quantile(values[draws].mean(axis=1), [.025, .975]).tolist())

    logits = {k: np.array([rows[key]["logits"] for key in keys]) for k, rows in conditions.items()}
    score = {k: (z[:, 0] - z[:, 1]) * signs for k, z in logits.items()}
    tops = {k: np.array([rows[key]["top"] for key in keys]) for k, rows in conditions.items()}
    eligible = (tops["X"] == np.where(signs > 0, 32, 33)) & (tops["Y"] == np.where(signs > 0, 33, 32))
    checks = {k: dict(score=stats(s), shift_toward_y=stats(score["X"] - s),
                      flips=int(np.sum(eligible & (tops[k] == tops["Y"]))))
              for k, s in score.items()}
    summary = dict(speakers=len(speakers), eligible=int(eligible.sum()), conditions=checks)
    if mode in ("native", "native_new"):
        summary["comparisons"] = {
            label: stats(score[f"donor_Y_{other}"] - score["donor_Y_26"])
            for other, label in (("24", "26_vs_24"), ("28", "26_vs_28"))
        }
        summary["comparisons"]["26_reverse_vs_same_direction"] = stats(score["donor_C_26"] - score["donor_Y_26"])
        summary["clean_speaker_gate"] = {
            "X": int((per_speaker(score["X"]) > 0).sum()),
            "Y": int((per_speaker(score["Y"]) < 0).sum())
        }
    if mode == "native":
        legacy_root = next(root.parent.glob("v214_*"))
        legacy, keys_legacy = load(legacy_root)
        assert keys_legacy == keys
        parity = {}
        for new, old in (("X", "X"), ("Y", "Y"), ("v214_relay", "relay"), ("v214_restore", "restore_handoff")):
            expected = np.array([legacy[old][key]["logits"] for key in keys])
            parity[new] = float(np.max(np.abs(expected - logits[new])))
        summary["legacy_max_ab_error"] = parity
    elif mode == "timing":
        minimum = checks["inject_19_all"]["shift_toward_y"]["mean"] * .25
        peaks = {}
        for start in (14, 16, 17, 18, 19, 20, 21, 22, 24):
            all_effect = checks[f"inject_{start}_all"]["shift_toward_y"]
            reads = range(max(20, start+1), 35)
            best = max(reads, key=lambda j: checks[f"inject_{start}_{j}"]["shift_toward_y"]["mean"])
            effect = checks[f"inject_{start}_{best}"]["shift_toward_y"]
            peaks[start] = dict(all_effect=all_effect, best_pair_start=best, effect=effect,
                                eligible=all_effect["ci"][0] > 0 and all_effect["mean"] >= minimum)
        summary["peaks"] = peaks
    elif mode == "qkv":
        comparisons = {}
        for window in (26, 28):
            def s(bits):
                suffix = "_clamp_xq" if bits[0] == "0" else ""
                return score[f"qkv_{window}_{bits}{suffix}"]
            comparisons[window] = {
                "K": stats(s("000") - s("010")),
                "V": stats(s("000") - s("001")),
                "KV": stats(s("000") - s("011")),
                "Q": stats(s("000") - s("100")),
                "KV_at_YQ": stats(s("100") - s("111")),
                "Q_change_in_KV_sensitivity": stats((s("100") - s("111")) - (s("000") - s("011"))),
                "KV_minus_K_plus_V": stats((s("000") - s("011")) - ((s("000") - s("010")) + (s("000") - s("001"))))
            }
        summary["comparisons"] = comparisons
    elif mode == "paths":
        options = np.where(signs > 0, 32, 33)
        summary["accuracy"] = {k: int((v == options).sum()) for k, v in tops.items()}
        summary["native_checks"] = {
            "sham_max_delta": float(np.abs(logits["sham"] - logits["X"]).max()),
            "sham_argmax_matches": int((tops["sham"] == tops["X"]).sum()),
            "donor_X_vs_unpatched_audio": {
                str(text): float(np.abs(logits[f"direct_X_{text}"] - logits[f"mask_0_{text}"]).max())
                for text in (0, 1)
            }
        }
        direct = {text: score[f"direct_X_{text}"] - score[f"direct_Y_{text}"] for text in (0, 1)}
        summary["direct_audio_contrasts"] = {str(text): stats(value) for text, value in direct.items()}
        summary["text_off_change_in_direct_sensitivity"] = stats(direct[1] - direct[0])
    with (root / "summary.json").open("x") as file:
        json.dump(summary, file, indent=2)
        file.write("\n")


if __name__ == "__main__":
    analyze(Path(sys.argv[1]), sys.argv[2])
