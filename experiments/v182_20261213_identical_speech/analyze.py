import argparse
import json

import numpy as np
from stimuli import ROOT, path_sha, write

ARMS = ("base", "same_pitch", "same_rate", "same_neutral", "mute_pitch", "mute_rate",
        "labeled_pitch", "labeled_rate")
KEYS = [(task, kind) for task in ("pitch", "rate") for kind in ("single", "conflict")]


def acoustic(rows):
    out = {}
    for split in ("train", "test"):
        data = [r["clips"] for r in rows if r["split"] == split]
        pitch, tempo, leak_f0, leak_time = [], [], [], []
        for clips in data:
            for high, low in (("hl", "ll"), ("hh", "lh")):
                a, b = clips[high], clips[low]
                if a["f0"] is not None and b["f0"] is not None:
                    pitch.append(float(1200*np.log2(a["f0"]/b["f0"])))
                leak_time.append(float(100*(a["active_samples"]/b["active_samples"]-1)))
            for fast, slow in (("hh", "hl"), ("lh", "ll")):
                a, b = clips[fast], clips[slow]
                tempo.append(float(a["active_samples"]/b["active_samples"]))
                if a["f0"] is not None and b["f0"] is not None:
                    leak_f0.append(float(1200*np.log2(a["f0"]/b["f0"])))
        out[split] = dict(pitch_pairs_valid=len(pitch), pitch_ordered=sum(x > 0 for x in pitch),
                          pitch_cents_median=float(np.median(pitch)), rate_pairs_valid=len(tempo),
                          rate_ordered=sum(x < 1 for x in tempo), faster_active_duration_ratio=float(np.median(tempo)),
                          median_abs_pitch_difference_in_rate_pair_cents=float(np.median(np.abs(leak_f0))),
                          median_abs_duration_difference_in_pitch_pair_pct=float(np.median(np.abs(leak_time))))
    return out


def reconstruct(arm, data, ids, source_ids):
    by_key = {}
    assert len(data["rows"]) == 16 * len(source_ids)
    for r in data["rows"]:
        k = (r["id"], r["task"], r["kind"], r["order"], r["mapping"])
        assert k not in by_key and r["gold"] == r["order"] ^ r["mapping"]
        by_key[k] = r
    report, ranks = {}, {}
    for task, kind in KEYS:
        scores, raw, choice, consistent, biases = [], [], [], [], []
        for source in source_ids:
            rows = [by_key[source, task, kind, order, mapping] for order in range(2) for mapping in range(2)]
            ds = [r["cand"][0]-r["cand"][1] for r in rows]
            score = (ds[0]-ds[1]-ds[2]+ds[3])/4
            scores.append(float(score))
            biases.append(float(np.mean(ds)))
            hits = [r["top"] == ids[r["gold"]] for r in rows]
            raw.extend(hits)
            consistent.append(all(hits))
            choice.extend(r["top"] in ids for r in rows)
        ranks[task, kind] = np.sign(scores)*.5+.5
        report[f"{task}_{kind}"] = dict(rank=float(ranks[task, kind].mean()),
                                       full_top=float(np.mean(raw)), all_four=float(np.mean(consistent)),
                                       valid_choice=float(np.mean(choice)), mean_letter_bias=float(np.mean(biases)),
                                       median_signed_margin=float(np.median(scores)),
                                       median_abs_margin=float(np.median(np.abs(scores))),
                                       ties=int(sum(s == 0 for s in scores)))
    report["both_conflict_rank"] = float(
        np.mean((ranks["pitch", "conflict"] == 1) & (ranks["rate", "conflict"] == 1)))
    if arm != "base":
        trace = data["trace"]
        assert len(trace) == 128 and all(t["grad_norm"] >= 0 for t in trace)
        report["training"] = dict(first=trace[0], first_16_loss=float(np.mean([t["loss"] for t in trace[:16]])),
                                  last_16_loss=float(np.mean([t["loss"] for t in trace[-16:]])),
                                  wall_seconds=data["train_wall_seconds"])
    return report, ranks


def main(partial):
    data_file = ROOT/"manifest.json"
    rows = json.loads(data_file.read_text())["data"]
    source_ids = [r["id"] for r in rows if r["split"] == "test"]
    result = ROOT/"results"
    ids = [32, 33]
    for f in result.glob("runtime_*.json"):
        runtime = json.loads(f.read_text())
        assert runtime["manifest"] == path_sha(data_file)
        assert ids == runtime["ids"]
    metrics, ranks = {}, {}
    for arm in ARMS:
        file = result/f"{arm}.json"
        if partial and not file.exists():
            continue
        metrics[arm], ranks[arm] = reconstruct(arm, json.loads(file.read_text()), ids, source_ids)
    rng = np.random.default_rng(1821213)
    idx = rng.integers(0, len(source_ids), (10000, len(source_ids)))

    def estimate(delta):
        return dict(pp=float(100*delta.mean()), interval=(100*np.quantile(delta[idx].mean(1), [.025, .975])).tolist(),
                    improved=int((delta > 0).sum()), worsened=int((delta < 0).sum()))

    contrasts = {}
    for task, kind in KEYS:
        arm = f"same_{task}"
        if arm not in ranks:
            continue
        contrasts[f"{task}_{kind}"] = {
            ref: estimate(ranks[arm][task, kind]-ranks[ref][task, kind])
            for ref in ("base", "same_neutral", f"mute_{task}") if ref in ranks
        }
    for kind in ("single", "conflict"):
        if "same_pitch" in ranks and "same_rate" in ranks:
            p, r = ranks["same_pitch"], ranks["same_rate"]
            contrasts[f"interaction_{kind}"] = estimate(p["pitch", kind]-r["pitch", kind]-
                                                         p["rate", kind]+r["rate", kind])
    report = dict(acoustic=acoustic(rows), metrics=metrics, paired_contrasts=contrasts)
    if not partial:
        write(ROOT/"summary.json", report)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--partial", action="store_true")
    main(parser.parse_args().partial)
