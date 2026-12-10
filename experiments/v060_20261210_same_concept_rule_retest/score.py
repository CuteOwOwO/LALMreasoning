"""Score corrected decisions, match precomputed concept beliefs, and retest clip ranks."""
from hashlib import sha256
from itertools import product
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
PAIRS = (("dog", "cow"), ("cat", "sheep"), ("crow", "hen"), ("frog", "pig"))
SEED = 20261210


def read(path):
    return json.loads(path.read_bytes())


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def exp(n):
    return next(HERE.parent.glob(n+"_*"))


def accuracy(x):
    return (np.sign(x)+1)/2


def logits(row):
    return np.array([np.subtract(*row["answers"]["%d_%d_%d_%d" % idx]["logits"])
                     for idx in product(range(4), range(2), range(2), range(2))]).reshape(4, 2, 2, 2)


def corrected(x, blank, species_bit):
    sign = (-1.)**(species_bit+np.arange(2))
    tilt = (x[..., 0]-x[..., 1])/2
    zero = (blank[..., 0]-blank[..., 1])/2
    margin = ((tilt-zero)*sign).mean(axis=-1)
    raw = accuracy(x*sign[:, None]*np.array([1, -1])).mean(axis=(-1, -2))
    return accuracy(margin), raw, margin


def analyze_rank(inputs):
    rng = np.random.default_rng(SEED)
    by_species = {}
    wins = np.zeros(10000)
    total = np.zeros(10000)
    for a, cells in inputs.items():
        n = len(cells)
        # Four groups, [side,style,clip]. Each group has the same control mask for all clips.
        groups = np.full((2, 2, n), np.nan)
        for side, style in product(range(2), repeat=2):
            half = cells[:, 2*side:2*side+2, style]
            valid = np.isfinite(half[0])
            if valid.any():
                groups[side, style] = half[:, valid].mean(axis=1)
        perm = np.stack([np.arange(n)] + [rng.permutation(n) for _ in range(9999)])
        i, j = np.triu_indices(n, 1)
        observed = []
        for style in range(2):
            x = groups[0, style]
            y = groups[1, 1-style][perm]
            order = np.sign(x[i]-x[j]) * np.sign(y[:, i]-y[:, j])
            ok = (order == 1).sum(axis=1)
            count = (np.abs(order) == 1).sum(axis=1)
            wins += ok
            total += count
            observed.append(dict(concordant=int(ok[0]), comparable=int(count[0]), candidates=len(i),
                                 missing=int(np.isnan(order[0]).sum()), tied=int((order[0]==0).sum())))
        by_species[a] = observed
    null = total[1:] > 0
    result = None if not total[0] else float(wins[0]/total[0])
    p = None if result is None else float((1+np.sum(wins[1:][null]/total[1:][null] >= result))/(1+null.sum()))
    coverage = sum(any(z["comparable"] for z in v) for v in by_species.values())
    return dict(by_species=by_species, concordant=int(wins[0]), comparable=int(total[0]), species=coverage,
                concordance=result, p=p, valid_permutations=int(null.sum()),
                pass_gate=bool(result is not None and result>=.60 and p<.05 and coverage>=4))


def paired(records, key, use_gate=True, suffix=""):
    rows = [r for r in records if r[key]]
    sums = np.zeros((4, 2, 3))
    counts = np.zeros((4, 2))
    animals = {}
    for r in rows:
        mask = np.asarray(r["gate"]) if use_gate else np.ones((4, 2), bool)
        sound, text = map(np.asarray, (r["sound"+suffix], r["text"+suffix]))
        data = np.stack((sound, text, text-sound), axis=-1)*mask[..., None]
        sums += data
        counts += mask
        a = r["animal"]
        num, den = animals.get(a, (0, 0))
        animals[a] = (num+data[..., 2].sum(), den+mask.sum())
    def reduce(n, d):
        return (n/d).tolist() if d else None
    halves = [[reduce(sums[2*h:2*h+2, s].sum(axis=0), counts[2*h:2*h+2, s].sum())
               for s in range(2)] for h in range(2)]
    styles = [reduce(sums[:, s].sum(axis=0), counts[:, s].sum()) for s in range(2)]
    return dict(n=len(rows), observations=int(counts.sum()), sound_text_delta=reduce(sums.sum(axis=(0, 1)), counts.sum()),
                by_style=styles, by_half_and_style=halves, animal_delta={a: reduce(n, d) for a, (n, d) in animals.items()},
                replication=all(v is not None and v[2] > 0 for half in halves for v in half)
                            and all(v is not None and v[2] >= .10 for v in styles))


def main():
    v46, v57, v58 = map(exp, ("v046", "v057", "v058"))
    beliefs = read(v57/"summary.json")
    native_hash = read(v46/"complete.json")["records"]
    rows, gate_counts, rank_inputs = [], {}, {}
    hashes = {str(p.relative_to(HERE.parent)): digest(p) for p in
              [HERE/"score.py", HERE/"protocol.md", v57/"summary.json", v58/"summary.json", v46/"complete.json"]}
    for g, pair in enumerate(PAIRS):
        folder = HERE/f"shard{g%2}"
        complete = read(folder/"complete.json")["hashes"]
        assert len(complete)==108
        qs = read(folder/"queries.json")[str(g)]
        for q in qs:
            _, _, swap, inv = map(int, q["id"].split("_"))
            assert pair[swap ^ inv] == q["gold_A_for"]
        def fetch(name):
            path = folder/(name+".json")
            assert digest(path)==complete[path.name]
            return logits(read(path))
        blank = np.mean([fetch(f"blank_{g}_{i}") for i in range(2)], axis=0)
        controls = [corrected(fetch(f"control_{a}_{i}"), blank, b)[0]
                    for b,a in enumerate(pair) for i in range(2)]
        gate = np.min(controls, axis=0)==1
        gate_counts["/".join(pair)] = dict(gate=gate.tolist(), control_hits=np.sum(controls, axis=0).tolist())
        for b, a in enumerate(pair):
            cls = beliefs["animals"].index(a)
            clips = []
            for k in range(24, 36):
                by_mode = {}
                for m in ("sound", "text"):
                    val, raw, margin = corrected(fetch(f"{a}_{k}_{m}"), blank, b)
                    by_mode.update({m:val.tolist(), m+"_raw":raw.tolist(), m+"_margin":margin.tolist()})
                matched = True
                for scheme in ("pooled", "text_transfer"):
                    p = np.asarray(beliefs["schemes"][scheme]["probabilities"])[:2, cls, k-24, :]
                    matched &= bool(p[:, cls].min()>=.75 and np.abs(p[0]-p[1]).sum()/2 <= .05)
                path = v46/"records"/f"{a}_{k}_sound.json"
                assert digest(path)==native_hash[path.name]
                rec = read(path)["answers"]
                recognized = all(rec[f"rec{i}"]["selected"][b]>=.75 for i in (0,1))
                if recognized:
                    clips.append(np.where(gate, by_mode["sound"], np.nan))
                rows.append(dict(animal=a, item=k, all=True, matched=matched, recognized=recognized, gate=gate.tolist(), **by_mode))
            rank_inputs[a] = np.stack(clips)
    primary = paired(rows, "matched")
    assert primary["n"] == read(v58/"summary.json")["comparisons"]["sound/text"]["independent"]["n"]
    result = dict(seed=SEED, numpy=np.__version__, hashes=hashes, controls=gate_counts, matched=primary,
                  all=paired(rows, "all"), matched_raw=paired(rows, "matched", suffix="_raw"), matched_ungated=paired(rows, "matched", False),
                  recognition_n=sum(r["recognized"] for r in rows), rank=analyze_rank(rank_inputs), rows=rows)
    with (HERE/"summary.json").open("x") as f:
        json.dump(result, f, indent=1, allow_nan=False)
        f.write("\n")
    print(json.dumps({k:v for k,v in result.items() if k not in ("rows","hashes")}, indent=1))
if __name__ == "__main__":
    main()
