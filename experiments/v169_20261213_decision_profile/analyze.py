"""Evaluate policies selected by decision costs on disjoint event and source groups."""
import hashlib
import json
import platform
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
MODES = ("text", "tts", "sound", "silence")
WEIGHTS = np.arange(11) / 10
EVENT = np.arange(4) // 2
SHIFT = np.arange(4) % 2


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write(name, obj):
    (HERE / name).write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")


def read(version, pattern):
    folder = next(HERE.parent.glob(version + "_*"))
    path = folder / "manifest.json"
    signature = digest(path)
    counts = np.zeros((11, 4, 4), dtype=int)
    channel = np.zeros((11, 4, 4, 4))
    greedy = np.zeros_like(channel)
    source = {}
    inputs = {}
    for block in json.loads(path.read_text())["blocks"]:
        idx = block["pair"]
        source.setdefault(idx, []).extend(block["targets"])
        pf = folder / pattern.format(block["id"])
        raw = json.loads(pf.read_text())
        assert raw["manifest"] == signature
        inputs[pf.name] = digest(pf)
        for job, pred in zip(block["jobs"], raw["rows"], strict=True):
            if job["task"] != "shift":
                continue
            mode = MODES.index(job["mode"])
            logits = np.array(pred["logits"])
            assert list(job["labels"]) == list(block["jobs"][-1]["labels"])
            probs = np.exp(logits - logits.max())
            probs /= probs.sum()
            # Argmax ties retain split mass so the numerical label order cannot win ties.
            top = logits == logits.max()
            top = top / top.sum()
            events = (0, 1) if job["mode"] == "silence" else (job["event"],)
            for event in events:
                s = 2 * event + job["shift"]
                if mode < 3:
                    assert s == job["gold"]
                channel[idx, mode, s] += probs
                greedy[idx, mode, s] += top
                counts[idx, mode, s] += 1
    assert len(inputs) == 110 and np.all(counts == 40)
    return channel / counts[..., None], greedy / counts[..., None], source, dict(
        manifest=signature, outputs=inputs)


def utilities(channel, train, known_shift=False, identity=False):
    """First index in result is independent event pair; each channel is row stochastic."""
    dev = channel[train].mean(axis=0)
    assert np.allclose(channel.sum(axis=-1), 1)
    values = np.zeros((len(channel), len(WEIGHTS), channel.shape[1]))
    for wi, w in enumerate(WEIGHTS):
        cost = w * (EVENT[:, None] != EVENT) + (1 - w) * (SHIFT[:, None] != SHIFT)
        for m in range(channel.shape[1]):
            for shift in ((0, 1) if known_shift else (None,)):
                states = np.arange(4) if shift is None else np.where(SHIFT == shift)[0]
                risk = dev[m, states].T @ cost[states]
                actions = np.arange(4) if identity else risk.argmin(axis=1)
                if known_shift:
                    # At w=1 a tie in reported shift is irrelevant; enforce known shift.
                    actions = (actions // 2) * 2 + shift
                reward = (1 - cost[states][:, actions]) / 4
                values[:, wi, m] += np.sum(channel[:, m][:, states] * reward, axis=(1, 2))
    return values


def policies(values, train, test):
    mean_train = values[train].mean(axis=0)
    def choose(score, axis=None):
        # Numerical ties to 12 decimals follow prespecified text/tts/sound order.
        return np.round(score, 12).argmax(axis=axis)
    selected = choose(mean_train[:, :3], axis=1)
    fixed = int(choose(mean_train[:, :3].mean(axis=0)))
    held = values[test]
    actual = held[:, np.arange(len(WEIGHTS)), selected]
    delta = actual - held[:, :, fixed]
    pair_gain = delta.mean(axis=1)
    rng = np.random.default_rng(1691213)
    interval = np.quantile(rng.choice(pair_gain, (20000, len(test))).mean(axis=1), [.025, .975])
    return dict(selected=[MODES[i] for i in selected], fixed=MODES[fixed],
                held_by_weight=held.mean(axis=0).tolist(), held_selected=actual.mean(axis=0).tolist(),
                weights=WEIGHTS.tolist(), gain_by_group=pair_gain.tolist(),
                gain_by_weight=delta.mean(axis=0).tolist(), gain=float(pair_gain.mean()),
                ci=interval.tolist(), positive=int((pair_gain > 1e-12).sum()),
                positive_gate=bool(pair_gain.mean() >= .01 and (pair_gain > 1e-12).sum() >= 5))


def main():
    ranks = sorted(range(11), key=lambda i:hashlib.sha256(f"v169/{i}".encode()).hexdigest())
    train, test = ranks[:5], ranks[5:]
    # Probe the exact score including action fitting against uninformative and noiseless channels.
    easy = np.broadcast_to(np.eye(4), (11, 4, 4, 4))
    chance = np.ones_like(easy) / 4
    assert np.allclose(utilities(easy, train), 1)
    assert np.allclose(utilities(chance, train), .5)
    assert np.allclose(utilities(chance, train, known_shift=True),
                       (1 - WEIGHTS/2)[None, :, None])
    results = {}
    provenance = {}
    for version, filename in (("v121", "block_{:03}.json"), ("v126", "omni_block_{:03}.json")):
        channel, greedy, source, files = read(version, filename)
        # Silence sees query shift; swapping event cannot alter its channel row.
        assert np.allclose(channel[:, 3, :2], channel[:, 3, 2:])
        leakage = {}
        fields = dict(id=lambda t:t["id"], source=lambda t:t["source"], category=lambda t:t["category"],
                      text_sha=lambda t:t["text_sha256"], sound_sha=lambda t:t["sha"]["sound"],
                      tts_sha=lambda t:t["sha"]["tts"])
        for field, f in fields.items():
            a = {f(t) for p in train for t in source[p]}
            b = {f(t) for p in test for t in source[p]}
            assert not a.intersection(b)
            leakage[field] = [len(a), len(b)]
        current = {}
        for key, matrix, known, identity in (
                ("blind", channel, False, False), ("shift_known", channel, True, False),
                ("identity", channel, False, True), ("greedy_blind", greedy, False, False)):
            values = utilities(matrix, train, known, identity)
            run = policies(values, train, test)
            current[key] = run
        null = np.repeat(channel[:, :1],4,axis=1)
        assert abs(policies(utilities(null,train),train,test)["gain"]) < 1e-12
        assert abs(current["shift_known"]["gain"]) < 1e-12
        results[version] = current
        provenance[version] = dict(files=files, train_test_counts=leakage,
                                   runtimes={p.name:digest(p) for p in sorted(next(HERE.parent.glob(version+"_*")).glob("runtime*.json"))})
    write("results.json", dict(train=train,test=test,models=results))
    write("provenance.json", dict(sources=provenance, python=platform.python_version(),
                                  numpy=np.__version__, seed=1691213, program=digest(Path(__file__))))
    for version, modes in results.items():
        for label, r in modes.items():
            print(version,label,r["selected"],r["fixed"],r["gain"],r["ci"],r["positive"])


if __name__ == "__main__":
    main()
