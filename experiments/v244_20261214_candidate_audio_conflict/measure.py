"""Route independent audio evidence to the two written candidate spans."""
import argparse
import importlib.util
import itertools
import json
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent


def load(version, name):
    source = next(ROOT.parent.glob(version + "_*")) / "measure.py"
    spec = importlib.util.spec_from_file_location(name, source)
    result = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


base = load("v238", "factorial")
older = load("v235", "lexical_qm")
routes, p = older.routes, base.p


class CandidateRoutes(routes.Routes):
    def attention(self, module, q, k, v, mask, *args, **kwargs):
        output, extra = super().attention(module, q, k, v, mask, *args, **kwargs)
        layer = self.index.get(module)
        if self.mode != "route" or layer not in self.window:
            return output, extra
        for (world, strength), span in self.assignments:
            if not strength:
                continue
            donor = [routes.transplant(cur, self.audio, raw)
                     for cur, raw in zip((k, v), self.banks[world][layer], strict=True)]
            other, _ = self.sdpa(module, q, *donor, mask, *args, **kwargs)
            original = output.index_select(1, span)
            update = other.index_select(1, span)
            output.index_copy_(1, span, torch.lerp(original, update, strength))
        return output, extra

    def mix(self, item, limbs, settings):
        self.assignments = list(zip(settings, limbs, strict=True))
        return self.run([item], "route", self.banks["Z"])


def positions(tokenizer, item, row):
    last = int(item["mask"].nonzero()[-1])
    tokens = item["ids"][last+1:].tolist()
    def decode(value):
        return tokenizer.decode(value, skip_special_tokens=False)
    text = decode(tokens)
    question = text.index("Which phrase is spoken:")
    endpoints = [len(decode(tokens[:i])) for i in range(len(tokens)+1)]
    phrases = row["options"][::-1] if row["candidate_order"] else row["options"]
    spans = []
    for phrase in phrases:
        start = text.index('"' + phrase + '"', question) + 1
        end = start + len(phrase)
        ix = [last+1+i for i, (a, b) in enumerate(zip(endpoints, endpoints[1:]))
              if a < b and 2 * max(0, min(b, end) - max(a, start)) >= b-a]
        assert ix
        spans.append(torch.tensor(ix, device="cuda"))
    assert not torch.isin(spans[0], spans[1]).any()
    return spans


def convert(net, proc, row, audio):
    bundle = base.make_inputs(proc, "voxtral", [row], [audio], "audio")
    return base.shared.convert(net, bundle, "voxtral", "single", False)[0][0]


def settings_for(grid, order):
    zero = ("Z", 0.)
    if not grid:
        nonzero = [(w, 1.) for w in ("X", "Y")]
        return [(zero, zero), *[(w, zero) for w in nonzero], *[(zero, w) for w in nonzero]], list(itertools.product(nonzero, repeat=2))
    x, y = ("Y", "X") if order else ("X", "Y")
    strengths = (.25, .5, .75, 1.)
    left, right = [(x, f) for f in strengths], [(y, f) for f in strengths]
    return [(zero, zero), *[(w, zero) for w in left], *[(zero, w) for w in right]], list(itertools.product(left, right))


@torch.inference_mode()
def run(args):
    gpu, weights, study, net, proc, revision = base.parent.init_model("voxtral")
    route = CandidateRoutes(study)
    route.mode = "capture"
    window, selector = base.parent.phase_one("voxtral")
    route.window = set(window)
    state, handle = older.capture_layer(route, window[-1])
    manifest = p.MATERIAL / "manifest.json"
    items = json.loads(manifest.read_text())["items"]
    dest = args.output
    dest.mkdir()
    metadata = dict(gpu=gpu, weights=weights, revision=revision, seed=2331214, phase=window,
                    selector=p.sha(selector), manifest=p.sha(manifest), code=p.sha(Path(__file__)),
                    plan=p.sha(dest.parent / "PLAN.md"), grid=args.grid,
                    torch=torch.__version__, transformers=p.transformers.__version__)
    (dest / "runtime.json").write_text(json.dumps(metadata, indent=2) + "\n")
    labels = proc.tokenizer
    layouts = ("q_first", "m_first", "repeat_rule") if args.grid else ("q_first", "m_first")
    with route.installed():
        for i in range(len(items)//2):
            ref = [items[j]["bank"]["0"]["wav"][0] for j in (2*i, 2*i+1, (2*i+2)%len(items))]
            audio = {world: p.MATERIAL / "audio" / rec["file"] for world, rec in zip("XYZ", ref, strict=True)}
            assert all(p.sha(path)==rec["sha"] for path, rec in zip(audio.values(), ref, strict=True))
            options = [items[j]["transcript"] for j in (2*i, 2*i+1)]
            cached = []
            solo_file = dest / f"{i:02}_solo.jsonl"
            with solo_file.open("x") as f:
                for order, mapping, layout in itertools.product((0, 1), (0, 1), layouts):
                    row = dict(source=i, options=options, candidate_order=order, mapping=mapping, layout=layout,
                               prompt_order="m_first" if layout == "repeat_rule" else layout)
                    condition = "repeat_rule" if layout == "repeat_rule" else "audio"
                    row["prompt"] = base.build_prompt(row, condition, "original")
                    groups = {world: convert(net, proc, row, path) for world, path in audio.items()}
                    anchor = groups["Z"]
                    assert all(all(torch.equal(state[key], anchor[key]) for key in ("ids", "pos", "mask", "active"))
                               for state in groups.values())
                    limbs = positions(labels, anchor, row)
                    clean = {world: route.run([item], "capture") for world, item in groups.items()}
                    route.banks = {world: values[2] for world, values in clean.items()}
                    single, joint = settings_for(args.grid, order)
                    scores = {}
                    norms = {}
                    def margin(out):
                        a, b = out[0][0].tolist()
                        return a - b
                    for setup in single:
                        out = route.mix(anchor, limbs, setup)
                        if setup == single[0]:
                            base.parent.base.compare(clean["Z"], out, 0.)
                            reference = state["h"].float()
                        norms[setup] = [float((state["h"].float() - reference).index_select(1, span).square().sum().sqrt())
                                        for span in limbs]
                        scores[setup] = margin(out)
                        f.write(json.dumps(dict(base.shared.v226.row_output(out, [row], labels)[0], settings=setup, activation_l2=norms[setup])) + "\n")
                    predictions = {setup: scores[setup[0], single[0][0]] + scores[single[0][0], setup[1]]
                                   - scores[single[0]] for setup in joint}
                    cached.append((row, anchor, limbs, route.banks, predictions, scores, norms))
            (dest / f"{i:02}_seal.json").write_text(json.dumps(dict(solo_sha=p.sha(solo_file),
                predictions=[dict(row=row, values=[dict(settings=s, predicted=v) for s,v in pred.items()])
                             for row, _, _, _, pred, _, _ in cached])) + "\n")
            with (dest / f"{i:02}_joint.jsonl").open("x") as f:
                for row, anchor, limbs, banks, predictions, single, norms in cached:
                    route.banks = banks
                    zero = ("Z", 0.)
                    baseline = single[zero, zero]
                    for setup, expected in predictions.items():
                        out = route.mix(anchor, limbs, setup)
                        a, b = single[setup[0], zero], single[zero, setup[1]]
                        if setup[0] == setup[1]:
                            combined = route.mix(anchor, [torch.cat(limbs), limbs[1]], (setup[0], zero))
                            base.parent.base.compare(out, combined, 0.)
                        result = base.shared.v226.row_output(out, [row], labels)[0]
                        f.write(json.dumps(dict(result, settings=setup, prediction=expected, first=a,
                                                second=b, baseline=baseline,
                                                activation_l2=[norms[setup[0], zero][0], norms[zero, setup[1]][1]])) + "\n")
            print(i+1, flush=True)
    handle.remove()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--grid", action="store_true")
    run(ap.parse_args())
