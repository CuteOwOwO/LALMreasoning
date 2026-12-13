import itertools
import json
import platform
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F
import transformers

from stimuli import ROOT, SEED, SIZE, path_sha, samples, write

V84 = next(ROOT.parent.glob("v084_*"))
sys.path.insert(0, str(V84))
from run import AUDIO, MODEL, START, SUFFIX, REVISION, Runner, ensure_gpu_idle
from engine import Captured

TASKS = ("pitch", "rate")
GROUPS = ("same_pitch", "same_rate", "same_neutral", "mute_pitch", "mute_rate",
          "labeled_pitch", "labeled_rate")
TRAIN = dict(pitch="Which recording has the higher pitch?",
             rate="Which recording is spoken faster?", neutral="Which recording would you pick?")
TEST = dict(pitch="In which clip does the voice sound higher in pitch?",
            rate="In which clip does the speaker say the word more quickly?")
PAIRS = (("pitch", "single", "hl", "ll"), ("rate", "single", "lh", "ll"),
         ("pitch", "conflict", "hl", "lh"), ("rate", "conflict", "lh", "hl"))
WIDTH, STEPS, LR = 4, 128, 3e-4


class LoRA(torch.nn.Module):
    def __init__(self, base):
        super().__init__()
        self.base = base
        self.down = torch.nn.Parameter(torch.empty(8, base.in_features, device="cuda"))
        self.up = torch.nn.Parameter(torch.zeros(base.out_features, 8, device="cuda"))
        torch.nn.init.kaiming_uniform_(self.down, a=5**.5)

    def forward(self, x):
        residual = F.linear(F.linear(x, self.down.to(x.dtype)), self.up.to(x.dtype))
        return self.base(x) + residual


def load_waves(row):
    waves = {}
    for name, clip in row["clips"].items():
        path = ROOT/clip["file"]
        assert path_sha(path) == clip["sha"]
        waves[name] = samples(path.read_bytes()).astype(np.float32)
        assert len(waves[name]) == SIZE
    return waves


def prompt(question, mapping):
    labels = ("first", "second")[::(-1 if mapping else 1)]
    return (f"{START}First recording: {AUDIO}\nSecond recording: {AUDIO}\n{question}\n"
            f"A: {labels[0]} recording. B: {labels[1]} recording. Answer with A or B.\n{SUFFIX}")


class Study:
    def __init__(self):
        self.runner = Runner()
        self.net = self.runner.net.requires_grad_(False)
        self.reader = self.net.model
        self.weight = self.net.lm_head.weight.float()
        self.ids = self.labels()
        self.adapter = []
        self.checks = {}

    def labels(self):
        tokenizer = self.runner.proc.tokenizer
        ends = tokenizer.encode(SUFFIX, add_special_tokens=False)
        ids = []
        for s in ("A", "B"):
            full = tokenizer.encode(SUFFIX+s, add_special_tokens=False)
            assert full[:-1] == ends and tokenizer.decode(full[-1:]) == s
            ids.append(full[-1])
        return ids

    @torch.no_grad()
    def cache(self, wave_a, wave_b, question, mapping, audit=False):
        inp = self.runner.proc(text=prompt(question, mapping), audio=[wave_a, wave_b],
                               sampling_rate=16000, return_tensors="pt").to("cuda")
        token = self.net.config.audio_token_index
        audio_mask = inp.input_ids[0] == token
        spans = (audio_mask & ~torch.roll(audio_mask, 1)).sum()
        assert spans.item() == 2
        result = {}

        def capture(module, args, kw):
            result["input"] = (kw["inputs_embeds"][0].clone(), kw["position_ids"][:, 0].clone())
            if not audit:
                raise Captured

        handle = self.reader.register_forward_pre_hook(capture, with_kwargs=True)
        try:
            native = self.net(**inp, use_cache=False).logits[0, -1, self.ids].float()
        except Captured:
            pass
        finally:
            handle.remove()
        emb, pos = result["input"]
        if audit:
            assert np.array_equal(wave_a, wave_b)
            a, b = emb[audio_mask].chunk(2)
            diff = (a.float()-b.float()).abs().max().item()
            score = self.logits([result["input"]])[0]
            self.checks["native_bf16"] = native.tolist()
            self.checks["cached_fp32"] = score.tolist()
            self.checks["identical_features_max_diff"] = float(
                (inp.input_features[0]-inp.input_features[1]).abs().max())
            assert self.checks["identical_features_max_diff"] == 0
            self.checks["identical_embeddings_max_diff"] = diff
            self.checks["identical_embeddings_rms_diff"] = (a.float()-b.float()).square().mean().sqrt().item()
            self.checks["audio_position_ids_equal"] = bool(torch.equal(*pos[:, audio_mask].chunk(2, dim=1)))
            expected = self.net.lm_head(self.hidden([result["input"]]))[0, self.ids].float()
            assert (expected-native).abs().max().item() <= .26, (expected, native)
            self.checks["native_parity_max_diff"] = (expected-native).abs().max().item()
        if wave_a is wave_b:
            a, b = audio_mask.nonzero().flatten().chunk(2)
            emb[b] = emb[a]
            assert torch.equal(emb[a], emb[b])
            if audit:
                self.checks["duplicated_embeddings_max_diff"] = 0.
                self.checks["exact_duplicate_fp32"] = self.logits([(emb, pos)])[0].tolist()
        return emb.cpu(), pos.cpu()

    def hidden(self, items):
        embs, pos = zip(*items)
        lengths = torch.tensor([len(x) for x in embs], device="cuda")
        embs = torch.nn.utils.rnn.pad_sequence(embs, batch_first=True).to("cuda")
        pos = torch.nn.utils.rnn.pad_sequence([x.T for x in pos], batch_first=True).permute(2, 0, 1).contiguous().to("cuda")
        mask = torch.arange(embs.shape[1], device="cuda")[None] < lengths[:, None]
        hs = self.reader(inputs_embeds=embs, attention_mask=mask, position_ids=pos,
                         use_cache=False).last_hidden_state
        return hs[torch.arange(len(items), device="cuda"), lengths-1]

    def logits(self, items, full=False):
        return F.linear(self.hidden(items).float(), self.weight if full else self.weight[self.ids])

    def attach(self):
        torch.manual_seed(SEED)
        self.adapter = []
        for layer in self.reader.layers[-8:]:
            for name in ("q_proj", "v_proj"):
                attn = layer.self_attn
                lora = LoRA(getattr(attn, name))
                setattr(attn, name, lora)
                self.adapter.extend([lora.down, lora.up])
        self.initial = [p.detach().clone() for p in self.adapter]

    def train_group(self, group, training, direction, schedule):
        with torch.no_grad():
            for p, initial in zip(self.adapter, self.initial):
                p.copy_(initial)
        opt = torch.optim.AdamW(self.adapter, lr=LR, weight_decay=0)
        trace = []
        mode = group.split("_", 1)[0]
        for step, indices in enumerate(schedule):
            items = [training[i] for i in indices]
            logits = self.logits([item[0] for item in items])
            if mode == "labeled":
                loss = F.cross_entropy(logits, torch.tensor([item[1] for item in items], device="cuda"))
            else:
                loss = -F.log_softmax(logits, dim=-1).mean()
            assert torch.isfinite(loss)
            diagnostic = {}
            if step == 0 and group.startswith("same_") and group != "same_neutral":
                train_grad = torch.autograd.grad(loss, self.adapter, retain_graph=True)
                dir_k, dir_gold = direction
                dir_loss = F.cross_entropy(self.logits([dir_k]), torch.tensor([dir_gold], device="cuda"))
                rank_grad = torch.autograd.grad(dir_loss, self.adapter)
                dot = sum((a*b).sum() for a, b in zip(train_grad, rank_grad))
                diagnostic["sgd_gradient_inner_product"] = float(dot)
                diagnostic["initial_direction_loss"] = float(dir_loss.detach())
            opt.zero_grad(set_to_none=True)
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(self.adapter, 1.)
            assert torch.isfinite(norm)
            opt.step()
            if step == 0 and diagnostic:
                with torch.no_grad():
                    diagnostic["post_first_adam_direction_loss"] = float(
                        F.cross_entropy(self.logits([dir_k]), torch.tensor([dir_gold], device="cuda")))
            trace.append(dict(loss=float(loss.detach()), grad_norm=float(norm),
                              logit_d=(logits[:, 0]-logits[:, 1]).detach().tolist(), **diagnostic))
        return trace

    @torch.no_grad()
    def evaluate(self, jobs):
        rows = []
        for start in range(0, len(jobs), 8):
            batch = jobs[start:start+8]
            logits = self.logits([entry for _, entry in batch], full=True)
            for (meta, _), cand, top in zip(batch, logits[:, self.ids].tolist(), logits.argmax(1).tolist()):
                rows.append(dict(meta, cand=cand, top=top))
        return rows


def verify_math():
    d = torch.tensor([-2., 0., 2.], requires_grad=True)
    logits = torch.stack((d, torch.zeros_like(d)), dim=-1)
    loss = -F.log_softmax(logits, dim=-1).mean(dim=-1).sum()
    torch.testing.assert_close(torch.autograd.grad(loss, d)[0], d.sigmoid()-.5)


def main():
    root = ROOT / "results"
    root.mkdir(exist_ok=True)
    shard = sys.argv[1]
    if shard == "a":
        groups = ("base", "same_pitch", "same_rate", "same_neutral")
    else:
        assert shard == "b"
        groups = ("mute_pitch", "mute_rate", "labeled_pitch", "labeled_rate")
    assert not any((root/f"{group}.json").exists() for group in groups)
    manifest = ROOT/"manifest.json"
    rows = json.loads(manifest.read_text())["data"]
    resource = ensure_gpu_idle()
    older = json.loads((next(ROOT.parent.glob("v180_*"))/"runtime.json").read_text())
    weights = {p.name: path_sha(p) for p in MODEL.glob("*.safetensors")}
    assert weights == older["weights"] and REVISION == older["revision"]
    verify_math()
    torch.manual_seed(SEED)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    model = Study()
    train = [row for row in rows if row["split"] == "train"]
    test = [row for row in rows if row["split"] == "test"]
    assert len(train) == len(test) == 64 and len({r["speaker"] for r in rows}) == 128
    audit_wave = load_waves(train[0])["original"]
    model.cache(audit_wave, audit_wave, TRAIN["pitch"], 0, audit=True)
    write(root/f"runtime_{shard}.json", dict(revision=REVISION, weights=weights, resource=resource,
          host=platform.node(), python=platform.python_version(), torch=torch.__version__,
          transformers=transformers.__version__, seed=SEED, ids=model.ids, audit=model.checks,
          manifest=path_sha(manifest), scripts={p.name: path_sha(p) for p in (ROOT/"run.py", ROOT/"stimuli.py")},
          steps=STEPS, batch=WIDTH, lr=LR))
    print("Loaded and checked", model.checks, flush=True)
    eval_jobs = []
    for row in test:
        waves = load_waves(row)
        for task, kind, higher, lower in PAIRS:
            for order, mapping in itertools.product(range(2), repeat=2):
                a, b = (higher, lower)[::(-1 if order else 1)]
                data = model.cache(waves[a], waves[b], TEST[task], mapping)
                eval_jobs.append((dict(id=row["id"], task=task, kind=kind, gold=order^mapping,
                                       order=order, mapping=mapping), data))
    print("Cached evaluation", len(eval_jobs), flush=True)
    if "base" in groups:
        write(root/"base.json", dict(rows=model.evaluate(eval_jobs)))
        print("Completed base", flush=True)
    model.attach()
    rng = np.random.default_rng(SEED)
    mapping_by_id = rng.permutation(np.tile([0, 1], 32))
    order_by_id = rng.permutation(np.tile([0, 1], 32))
    base_schedule = np.concatenate([rng.permutation(len(train)) for _ in range(8)]).reshape(STEPS, WIDTH)
    for group in groups:
        if group == "base":
            continue
        start = time.monotonic()
        mode, task = group.split("_", 1)
        entries = []
        for i, row in enumerate(train):
            waves = load_waves(row)
            mapping, order = int(mapping_by_id[i]), int(order_by_id[i])
            gold = -1
            if mode == "labeled":
                high, low = ("hl", "ll") if task == "pitch" else ("lh", "ll")
                left, right = [waves[high], waves[low]][::(-1 if order else 1)]
                gold = mapping ^ order
            elif mode == "same":
                left = right = waves["original"]
            else:
                left = right = np.zeros(SIZE, np.float32)
            entries.append((model.cache(left, right, TRAIN[task], mapping), gold))
        diagnostic = None
        if mode == "same" and task in TASKS:
            high, low = ("hl", "ll") if task == "pitch" else ("lh", "ll")
            waves = load_waves(train[0])
            diagnostic = (model.cache(waves[high], waves[low], TRAIN[task], 0), 0)
        trace = model.train_group(group, entries, diagnostic, base_schedule)
        elapsed = time.monotonic()-start
        write(root/f"{group}.json", dict(trace=trace, rows=model.evaluate(eval_jobs), train_wall_seconds=elapsed))
        print("Completed", group, round(elapsed, 1), "seconds before eval", flush=True)


if __name__ == "__main__":
    main()
