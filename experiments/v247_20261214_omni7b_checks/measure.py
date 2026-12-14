"""Run independent pitch and lexical baselines on the official Omni-7B Thinker."""
import argparse
import importlib.util
import json
from pathlib import Path
import shutil

from safetensors import safe_open
from safetensors.torch import save_file
import torch
from transformers import Qwen2_5OmniConfig, Qwen2_5OmniThinkerForConditionalGeneration
from transformers import Qwen2_5OmniProcessor

ROOT = Path(__file__).resolve().parent
REVISION = "ae9e1690543ffd5c0221dc27f79834d0294cba00"
RAW = Path("/mnt/local/i_Angus/lalm_reasoning/omni7b_ae9e1690")
THINKER = RAW.with_name(RAW.name + "_thinker")
source = next(ROOT.parent.glob("v238_*")) / "measure.py"
spec = importlib.util.spec_from_file_location("factorial", source)
base = importlib.util.module_from_spec(spec)
spec.loader.exec_module(base)
p = base.p


def subset():
    published = json.loads((RAW / "model.safetensors.index.json").read_text())["weight_map"]
    index = {k.removeprefix("thinker."): v for k, v in published.items() if k.startswith("thinker.")}
    assert len(index) == 1346
    THINKER.mkdir()
    config = Qwen2_5OmniConfig.from_pretrained(RAW, local_files_only=True).thinker_config
    config.save_pretrained(THINKER)
    known = {}
    for shard in sorted(set(index.values())):
        original = RAW / shard
        assert not original.is_symlink()
        known[shard] = p.sha(original)
        with safe_open(original, framework="pt") as f:
            weights = {k: f.get_tensor("thinker." + k) for k, v in index.items() if v == shard}
            save_file(weights, THINKER / shard, metadata={"format":"pt"})
    (THINKER / "model.safetensors.index.json").write_text(json.dumps(dict(metadata={}, weight_map=index)))
    (THINKER / "source.json").write_text(json.dumps(dict(revision=REVISION, original_shards=known))+"\n")
    for name in ("generation_config.json",):
        if (RAW / name).exists():
            shutil.copyfile(RAW / name, THINKER / name)


@torch.inference_mode()
def run(task):
    gpu = p.gpu_preflight()
    info = json.loads((THINKER / "source.json").read_text())
    assert info["revision"] == REVISION
    torch.manual_seed(2471214)
    torch.backends.cuda.matmul.allow_tf32 = False
    proc = Qwen2_5OmniProcessor.from_pretrained(RAW, local_files_only=True)
    proc.tokenizer.padding_side = "left"
    net, load = Qwen2_5OmniThinkerForConditionalGeneration.from_pretrained(
        THINKER, dtype=torch.bfloat16, attn_implementation="sdpa",
        local_files_only=True, output_loading_info=True)
    assert not any(load[k] for k in ("missing_keys","unexpected_keys","mismatched_keys","error_msgs")), load
    net = net.to("cuda").eval()
    manifest = p.MATERIAL / "manifest.json"
    material = json.loads(manifest.read_text())["items"]
    dest = ROOT / task
    dest.mkdir()
    (dest / "runtime.json").write_text(json.dumps(dict(gpu=gpu, seed=2471214, revision=REVISION, source=info,
        thinker={file.name:p.sha(file) for file in THINKER.glob("*.safetensors")},
        torch=torch.__version__, transformers=p.transformers.__version__, data=p.sha(manifest), code=p.sha(Path(__file__)),
        plan=p.sha(ROOT / "PLAN.md")), indent=2)+"\n")
    support = base.parent.support
    with (dest / ("audio.jsonl" if task == "lexical" else "predictions.jsonl")).open("x", buffering=1) as f:
        if task == "lexical":
            for i, (rows, paths) in enumerate(base.factorial(p.MATERIAL, "audio", "original")):
                for row in base.read_batch(net, proc, "omni", rows, paths, "audio"):
                    f.write(json.dumps(row)+"\n")
                if i % 16 == 15:
                    print(task, i+1, flush=True)
        else:
            labels = [proc.tokenizer.encode(k, add_special_tokens=False)[0] for k in "AB"]
            cases = list(p.cases(material, (-500, 500)))
            for pos in range(0, len(cases), 4):
                rows, paths = zip(*cases[pos:pos+4], strict=True)
                prompts = [f"{support.START}First recording: {p.AUDIO}\nSecond recording: {p.AUDIO}\n"
                           + p.text(row["mapping"]) + support.SUFFIX for row in rows]
                waves = [p.qwen_wave(path) for pair in paths for path in pair]
                bundle = proc(text=prompts,audio=waves,sampling_rate=16000,return_tensors="pt",padding=True).to("cuda")
                audio_mask = bundle.input_ids.eq(net.config.audio_token_index)
                assert ((audio_mask & ~audio_mask.roll(1, 1)).sum(1) == 2).all() and bundle.attention_mask[:,-1].all()
                logits = net(**bundle,use_cache=False).logits[:,-1].float().cpu()
                for row, scores, token in zip(rows, logits[:, labels].tolist(), logits.argmax(1).tolist(), strict=True):
                    f.write(json.dumps(dict(row, logits=scores, top=proc.tokenizer.decode([token]).strip()))+"\n")
                if pos % 32 == 0:
                    print(task, pos+4, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("task", choices=("subset","pitch","lexical"))
    command = parser.parse_args().task
    subset() if command == "subset" else run(command)
