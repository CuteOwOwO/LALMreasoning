"""Frozen Qwen behavior under an invertible, question-blind coordinate change."""
import importlib.util
import json
import os
import re
import socket
import subprocess
import time

import librosa
import numpy as np
import torch
import transformers
from transformers import AutoProcessor, Qwen2AudioForConditionalGeneration

from pathlib import Path
import sys
V17 = next(Path(__file__).resolve().parent.parent.glob("v017_*"))
sys.path.insert(0, str(V17))
from geometry import MODES, SEED, V6, read_rows, sha

HERE = Path(__file__).resolve().parent
CONDITIONS = ("identity", "negate", "random_sign")

V7 = HERE.parent / "v007_20261209_trimodal_reasoning"
V12 = HERE.parent / "v012_20261209_modality_neutral_questions"
spec = importlib.util.spec_from_file_location("v7", V7 / "run.py")
v7 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(v7)
assert sha(V7 / "run.py") == "b4fa14e7eb91ca00f307c9a6abce38f041905c20e1572be89fcae3f998da6f06"


def dump(path, obj):
    path.write_text(json.dumps(obj, indent=2) + "\n")


def main():
    assert not (HERE / "behavior.jsonl").exists()
    negative = np.flatnonzero(np.random.default_rng(SEED).choice([-1,1], 4096) == -1).tolist()
    masks = {"negate": list(range(4096)), "random_sign": negative}
    dump(HERE / "masks.json", masks)
    recognition = {r["sample_id"]: r["recognition"] for r in read_rows(V7 / "predictions.jsonl")}
    old = {r["case_id"]: r for r in read_rows(V12 / "predictions.jsonl")}
    questions = {r["case_id"]: r for r in read_rows(V12 / "manifest.jsonl")}
    rows = read_rows(V6 / "manifest.jsonl")
    free, total = torch.cuda.mem_get_info()
    assert free > 19.2 * 1024**3
    torch.cuda.set_per_process_memory_fraction(18.5 * 1024**3 / total)
    torch.manual_seed(SEED)
    start = time.monotonic()
    meta = dict(host=socket.gethostname(), physical_device=os.environ["CUDA_VISIBLE_DEVICES"],
                resources=subprocess.check_output(["nvidia-smi"], text=True), torch=torch.__version__,
                numpy=np.__version__, transformers=transformers.__version__, model=str(v7.MODEL),
                seed=SEED, loader="bf16 SDPA offline", decoding="greedy 64, matched triplets per batch",
                hashes={str(p): sha(p) for p in [HERE/"run.py", HERE/"protocol.md", HERE/"masks.json", V17/"geometry.py",
                        V6/"manifest.jsonl", V7/"run.py", V7/"predictions.jsonl", V12/"manifest.jsonl",
                        V12/"predictions.jsonl", v7.MODEL/"config.json"]})
    dump(HERE / "runtime.json", meta)
    proc = AutoProcessor.from_pretrained(v7.MODEL, local_files_only=True)
    model = Qwen2AudioForConditionalGeneration.from_pretrained(
        v7.MODEL, dtype=torch.bfloat16, attn_implementation="sdpa", local_files_only=True).to("cuda:0").eval()
    model.requires_grad_(False)
    model.generation_config.do_sample = False
    for name in ("temperature", "top_p", "top_k"):
        setattr(model.generation_config, name, None)
    model.generation_config.pad_token_id = proc.tokenizer.pad_token_id
    core = model.language_model.model
    waves = {}
    id_question = "Which animal is represented by the input? " + " ".join(
        f"({chr(97+i)}) {c}" for i, c in enumerate(v7.CLASSES))
    rec_counts = {}
    with (HERE / "behavior.jsonl").open("x", buffering=1) as log:
        def evaluate(row, q, task, case, previous, alphabet):
            source = row["modality"]
            payload = [{"type": "audio", "audio_url": "input.wav"},
                       {"type": "text", "text": "\n" + v7.ANCHOR + " " + v7.PREAMBLE + q + v7.FORMAT}]
            raw = proc.apply_chat_template([{"role":"user", "content":payload}],
                                           add_generation_prompt=True, tokenize=False)
            raw = re.sub(r"\A<\|im_start\|>system\n.*?<\|im_end\|>\n", "", raw, count=1, flags=re.S)
            path = row["waveform_path"]
            if path not in waves:
                expected = row["source_sha256"] if source == "sound" else row["tts_sha256"]
                assert sha(path) == expected
                waves[path] = librosa.load(path, sr=proc.feature_extractor.sampling_rate)[0]
            inputs = proc(text=raw, audio=[waves[path]], sampling_rate=proc.feature_extractor.sampling_rate,
                          return_tensors="pt", padding=True).to("cuda:0")
            batch = {key: value.repeat_interleave(3, dim=0) for key, value in inputs.items()}
            positions = torch.where(inputs.input_ids[0] == model.config.audio_token_index)[0]
            assert len(positions)
            calls = []
            def intervene(module, args, kwargs):
                h = kwargs.get("inputs_embeds")
                if h is None or h.shape[1] != inputs.input_ids.shape[1]:
                    return None
                assert h.dtype == torch.bfloat16 and h.shape[0] == 3
                # The three batched rows contain identical inputs before the intervention.
                assert torch.equal(h[0], h[1]) and torch.equal(h[0], h[2])
                changed = h.clone()
                ratios = [0.]
                for b, key in enumerate(CONDITIONS[1:], start=1):
                    dims = torch.tensor(masks[key], device=h.device)
                    index = (b, positions[:, None], dims[None, :])
                    changed[index] = -h[index]
                    restored = changed[b].clone()
                    restored[positions[:, None], dims[None, :]] *= -1
                    assert torch.equal(restored.view(torch.int16), h[b].view(torch.int16))
                    ratios.append(float(2 * h[index].float().norm() / h[b, positions].float().norm()))
                kwargs["inputs_embeds"] = changed
                calls.append(ratios)
                return args, kwargs
            hook = core.register_forward_pre_hook(intervene, with_kwargs=True)
            try:
                with torch.inference_mode():
                    result = model.generate(**batch, max_new_tokens=64, do_sample=False, use_cache=True)
            finally:
                hook.remove()
            assert len(calls) == 1
            hits = []
            for b, cond in enumerate(CONDITIONS):
                ids = result[b, inputs.input_ids.shape[1]:].tolist()
                eos = model.generation_config.eos_token_id
                stops = {eos} if isinstance(eos, int) else set(eos)
                first = next((i for i, token in enumerate(ids) if token in stops), len(ids))
                ids = ids[:first+1]
                response = proc.tokenizer.decode(ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)
                pred = v7.parse_answer(response, alphabet)
                hit = pred == previous["gold"]
                hits.append(int(hit))
                record = dict(case=case, sample_id=row["sample_id"], pair=row["pair_id"], source=source,
                              concept=row["concept"], split=row["split"], task=task, condition=cond,
                              gold=previous["gold"], pred=pred, correct=hit, response=response, ids=ids,
                              positions=len(positions), relative_change=calls[0][b],
                              baseline_response_equal=response==previous["response"] if b==0 else None,
                              baseline_score_equal=hit==previous["correct"] if b==0 else None)
                log.write(json.dumps(record)+"\n")
            return np.array(hits)
        for split in ("test",):
            for source in MODES:
                counts = np.zeros(3, dtype=int)
                for row in rows:
                    if row["modality"] != source or row["split"] != split:
                        continue
                    key = row["sample_id"]
                    counts += evaluate(row, id_question, "recognition", key, recognition[key], "abcdefghi")
                    if split == "test":
                        for rotation in range(4):
                            case = f"{key}_rot{rotation}"
                            evaluate(row, questions[case]["question"], "qa", case, old[case], "abcd")
                rec_counts[split, source] = dict(counts=counts.tolist(), passed=bool(counts[1] >= counts[0]-2))
                print(split, source, rec_counts[split, source], flush=True)
    meta.update(status="completed", seconds=time.monotonic()-start, peak_bytes=torch.cuda.max_memory_allocated(),
                recognition={f"{s}_{m}":v for (s,m),v in rec_counts.items()},
                behavior_sha256=sha(HERE/"behavior.jsonl"))
    dump(HERE/"runtime.json", meta)


if __name__ == "__main__":
    main()
