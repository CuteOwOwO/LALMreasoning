"""Reuse real Qwen audio projection; batch queries sharing the unconditioned prefix."""
import hashlib
import json
import os
import platform
import socket
import subprocess
from pathlib import Path

import librosa
import torch
import transformers
from transformers import AutoProcessor, Qwen2AudioForConditionalGeneration

HERE = Path(__file__).resolve().parent
V6 = next(HERE.parent.glob("v006_*"))
MODEL = json.loads((V6/"config.json").read_text())["model"]
TURN = "<|im_end|>\n<|im_start|>assistant\n"
SEED = 20261210


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


class PrefixCaptured(Exception):
    pass


class Runner:
    def __init__(self, paths):
        gpu = subprocess.check_output(["nvidia-smi"],text=True)
        free, total = torch.cuda.mem_get_info()
        assert free > 19.2*1024**3
        torch.cuda.set_per_process_memory_fraction(19*1024**3/total)
        torch.manual_seed(SEED)
        self.meta = dict(model=MODEL,seed=SEED,torch=torch.__version__,transformers=transformers.__version__,
                         python=platform.python_version(),gpu=os.environ["CUDA_VISIBLE_DEVICES"],host=socket.gethostname(),
                         snapshot=gpu,hashes={str(p):sha(p) for p in paths+[Path(__file__),V6/"manifest.jsonl"]})
        self.proc = AutoProcessor.from_pretrained(MODEL,local_files_only=True)
        self.model = Qwen2AudioForConditionalGeneration.from_pretrained(
            MODEL,dtype=torch.bfloat16,attn_implementation="sdpa",local_files_only=True).to("cuda").eval()
        self.lm = self.model.language_model
        self.emb = self.lm.get_input_embeddings()

    def ids(self, text):
        return self.proc.tokenizer(text,add_special_tokens=False).input_ids

    def prepare(self, queries):
        prepared=[]
        for q in queries:
            suffix=q["prompt"]+TURN+q["stem"]
            tokens=self.ids(suffix)
            candidate=[]
            for label in q["labels"]:
                full=self.ids(suffix+" "+label)
                assert full[:-1]==tokens and len(full)==len(tokens)+1, (suffix,label)
                candidate.append(full[-1])
            prepared.append((q,suffix,tokens,candidate))
        return prepared

    def prefix(self, row):
        sound = row["modality"]!="text"
        prefix = "<|im_start|>user\n" + ("<|audio_bos|><|AUDIO|><|audio_eos|>" if sound else row["text"]) + "\nInput complete."
        args, digest = {}, None
        if sound:
            path=row["waveform_path"]
            digest=sha(path)
            assert digest==row["source_sha256" if row["modality"]=="sound" else "tts_sha256"]
            args=dict(audio=[librosa.load(path,sr=16000)[0]],sampling_rate=16000)
        inp = self.proc(text=prefix,return_tensors="pt",**args).to("cuda")
        if not sound:
            return prefix,self.emb(inp["input_ids"])[0],digest
        captured=[]
        def take(module, args, kwargs):
            captured.append(kwargs["inputs_embeds"])
            raise PrefixCaptured
        hook=self.lm.register_forward_pre_hook(take,with_kwargs=True)
        try:
            self.model(**inp)
        except PrefixCaptured:
            pass
        finally:
            hook.remove()
        assert len(captured)==1
        return prefix,captured[0][0],digest

    def score(self, row, prepared, batch=8):
        prefix, embedded, digest=self.prefix(row)
        results={}
        for start in range(0,len(prepared),batch):
            chunk=prepared[start:start+batch]
            seqs=[]
            prefix_tokens=self.ids(prefix)
            for q,suffix,tokens,candidates in chunk:
                assert self.ids(prefix+suffix)==prefix_tokens+tokens
                seqs.append(torch.cat([embedded,self.emb(torch.tensor(tokens,device="cuda"))]))
            lengths=torch.tensor([s.shape[0] for s in seqs],device="cuda")
            padded=torch.nn.utils.rnn.pad_sequence(seqs,batch_first=True)
            mask=torch.arange(padded.shape[1],device="cuda")[None,:]<lengths[:,None]
            hidden=self.lm.model(inputs_embeds=padded,attention_mask=mask,use_cache=False).last_hidden_state
            logits=self.lm.lm_head(hidden[torch.arange(len(chunk),device="cuda"),lengths-1]).float()
            for li,(q,_,_,candidates) in enumerate(chunk):
                vals=logits[li,candidates]
                results[q["id"]]=dict(logits=vals.tolist(),selected=vals.softmax(0).tolist(),
                                      full=(vals-logits[li].logsumexp(0)).exp().tolist())
        return dict(id=row["sample_id"],modality=row["modality"],text=row["text"] if row["modality"]=="text" else None,
                    concept=row["concept"],wave_sha=digest,prefix_tokens=len(embedded),answers=results)


def save(path, obj):
    temp=path.with_suffix(".tmp")
    temp.write_text(json.dumps(obj,indent=2)+"\n")
    temp.replace(path)
