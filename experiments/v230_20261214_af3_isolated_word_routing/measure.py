"""Encode each AF3 audio item in isolation, then batch the aligned decoder states."""
import importlib.util
from pathlib import Path

import torch

ROOT=Path(__file__).resolve().parent
path=next(ROOT.parent.glob("v227_*"))/"measure.py"
spec=importlib.util.spec_from_file_location("portable_route",path)
p=importlib.util.module_from_spec(spec)
spec.loader.exec_module(p)
original_input=p.task_input
original_convert=p.convert
original_batch=p.run_batch
support=p.support
audit_recorded=False


class SingleBundles:
    def __init__(self, bundles):
        self.bundles=bundles

    def get(self, name, default):
        assert name=="attention_mask"
        return torch.stack([x[name] for x in self.bundles])


def isolated_input(proc, model, task, batch):
    return SingleBundles([original_input(proc,model,task,[case]) for case in batch])


def isolated_convert(net, container, model, task, capture_native):
    cases,natives=[],[]
    for bundle in container.bundles:
        rows, logits=original_convert(net,bundle,model,task,capture_native)
        assert len(rows)==1
        cases.extend(rows)
        if logits is not None:
            natives.append(logits)
    return cases,torch.cat(natives) if natives else None


def record_audit(net,proc,batch):
    batch_item=original_input(proc,"audio_flamingo3","single",batch).to("cuda")
    masks=batch_item["input_ids"].eq(net.config.audio_token_id)
    encoded=net.get_audio_features(batch_item["input_features"],
                                   batch_item["input_features_mask"],return_dict=True)
    slots=masks.sum(1)
    lengths=(batch_item["input_features_mask"].sum(-1)-2)//2+1
    projected=torch.minimum(lengths,torch.full_like(lengths,encoded.last_hidden_state.shape[1]))
    assert int(projected.sum())==len(encoded.pooler_output)
    batched=net(**batch_item,use_cache=False,logits_to_keep=1).logits[:, -1].float()
    for item in batch:
        single=original_input(proc,"audio_flamingo3","single",[item]).to("cuda")
        assert single["input_ids"].shape[0]==1
    singles=torch.cat([net(**original_input(proc,"audio_flamingo3","single",[case]).to("cuda"),
                       use_cache=False,logits_to_keep=1).logits[:,-1].float() for case in batch])
    label,_=p.p.label_ids(proc.tokenizer,"audio_flamingo3")
    ids=[label[k][0] for k in ("A","B")]
    support.write(ROOT/"alignment_audit.json",dict(source=[m for m,_ in batch],slots=slots.tolist(),
        projected=projected.tolist(),bad_batch=batched[:,ids].cpu().tolist(),
        isolated=singles[:,ids].cpu().tolist(),max_difference=float((batched[:,ids]-singles[:,ids]).abs().max())))


def run_batch(route,net,proc,model,task,batch,meta,windows,check_native):
    global audit_recorded
    if not audit_recorded:
        record_audit(net,proc,batch)
        audit_recorded=True
    return original_batch(route,net,proc,model,task,batch,meta,windows,check_native)


if __name__=="__main__":
    p.task_input=isolated_input
    p.convert=isolated_convert
    p.run_batch=run_batch
    p.main(ROOT,"audio_flamingo3","single")
