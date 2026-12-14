"""Use the matched four-model lexical task to localize a 7B handoff."""
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from transformers import Qwen2_5OmniThinkerForConditionalGeneration, Qwen2_5OmniProcessor

from pitch_circuit import ROOT, measure, project, p, handoff, route, setup, forward, score

parent = measure.base.parent


@torch.inference_mode()
def main():
    gpu = p.gpu_preflight()
    torch.manual_seed(2471214)
    torch.backends.cuda.matmul.allow_tf32 = False
    net, load = Qwen2_5OmniThinkerForConditionalGeneration.from_pretrained(measure.THINKER, local_files_only=True,
        dtype=torch.bfloat16, attn_implementation="sdpa", output_loading_info=True)
    assert not any(load.values()), load
    net = net.to("cuda").eval()
    proc = Qwen2_5OmniProcessor.from_pretrained(measure.RAW, local_files_only=True)
    study = object.__new__(project.Study)
    study.runner = SimpleNamespace(proc=proc, net=net)
    study.net, study.reader, study.weight = net, net.model, net.lm_head.weight.float()
    study.ids = study.labels()
    model = handoff.TextHandoff(study)
    depth = len(model.index)
    dest = ROOT/"lexical_circuit"
    dest.mkdir()
    dev = next(ROOT.parent.glob("v208_*"))
    windows = {j:set(range(j,min(j+5,depth))) for j in (4,9,14,19,23) if j<depth-2}

    def pack(material, limit=None):
        for i, (rows, meta) in enumerate(parent.shared.task_pairs(material,"single")):
            if limit is not None and i>=limit:
                break
            parts = parent.prepare("omni",study,net,proc,rows,meta)
            yield [({500:x,-500:y},m) for x,y,m,_ in parts]

    development = list(pack(dev))
    reads = {j:[] for j in windows}
    with model.installed():
        for parts in development:
            for groups, meta in parts:
                X,Y = setup(model,groups,"after_audio")
                for j,w in windows.items():
                    route.MID = w
                    reads[j].append(score(forward(model,groups,X,Y,()),meta))
    stage1 = min(reads,key=lambda j:np.mean(reads[j]))
    route.MID = windows[stage1]
    candidate = {j:set(range(j,j+4)) for j in range(stage1+1,depth-3)}
    if not candidate:
        print("No four-layer handoff window after selected stage 1", flush=True)
        return
    text_scores = {j:[] for j in candidate}
    with model.installed():
        for parts in development:
            for groups,meta in parts:
                X,Y = setup(model,groups,"after_audio")
                for j,w in candidate.items():
                    text_scores[j].append(score(forward(model,groups,X,Y,w),meta))
    stage2 = max(text_scores,key=lambda j:np.mean(text_scores[j]))
    selected = candidate[stage2]
    downstream = set(range(stage1,depth))
    info = dict(gpu=gpu, seed=2471214, torch=torch.__version__, transformers=p.transformers.__version__,
                weight=p.sha(measure.THINKER/"source.json"), revision=measure.REVISION, code=p.sha(Path(__file__)),
                plan=p.sha(ROOT/"LEXICAL_PLAN.md"), data=p.sha(p.MATERIAL/"manifest.json"), dev=p.sha(dev/"manifest.json"),
                stage1=sorted(route.MID), stage2=sorted(selected), audio_scores=reads, text_scores=text_scores)
    (dest/"selection.json").write_text(json.dumps(info,indent=2)+"\n")
    heldout=dest/"heldout"
    heldout.mkdir()
    for i, parts in enumerate(pack(p.MATERIAL)):
        out,checks = [],[]
        with model.installed():
            for groups,meta in parts:
                X,Y = setup(model,groups,"after_audio")
                results = dict(X=X,Y=Y,relay=forward(model,groups,X,Y,()),
                               remove=forward(model,groups,X,Y,selected),
                               restore=forward(model,groups,X,Y,downstream-selected),
                               full=forward(model,groups,X,Y,downstream),
                               direct=forward(model,groups,X,Y,(),"answer"))
                checks.append(parent.base.compare(X,results["full"],0.))
                for name,values in results.items():
                    out.extend(dict(r,arm=name) for r in parent.shared.v226.row_output(values,meta,proc.tokenizer))
        (heldout/f"{i:02}.json").write_text(json.dumps(dict(rows=out,checks=checks))+"\n")
        print("lexical circuit",i+1,flush=True)


if __name__=="__main__":
    main()
