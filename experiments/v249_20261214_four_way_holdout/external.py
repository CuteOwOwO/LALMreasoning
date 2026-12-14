"""Run the core held-out four-choice comparison on additional models."""
import argparse
from functools import lru_cache
import importlib.util
import inspect
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("suite_runner",ROOT/"run.py")
runner = importlib.util.module_from_spec(spec)
spec.loader.exec_module(runner)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("model",choices=("qwen2_audio","audio_flamingo3"))
    args = parser.parse_args()
    four = runner.build()
    original = four.load
    check = {}
    @lru_cache(maxsize=1)
    def load(model):
        gpu,weights,net,proc,revision = original(model)
        native = net.forward
        if "logits_to_keep" in inspect.signature(native).parameters:
            ready = False
            def short(**kwargs):
                nonlocal ready
                if ready:
                    return native(**kwargs,logits_to_keep=1) if check["enabled"] else native(**kwargs)
                usual = native(**kwargs)
                cutoff = native(**kwargs,logits_to_keep=1)
                import torch
                exact = torch.equal(usual.logits[:,-1],cutoff.logits[:,-1])
                check.update(enabled=exact,max_error=(usual.logits[:,-1]-cutoff.logits[:,-1]).abs().max().item())
                ready = True
                return usual
            net.forward = short
        return gpu,weights,net,proc,revision
    four.load = load
    dest = ROOT/args.model
    dest.mkdir()
    # Core rule-first condition precedes the question-first control.
    for name,layout in (("rule-first","m_first"),("question-first","q_first")):
        config = argparse.Namespace(model=args.model,output=dest/name,lo=8,hi=27,batch=1 if args.model=="audio_flamingo3" else 10,
            conditions=("audio","text"),layout=layout,clauses=four.LETTERS,compact=True,plan=ROOT/"PLAN.md")
        four.run(config)
        (config.output/"launcher.json").write_text(json.dumps(dict(
            code=four.base.p.sha(Path(__file__)),last_position=check),indent=2)+"\n")


if __name__=="__main__":
    main()
