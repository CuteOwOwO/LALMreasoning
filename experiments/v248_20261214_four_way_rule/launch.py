"""Reuse the native four-choice scorer, caching identical audio preprocessing."""
import importlib.util
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
source = ROOT / "measure.py"


def build():
    sys.path.insert(0, str(source.parent))
    spec = importlib.util.spec_from_file_location("four_way_native", source)
    four = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(four)
    return four


if __name__ == "__main__":
    four = build()
    from fast_inputs import cache_input
    check = cache_input(four)
    # Use the same CLI implementation while keeping the prior source intact.
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("model", choices=("omni","omni7b","voxtral","qwen2_audio","audio_flamingo3"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--lo", type=int, default=8)
    parser.add_argument("--hi", type=int, default=27)
    parser.add_argument("--layout", choices=("m_first","q_first","paraphrase","default"), default="m_first")
    parser.add_argument("--clauses", choices=("ABCD","DCBA"), default="ABCD")
    parser.add_argument("--conditions", nargs="+", choices=("audio","text"), default=("audio","text"))
    parser.add_argument("--plan",type=Path,default=ROOT/"PLAN.md")
    parser.add_argument("--batch", type=int, default=10)
    parser.add_argument("--full", action="store_true")
    args = parser.parse_args()
    if args.model == "audio_flamingo3":
        args.batch = 1
    args.compact = not args.full
    four.run(args)
    (args.output/"launcher.json").write_text(json.dumps(dict(code=four.base.p.sha(Path(__file__)),preprocessing=check),indent=2)+"\n")
