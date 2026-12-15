"""Compare prospectively chosen windows and V→Q pairs with the full replay."""
import importlib.util
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PARENT = next(ROOT.parent.glob("v271_*"))
spec = importlib.util.spec_from_file_location("matched_query_analysis", PARENT / "analyze.py")
shared = importlib.util.module_from_spec(spec)
spec.loader.exec_module(shared)


def main():
    seal = json.loads((ROOT / "predictions.json").read_text())
    result = {}
    for model, predictions in seal["predictions"].items():
        existing = ROOT/model/"summary.json"
        value = json.loads(existing.read_text()) if existing.exists() else shared.analysis(ROOT, model)
        gold = value["best_four_start"]
        windows = {name: dict(start=index, offset=index-gold, restoration=value["all_four_shares"][str(index)])
                   for name, index in predictions["four_start"].items()}
        pairs = {key: dict(layers=layers, **value["pairs"][f"{layers[0]}_{layers[1]}"])
                 for key, layers in predictions["v_q_pair"].items()}
        result[model] = dict(best_four_start=gold, windows=windows, pairs=pairs, q_loss=value["q_loss"],
            q_window_expected_direction=predictions["q_window_expected_direction"],
            eligible=value["eligible"], clean_correct=value["clean_correct"], window_share=value["window_share"],
            budgeted_cost=[len(predictions["budgeted_tested"]), predictions["possible_four_windows"]])
    with (ROOT/"prediction_evaluation.json").open("x") as file:
        json.dump(result,file,indent=2)
        file.write("\n")


if __name__ == "__main__":
    main()
