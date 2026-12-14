"""Compare full prompt KV transfer with first-audio-only evidence."""
import importlib.util
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent
parent_path = next(ROOT.parent.glob("v264_*")) / "measure.py"
spec = importlib.util.spec_from_file_location("pitch_recomparison", parent_path)
old = importlib.util.module_from_spec(spec)
spec.loader.exec_module(old)


class FullRecomparison(old.Recomparison):
    first_donor = None

    def attention(self, module, q, k, v, mask, *args, **kwargs):
        normal, extra = super().attention(module, q, k, v, mask, *args, **kwargs)
        if self.first_donor is not None and module in self.index:
            j = self.index[module]
            if 19 <= j <= 23:
                kd, vd = self.first_donor[j]["first_audio"]
                indexes = self.spans["first_audio"]
                altered, _ = self.sdpa(module, q, old.routes.transplant(k, indexes, kd),
                                       old.routes.transplant(v, indexes, vd), mask, *args, **kwargs)
                loc = self.spans["full_text"]
                normal.index_copy_(1, loc, altered.index_select(1, loc))
        return normal, extra


def evaluate(study, groups, meta):
    model = FullRecomparison(study)
    rows = []
    mask = next(iter(groups.values()))[0]["mask"]
    positions = torch.arange(len(mask), device="cuda")
    audio = positions[mask.cuda()]
    split = (audio[1:] - audio[:-1] > 1).nonzero().flatten()
    assert len(split) == 1
    model.spans = dict(first_audio=audio[:split.item()+1],
                       full_text=positions[(positions > audio[-1]) & (positions < len(mask)-1)])
    model.destination = positions[-1:]
    tokenizer = study.runner.proc.tokenizer
    banks = {}

    def record(name, pair, capture=False):
        result = model.run(groups[pair], "capture" if capture else "read")
        rows.extend(old.base.result_rows(*result[:2], meta, name, -1, tokenizer.decode))
        return result

    with model.installed():
        native = {}
        for pair in groups:
            native[pair] = record(f"clean_{pair[0]}_{pair[1]}", pair, True)
            banks[pair] = native[pair][2]
        for comparator in old.COMPARATORS:
            pair = (old.ORIGINAL_FIRST, comparator)
            model.window = range(36)
            model.sources = ("full_text", banks[pair])
            old.base.compare(native[pair], record(f"sham_{comparator}", pair), 0.)
            model.sources = None
            for donor in old.DONORS:
                for tag, donor_second in (("fixed", old.OLD_SECOND), ("matched_gap", 500 if donor == 0 else 0)):
                    donor_bank = banks[donor, donor_second]
                    for width, window in (("handoff", {26, 27}), ("all", range(36))):
                        model.window = window
                        model.sources = ("full_text", donor_bank)
                        record(f"{tag}_{width}_{donor}_{comparator}", pair)
                model.sources = None
                model.first_donor = banks[donor, old.OLD_SECOND]
                record(f"first_audio_{donor}_{comparator}", pair)
                model.first_donor = None
    return rows


if __name__ == "__main__":
    old.ROOT = ROOT
    old.evaluate = evaluate
    old.main()
