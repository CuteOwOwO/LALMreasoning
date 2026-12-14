"""Use v234's frozen acoustic heads for the v243 rule readout intervention."""
import importlib.util
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
source = next(ROOT.parent.glob("v243_*"))
spec = importlib.util.spec_from_file_location("v243_rule_readout", source/"measure.py")
rule = importlib.util.module_from_spec(spec)
spec.loader.exec_module(rule)
Original = rule.parent.text.TextHandoff
routes = rule.routes


class RuleHeads(Original):
    def attention(self, module, q, k, v, mask, *args, **kwargs):
        j = self.index.get(module)
        if self.mode != "route" or not isinstance(self.window, dict):
            return super().attention(module, q, k, v, mask, *args, **kwargs)
        result, extra = routes.Routes.attention(self,module,q,k,v,mask,*args,**kwargs)
        if j not in self.window:
            return result, extra
        native = [routes.transplant(x,self.audio,b) for x,b in zip((k,v),self.x[j],strict=True)]
        donor = [routes.transplant(x,self.text,b.index_select(2,self.text))
                 for x,b in zip(native,self.text_bank[j],strict=True)]
        alternative, _ = self.sdpa(module,q,*donor,mask,*args,**kwargs)
        indices = self.window[j]
        result[:, -1, indices, :] = alternative[:, -1, indices, :]
        return result, extra


def main():
    rank = next(ROOT.parent.glob("v234_*"))/"voxtral/selection.json"
    variants = json.loads(rank.read_text())["variants"]
    chosen = {k:{int(j):heads for j,heads in variants[k][1].items()}
              for k in ("top4","random0","random1","random2","random3")}
    dest = ROOT/"rule_heads"
    dest.mkdir()
    (dest/"README.md").write_bytes((ROOT/"RULE_HEADS_PLAN.md").read_bytes())
    (dest/"PLAN.md").write_bytes((ROOT/"RULE_HEADS_PLAN.md").read_bytes())
    (dest/"heads.json").write_text(json.dumps(dict(arms=chosen, rank=rule.base.p.sha(rank),
        script=rule.base.p.sha(Path(__file__)), original=rule.base.p.sha(source/"measure.py")),indent=2)+"\n")
    rule.parent.text.TextHandoff = RuleHeads
    rule.ROOT = dest
    rule.WINDOWS = chosen
    rule.run()


if __name__=="__main__":
    main()
