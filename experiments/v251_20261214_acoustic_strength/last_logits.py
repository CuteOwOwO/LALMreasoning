"""Project only the position that the experiment scores."""
def install(four):
    import torch

    original_load = four.load
    original_inputs = four.base.make_inputs
    validation = {}
    state = {}

    def load(model):
        data = original_load(model)
        state["net"] = data[2]
        return data

    def inputs(proc, model, rows, paths, condition):
        bundle = original_inputs(proc,model,rows,paths,condition)
        if "handle" not in state:
            net = state["net"]
            with torch.inference_mode():
                gpu_bundle = bundle.to("cuda")
                native = net(**gpu_bundle,use_cache=False).logits[:,-1].float()
                def last_position(_, args):
                    return (args[0][:,-1:],)
                state["handle"] = net.lm_head.register_forward_pre_hook(last_position)
                trimmed = net(**gpu_bundle,use_cache=False).logits[:,-1].float()
                ids = [proc.tokenizer.encode(c,add_special_tokens=False)[0] for c in four.LETTERS]
                err = (native[:,ids]-trimmed[:,ids]).abs().max().item()
                same = torch.equal(native.argmax(-1),trimmed.argmax(-1))
                validation.update(n=len(rows),max_answer_logit_error=err,same_top=same)
                if err or not same:
                    state["handle"].remove()
                    validation["enabled"] = False
                else:
                    validation["enabled"] = True
                bundle = gpu_bundle.to("cpu")
        return bundle

    four.load = load
    four.base.make_inputs = inputs
    return validation
