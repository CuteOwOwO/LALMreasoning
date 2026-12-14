"""Cache fixed native Omni audio inputs across different text rules."""
def cache_input(four):
    original = four.base.make_inputs
    states = {}
    check = {}

    def prepare(proc, model, rows, files, condition):
        if model != "omni" or condition != "audio":
            return original(proc,model,rows,files,condition)
        import torch
        from transformers.feature_extraction_utils import BatchFeature
        assert len(set(files)) == 1
        wav = files[0]
        if wav not in states:
            first = original(proc,model,rows[:1],files[:1],condition)
            mask = first["feature_attention_mask"]
            length = int(mask.sum())
            assert mask[0,:length].all() and not mask[0,length:].any()
            states[wav] = (first.input_ids.eq(proc.tokenizer.convert_tokens_to_ids(proc.audio_token)).sum().item(),
                           first["input_features"][...,:length].clone(), mask[:,:length].clone())
        audio_length, features, mask = states[wav]
        support = four.base.parent.support
        texts = [support.START + f"Recording: {support.AUDIO.replace(proc.audio_token,proc.audio_token*audio_length)}\n"
                 + row["prompt"] + support.SUFFIX for row in rows]
        fast = proc.tokenizer(texts, padding=True, return_tensors="pt")
        fast = BatchFeature(dict(fast, input_features=features.repeat(len(rows),1,1),
                                 feature_attention_mask=mask.repeat(len(rows),1)))
        if not check:
            native = original(proc,model,rows,files,condition)
            assert torch.equal(fast.input_ids,native.input_ids)
            assert torch.equal(fast.attention_mask,native.attention_mask)
            for column in ("input_features","feature_attention_mask"):
                assert torch.equal(fast[column],native[column][...,:mask.shape[-1]]), column
            check.update(verified_rows=len(rows),clip=wav.name)
        return fast

    four.base.make_inputs = prepare
    return check


