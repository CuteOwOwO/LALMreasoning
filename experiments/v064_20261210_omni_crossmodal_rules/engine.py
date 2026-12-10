"""Score cached native Omni embeddings with their original three-axis positions."""
import numpy as np
import torch
from PIL import Image
import librosa
from transformers import AutoProcessor, PreTrainedModel, Qwen2_5OmniConfig, Qwen2_5OmniForConditionalGeneration
from design import ASSETS, ANIMALS, questions, sha

MODEL=ASSETS/'model'
START='<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n<|im_start|>user\n'
END='\nInput complete.'
AUDIO='<|audio_bos|><|AUDIO|><|audio_eos|>'
IMAGE='<|vision_bos|><|IMAGE|><|vision_eos|>'


class Captured(Exception):
    pass


class Runner:
    def __init__(self):
        cfg=Qwen2_5OmniConfig.from_pretrained(MODEL)
        cfg.enable_audio_output=False
        outer,info=PreTrainedModel.from_pretrained.__func__(Qwen2_5OmniForConditionalGeneration,MODEL,
                    config=cfg,dtype=torch.bfloat16,attn_implementation='sdpa',local_files_only=True,output_loading_info=True)
        assert not info['missing_keys'] and not info['mismatched_keys'] and not any(k.startswith('thinker.') for k in info['unexpected_keys']),info
        self.net=outer.thinker.eval().to('cuda')
        self.proc=AutoProcessor.from_pretrained(MODEL,local_files_only=True)
        self.emb=self.net.get_input_embeddings()
        self.qs=questions()
        self.suffixes=[' '+q['prompt']+'<|im_end|>\n<|im_start|>assistant\n'+q['stem'] for q in self.qs]
        self.tokens=[self.ids(s) for s in self.suffixes]
        self.labels=[]
        for q,s,ids in zip(self.qs,self.suffixes,self.tokens):
            full=[self.ids(s+' '+x) for x in q['labels']]
            assert all(x[:-1]==ids for x in full)
            self.labels.append([x[-1] for x in full])

    def ids(self,s):
        return self.proc.tokenizer(s,add_special_tokens=False).input_ids

    def inputs(self,row,mode,suffix=''):
        args={}
        if mode in ('sound','tts','silence'):
            if mode=='silence': samples=np.zeros(80000,dtype='float32')
            else:
                assert sha(row['paths'][mode])==row['sha'][mode]
                samples=librosa.load(row['paths'][mode],sr=16000)[0]
            args=dict(audio=[samples],sampling_rate=16000)
            content=AUDIO
        elif mode in ('photo','print','white'):
            if mode=='white':im=Image.new('RGB',(224,224),'white')
            else:
                assert sha(row['paths'][mode])==row['sha'][mode]
                with Image.open(row['paths'][mode]) as f:im=f.convert('RGB')
            if mode=='photo':im=im.resize((224,224),Image.Resampling.BICUBIC)
            args=dict(images=[im])
            content=IMAGE
        else: content=row['phrase']
        full=START+content+END+suffix
        inp=self.proc(text=full,return_tensors='pt',**args).to('cuda')
        return inp, content

    def prefix(self,row,mode):
        inp,content=self.inputs(row,mode)
        got={}
        def capture(module,args,kw):
            got.update(emb=kw['inputs_embeds'][0],pos=kw['position_ids'][:,0,:])
            raise Captured
        h=self.net.model.register_forward_pre_hook(capture,with_kwargs=True)
        try:self.net(**inp,use_cache=False)
        except Captured:pass
        finally:h.remove()
        ids=inp.input_ids[0]
        if content in (AUDIO,IMAGE):
            token=self.net.config.audio_token_index if content==AUDIO else self.net.config.image_token_index
            mask=ids==token
            assert mask.any()
        else:
            mask=torch.zeros_like(ids,dtype=torch.bool)
            # Take only textual content, with the common delimiters removed.
            lo=len(self.ids(START));hi=len(ids)-len(self.ids(END))
            mask[lo:hi]=True
        return got['emb'],got['pos'],mask

    def score(self,emb,pos):
        answers={}
        for start in range(0,len(self.qs),12):
            seqs=self.tokens[start:start+12]
            sizes=torch.tensor([len(i) for i in seqs],device='cuda')
            n=len(seqs);tail=int(sizes.max())
            ids=torch.zeros((n,tail),device='cuda',dtype=torch.long)
            for i,seq in enumerate(seqs):ids[i,:len(seq)]=torch.tensor(seq,device='cuda')
            x=torch.cat((emb.expand(n,-1,-1),self.emb(ids)),dim=1)
            positions=torch.cat((pos,torch.arange(1,tail+1,device='cuda')[None,:]+pos[:,-1:]),dim=1)
            mask=torch.arange(x.shape[1],device='cuda')[None,:]<(len(emb)+sizes[:,None])
            out=self.net.model(inputs_embeds=x,position_ids=positions[:,None,:].expand(-1,n,-1),
                               attention_mask=mask,use_cache=False).last_hidden_state
            last=out[torch.arange(n,device='cuda'),len(emb)+sizes-1]
            logits=self.net.lm_head(last).float()
            for i in range(n):
                k=start+i
                vals=logits[i,self.labels[k]]
                answers[self.qs[k]['id']]=dict(logits=vals.tolist(),full=(vals-logits[i].logsumexp(0)).exp().tolist())
        return answers

    def parity(self,row,mode,answers):
        inp,_=self.inputs(row,mode,self.suffixes[0])
        vals=self.net(**inp,use_cache=False).logits[0,-1,self.labels[0]].float()
        err=float((vals-torch.tensor(answers['r0']['logits'],device='cuda')).abs().max())
        assert err<=.26 and int(vals.argmax())==int(np.argmax(answers['r0']['logits'])),(mode,err)
        return err
