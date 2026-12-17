import math
from contextlib import contextmanager
import torch.nn.functional as F


def resize(mask,size):
    return F.interpolate(mask[None,None], size=(size, size),mode="area")[0,0]

def bias(mask, alpha):
    fg = mask.flatten() >= .5
    pairs = fg[:,None] & ~fg[None,:]

    return pairs.float()* math.log(alpha)


@contextmanager
def intervene(net, mask,layer, alpha,capture):
    blocks = {"early":net.down_blocks[0].resnets[-1], "middle": net.mid_block,
              "late":net.up_blocks[-1].resnets[-1]}
    handles = []

    def feature(name):
        def hook(module,inputs, h):
            if capture is not None:
                capture[name] = h.detach()
            if layer ==name:
                m = resize(mask,h.shape[-1]).to(h.dtype)
                return h*(m + alpha*(1-m))
        return hook

    def attention(module,inputs,kwargs):
        assert kwargs.get("encoder_hidden_states") is None and kwargs.get("attention_mask") is None
        h = inputs[0]
        n = math.isqrt(h.shape[1])
        assert n*n== h.shape[1] and n <=16
        b = bias(resize(mask,n),alpha).to(h.dtype)
        kwargs["attention_mask"] = b.expand(h.shape[0]*module.heads,-1,-1)
        return inputs,kwargs

    try:
        for name,block in blocks.items():
            if capture is not None or name ==layer:
                handles.append(block.register_forward_hook(feature(name)))

        if layer == "attention" and alpha!=1:
            for block in [net.down_blocks[2],net.mid_block, net.up_blocks[1]]:
                for name,mod in block.named_modules():
                    if name.endswith(".attn1"):
                        assert type(mod.processor).__name__ =="AttnProcessor2_0"
                        handles.append(mod.register_forward_pre_hook(attention,with_kwargs=True))
            assert len(handles)==6
        yield
    finally:
        for handle in handles:
            handle.remove()