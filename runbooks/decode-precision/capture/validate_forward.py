"""Check the capture against a dense FP64, complex-RoPE reference on a 64-token prefix."""
import argparse
import json
from pathlib import Path

import numpy as np

from forward import Checkpoint, from_bf16


def check(checkpoint, captures):
    model = Checkpoint(checkpoint)
    cfg = model.config
    h = cfg["num_attention_heads"]
    g = cfg["num_key_value_heads"]
    d = cfg["hidden_size"] // h
    n = 64
    saved = {int(path.stem[-2:]): path for path in captures.glob("layer-*.npz")}
    with np.load(saved[0]) as ref:
        ids = ref["token_ids"][:n]
    x = from_bf16(model.words("model.embed_tokens.weight")[ids]).astype(np.float64)
    phase = np.exp(1j * np.outer(np.arange(n), cfg["rope_theta"] ** (-np.arange(0,d,2) / d)))[:,None,:]
    mask = np.triu(np.ones((n,n),bool),1)
    rows = []

    def rotate(t):
        c = (t[...,:d//2] + 1j*t[...,d//2:])*phase
        return np.concatenate([c.real,c.imag],axis=-1)

    def normalize(t, name):
        return (t / np.sqrt(np.square(t).mean(axis=-1,keepdims=True) + cfg["rms_norm_eps"])) * model.weight(name)

    def project(t, name):
        value=t @ model.weight(name+".weight").astype(np.float64).T
        if name+".bias" in model.header:
            value += model.weight(name+".bias")
        return value

    for i in range(cfg["num_hidden_layers"]):
        base=f"model.layers.{i}."
        attn=base+"self_attn."
        y=normalize(x,base+"input_layernorm.weight")
        q=rotate(project(y,attn+"q_proj").reshape(n,h,d))
        k=rotate(project(y,attn+"k_proj").reshape(n,g,d))
        v=project(y,attn+"v_proj").reshape(n,g,d)
        if i in saved:
            with np.load(saved[i]) as ref:
                idx=list(ref["pos"]).index(n-1)
                for kind, original, independent in (("q",ref["q"][idx],q[-1]),
                                                   ("k",ref["k"][:n],k),
                                                   ("v",ref["v"][:n],v)):
                    diff=independent-original
                    rel=float(np.linalg.norm(diff)/np.linalg.norm(independent))
                    rows.append({"layer":i,"tensor":kind,"relative_l2":rel,
                                 "max_abs":float(np.abs(diff).max())})
                    if rel>1e-4:
                        raise ArithmeticError(str(rows[-1]))
        repeated_k=np.repeat(k,h//g,axis=1).transpose(1,0,2)
        repeated_v=np.repeat(v,h//g,axis=1).transpose(1,0,2)
        scores=(q.transpose(1,0,2) @ repeated_k.transpose(0,2,1)) / np.sqrt(d)
        scores[:,mask]=-np.inf
        probs=np.exp(scores-scores.max(axis=-1,keepdims=True))
        probs/=probs.sum(axis=-1,keepdims=True)
        out=(probs@repeated_v).transpose(1,0,2).reshape(n,-1)
        x=x+project(out,attn+"o_proj")
        y=normalize(x,base+"post_attention_layernorm.weight")
        gate=project(y,base+"mlp.gate_proj")
        up=project(y,base+"mlp.up_proj")
        x=x+project((gate/(1+np.exp(-gate)))*up,base+"mlp.down_proj")
    return rows


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("checkpoint",type=Path)
    p.add_argument("document_capture",type=Path)
    p.add_argument("output",type=Path)
    a=p.parse_args()
    a.output.write_text(json.dumps(check(a.checkpoint,a.document_capture),indent=2)+"\n")
