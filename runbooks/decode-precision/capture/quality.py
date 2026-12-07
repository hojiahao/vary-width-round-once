"""All-layer teacher-forced model quality for midpoint keys at a fixed per-layer read quota.

The fixed policy and the online policy have identical counts per step. They
allocate a high-precision query to floor(Hkv/2) groups on even positions and
ceil(Hkv/2) groups on odd positions. Other groups read an extra historical key
bit. The historical values and the current token's score retain FP32 precision.
"""
import argparse
import json
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer

from forward import Checkpoint, forward, attention, from_bf16


def bf16(x):
    bits=x.view(np.uint32)
    return ((bits+32767+((bits>>16)&1)) & np.uint32(0xffff0000)).view(np.float32)


def quant(x):
    step=np.max(np.abs(x),axis=-1,keepdims=True)/np.float32(7.0)
    scaled=np.divide(np.abs(x).astype(np.float64),step,out=np.zeros(x.shape,np.float64),where=step!=0)
    mag=np.minimum(7,np.floor(scaled+0.5)).astype(np.int32)
    full=np.copysign(mag.astype(np.float32)*step,x)
    mid=np.copysign(((mag//2)*2+np.float32(.5)).astype(np.float32)*step,x)
    return full,mid


def direct3(k):
    base=np.max(np.abs(k),axis=-1,keepdims=True)
    best=np.full(k.shape[:-1]+(1,),np.inf)
    result=np.zeros_like(k)
    for candidate in range(10,21):
        step=(base.astype(np.float64)*candidate/112).astype(np.float32)
        units=np.divide(np.abs(k).astype(np.float64),2*step,out=np.zeros(k.shape,np.float64),where=step!=0)
        level=2*np.minimum(3,np.floor(units))+1
        value=np.copysign(level.astype(np.float32)*step,k)
        error=np.square(value.astype(np.float64)-k).sum(axis=-1,keepdims=True)
        use=error<best
        result=np.where(use,value,result)
        best=np.minimum(best,error)
    return result


def approx(q,k,v,mask,standalone=None):
    # mask[t,g] == True: native BF16 query and 3-bit midpoint key.
    # False: INT4 query and full 4-bit key. Keep the current token score.
    n,h,d=q.shape
    g=k.shape[1]
    nq=bf16(q)
    q4,_=quant(nq)
    fine,mid=quant(k)
    if standalone=="direct4_bf16":
        mid=fine
    if standalone=="direct3_bf16":
        mid=direct3(k)
    out=np.empty_like(q)
    time=np.arange(n)
    for head in range(h):
        group=head//(h//g)
        diag=np.sum(q[:,head]*k[:,group],axis=-1)
        for high_query,qa,ka in ((False,q4,fine),(True,nq,mid)):
            rows=np.flatnonzero(mask[:,group]==high_query)
            kt=np.ascontiguousarray(ka[:,group])
            vt=np.ascontiguousarray(v[:,group])
            for lo in range(0,len(rows),128):
                ix=rows[lo:lo+128]
                hi=int(ix[-1])+1
                s=qa[ix,head]@kt[:hi].T
                s[np.arange(len(ix)),ix]=diag[ix]
                s*=np.float32(d**-.5)
                s[time[None,:hi]>ix[:,None]]=-np.inf
                s-=s.max(axis=1,keepdims=True)
                np.exp(s,out=s)
                s/=s.sum(axis=1,keepdims=True)
                out[ix,head]=s@vt[:hi]
    return out.reshape(n,-1)


def channel_block_attention(q,k,v):
    """Seal 32 previous tokens at a time with channelwise symmetric INT4 scales."""
    n,h,d=q.shape
    g=k.shape[1]
    query=bf16(q)
    out=np.empty_like(q)
    indices=np.arange(n)
    sealed=np.empty_like(k)
    for start in range(0,n,32):
        stop=min(start+32,n)
        chunk=k[start:stop]
        step=np.max(np.abs(chunk),axis=0,keepdims=True)/7
        mag=np.divide(np.abs(chunk),step,out=np.zeros_like(chunk),where=step!=0)
        sealed[start:stop]=np.copysign(np.minimum(7,np.floor(mag+.5))*step,chunk)
    for head in range(h):
        group=head//(h//g)
        diag=np.sum(q[:,head]*k[:,group],axis=-1)
        for start in range(0,n,32):
            stop=min(start+32,n)
            row=np.arange(start,stop)
            # Only earlier completed blocks see their quantized representation.
            kt=np.concatenate((sealed[:start,group],k[start:stop,group]))
            logits=query[start:stop,head]@kt.T
            logits[np.arange(len(row)),row]=diag[row]
            logits*=np.float32(d**-.5)
            logits[indices[None,:stop]>row[:,None]]=-np.inf
            logits-=logits.max(axis=1,keepdims=True)
            np.exp(logits,out=logits)
            logits/=logits.sum(axis=1,keepdims=True)
            out[start:stop,head]=logits@v[:stop,group]
    return out.reshape(n,-1)


def feature(q,g):
    nq=bf16(q)
    q4,_=quant(nq)
    err=np.square(nq-q4).reshape(len(q),g,-1).mean(axis=-1)
    return np.log(np.maximum(err,1e-20))


def fit(checkpoint,tok,docs,corpus,out):
    model=Checkpoint(checkpoint)
    loss,features=[],[]
    for doc in docs:
        if doc["split"]!="cal":continue
        ids=tok.encode((corpus/doc["file"]).read_text(),add_special_tokens=False).ids[:128]
        losses=[]; feats=[]
        def instrument(i,q,k,v):
            n,h,d=q.shape; g=k.shape[1]
            selected=np.arange(15,n,8)
            raw=attention(q,k,v).reshape(n,g,-1)[selected]
            mask=np.zeros((n,g),bool)
            ech=np.square(approx(q,k,v,mask).reshape(n,g,-1)[selected]-raw).mean(axis=-1)
            eq=np.square(approx(q,k,v,~mask).reshape(n,g,-1)[selected]-raw).mean(axis=-1)
            feats.append(feature(q,g)[selected])
            losses.append(eq-ech)
        forward(model,np.array(ids),snapshot=instrument)
        features.append(feats);loss.append(losses)
    # One cell per model layer and KV head. Fit one shared slope for deviations
    # from the frozen calibration mean and a per-cell intercept.
    x=np.concatenate(features,axis=1).astype(np.float64)
    y=np.concatenate(loss,axis=1).astype(np.float64)
    mu=x.mean(axis=1); means=y.mean(axis=1)
    z=x-mu[:,None]; residual=y-means[:,None]
    beta=float(np.sum(z*residual)/(np.sum(z*z)+1.0))
    record={"source_model":json.loads((checkpoint/"checkpoint.json").read_text())["repo"],"training_prompts":[d['prompt'] for d in docs if d['split']=='cal'],
            "training_positions":list(range(15,128,8)),"delta":"output MSE(query) - output MSE(key)",
            "mu":mu.tolist(),"means":means.tolist(),"beta":beta}
    out.write_text(json.dumps(record,indent=2)+"\n")


def route(layer,nlayers,q,k,mode,trained):
    n,g=k.shape[:2]
    means,mu=np.asarray(trained['means']),np.asarray(trained['mu'])
    li=int(np.rint(layer*(len(means)-1)/(nlayers-1)))
    groups=np.rint(np.arange(g)*(means.shape[1]-1)/max(1,g-1)).astype(int)
    scores=np.broadcast_to(means[li,groups],(n,g)).copy()
    if mode=="online":
        scores+=trained["beta"]*(feature(q,g)-mu[li,groups])
    order=np.argsort(scores,axis=1,kind='stable')
    ranks=np.argsort(order,axis=1)
    quota=g//2+(np.arange(n)%2)*(g%2)
    return ranks<quota[:,None]


def predict_nll(model,x,targets):
    # Stream the vocabulary to avoid materializing a 151936 x 896 FP32 matrix.
    words=model.words("model.embed_tokens.weight")
    rows=len(targets)
    target=np.empty(rows,dtype=np.float64)
    lse=np.full(rows,-np.inf)
    for lo in range(0,len(words),4096):
        hi=min(lo+4096,len(words))
        logits=(x@from_bf16(words[lo:hi]).T).astype(np.float64)
        ids=np.flatnonzero((targets>=lo)&(targets<hi))
        target[ids]=logits[ids,targets[ids]-lo]
        maxima=logits.max(axis=1)
        lse=np.logaddexp(lse,maxima+np.log(np.exp(logits-maxima[:,None]).sum(axis=1)))
    return lse-target


def examples(tok,docs,corpus):
    def enc(s):return tok.encode(s,add_special_tokens=False).ids
    for doc in docs:
        if doc["split"]=="test":
            yield doc["prompt"],"nll",np.array(enc((corpus/doc["file"]).read_text())[:128]),None
    base=enc((corpus/"test-fractions.txt").read_text())
    candidates=[enc(" red"),enc(" blue")]
    if any(len(x)!=1 for x in candidates):raise ValueError("expected single-token labels")
    for color in ("red","blue"):
        pref=enc("Archive entry. The secret color is "+color+".\n")
        suf=enc("\nArchive question. The secret color is")
        ids=pref+base[:1024-len(pref)-len(suf)]+suf
        yield "retrieval-"+color, "choice",np.array(ids),[c[0] for c in candidates]


def score(args,docs,tok):
    model=Checkpoint(args.checkpoint)
    meta=json.loads((args.checkpoint/"checkpoint.json").read_text())
    trained=json.loads(args.fit.read_text())
    nl=model.config["num_hidden_layers"]
    root=args.output/meta["repo"].split("/")[-1]
    root.mkdir(parents=True,exist_ok=True)
    for name,task,ids,candidates in examples(tok,docs,args.corpus):
        if args.tasks and task not in args.tasks:continue
        for mode in args.modes:
            path=root/(name+"-"+mode+".json")
            if path.is_file():continue
            used=[0,0]
            layer=0
            def evaluate(q,k,v):
                nonlocal layer
                if mode=="channel4_bf16":
                    return channel_block_attention(q,k,v)
                standalone=mode.startswith("direct")
                if standalone:
                    mask=np.ones(k.shape[:2],bool)
                else:
                    mask=route(layer,nl,q,k,mode,trained)
                used[0]+=int(mask.sum());used[1]+=int(mask.size-mask.sum())
                layer+=1
                return approx(q,k,v,mask,standalone=mode)
            states,_=forward(model,ids,attention if mode=="fp32" else evaluate)
            record={"model":meta["repo"],"example":name,"task":task,"mode":mode,
                    "input_ids":ids.tolist(),"query_group_choices":used[0],"key_group_choices":used[1]}
            if mode not in ("fixed","online"):
                record["query_group_choices"]=None
                record["key_group_choices"]=None
            if mode in ("fixed","online"):
                record["fit_source_model"]=trained["source_model"]
            if task=="nll":
                values=predict_nll(model,states[:-1],ids[1:])
                record.update(token_nll=values.tolist(),total_nll=float(values.sum()),count=len(values))
            else:
                labels=from_bf16(model.words("model.embed_tokens.weight")[candidates])
                logits=states[-1]@labels.T
                record.update(candidate_tokens=candidates,red_logit=float(logits[0]),
                              blue_logit=float(logits[1]),correct=int(int(np.argmax(logits))==int(name.endswith("blue"))))
            tmp=path.with_suffix(".json.part")
            tmp.write_text(json.dumps(record)+"\n");tmp.replace(path)
            print(meta["repo"],name,mode,record.get("total_nll",record.get("correct")),flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("checkpoint",type=Path);p.add_argument("corpus",type=Path)
    p.add_argument("output",type=Path);p.add_argument("fit",type=Path)
    p.add_argument("--train",action="store_true");p.add_argument("--tasks",nargs="+",choices=["choice","nll"])
    p.add_argument("--modes",nargs="+",default=["fp32","fixed","online"],choices=["fp32","fixed","online","direct3_bf16","direct4_bf16","channel4_bf16"])
    a=p.parse_args()
    docs=json.loads((a.corpus/"manifest.json").read_text())
    t=Tokenizer.from_file(str(a.checkpoint/"tokenizer.json"))
    if a.train: fit(a.checkpoint,t,docs,a.corpus,a.fit)
    else:score(a,docs,t)


if __name__=="__main__":main()
