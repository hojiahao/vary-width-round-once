"""Evaluate frozen causal and oracle precision policies on grouped attention replay."""
import argparse
import csv
import hashlib
import json
import math
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

ROUTES = ("base", "key", "query", "both")
COARSE = ("zero", "midpoint")
BUDGETS = {"four_way": (0, 1, 2, 3), "key_or_query": (1, 2)}
FEATURES = ("q_mse", "q_l2", "q_peak_ratio", "history_k_scale_mean")
MEASURES = ("output_sse", "logical_k_read_B", "logical_k_stored_B", "high_q_heads", "high_q_groups")


def write_csv(path, rows):
    with path.open("w", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


@dataclass
class Group:
    layer: int
    kv: int
    reference: float = 0.0
    heads: int = 0
    features: list = field(default_factory=list)
    actions: dict = field(default_factory=dict)


def read_replays(paths):
    positions = defaultdict(dict)
    for path in paths:
        with path.open() as source:
            for row in csv.DictReader(source):
                model,prompt,split = (row[k] for k in ("model","prompt","split"))
                layer, pos, kv = (int(row[k]) for k in ("layer","position","kv_head"))
                block = positions[model,prompt,split,pos]
                if (layer,kv) not in block:
                    block[layer,kv] = Group(layer,kv)
                group = block[layer,kv]
                if row["coarse"] == "zero" and row["route"] == "base":
                    group.reference += float(row["reference_norm_sq"])
                    group.heads += 1
                    group.features.append([float(row[f]) for f in FEATURES])
                action = row["coarse"], row["route"]
                read, stored = (int(row[k]) for k in ("history_k_read_bytes","history_k_stored_bytes"))
                high = int(row["q_format"] in ("bf16","fp32"))
                if action not in group.actions:
                    group.actions[action] = np.array([0,read,stored,0,high], dtype=float)
                metric = group.actions[action]
                assert (metric[1],metric[2],metric[4]) == (read,stored,high)
                metric[0] += float(row["output_sse"])
                metric[3] += high
    return {ident:[groups[k] for k in sorted(groups)] for ident,groups in sorted(positions.items())}


def features(group):
    # Query telemetry derives from the native BF16 query before route selection.
    # A per-layer implementation can accumulate the scale at append rather than scanning K.
    values = np.mean(group.features,axis=0)
    return np.log(np.maximum(values, 1e-20))


def action_values(groups, coarse):
    return np.array([[g.actions[coarse,r] for r in ROUTES] for g in groups])


def cell_ids(groups, train_kv_count):
    layers = sorted({g.layer for g in groups})
    kv_count = max(g.kv for g in groups) + 1
    return [(layers.index(g.layer), int(np.rint(g.kv*(train_kv_count-1)/max(1,kv_count-1)))) for g in groups]


def fit(calibration, coarse):
    first = next(iter(calibration.values()))
    n_kv = max(g.kv for g in first)+1
    cell_features, cell_loss, layer_loss = defaultdict(list),defaultdict(list),defaultdict(list)
    for groups in calibration.values():
        for g, cell in zip(groups,cell_ids(groups,n_kv)):
            loss = np.array([g.actions[coarse,r][0]/g.heads for r in ROUTES])
            loss -= loss[0]
            cell_features[cell].append(features(g))
            cell_loss[cell].append(loss)
            layer_loss[cell[0]].append(loss)
    mu = {k:np.mean(v,axis=0) for k,v in cell_features.items()}
    means = {k:np.mean(v,axis=0) for k,v in cell_loss.items()}
    x = np.vstack([np.array(cell_features[k])-mu[k] for k in mu])
    y = np.vstack([np.array(cell_loss[k])-means[k] for k in mu])
    scale = np.maximum(x.std(axis=0),1e-6)
    z = x / scale
    # Fixed regularization and standardized feature clipping apply on every held-out document.
    coef = np.linalg.solve(z.T@z + np.eye(z.shape[1]), z.T@y)
    fixed = int(np.argmin(np.vstack(list(cell_loss.values())).mean(axis=0)))
    return dict(nkv=n_kv,mu=mu,means=means,layers={k:np.mean(v,axis=0) for k,v in layer_loss.items()},
                scale=scale,coef=coef,fixed=fixed)


def assign(costs, slots):
    row, col = linear_sum_assignment(costs[:,slots])
    assert np.array_equal(row,np.arange(len(slots)))
    return np.asarray(slots)[col]


def causal(groups, cells, model, slots):
    static = np.array([model["means"][cell]*g.heads for cell,g in zip(cells,groups)])
    remaining = list(slots)
    chosen = []
    start = 0
    while start < len(groups):
        layer = groups[start].layer
        end = start+1
        while end < len(groups) and groups[end].layer == layer:
            end += 1
        costs = static[start:].copy()
        for j in range(start,end):
            centered = (features(groups[j]) - model["mu"][cells[j]]) / model["scale"]
            costs[j-start] += (np.clip(centered,-3,3) @ model["coef"])*groups[j].heads
        labels = assign(costs, remaining)[:end-start].tolist()
        chosen.extend(labels)
        for label in labels:
            remaining.remove(label)
        start = end
    return np.array(chosen)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("replay",type=Path)
    parser.add_argument("out",type=Path)
    parser.add_argument("--train-model",default="smol")
    args=parser.parse_args()
    paths=sorted(args.replay.rglob("*.csv"))
    if not paths:
        raise ValueError("No replay shards")
    positions=read_replays(paths)
    train = {i:g for i,g in positions.items() if args.train_model.lower() in i[0].lower() and i[2]=="cal"}
    if not train:
        raise ValueError("No calibration rows for training model")
    training_prompts={i[1] for i in train}
    for ident in positions:
        if ident[2] != "cal" and ident[1] in training_prompts:
            raise ValueError("Calibration and evaluation document overlap")
    metrics, selection = [], []
    fits={coarse:fit(train,coarse) for coarse in COARSE}
    for (model,prompt,split,pos),groups in positions.items():
        if len({g.heads for g in groups})!=1 or len({g.layer for g in groups})!=3:
            raise ValueError(f"Partial replay or asymmetric GQA groups: {model} {prompt} {pos}")
        ident=dict(model=model,prompt=prompt,split=split,position=pos)
        reference=sum(g.reference for g in groups)
        def record(coarse, budget, policy, totals):
            metrics.append(dict(**ident,coarse=coarse,budget=budget,policy=policy,groups=len(groups),
                heads=sum(g.heads for g in groups),reference_norm_sq=reference,**dict(zip(MEASURES,totals))))
        for name in ("int3_bf16","int4_bf16","native_bf16","reference_fp32"):
            record("standalone","fixed",name,sum(g.actions["standalone",name] for g in groups))
        for coarse, fitted in fits.items():
            array = action_values(groups,coarse)
            loss = array[:,:,0]
            idx = np.arange(len(groups))
            cells=cell_ids(groups,fitted["nkv"])
            layer_cost=np.array([fitted["layers"][cell[0]]*g.heads for g,cell in zip(groups,cells)])
            cell_cost=np.array([fitted["means"][cell]*g.heads for g,cell in zip(groups,cells)])
            def evaluate(budget, policy, labels):
                totals=array[idx,labels].sum(axis=0)
                record(coarse,budget,policy,totals)
                for g, label in zip(groups,labels):
                    selection.append(dict(**ident,coarse=coarse,budget=budget,policy=policy,
                                          layer=g.layer,kv_head=g.kv,action=ROUTES[label]))
                return totals
            for j,name in enumerate(ROUTES):
                record(coarse,"fixed",name,array[:,j].sum(axis=0))
            record(coarse,"fixed","calibration_best_fixed",array[:,fitted["fixed"]].sum(axis=0))
            evaluate("unconstrained","oracle",np.argmin(loss,axis=1))
            for budget, allowed in BUDGETS.items():
                # Rotate the extra slot deterministically by position. Counts depend on no labels.
                slots=np.array([allowed[(i+pos)%len(allowed)] for i in range(len(groups))])
                fractions=np.bincount(slots,minlength=4)/len(slots)
                expected=np.einsum("gam,a->m",array,fractions)
                # Resource counts are identical integers across valid permutations.
                expected[1:]=np.rint(expected[1:])
                record(coarse,budget,"random_expectation",expected)
                plans = dict(oracle=assign(loss,slots),layer_static=assign(layer_cost,slots),
                             layer_kv_static=assign(cell_cost,slots),
                             causal_ridge=causal(groups,cells,fitted,slots))
                for name,labels in plans.items():
                    assert sorted(labels)==sorted(slots)
                    totals=evaluate(budget,name,labels)
                    np.testing.assert_allclose(totals[1:],expected[1:],rtol=1e-12,atol=1e-8)
                    assert totals[0] >= np.sum(loss[idx,plans["oracle"]])-1e-8
    args.out.mkdir(exist_ok=True,parents=True)
    write_csv(args.out/"per_position.csv",metrics)
    write_csv(args.out/"selected_actions.csv",selection)
    for level,group_names in [("per_document",("model","split","prompt","coarse","budget","policy")),
                              ("summary",("model","split","coarse","budget","policy"))]:
        grouped=defaultdict(list)
        for m in metrics:
            grouped[tuple(m[f] for f in group_names)].append(m)
        aggregate=[]
        for key,rs in grouped.items():
            result=dict(zip(group_names,key))
            result.update(documents=len({r["prompt"] for r in rs}),positions=len(rs),groups=sum(r["groups"] for r in rs))
            for f in ("reference_norm_sq",*MEASURES):
                result[f]=sum(r[f] for r in rs)
            result["relative_l2"]=math.sqrt(result["output_sse"]/result["reference_norm_sq"])
            aggregate.append(result)
        write_csv(args.out/f"{level}.csv",aggregate)
    fit_json = {}
    for name,model in fits.items():
        fit_json[name]={k:({str(i):v.tolist() for i,v in value.items()} if isinstance(value,dict)
                        else value.tolist() if isinstance(value,np.ndarray) else value) for k,value in model.items()}
    description=dict(train_model=args.train_model,train_documents=sorted(training_prompts),
                     training_positions=len(train),replay_sha256={str(p.relative_to(args.replay)):
                     hashlib.sha256(p.read_bytes()).hexdigest() for p in paths},models=fit_json)
    (args.out/"fit.json").write_text(json.dumps(description,indent=2)+"\n")
    print(f"{len(paths)} shards, {len(positions)} document-positions, {len(train)} calibration positions")


if __name__ == "__main__":
    main()
