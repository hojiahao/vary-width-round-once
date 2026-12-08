"""Replay a linear kernel-ridge classifier with exactly rounded Gram entries."""
import argparse
import json
import platform
import subprocess
import sys
from pathlib import Path

import numpy as np
import scipy
import sklearn
from sklearn.datasets import load_wine
from sklearn.kernel_ridge import KernelRidge
from sklearn.metrics.pairwise import linear_kernel
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_info, threadpool_limits

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "digits"))
from capture import save_csv, save_kernel


def run(out, reference):
    dataset = load_wine()
    data, labels = dataset.data, dataset.target
    one_hot = np.eye(len(dataset.target_names))[labels]
    (out / "inputs").mkdir(parents=True)
    for subdir in ["cpu-products", "folds"]:
        (out / subdir).mkdir()
    np.savez(out / "dataset.npz", data=data, labels=labels)
    folds = StratifiedKFold(3, shuffle=True, random_state=41701)
    counts, predictions, witnesses = [], [], []
    for fold, (train, test) in enumerate(folds.split(data, labels), 1):
        scaler = StandardScaler().fit(data[train])
        x, z = scaler.transform(data[train]), scaler.transform(data[test])
        scores = {}
        for phase, left in [("fit", x), ("predict", z)]:
            name = f"wine-{fold}-{phase}"
            ordinary = linear_kernel(left, x)
            entry, row_checks = save_kernel(out, name, left, x.T, ordinary)
            witnesses.extend(row_checks)
            subprocess.run([reference, out / "exact-products", out / "inputs" / (name + ".bin")], check=True)
            rounded = np.fromfile(out / "exact-products" / (name + ".f64"), dtype="<f8").reshape(ordinary.shape)
            counts.append(dict(case=name, entries=ordinary.size,
                               changed=int(np.count_nonzero(rounded.view("u8") != ordinary.view("u8"))),
                               rational_witnesses=entry["witnesses"]))
            scores[phase] = (ordinary, rounded)
        def predict(train_kernel, test_kernel):
            return KernelRidge(alpha=1.0, kernel="precomputed").fit(train_kernel, one_hot[train]).predict(test_kernel)
        base, exact = [predict(a, b) for a, b in zip(scores["fit"], scores["predict"], strict=True)]
        usual = KernelRidge(alpha=1.0, kernel="linear").fit(x, one_hot[train]).predict(z)
        np.testing.assert_array_equal(usual.view("u8"), base.view("u8"))
        np.savez(out / "folds" / f"fold{fold}.npz", train=train, test=test, mean=scaler.mean_,
                 scale=scaler.scale_, baseline_scores=base, reference_scores=exact)
        ordered = np.sort(base, axis=1)
        gaps = ordered[:, -1] - ordered[:, -2]
        errors = np.abs(base - exact).max(axis=1)
        for index, gap, error, before, after in zip(test, gaps, errors, base.argmax(axis=1),
                                                    exact.argmax(axis=1), strict=True):
            predictions.append(dict(index=int(index), fold=fold, label=int(labels[index]),
                                    baseline=int(before), rounded=int(after), gap=float(gap),
                                    max_score_error=float(error), stable_by_gap=bool(gap > 2 * error)))
    predictions.sort(key=lambda row: row["index"])
    assert [row["index"] for row in predictions] == list(range(len(labels)))
    summary = dict(samples=len(labels), entries=sum(r["entries"] for r in counts),
                   different=sum(r["changed"] for r in counts),
                   min_gap=min(r["gap"] for r in predictions),
                   max_score_error=max(r["max_score_error"] for r in predictions),
                   passing=sum(r["stable_by_gap"] for r in predictions),
                   changed_predictions=sum(r["baseline"] != r["rounded"] for r in predictions),
                   baseline_correct=sum(r["baseline"] == r["label"] for r in predictions),
                   rounded_correct=sum(r["rounded"] == r["label"] for r in predictions),
                   rational_witnesses=sum(r["rational_witnesses"] for r in counts))
    save_csv(out / "witnesses.csv", witnesses)
    save_csv(out / "products.csv", counts)
    save_csv(out / "predictions.csv", predictions)
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    (out / "environment.json").write_text(json.dumps(dict(python=platform.python_version(), numpy=np.__version__,
             sklearn=sklearn.__version__, scipy=scipy.__version__, libraries=threadpool_info()), indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path, help="Result directory without a previous capture")
    parser.add_argument("reference", type=Path, help="Compiled runbooks/digits/all_kernel_products.cpp")
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        run(args.out.resolve(), args.reference.resolve())
