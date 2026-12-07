# Fresh A100 artifact replay

Commit `981c6489ffdcba4958d424cba8bb96541ae21b4b` was checked out and built in a fresh Ubuntu 24.04.4 container. The A100-SXM4-80GB was the same physical card as in the first NearSum run. This replay tests a fresh build and different NumPy, SciPy and OpenBLAS versions on that card. Both GEMM backends always transferred the complete host operands and returned the result to the host. The published NearSum configuration used an 8 GiB workspace. All three applications used four OpenBLAS threads. [Software versions](env.json) · [First process](../nearsum-a100/README.md)

## Results

| Application | Uniform (ms) | Fixed 8 (ms) | Fixed 32 (ms) | Mixed (ms) | NearSum (ms) | Median paired saving, mixed over NearSum (ms) |
|---|---:|---:|---:|---:|---:|---:|
| PPE354 | 31.283 | 36.707 | 31.749 | 31.281 | 32.368 | 1.171 |
| PPE3594 | 10388.216 | 10319.295 | 5485.003 | 5487.613 | 6553.786 | 1054.480 |
| BCSSTK14 | 211.630 | 211.144 | 206.744 | 210.978 | 246.857 | 35.987 |

Each time column is a median of seven randomized rounds after warmup. The last column takes the median of the within-round differences. The mixed policy finished before NearSum in all seven rounds for each input. Each product and both endpoints agreed bitwise for all five methods. An independent integer computation also checked every entry of the structural product. [Per-round comparisons](analysis/seconds-saved-per-round.csv) · [Output checks and medians](analysis/verified-summary.json) · [Full structural audit](run/bcsstk14/exact-audit.csv)

Three CPU tests covered exact-dot rounding against MPFR, CRT dot products and rectangular GEMM. For A1, each GPU policy reproduced all 1,581,924 expected results in an ordinary pass and in a second pass with 128-by-128 panels. For A2, the public generator recreated 51 inputs. Each round checked 512 references per input, across 11 rounds and four strategies. Summed per-input median times were 283.488, 247.018, 237.652 and 236.508 ms for uniform, fixed 8, fixed 32 and the historical frozen selector, respectively. All 2,244 measured calls matched their references. [CPU checks](a1/cpu-ctest.txt) · [Ordinary pass](a1/edges.csv) · [Panel pass](a1/panels.csv) · [A2 totals](a2/family-totals.csv)

## Timing and inputs

The direct GitHub clone timed out at 40 seconds. The repository was transferred as a Git bundle, and the checked-out revision matched the full public hash above. The four ELSES inputs and the NIST matrix downloaded from their public sources. The two A1 inputs were copied from an existing archive and verified against their original SHA-256 digests. A2 regenerated all 51 inputs and matched every digest in the public manifest before execution. [Case hashes](inputs.sha256) · [Input manifest](../../../matched/matched-inputs.csv)

The stage timings use wall-clock seconds. A2 generation includes input hashing. Its GPU stage includes a second hash check. The A3 solve stages include warmup, all seven rounds, and the post-measurement comparisons in the application driver. The per-round timings in the raw CSVs include the in-memory CPU solve, device transfers, GPU products and final interval validation. Hashing and bitwise comparison follow those timers. Independent post-run integer audits have their own stage times. The installed system BLAS initially used a reference implementation. All reported application times come from fresh, four-thread OpenBLAS runs. The final structural trial ran after A2 finished. Diagnostic rows identify the earlier trials separately. [Stage timings](stages.csv)

## Recalculate the results

Run the following commands from this directory. The paired analysis reads the A3 CSVs directly. The A2 validator checks input names, repetitions, policies and bitwise comparisons before recalculating the aggregate.

```sh
sha256sum -c SHA256SUMS
out=$(mktemp -d)
cp -R run "$out/run"
mkdir "$out/analysis"
cp ../nearsum-a100/analysis/verify_and_summarize.py "$out/analysis/"
python3 "$out/analysis/verify_and_summarize.py"
cmp analysis/verified-summary.json "$out/analysis/verified-summary.json"
cmp analysis/seconds-saved-per-round.csv "$out/analysis/seconds-saved-per-round.csv"
python3 ../../../matched/run_matched.py summarize \
  a2/rect-v1.csv a2/rect-v2.csv a2/rect-shape-test.csv --output "$out/matched"
cmp a2/family-totals.csv "$out/matched/family-totals.csv"
```
