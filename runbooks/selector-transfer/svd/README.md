# Verified thin SVD on two surveying matrices

[Study protocol](PROTOCOL.md) fixes the two inputs, five GPU policies, execution
order, endpoints and acceptance checks. [Enclosure derivation](CERTIFICATE.md)
identifies every product and the bound used for each ordered singular value.
The two inputs both have shape 1033 by 320. Disk parsing and cross-strategy
audits take place outside timed application calls.

The example below assumes the shared study's calibrated CUDA library and
model are already built. Set the study directory to a fresh location when
collecting a new independent timing session. The runner opens the timings
files in exclusive mode to protect the original data.

```bash
study=/data/coding/ozaki-study-30604
source_dir="$study/repo/runbooks/selector-transfer/svd"
mkdir -p "$study/results/svd/inputs" "$study/build"
for name in well1033 illc1033; do
    curl --fail --location \
        "https://math.nist.gov/pub/MatrixMarket2/Harwell-Boeing/lsq/$name.mtx.gz" \
        --output "$study/results/svd/inputs/$name.mtx.gz"
done
g++ -std=c++17 -O2 -fPIC -shared -frounding-math -ffp-contract=off -fno-fast-math \
    "$source_dir/certificate.cpp" -o "$study/build/svd-certificate.so"
flock "$study/gpu.lock" bash "$source_dir/run.sh" "$study" 4
python3 "$source_dir/summarize.py" "$study/results/svd"
```

The CSVs contain per-call wall times, actual choices and counts of bitwise
comparisons. The reference NPZs contain LAPACK factors, products, and both
interval endpoints. The audit JSONs contain complete rational-arithmetic
spot checks and comparisons to the second LAPACK driver.
