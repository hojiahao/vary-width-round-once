# Independent linear-kernel decision audit

[Protocol](protocol.md) · [UCI Wine](https://doi.org/10.24432/C5PC7J)

Use Python 3.12, NumPy, SciPy, scikit-learn and threadpoolctl. From the repository root run the following commands on a CPU with Boost headers installed.

```sh
c++ -O3 -std=c++17 -Iinclude runbooks/digits/all_kernel_products.cpp -o /tmp/wine-exact-products
python runbooks/wine/audit.py runs/wine /tmp/wine-exact-products
```

The output includes both sets of score vectors, the fold assignment, all six Gram matrices for each arithmetic mode, binary64 operands, rational witnesses, the software environment and a summary. Use a fresh output directory on replay.
