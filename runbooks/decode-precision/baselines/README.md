# Quantizer quality comparisons on captured models

Run the commands below from this directory with NumPy and SciPy installed. DATA points to the study's root. The captures contain only original causal attention (no sliding window or logit soft cap). Historical values and the current-token score retain source precision in every replay. Report hardware time only from an independent GPU benchmark.

```sh
OPENBLAS_NUM_THREADS=1 python3 batch.py "$DATA"
OPENBLAS_NUM_THREADS=1 python3 matched_query.py "$DATA"
```

The first command reads three fixed random seeds. It measures a zero-center RaBitQ estimator, the spherical Lloyd–Max TurboQuant-MSE estimator at 2/3/4 bits, and the TurboQuant product estimator at the same nominal widths. The product includes the extra residual scalar. The output includes per-group row bytes, a separately charged shared rotation/projection and codebook, value bytes, and normalized output errors. Estimated logits are computed with BF16-rounded queries via score-equivalent reconstruction in FP64. The direct estimator and its reconstructed representation are compared internally. Shared table costs assume cross-head reuse and must be charged again if an implementation stores a different transform per head. A GPU kernel need not materialize this reconstruction.

The second command requires the completed policy/selected_actions.csv. It measures a fixed three-bit TurboQuant-MSE key using the exact BF16/INT4 query allocation of the frozen layer-static two-action policy. Keys use 28 bytes per 64-dimensional token and group, including a four-byte norm. This diagnostic compares history payload and the number of high-precision queries. It does not price the rotation or infer runtime.
