# Replay of query and key precision on captured causal GQA

Each capture NPZ supplies q[P,H,D], k[T,Hkv,D], v[T,Hkv,D], positions `pos[P]`, and scalar model, prompt, split and layer labels. Queries and keys must already include the network's positional transformations. The default score multiplier is 1/sqrt(D), and `score_scale` can override it. An optional positive `window` restricts attention to that many tokens including the current token. Each sibling group of H/Hkv query heads uses a single KV head. Replay expects finite inputs representable by BF16, standard causal attention, and a shared value dimension D.

The four paths combine nested 3- or 4-bit historical keys with an INT4 or BF16 query. We repeat each comparison using the lower endpoint and the midpoint of each signed magnitude bin. A historical key has an FP32 step equal to its maximum absolute coordinate divided by seven. Its three-bit code stores a sign and the upper two magnitude bits. The one-bit refinement plane restores the nearest signed INT4 magnitude (ties round away from zero). With the midpoint rule, the lowest-magnitude bin reconstructs ±0.5 step according to its stored sign and the highest bin reconstructs ±6.5 steps. A zero-scale vector decodes to zero. Standalone baselines include an eight-level, midpoint INT3 quantizer with an independent per-key scale chosen by reconstruction SSE from eleven clipping factors, direct INT4 with a BF16 query, BF16 Q/K, and native source Q/K.

The INT4 query is encoded from its BF16-rounded value so that the query-only upgrade corresponds exactly to using BF16. Every candidate uses the original captured query and key for the current token. All routes use source V with double-precision accumulation, and compare with an FP64 evaluation of the unrounded source Q/K/V. The CSV reports squared output error before the output projection, squared reference norm, and logit SSE across the causal positions including the current score. The feature `history_k_scale_mean` only requires the scalar steps of visible historical keys. The features `q_mse`, `q_l2` and `q_peak_ratio` can be computed from the current query.

Read and stored bytes include the four-byte historical key scale and per-vector byte rounding for bit planes where applicable. Metrics exclude the common current key, V, alignment of GPU allocations, and real memory transactions. All nested routes retain full planes in the cache. A GQA group shares each key and can load the union of the planes required by its query heads. A sum across individual heads double counts these bytes. The FP64 CPU reference decodes the planes once and scores directly at each precision. It does not predict a speedup or measure the extra work of residual-dot-product kernels.

Build and run on a little-endian machine with C++17 and Python 3/NumPy:

```sh
g++ -std=c++17 -O3 -Wall -Wextra -pedantic replay.cpp -o /tmp/decode-precision-replay.bin
python3 validate.py RESULT_DIR/validation --binary /tmp/decode-precision-replay.bin
python3 batch.py CAPTURE_DIR RESULT_DIR/replay --binary /tmp/decode-precision-replay.bin
python3 ranking.py RESULT_DIR/replay RESULT_DIR/ranking
```

Use `--replace` in batch.py when source, executable or configuration changes. For fixture verification, run `python3 validate.py RESULT_DIR/validation STORIES260K_MULTIHEAD_ARCHIVE --binary /tmp/decode-precision-replay.bin`. The independent NumPy evaluator checks all 12 route rows, including aliases, for each query head on the 4 previous stories260K prompts and an odd-dimension synthetic windowed GQA capture.

The standalone signed INT3 sensitivity check in signed_int3.py uses all eight codes from -4 to 3 and can represent zero exactly. It fits a per-key clipping scale by minimizing source reconstruction SSE over eleven scales, using no query information. It consumes the same logical bytes as the midpoint eight-level INT3 baseline. Run it with `python3 signed_int3.py CAPTURE_DIR RESULT_DIR/validation/signed-int3.csv`. The optional `--real-captures CAPTURE_DIR` flag for validate.py adds an independent NumPy check of all 12 paths for every head at the final query position in the final layer of both models' held-out gzip document. ranking.py records how often the score/output ranking reverses, including reversals in which the normalized output error changes by at least 0.01.
