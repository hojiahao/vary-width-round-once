# Trained-model captures and downstream checks

The experiment uses the published BF16 weights and tokenizers of HuggingFaceTB/SmolLM2-135M and Qwen/Qwen2.5-0.5B. It targets their causal full-attention configurations and 64-dimensional query and key heads. The NumPy frontend expands BF16 checkpoint values exactly to FP32, computes the full decoder in FP32, and saves grouped post-RoPE queries, post-RoPE keys and uncompressed values. NumPy, its BLAS backend and the Rust-backed Python tokenizers package are required. The ECS used numpy 2.5.5, tokenizers 0.22.2, a single OpenBLAS thread and little-endian x86-64. The independent checker implements dense attention and complex-valued RoPE in FP64.

Set `DATA` to a fresh output directory and `CACHE_DIR` to a directory with at least 1.4 GB free. The six input texts are standard documentation and Python library files. The [input manifest](corpus.json) pins their sizes and SHA-256 digests. The study used Ubuntu packages `bash 5.3-2ubuntu1`, `gzip 1.14-1~exp2ubuntu1.1`, `base-files 14ubuntu6.3` and `libpython3.14-stdlib 3.14.4-1ubuntu0.2`. Run from this directory on a system with matching files, or pass `--sysroot /path/to/extracted-packages` to read packages unpacked with `dpkg-deb -x`.

```sh
export OPENBLAS_NUM_THREADS=1
python3 prepare_corpus.py "$DATA/corpus"
python3 fetch.py smol "$CACHE_DIR"
python3 fetch.py qwen "$CACHE_DIR"
mkdir -p "$DATA/captures" "$DATA/validation" "$DATA/quality/qwen-target-calibrated"

for model in smol qwen
do
  python3 forward.py "$CACHE_DIR/$model" "$DATA/corpus" "$DATA/captures"
done
python3 validate_forward.py "$CACHE_DIR/smol" "$DATA/captures/SmolLM2-135M/cal-bash" "$DATA/validation/smol-forward.json"
python3 validate_forward.py "$CACHE_DIR/qwen" "$DATA/captures/Qwen2.5-0.5B/cal-bash" "$DATA/validation/qwen-forward.json"

python3 quality.py "$CACHE_DIR/smol" "$DATA/corpus" "$DATA/quality" "$DATA/quality/frozen-fit.json" --train
for model in smol qwen
do
  python3 quality.py "$CACHE_DIR/$model" "$DATA/corpus" "$DATA/quality" "$DATA/quality/frozen-fit.json"
  python3 quality.py "$CACHE_DIR/$model" "$DATA/corpus" "$DATA/quality" "$DATA/quality/frozen-fit.json" --tasks nll --modes direct3_bf16 direct4_bf16 channel4_bf16
done
TARGET="$DATA/quality/qwen-target-calibrated"
python3 quality.py "$CACHE_DIR/qwen" "$DATA/corpus" "$TARGET" "$TARGET/fit.json" --train
python3 quality.py "$CACHE_DIR/qwen" "$DATA/corpus" "$TARGET" "$TARGET/fit.json" --tasks nll --modes fixed online
python3 quality_summary.py "$DATA/quality"
```

The corpus has two calibration and four held-out documents. Each input text is tokenized once without additional special tokens. The first 1,024 tokens feed the capture, extended to 4,096 on test-fractions. Positions are indexed from zero. Each NPZ stores sampled Q at positions 63, 127, 255, 511 and 1,023, plus 2,047 and 4,095 on the long text. It stores full-length K and V. A query sees key positions from zero up to and including its own position. SmolLM2 uses query/KV counts 9/3 and layers 0, 14, 29. Qwen uses 14/2 and layers 0, 11, 23. The SHA-256 hashes, exact input IDs and per-layer times are available in each capture directory.

The downstream benchmark runs all 30 or 24 layers for every document and policy. It scores each of the 127 next tokens in four 128-token held-out prompts. Perplexity is the exponential of summed NLL divided by 508, evaluated separately per tokenizer. At each layer and time, the two matched policies give approximately half the KV groups native BF16 queries with midpoint 3-bit keys and the rest INT4 queries with full 4-bit keys. Counts match exactly within every layer and time. The current unquantized score is restored and values remain FP32. The fixed policy ranks groups by their calibrated difference in output MSE; odd-sized group quotas alternate with position. The online variant adds a single calibrated coefficient times a centered query quantization-error feature. The fit uses fifteen positions per calibration document and all layers. For transfer, layer and group indices map by nearest fractional depth and KV-head index. Separate target-model fits quantify the cost of transfer. The two standalone controls always use BF16 queries and fixed-width keys; the 3-bit version fits a scale per vector over eleven candidates. A third control uses per-channel INT4 keys with FP32 scales for each completed 32-token block, keeps the current incomplete block in FP32, and uses BF16 queries. All three provide distinct resource points. Per-channel results combine a change of scale axis and a recent full-precision tail.

The synthetic long-context forced-choice check places a red or blue fact at the beginning, fills with fractions-module text, and asks for the color at position 1,024. Both candidate answers are single tokens. The two trials are paired counterfactuals and do not represent a benchmark of long-context quality. Raw output saves input IDs, individual token NLLs or the two candidate logits. CPU execution does not provide deployment latency or GPU memory traffic.
