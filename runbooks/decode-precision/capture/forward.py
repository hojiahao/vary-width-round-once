"""Capture post-RoPE Q/K and pre-attention V in decoder-only GQA checkpoints.

Only the HuggingFace Llama and Qwen2 model configurations used in this study
are supported. Weights are losslessly expanded from BF16 to FP32. Attention
and the rest of the forward pass use FP32. This script does not benchmark GPU
inference. Cache positions include the current token, with no context padding.
"""
import argparse
import hashlib
import json
import mmap
import os
from pathlib import Path
import shutil
import struct
import time

import numpy as np
from tokenizers import Tokenizer


def from_bf16(words):
    return np.left_shift(words.astype(np.uint32), 16).view(np.float32)


class Checkpoint:
    def __init__(self, path):
        self.file = (path / "model.safetensors").open("rb")
        header_size = struct.unpack("<Q", self.file.read(8))[0]
        self.header = json.loads(self.file.read(header_size))
        self.base = 8 + header_size
        self.mapping = mmap.mmap(self.file.fileno(), 0, access=mmap.ACCESS_READ)
        self.config = json.loads((path / "config.json").read_text())

    def words(self, name):
        entry = self.header[name]
        if entry["dtype"] != "BF16":
            raise ValueError(f"unexpected weight dtype for {name}")
        return np.ndarray(entry["shape"], dtype="<u2", buffer=self.mapping,
                          offset=self.base + entry["data_offsets"][0])

    def weight(self, name):
        return from_bf16(self.words(name))

    def linear(self, x, name):
        result = x @ self.weight(name + ".weight").T
        if name + ".bias" in self.header:
            result += self.weight(name + ".bias")
        return result


def norm(x, weight, eps):
    return x * (1.0 / np.sqrt(np.mean(x*x, axis=-1, keepdims=True) + eps)) * weight


def rotary(x, cosine, sine):
    half = x.shape[-1] // 2
    a, b = x[..., :half], x[..., half:]
    return np.concatenate((a * cosine - b * sine, b * cosine + a * sine), axis=-1)


def attention(q, k, v):
    tokens, heads, d = q.shape
    group = heads // k.shape[1]
    result = np.empty_like(q)
    scale = np.float32(d ** -0.5)
    # Causal query blocks bound temporary memory while retaining a direct dense reference.
    key_positions = np.arange(tokens)
    for h in range(heads):
        kh = np.ascontiguousarray(k[:, h // group])
        vh = np.ascontiguousarray(v[:, h // group])
        for lo in range(0, tokens, 128):
            hi = min(lo+128, tokens)
            scores = (np.ascontiguousarray(q[lo:hi, h]) @ kh[:hi].T) * scale
            scores[key_positions[:hi][None, :] > key_positions[lo:hi, None]] = -np.inf
            scores -= scores.max(axis=-1, keepdims=True)
            np.exp(scores, out=scores)
            scores /= scores.sum(axis=-1, keepdims=True)
            result[lo:hi, h] = scores @ vh[:hi]
    return result.reshape(tokens, -1)


def swiglu(x, gate, up, down):
    out = np.empty_like(x)
    for lo in range(0, len(x), 256):
        part = x[lo:lo+256]
        g = part @ gate.T
        # Stable SiLU, equivalent to x*sigmoid(x).
        silu = g * np.exp(-np.logaddexp(0.0, -g))
        out[lo:lo+256] = (silu * (part @ up.T)) @ down.T
    return out


def forward(model, ids, attention_fn=attention, snapshot=None):
    cfg = model.config
    d = cfg["hidden_size"] // cfg["num_attention_heads"]
    heads, kv_heads = cfg["num_attention_heads"], cfg["num_key_value_heads"]
    layers = cfg["num_hidden_layers"]
    if cfg["model_type"] not in {"llama", "qwen2"} or cfg.get("use_sliding_window") or cfg.get("rope_scaling"):
        raise ValueError("unsupported model configuration")
    freq = 1.0 / np.power(np.float32(cfg["rope_theta"]), np.arange(0, d, 2, dtype=np.float32) / d)
    angle = np.arange(len(ids), dtype=np.float32)[:, None] * freq
    cosine = np.cos(angle)[:, None, :]
    sine = np.sin(angle)[:, None, :]
    x = from_bf16(model.words("model.embed_tokens.weight")[ids])
    times = []
    for i in range(layers):
        start = time.monotonic()
        base = f"model.layers.{i}."
        n = norm(x, model.weight(base+"input_layernorm.weight"), cfg["rms_norm_eps"])
        proj = base+"self_attn."
        q = rotary(model.linear(n, proj+"q_proj").reshape(-1, heads, d), cosine, sine)
        k = rotary(model.linear(n, proj+"k_proj").reshape(-1, kv_heads, d), cosine, sine)
        v = model.linear(n, proj+"v_proj").reshape(-1, kv_heads, d)
        if snapshot is not None:
            snapshot(i, q, k, v)
        x += model.linear(attention_fn(q, k, v), proj+"o_proj")
        n = norm(x, model.weight(base+"post_attention_layernorm.weight"), cfg["rms_norm_eps"])
        prefix = base+"mlp."
        x += swiglu(n, *[model.weight(prefix+key+"_proj.weight") for key in ("gate", "up", "down")])
        times.append(time.monotonic() - start)
    return norm(x, model.weight("model.norm.weight"), cfg["rms_norm_eps"]), times



def capture(model, meta, doc, ids, positions, output):
    layers = model.config["num_hidden_layers"]
    selected = {0, (layers-1)//2, layers-1}
    d = model.config["hidden_size"] // model.config["num_attention_heads"]

    def save(i, q, k, v):
        if i not in selected:
            return
        name = output / f"layer-{i:02}.npz"
        with name.with_suffix(".npz.part").open("wb") as target:
            np.savez(target, q=q[positions], k=k, v=v, pos=positions,
                     layer=np.array(i), model=meta["repo"], prompt=doc["prompt"],
                     split=doc["split"], score_scale=np.float32(d**-0.5), token_ids=ids,
                     capture_dtype="float32", weight_sha256=meta["files"]["model.safetensors"]["Sha256"])
        name.with_suffix(".npz.part").replace(name)

    _, times = forward(model, ids, snapshot=save)
    return times


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("corpus", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--tokens", type=int, default=1024)
    parser.add_argument("--long-prompt", default="test-fractions")
    parser.add_argument("--long-tokens", type=int, default=4096)
    parser.add_argument("--documents", nargs="+")
    args = parser.parse_args()
    meta = json.loads((args.checkpoint / "checkpoint.json").read_text())
    model = Checkpoint(args.checkpoint)
    tok = Tokenizer.from_file(str(args.checkpoint / "tokenizer.json"))
    docs = json.loads((args.corpus / "manifest.json").read_text())
    root = args.output / meta["repo"].split("/")[-1]
    root.mkdir(parents=True, exist_ok=True)
    for filename in ("config.json", "checkpoint.json"):
        shutil.copyfile(args.checkpoint / filename, root / filename)
    for doc in docs:
        if args.documents and doc["prompt"] not in args.documents:
            continue
        out = root / doc["prompt"]
        out.mkdir(exist_ok=True)
        target = args.long_tokens if doc["prompt"] == args.long_prompt else args.tokens
        source = (args.corpus / doc["file"]).read_bytes()
        if hashlib.sha256(source).hexdigest() != doc["sha256"]:
            raise ValueError("source changed since manifest was created")
        input_ids = tok.encode(source.decode(), add_special_tokens=False).ids
        ids = np.array(input_ids[:target], dtype=np.int32)
        if len(ids) != target:
            raise ValueError(f"{doc['prompt']} has only {len(ids)} tokens of {target}")
        positions = np.array([pos for pos in (63,127,255,511,1023,2047,4095) if pos < target])
        fingerprint = hashlib.sha256(ids.tobytes()).hexdigest()
        existing = out / "capture.json"
        if existing.exists():
            old = json.loads(existing.read_text())
            if old["token_ids_sha256_le_i32"] == fingerprint and all(
                (out / f"layer-{i:02}.npz").is_file() for i in old["layers"]
            ):
                print("already captured", meta["repo"], doc["prompt"], flush=True)
                continue
        print("starting", meta["repo"], doc["prompt"], len(ids), flush=True)
        begin = time.monotonic()
        times = capture(model, meta, doc, ids, positions, out)
        n = model.config["num_hidden_layers"]
        record = {"model":meta["repo"],"prompt":doc["prompt"],"split":doc["split"],
                  "total_text_tokens":len(input_ids),"tokens":len(ids),"pos":positions.tolist(),
                  "layers":[0,(n-1)//2,n-1],"input_sha256":doc["sha256"],
                  "token_ids_sha256_le_i32":fingerprint,"special_tokens_added":False,
                  "elapsed_s":time.monotonic()-begin,"per_layer_s":times,
                  "environment":{"numpy":np.__version__,"tokenizers":__import__("tokenizers").__version__,
                                 "openblas_threads":os.environ.get("OPENBLAS_NUM_THREADS")}}
        tmp = out / "capture.json.part"
        tmp.write_text(json.dumps(record,indent=2)+"\n")
        tmp.replace(existing)
        print("completed",meta["repo"],doc["prompt"],round(record["elapsed_s"],2),flush=True)


if __name__ == "__main__":
    main()
