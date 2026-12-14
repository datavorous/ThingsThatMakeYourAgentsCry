import csv
import math
from pathlib import Path

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer, DynamicCache

from rdp import rdp_indices


model_name = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"
device = "mps"
data_path = Path(__file__).resolve().parent.parent / "LiChao" / "data" / "input.txt"
prefill_lengths = [2048, 4096, 8192]
score_tokens = 128
keep_fractions = [0.5]
random_seeds = [1337, 1338, 1339, 1340, 1341]
anchors = list(range(16384, 16384 + 12 * 16384, 16384))
selection = "headwise"
result_file = "extrapolation_results.csv"


def cache_bytes(cache):
    return sum(
        tensor.numel() * tensor.element_size()
        for layer in cache.layers
        for tensor in (layer.keys, layer.values)
    )


def selected_cache(cache, indices, config):
    result = DynamicCache(config=config)
    indices = indices.to(device)
    for layer_index, layer in enumerate(cache.layers):
        gather_indices = indices[layer_index][None, :, :, None].expand(
            1, layer.keys.shape[1], indices.shape[-1], layer.keys.shape[-1],
        )
        result.update(
            layer.keys.gather(-2, gather_indices),
            layer.values.gather(-2, gather_indices),
            layer_index,
        )
    return result


def score_suffix(model, window, prefill_tokens, cache):
    retained_tokens = cache.get_seq_length()
    mask = torch.zeros(
        (1, 1, score_tokens, retained_tokens + score_tokens),
        dtype=torch.float32, device=device,
    )
    mask[:, :, :, retained_tokens:] = torch.full(
        (score_tokens, score_tokens), float("-inf"), dtype=torch.float32, device=device,
    ).triu(1)
    output = model(
        window[:, prefill_tokens:prefill_tokens + score_tokens],
        cache=cache,
        position_ids=torch.arange(prefill_tokens, prefill_tokens + score_tokens, device=device)[None, :],
        attention_mask=mask,
        use_cache=True,
        logits_to_keep=score_tokens,
    )
    nll_sum = F.cross_entropy(
        output.logits.float().reshape(-1, output.logits.shape[-1]),
        window[:, prefill_tokens + 1:prefill_tokens + score_tokens + 1].reshape(-1),
        reduction="sum",
    ).item()
    return nll_sum, cache_bytes(output.cache)


@torch.inference_mode()
def main():
    root = Path(__file__).resolve().parent
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    corpus = Path(data_path).read_text()
    tokens = tokenizer(corpus, add_special_tokens=False, truncation=False, verbose=False)["input_ids"]
    model = AutoModelForCausalLM.from_pretrained(
        model_name, dtype=torch.float16, attn_implementation="sdpa"
    ).to(device).eval()
    rows = []
    fields = [
        "method", "selection", "offset", "prefill_tokens", "keep_fraction", "random_seed",
        "retained_tokens", "score_tokens", "original_cache_bytes",
        "retained_cache_bytes", "final_cache_bytes", "nll_sum", "perplexity",
    ]
    experiment = (
        "beyond-trained-context extrapolation"
        if max(prefill_lengths) + score_tokens > model.config.max_position_embeddings
        else "native context"
    )
    print(
        f"TinyLlama on MPS; native context={model.config.max_position_embeddings}; "
        f"experiment={experiment}; stock RoPE unchanged; "
        f"data={data_path}; "
        f"prefills={prefill_lengths}, suffix={score_tokens}, anchors={len(anchors)}; "
        f"fixed-budget RDP-N; selection={selection}; {len(random_seeds)} random draws={random_seeds}. "
        "Memory measures retained KV tensors only.", flush=True,
    )
    with (root / result_file).open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        handle.flush()
        for prefill_tokens in prefill_lengths:
            for anchor_index, anchor in enumerate(anchors):
                window = torch.tensor(
                    [[tokenizer.bos_token_id] + tokens[anchor - (prefill_tokens - 1):anchor + score_tokens + 1]],
                    dtype=torch.long, device=device,
                )
                prefix_cache = DynamicCache(config=model.config)
                for start in range(0, prefill_tokens, 512):
                    prefix_cache = model(
                        window[:, start:min(start + 512, prefill_tokens)],
                        cache=prefix_cache, use_cache=True, logits_to_keep=1,
                    ).cache
                original_bytes = cache_bytes(prefix_cache)
                layer_count = len(prefix_cache.layers)
                head_count = prefix_cache.layers[0].keys.shape[1]

                def evaluate(method, fraction, indices, random_seed=""):
                    cache = selected_cache(prefix_cache, indices, model.config)
                    retained_bytes = cache_bytes(cache)
                    nll_sum, final_bytes = score_suffix(model, window, prefill_tokens, cache)
                    row = {
                        "method": method,
                        "selection": selection,
                        "offset": anchor,
                        "prefill_tokens": prefill_tokens,
                        "keep_fraction": fraction,
                        "random_seed": random_seed,
                        "retained_tokens": indices.shape[-1],
                        "score_tokens": score_tokens,
                        "original_cache_bytes": original_bytes,
                        "retained_cache_bytes": retained_bytes,
                        "final_cache_bytes": final_bytes,
                        "nll_sum": nll_sum,
                        "perplexity": math.exp(nll_sum / score_tokens),
                    }
                    rows.append(row)
                    writer.writerow(row)
                    handle.flush()

                evaluate("original", 1.0, torch.arange(prefill_tokens).expand(layer_count, head_count, -1))
                head_points = [layer.keys[0].to("cpu", torch.float32) for layer in prefix_cache.layers]
                if selection != "headwise":
                    layer_points = [points.transpose(0, 1).reshape(prefill_tokens, -1) for points in head_points]
                if selection == "shared":
                    shared_points = torch.cat(layer_points, dim=1)
                for fraction in keep_fractions:
                    keep_count = round(prefill_tokens * fraction)
                    if selection == "shared":
                        indices = rdp_indices(shared_points, keep_count).expand(layer_count, head_count, -1)
                    elif selection == "layerwise":
                        indices = torch.stack([rdp_indices(points, keep_count) for points in layer_points])
                        indices = indices[:, None, :].expand(-1, head_count, -1)
                    else:
                        indices = torch.stack([
                            torch.stack([rdp_indices(points, keep_count) for points in heads])
                            for heads in head_points
                        ])
                    evaluate("rdp", fraction, indices)
                    uniform = torch.linspace(0, prefill_tokens - 1, keep_count).round().long()
                    evaluate("uniform", fraction, uniform.expand(layer_count, head_count, -1))
                    for random_seed in random_seeds:
                        generator = torch.Generator(device="cpu").manual_seed(random_seed + anchor)
                        draw_layers = 1 if selection == "shared" else layer_count
                        draw_heads = head_count if selection == "headwise" else 1
                        draws = []
                        for _ in range(draw_layers * draw_heads):
                            interior = torch.randperm(prefill_tokens - 2, generator=generator)[:keep_count - 2] + 1
                            draws.append(torch.cat((torch.tensor([0, prefill_tokens - 1]), interior)).sort().values)
                        indices = torch.stack(draws).reshape(draw_layers, draw_heads, keep_count)
                        indices = indices.expand(layer_count, head_count, -1)
                        evaluate("random", fraction, indices, random_seed)
                del head_points, prefix_cache
                if selection != "headwise":
                    del layer_points
                if selection == "shared":
                    del shared_points
                print(
                    f"prefill={prefill_tokens} anchor={anchor} ({anchor_index + 1}/{len(anchors)}) complete; "
                    f"{len(rows)} rows saved", flush=True,
                )

    for prefill_tokens in prefill_lengths:
        print(f"\nPrefill={prefill_tokens}; PPL pools summed NLL and scored tokens", flush=True)
        print("Retention  Method    initial KV MiB  reduction %  final KV MiB  aggregate PPL", flush=True)
        for fraction in [1.0] + keep_fractions:
            methods = ("original",) if fraction == 1.0 else ("rdp", "uniform", "random")
            for method in methods:
                selected = [
                    row for row in rows
                    if row["prefill_tokens"] == prefill_tokens
                    and row["keep_fraction"] == fraction and row["method"] == method
                ]
                initial = sum(row["retained_cache_bytes"] for row in selected) / len(selected)
                original = sum(row["original_cache_bytes"] for row in selected) / len(selected)
                final = sum(row["final_cache_bytes"] for row in selected) / len(selected)
                ppl = math.exp(sum(row["nll_sum"] for row in selected) / sum(row["score_tokens"] for row in selected))
                print(
                    f"{fraction:9.2f}  {method:8} {initial / 2**20:14.2f} "
                    f"{100 * (1 - initial / original):12.2f} {final / 2**20:13.2f} {ppl:14.4f}",
                    flush=True,
                )
    print(f"Saved {root / result_file}", flush=True)


if __name__ == "__main__":
    main()
