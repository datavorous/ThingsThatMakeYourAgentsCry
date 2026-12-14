# RDP KV-cache experiments

Use simple PyTorch on this Mac's MPS GPU. Preserve README.md, AGENTS.md and LiChao/. No argparse, CPU fallback, tests, generic framework or verbose comments/docstrings. Keep settings plainly editable at the top of run.py. Implementation changes belong to a worker; the coordinator supplies this shared spec and runs/analyzes experiments.

## Model and inputs

TinyLlama/TinyLlama-1.1B-Chat-v1.0, Transformers 5.27.1, PyTorch 2.15.0, float16, SDPA, eval mode and inference_mode. Use the native subword tokenizer without truncation. The original corpus is LiChao/data/input.txt (Tiny Shakespeare). The second corpus is Project Gutenberg's Pride and Prejudice, downloaded from https://www.gutenberg.org/ebooks/1342.txt.utf-8 into RDPEviction/data/pride_and_prejudice.txt. No fine-tuning or weight changes.

An anchor is the corpus position of the first suffix input. A window is BOS + tokens[anchor-(prefill_tokens-1):anchor+score_tokens+1]. Across prefill lengths at the same anchor, all methods score the same next-token targets. The final target is predicted, not fed to the model.

TinyLlama's trained input context is 2048 tokens. Native confirmation uses prefix+suffix input counts <=2048. Experiments exceeding that are explicitly labeled extrapolation and use stock RoPE unchanged; their results do not establish usable native-context performance.

## RDP and controls

rdp.py exports rdp_indices(points, keep_count), with CPU float32 [tokens,features] points and sorted unique long token indices. Use fixed-budget RDP-N: keep endpoints, prioritize the segment whose interior point is farthest from its endpoint segment, keep that point and split, until exactly keep_count survivors remain. Use Euclidean point-to-segment distance with projection clamped to [0,1]. Equal endpoint vectors use ordinary point distance; empty-interior segments are leaves. Assume 2 <= keep_count <= len(points); no argument-validation or fallback branches.

Use cached post-RoPE keys. Shared geometry concatenates all layers and KV heads into one point per token. Layerwise geometry concatenates heads within each layer and selects independently per layer. Headwise geometry selects independently for each layer/KV-head key trajectory. Preserve all three measured variants in run.py.

Every eviction policy has the same exact retention budget, keeps the first/last cached token and chronological order, and gathers matching values with the keys. Uniform uses rounded linspace. Random uses seeded, unique interior permutations and must match the RDP selection granularity: one shared draw, one draw per layer, or one draw per layer/head. Five seeds are 1337 through 1341; each is combined with the anchor reproducibly. No suffix targets affect survivor selection.

Internally indices have shape [layers,kv_heads,keep_count]. Gather each layer's keys and values along the token axis with indices expanded to [1,kv_heads,keep_count,head_dim]. DynamicCache(config=model.config) and cache.update create independent smaller tensors; do not retain views of the full storage or mutate the reference prefix cache.

## Prefill and continuation

The original native experiments prefetched the prefix in one call. The later extrapolation implementation prefills in fixed 512-token chunks, evolving a fresh DynamicCache. Stop the last chunk exactly at prefill_tokens. Before eviction, physical cache positions match absolute positions, so standard model mask/position handling applies.

After eviction, score a teacher-forced suffix in one causal forward call. Query positions are arange(prefill_tokens,prefill_tokens+score_tokens); never substitute compressed cache length for rotary positions. Pass a 4D additive mask [1,1,score_tokens,retained_tokens+score_tokens], allowing all retained prefix keys and only suffix keys j<=i at suffix query i. Future suffix entries are -inf. New suffix KV states append normally and are not evicted during this measurement.

Discard prefill logits because they precede eviction. Feed window[:,P:P+S] and score window[:,P+1:P+S+1]. Compute summed cross entropy from float32 logits and true targets. Aggregate perplexity is exp(total NLL / total targets), including pooling across random seeds; never average perplexities directly. Batched float16 scoring can differ slightly from sequential decoding. The initial one-passage calibration differed by approximately 0.01 perplexity.

## Memory and evidence

KV bytes are the sum of numel*element_size for every layer's keys and values. Record original prefix bytes, retained bytes immediately after eviction, and final bytes after the suffix. These are policy KV tensor footprints, not process peak memory or model-weight savings. The full prefix is retained as an experimental reference.

Each CSV row contains method, selection (newer files), anchor offset, prefill tokens, retention fraction, random seed, retained tokens, scored targets, original/retained/final cache bytes, summed NLL and PPL. Flush each row. No metrics/config/history framework. Retain all completed raw CSVs, including failures.

summary.csv combines all trials. Negative rdp_vs_random_percent favors RDP. Paired uncertainty resamples passage-level differences between RDP mean NLL and the five-seed mean random NLL: NumPy generator seed 2026, 20000 bootstrap samples, 2.5/97.5 percentiles transformed back to relative PPL. Four-consecutive-passage block intervals are also recorded. Development intervals are exploratory and not corrected for searching configurations.

## Completed trial registry

Exact anchors and measurements are stored in each raw CSV.

| File | Corpus / role | Selection | Prefill | Scored suffix | Retention | Passages |
| --- | --- | --- | --- | --- | --- | --- |
| results.csv | Shakespeare initial run | shared | 1024 | 64 | 0.5 | 3 |
| batch_calibration.csv | Initial passage, batched scoring calibration | shared | 1024 | 64 | 0.5 | 1 |
| longer_results.csv | Shakespeare development | shared | 1024,1536,1792 | 128 | 0.25,0.5,0.75 | 12 per setting |
| holdout_1024_50.csv | Disjoint Shakespeare confirmation | shared | 1024 | 128 | 0.5 | 48 |
| holdout_1792_75.csv | Same confirmation targets, longer prefix | shared | 1792 | 128 | 0.75 | 48 |
| layerwise_results.csv | Original development anchors | layerwise | 1024,1536,1792 | 128 | 0.5 | 12 per setting |
| layerwise_holdout.csv | New disjoint Shakespeare confirmation | layerwise | 1792 | 256 | 0.5 | 48 |
| headwise_results.csv | Original development anchors | headwise | 1536,1792 | 128 | 0.5 | 12 per setting |
| headwise_holdout.csv | New disjoint Shakespeare confirmation | headwise | 1536 | 512 | 0.5 | 48 |
| novel_holdout.csv | Frozen cross-corpus replication | headwise | 1536 | 512 | 0.5 | 80 |
| extrapolation_results.csv | Shakespeare, beyond trained context | headwise | 2048,4096,8192 | 128 | 0.5 | 12 per setting |

Development anchors start at 16384 with spacing 8192. Shared confirmation anchors start at 131072 with spacing 4096. Layerwise confirmation uses their disjoint midpoints starting at 133120. Headwise confirmation uses 48 whole-body windows greedily allocated from gaps outside every earlier prefix/target interval. The novel configuration and its first 80 consecutive 2048-token body windows were frozen before observing the headwise confirmation scores, with no chapter selection or retuning. Extrapolation anchors start at 16384 with spacing 16384; they are exploratory, not a new held-out sample.

The two shared development wins failed confirmation. Layerwise/headwise Shakespeare confirmation produced tiny numerical gains with intervals spanning a tie. The frozen novel replication produced a 0.851% headwise RDP gain over matched random, with paired/block intervals excluding zero. Stock-model 4K/8K perplexity degraded severely; report those separately even when relative RDP gains look large.

## Current script defaults

run.py currently reproduces the extrapolation sweep: Shakespeare, headwise, prefixes [2048,4096,8192], suffix 128, half retention, 12 anchors and five random seeds, writing extrapolation_results.csv. Native novel replication uses data_path=data/pride_and_prejudice.txt, prefixes=[1536], suffix=512, half retention and anchors=range(1535,1535+80*2048,2048). All are ordinary top-level settings; no CLI is required.
