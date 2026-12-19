# Speculative acceptance measurement

Objective: find out empirically whether the Qwen2.5-0.5B draft model helps the
Qwen2.5-14B target on this machine, how often the draft is accepted, and how
long the draft should be, so the speculative flags are tuned from evidence
instead of guesswork.

Measured with `scripts/bench_speculative.py` against llama.cpp build
`bin/llama-b12284`, RTX 4060 Ti 16 GB, 16 CPU threads, Qwen2.5-14B-Instruct
Q4_K_M as target and Qwen2.5-0.5B-Instruct Q8_0 as draft.

## Specs

- **S1** Every number below comes from an observed run of the script; nothing
  is extrapolated or invented.
- **S2** A configuration that could not be measured is reported as not
  measured, with the exact reason and the command that would reproduce it.
- **S3** The script is read-only with respect to the production stack: it
  launches its own servers on spare ports or attaches to an existing one.
- **S4** Production defaults are only changed when the measurement clearly
  justifies it; otherwise the exact proposed change is written down instead of
  applied.

## Method

- Same prompt set for every row (three fixed seeds), synthetic long prompts
  grown with `/tokenize` until the target context is reached.
- `cache_prompt: false`, one request per row, `temperature = 0`.
- Per-request `timings` from `/completion` give prompt tok/s and generation
  tok/s; the `spec_decode_num_draft_tokens_total`,
  `spec_decode_num_accepted_tokens_total` and `spec_decode_num_drafts_total`
  counters from `/metrics` (deltas around each request) give the acceptance
  rate and the realised draft length.
- Acceptance rate = accepted draft tokens / generated draft tokens.
  Draft length = generated draft tokens / verification steps.

## The live stack does not run speculative decoding

`ps` shows the production master (`:8081`) launched with the draft model:

```
llama-server --model models/Qwen2.5-14B-Instruct-Q4_K_M.gguf --ctx-size 32768 \
  --flash-attn on --cache-type-k q8_0 --cache-type-v q8_0 --cont-batching \
  --threads 16 --n-gpu-layers 99 --parallel 1 --host 127.0.0.1 --port 8081 \
  --metrics --model-draft models/Qwen2.5-0.5B-Instruct-Q8_0.gguf \
  --spec-draft-n-max 5 --spec-draft-n-min 1 --spec-draft-p-min 0.75 \
  --n-gpu-layers-draft 99
```

but the build defaults `--spec-type` to `none`
(`llama-server --help`: `--spec-type ... (default: none)`), and
`LlamaServerManager.build_command()` never passes it. Consequences observed
directly:

- after real completions the spec counters stay at
  `spec_decode_num_draft_tokens_total 0`,
  `spec_decode_num_accepted_tokens_total 0`, `spec_decode_num_drafts_total 0`;
- the server log has no `draft acceptance` line in `print_timing`;
- `data/synap_server.log` still shows `common_speculative_init_result: loading
  draft model ...`, so the draft weights are loaded and occupy VRAM while the
  draft is never used.

In other words, gamma is not merely unmeasured: it is currently zero by
configuration, and the stack pays the draft model's memory cost for nothing.

## Results

### A. Matched comparison (same server settings, with vs without draft)

Measured on a spare `llama-server` on `:8091` with the same target model,
`--n-gpu-layers 12 --n-gpu-layers-draft 99 --ubatch-size 128`,
`--cache-type-k/v q8_0`, `temperature 0`, `n_predict 96` (32 at 32k).
Only 12 of the 14B layers fit on the GPU because the production master
occupies the rest, so **absolute tok/s are much lower than production**; the
with/without ratio and the acceptance rate are what matter here.

| ctx | mode | n_max | prompt_n | pp tok/s | tg tok/s | accept | draft len | acc/step |
|---|---|---|---|---|---|---|---|---|
| 256 | spec | 3 | 258 | 138.5 | 4.6 | 92.3% | 1.77 | 1.64 |
| 256 | spec | 5 | 258 | 106.6 | 5.9 | 92.3% | 1.77 | 1.64 |
| 256 | spec | 7 | 258 | 117.2 | 5.2 | 92.3% | 1.77 | 1.64 |
| 256 | baseline | 0 | 258 | 129.9 | 3.8 | - | - | - |
| 4096 | spec | 5 | 4108 | 128.7 | 2.2 | 93.5% | 1.72 | 1.61 |
| 4096 | baseline | 0 | 4108 | 128.9 | 1.4 | - | - | - |
| 4096 | spec, p_min 0.5 | 5 | 4108 | 90.0 | 2.1 | 68.8% | 2.46 | 1.69 |
| 32000 | spec | 5 | 32010 | 55.7 | 1.7 | 91.7% | 1.71 | 1.57 |
| 32000 | baseline | 0 | 32010 | 62.8 | 0.6 | - | - | - |

Speedup of generation (same context, same offload): 1.2-1.55x at 256,
1.57x at 4096, ~2.8x at 32000 (single run each; the 32k baseline is the
noisiest row).

### B. Production master as-is (full GPU, no speculative decoding)

| ctx | mode | prompt_n | pp tok/s | tg tok/s |
|---|---|---|---|---|
| 30000 | baseline | 30008 | 823.3 | 18.6 |
| short | baseline | 12-21 | 144 | 28.2 |

Production is faster in absolute terms because all layers are on the GPU;
these rows are the reference for what the hardware can do, not a comparison
against the draft.

### Observations

- Acceptance is high and stable: **91.7-93.5%** across 256, 4096 and 32000
  tokens of context. The 0.5B draft predicts the 14B target very well.
- The realised draft length is **~1.7-1.8 tokens per step even with
  `n_max` 3, 5 or 7**: `--spec-draft-p-min 0.75` truncates the draft before
  `n_max` binds. Changing `n_max` alone changes nothing.
- Lowering `p_min` to 0.5 raises the draft length to 2.46 but drops acceptance
  to 68.8%; accepted tokens per step barely move (1.69 vs 1.61) and tok/s does
  not improve. `p_min 0.75` is a reasonable setting.
- The draft costs ~0.5 GB of VRAM and a second model load even when disabled.

## Recommendation

Based on the numbers above:

1. **Enable it, don't leave it half-configured.** With ~92% acceptance and a
   1.2-2.8x generation speedup in matched runs, speculative decoding earns its
   0.5 GB. The exact change (proposed, not applied here because
   `src/inference/llama_server_manager.py` is outside this task's edit
   surface) is to append `"--spec-type", "draft-simple"` to the draft block in
   `LlamaServerManager.build_command()`:

   ```python
   if self.draft_model_path:
       command.extend([
           "--model-draft", self.draft_model_path,
           "--spec-type", "draft-simple",
           "--spec-draft-n-max", str(DRAFT_MAX),
           ...
       ])
   ```

   If that is not wanted, the honest alternative is to stop passing the draft
   model at all and reclaim the VRAM, rather than loading it with no effect.

2. **Keep `n_max 5`, `n_min 1`, `p_min 0.75`.** `n_max` does not bind at these
   acceptance levels, and `p_min 0.5` traded acceptance for draft length
   without a speedup. The roadmap target `gamma >= 0.65` is comfortably met
   (measured 0.92) once the flag is present.

3. **The `>30 tok/s` roadmap target is about the full-GPU stack**, which the
   production master already reaches without the draft at short context
   (28.2 tok/s) and would exceed with it; at 30k context production gives
   18.6 tok/s without the draft, so speculative decoding is most valuable
   exactly there.

4. **Caveat on the tok/s table:** the with/without comparison ran at
   `--n-gpu-layers 12` because the production master holds the GPU. Acceptance
   is hardware independent, but absolute tok/s must be re-measured on the full
   GPU before quoting them as production throughput.

## Reproduce

```sh
# short and 4k contexts, with and without draft, on spare ports
python3 scripts/bench_speculative.py --ctx 256,4096 --ngl 12 --ngl-draft 99

# tune the draft length
python3 scripts/bench_speculative.py --ctx 256 --modes spec --spec-n-max 3,5,7

# the live stack as-is (no launch, no restart)
python3 scripts/bench_speculative.py --attach 8081 --ctx 4096 --modes baseline
```
