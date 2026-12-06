# Control API

Base: `http://127.0.0.1:<port>/api/v1` — loopback only. Every request needs
`Authorization: Bearer <session-token>`; the WebSocket
(`GET /api/v1/events`) takes `{"token":"…"}` as its first frame.

Errors: `{"error": "message", "detail": "debug detail"}`.

## Core

| Method & path | Purpose |
|---|---|
| GET `/status` | app identity: `version`, `commit`, `date`, `goos`/`goarch`, `api`, `data_dir` |
| GET `/hardware[?refresh=1]` | detected hardware + backend recommendation |
| GET `/settings` / PUT `/settings/{key}` | key-value settings (`{"value":"…"}`) |
| GET `/logs/files`, GET `/logs/tail?name=` | log files, redacted tails |

## Hugging Face

| Method & path | Purpose |
|---|---|
| GET `/hf/search?q=&sort=&limit=&kind=` | repo search (sort: downloads, likes, trending, lastModified). `kind=all` (what the app uses) merges GGUF repos with image/video generators — diffusers bundles, single-file / ComfyUI safetensors repos (`diffusion-single-file`, `comfyui` tags), repos tagged text-to-image / text-to-video / image-to-video, and, for a non-empty query, untagged repos whose files are GGUF or generator weights — into one deduplicated list, and still answers if some sources fail. A pasted Hugging Face URL or `owner/name` is looked up directly and listed first. `kind=llm` (default) is GGUF only, `kind=diffusion` is generators only. Results include `modalities`, `mtp`, `embedding` (`embedding`\|`reranker`) and `diffusion` (`image`\|`video`\|`both`) when detectable |
| GET `/hf/repo/{author}/{name}` | repo detail + `plan` (see below) + `modalities` + `mtp` + `embedding` + `diffusion` + model card. The older `groups` / `projectors` / `drafts` / `diffusion_groups` fields are still returned |
| GET/PUT/DELETE `/hf/token` | token status / store in OS keychain / remove |

### Download plan

`plan` describes a repository as components the user can include or leave out,
each with one option per stored precision, so a client can offer "pick what you
want, then confirm" instead of "download every variant":

```json
{"kind": "chat|generator",
 "components": [{
   "id": "model", "role": "model", "label": "Model", "short": "", "hint": "…",
   "selected": true,            // included by default
   "experimental": false,       // off until the matching feature is enabled
   "default": "<option id>",
   "follow_precision_of": "",   // a drafter tracks the model's precision
   "options": [{
     "id": "…", "label": "Q4_K_M", "variant": "", "precision": "q4_k_m",
     "bits": 4.58, "class": "quant|full|fp8|int8|4bit", "kind": "",
     "tags": ["3 parts"], "total_bytes": 0, "est_memory_bytes": 0,
     "recommended": true, "warn": "",   // warn: unlikely to load, still selectable
     "packed": false,                   // ComfyUI-only quantization pack (scaled FP8, INT8 convrot, NVFP4, AWQ, W6A8)
     "files": [{"path": "…", "size": 0, "part": 0, "dest": ""}]}]}],
 "notes": ["…"]}
```

Chat repositories yield `model` (one option per quantization or split set),
`projector` (one option per mmproj precision; llama.cpp loads one projector per
model) and `drafter`. Generator repositories yield `model`, `vae`, text encoders
(`t5xxl`, `clip_l`, `clip_g`, `llm`), `clip_vision`, `tokenizer` and optional
`controlnet` / `esrgan` / `lora` / `taesd`. Precision comes from the file name
(`fp16`, `bf16`, `fp8`, `int8`, GGUF quant). Packs stable-diffusion.cpp is known
to reject (scaled FP8, INT8, 4-bit, W6A8/AWQ/GPTQ packs) and multi-file sets carry a `warn`; when every build of a part is a pack, `notes` says the model will probably not run in stable-diffusion.cpp. A
repository's diffusers folders (`unet/`, `vae/`, …) become their own components,
off by default when single-file weights exist.

## Downloads

| Method & path | Purpose |
|---|---|
| GET `/downloads` | queue with per-file progress |
| POST `/downloads` | enqueue `{kind,label,repo,group,files:[{path,size,url?,dest?}]}`. Files are saved flat under `models/<owner>--<repo>/<group>/`; files that would share a name (`vae/model.safetensors`, `unet/model.safetensors`) keep their repo folders, and `dest` pins a folder-relative path. Two files that would land on the same path are rejected. For `plan:"generator"` each file's `role` (`model`, `vae`, `t5xxl`, …) and the repository's `diffusion` kind are recorded in `.openinfer-download.json` next to the files, so the library lists the model (and wires the VAE / text encoders) even for an architecture whose tensor names it does not know |
| POST `/downloads/{id}/pause|resume|cancel|retry` | control |
| POST `/downloads/{id}/reorder` | `{"position":n}` |
| DELETE `/downloads/{id}` | remove record + partials |

Events: `download.progress` (bytes, speed, ETA), `download.state_changed`.

## Library & models

| Method & path | Purpose |
|---|---|
| GET `/models` | all models (favorites first), including backend-computed `ui_summary` (`kind`, `badges`, `is_looped`, `loop`, `has_engram`, `engram`, `has_mtp`, `nextn_predict_layers`, `min_runtime_build`, `can_chat`, `is_image_gen`) |
| POST `/models/scan` | rescan registered directories |
| POST `/models/import` | `{"path": "/…/file.gguf"}` copy into managed `models/local--…/files/` (plus same-dir shards/mmproj), then scan |
| GET `/models/{id}` | model + presets + live instance |
| PATCH `/models/{id}` | `alias` (library display name; empty rejected), favorite, notes, pinned_runtime, pinned_backend |
| DELETE `/models/{id}` | two-phase: first call returns `paths`; re-call with `?confirmed=1&delete_files=1` |
| GET/POST `/models/{id}/presets`, PUT/DELETE `…/presets/{pid}` | load presets |
| GET/POST/DELETE `/directories[/{id}]` | extra model directories |

Events: `library.scanned`, `library.model_imported`, `library.model_updated` (`id`, `alias`).

## Loading & instances

| Method & path | Purpose |
|---|---|
| POST `/models/{id}/preview` | resolved command, resolutions, warnings — nothing started |
| POST `/models/{id}/estimate` | projected memory: weights, Engram (`engram_bytes`, resolved `engram_offload` `ram\|ssd\|gpu`, auto `engram_recommended` `ram\|ssd`, `engram_reason`), built-in MTP (`has_mtp`, `nextn_predict_layers`), draft, mmproj, KV (loop-aware: expands `[loop.start, loop.end)` by `loop.count` and returns `physical_layers`, `effective_kv_layers`, `loop_kv_bytes`), compute, media, overhead; independent `gpu_bytes`/`cpu_bytes` vs `gpu_budget_bytes`/`cpu_budget_bytes` (`fits_gpu`/`fits_cpu`/`fits`); `offload_fraction` for custom layer offload; `budget_kind` is `VRAM+RAM`, `VRAM`, `RAM`, or `unified RAM` |
| GET `/models/{id}/draft-candidates[?filter=0\|1]` | draft picker list; filter on (default / `load.filter_incompatible_drafts`) returns only speculative sidecars (mtp-/gemma4-assistant/eagle3-/dflash-/dspark-); filter off returns all other library models |
| POST `/models/{id}/load` | start (LoadSettings JSON; all fields optional). Engram offload (for models with Per-Layer / Engram lookup tables such as Qwen 4 when the selected llama.cpp runtime advertises `--lazy-mode`): `engram_offload` (`auto\|ram\|ssd\|gpu`; default `auto` picks `ram` if system RAM can accommodate the resident table, else `ssd` hot-load via `--lazy-mode on --load-mode mmap`; `ram` emits `--lazy-mode off --override-tensor <pat>=CPU`; `gpu` emits `--lazy-mode off --override-tensor <pat>=<GPU>`). Speculative / built-in MTP: `draft_model`, `draft_max`, `draft_min`, `draft_p_min` (`0..1`, emits `--spec-draft-p-min` / `--draft-p-min`), `spec_type` (set `spec_type: "draft-mtp"` with empty `draft_model` for fused built-in MTP heads). Embedders: `embedding` (bool; auto-true for detected embedders), `pooling` (`none\|mean\|cls\|last\|rank`; empty = model default; rerankers prefer `rank`). Emits `--embedding` / `--pooling` when the runtime advertises them. Block-diffusion models (`is_diffusion`, e.g. DiffusionGemma) launch `llama-diffusion-gemma-visual-server` beside the runtime with an OpenAI-compatible shim instead of `llama-server`. Muse Glimmer (`muse-glimmer`, including text-only OID quants): auto `--jinja` and `--chat-template-kwargs {"reasoning_strength":"low"}` so thought splits into `reasoning_content` and the answer can stream before `max_tokens` is spent. Override with `jinja` / `chat_template_kwargs`. Chat templates that can keep prior-turn reasoning (`metadata.reasoning.can_preserve`: `preserve_thinking` / `preserve_reasoning` / `clear_thinking`) default `reasoning_preserve` on (`--reasoning-preserve`; older runtimes get the equivalent `chat_template_kwargs`). Override with `reasoning_preserve`. Expert/perf: `threads_batch`, `cont_batching`, `cache_reuse`, `prio`, `poll`, `numa`, `fit`, `kv_offload`, `op_offload`, `kv_unified`, `swa_full`, `cpu_moe`, `n_cpu_moe`, `main_gpu`, `device`, `split_mode`, `tensor_split`, `no_warmup`, `raw_args` |
| POST `/models/{id}/unload[?force=1]` | graceful / forced stop |
| POST `/models/{id}/restart` | reload with settings |
| GET `/models/{id}/logs` | redacted log tail |
| GET `/models/{id}/activity` | latest `/slots` snapshot (busy, tokens, tok/s) |
| GET `/models/{id}/diagnostics[?redact_home=1]` | full failure report |
| GET `/instances` | live instances with state machine state |

Events: `instance.state_changed`, `instance.updated`, `instance.activity`,
`instance.log`.

## Runtimes

| Method & path | Purpose |
|---|---|
| GET `/runtimes` | installed builds + `build_number` + `supports_looped` (b12600+) + `supports_engram_offload` (`--lazy-mode`) + capabilities + pinning |
| GET `/runtimes/releases[?backend=]` | official releases with scored asset matches |
| POST `/runtimes/install` | `{tag, asset, backend}` — async, progress via events |
| POST `/runtimes/import` | `{path}` custom llama-server executable or archive (`.zip` / `.tar.gz` / `.tgz`) |
| POST `/runtimes/{id}/preferred`, `/health` | |
| GET `/runtimes/{id}/capabilities` | parsed caps + raw help + version output |
| GET `/runtimes/{id}/tools` | sibling binaries (`llama-quantize`, `llama-imatrix`, `llama-gguf-split`) + parsed flags + advertised ftypes |
| DELETE `/runtimes/{id}` | refused while pinned by models |

## Quantization

GGUF → GGUF jobs driven by the selected runtime’s `llama-quantize` /
`llama-imatrix`. HTTP is async: `POST /quantize/jobs` returns **202** and a
job id. Preview remains a cheap internal estimate; queued jobs verify output
size with `llama-quantize --dry-run` when the runtime advertises it.

| Method & path | Purpose |
|---|---|
| GET `/quantize/types?runtime_id=` | ftypes with band, bpw, imatrix policy, plus tool catalog |
| GET `/quantize/from-hf/preview?repo=` | probe a Hugging Face safetensors repo: compatible, architecture, weight dtype, download/GGUF/disk estimates, reuse if a matching high-precision GGUF is already in the library |
| POST `/quantize/preview` | estimated size, VRAM/RAM/disk fit, warnings, companions, recommended ftype. Body is a `Request` |
| POST `/quantize/jobs` | start `quantize` \| `imatrix` \| `combine_imatrix` \| `adaptive_quantize` \| `from_hf`. Returns 202 `{id, job}` |
| GET `/quantize/jobs` | recent jobs |
| GET `/quantize/jobs/{id}` | job + redacted log tail |
| POST `/quantize/jobs/{id}/pause` | stop tools and free the GPU; Dynamic checkpoints and the repaired source copy are kept. Queued jobs pause immediately |
| POST `/quantize/jobs/{id}/resume` | re-queue a paused job. Dynamic work continues from the last checkpoint; classic `llama-quantize` restarts that tool |
| POST `/quantize/jobs/{id}/cancel` | KillTree; incomplete dest GGUF is deleted. Paused jobs are abandoned without starting |
| DELETE `/quantize/jobs/{id}` | remove a queued, paused, or finished job from history (not running/pausing). Library GGUFs are kept |
| POST `/quantize/jobs/clear-history` | delete complete/failed/canceled jobs; paused and queued jobs are kept; returns `{removed}` |
| GET `/quantize/imatrices?model_id=` | reusable importance matrices |
| POST `/quantize/imatrices/import` | `{path, source_model_id, dataset_label}` copies into managed storage |
| DELETE `/quantize/imatrices/{id}[?delete_file=1]` | forget (+ optional file delete) |

`Request` fields (unknown JSON keys are rejected): `kind`, `runtime_id`,
`source_model_id`, `hf_repo`, `ftype`, `output_name`, `threads`, `allow_requantize`,
`leave_output_tensor`, `pure`, `keep_split`, `output_tensor_type`,
`token_embedding_type`, `tensor_types`, `tensor_type_file`, `imatrix_id`,
`generate_imatrix`, `calibration_path`, `calibration_preset`
(`quick`\|`standard`\|`thorough`\|`research`), `chunks`, `chunk_skip`, `gpu_layers`,
`parse_special`, `process_output`, `combine_imatrix_ids`,
`delete_intermediates`, `keep_imatrix`, `quantize_projector`,
`projector_ftype`, `copy_projector`, `draft_model_id`, `quantize_draft`,
`draft_ftype`, `effort` (`fast`\|`profiled`\|`deep`, default `profiled`),
`quant_tier` (`q5`\|`q4`\|`q3`\|`q2`\|`custom`, default `q4`),
`adaptive_mode` (deprecated alias for `effort`), `adaptive_preset` (deprecated;
translated to `target_bpw`), `target_bpw`, `target_bytes`,
`prior_weight`, `acknowledge_requantize`,
`acknowledge_experimental`, `unload_first`.

`quant_tier` selects the OpenInfer Dynamic compression tier. A named tier
overrides `target_bpw` with the tier's bits-per-weight and clears
`target_bytes`; `quant_tier=custom` targets an explicit `target_bytes` (which
must be positive). An empty `quant_tier` defers to `target_bpw`/`target_bytes`
for backward compatibility. Tier → BPW:

| `quant_tier` | target BPW | notes |
|---|---|---|
| `q5` | 5.5 | highest Dynamic quality |
| `q4` (default) | 4.5 | balanced |
| `q3` | 3.5 | compact |
| `q2` | 2.5 | smallest |
| `custom` | — | explicit `target_bytes` |

For `kind=adaptive_quantize`, omitting `quant_tier`, `target_bpw`,
`target_bytes`, and `adaptive_preset` uses the default size goal of **4.5 BPW**
(the `q4` tier). `target_bytes`, when supplied (or `quant_tier=custom`),
overrides the BPW target.

`kind=from_hf` converts a Hugging Face **BF16/F16/F32 safetensors** repo to a
library GGUF. Convert detects the graph from `config.json` and tensor names,
maps it onto a llama.cpp `general.architecture` (from llama.cpp
`MODEL_ARCH_NAMES`), and fail-closes if llama.cpp has no loader or the weight
layout cannot be emitted (MLA, packed Qwen3-Next, RWKV/Mamba, Gemma 4
mixture-of-experts, altup outside Gemma 3n). Gemma 3n and dense Gemma 4
(per-layer embeddings, AltUp, LAuReL) are mapped natively. Hugging
Face class names are not allowlisted — Mistral/Mixtral write GGUF `llama`
because that is the loader llama.cpp uses. Vision weights are skipped so the
GGUF is language-only. Then the same quantize / OID path runs as a library
source. `hf_repo` is
`author/model`. Probe with `GET /quantize/from-hf/preview?repo=` before
downloading: NVFP4 / GPTQ / AWQ / unknown architectures fail closed. The
high-precision GGUF is kept if the later quantize step fails. Snapshot files
are stored under the Hugging Face cache (not `models/`) and deleted after a
successful convert. If the library already has an F32/F16/BF16 (or Q8) with
`source_repo` equal to that id, download+convert is skipped.

I-quants that require an imatrix: `IQ1_*`, `IQ2_*`, `IQ3_XXS`, `Q2_K`,
`Q2_K_S`. Mixed-precision jobs use `kind=adaptive_quantize` and are labeled
after their compression tier: **OID-Q5_K_XL** (q5, ~5.5 bpw) /
**OID-Q4_K_XL** (q4, ~4.5 bpw, IQ4_XS-class size) /
**OID-Q3_K_XL** (q3, ~3.5 bpw, Unsloth UD-Q3_K_XL-class size) /
**OID-Q2_K_XL** (q2, ~2.5 bpw) — OpenInfer Dynamic, not Unsloth `UD-`.
`quant_tier` selects the size goal and the OID label is derived from it: named
tiers map directly (`q4` → `OID-Q4_K_XL`), and `quant_tier=custom` maps the
achieved bits-per-weight to the nearest tier (≥5 → Q5, ≥4 → Q4, ≥3 → Q3, else
Q2). The result JSON carries `quant_tier`. The mix is architecture-general: dense
FFN up/gate/down on compact stays `IQ3_S` (same bytes as Unsloth `Q3_K`);
`attn_gate` is treated as FFN-like bulk, not attention. Compact typically
keeps `IQ3_S` on `attn_q` / `attn_gate` (Unsloth used `Q2_K` on a middle
band). The aggressive SKU (**OID-Q2_K_XL**, q2)
keeps dense `ffn_gate` at `IQ3_S` (Unsloth never goes below `Q3_K` there),
uses confidence-weighted per-model activation evidence to place `IQ4_XS` on
sensitive `ffn_down` layers, and only harvests `attn_q` / `attn_gate` to
`Q2_K` if the byte budget requires it. ZD drives cliff protection while
adjacent-layer CosSim only smooths noisy FFN evidence. Never `IQ2_*` on dense FFN. High-importance and
first/last layers keep `IQ3_S` or higher on dense FFN. Embeddings and output
stay `Q6_K`. MoE expert bulk still floors at `IQ3_XXS`. attn_v / output / MLA
`attn_*_b` stay high. Each OID GGUF writes a sidecar `.oid-plan.json`
(inspectable tensor map). `llama-imatrix` uses `--ctx-size` up to 4096 when
advertised (adaptive / thorough / research) if the calibration file fills at
least four unique windows; shorter files drop to 2048/1024/512 so the matrix
is not two windows looped hundreds of times. `--chunks` is also capped at
4× unique windows. The bundled deterministic corpus is a mixed, original set of several million
estimated tokens across prose, facts, code, multilingual, structured
tool-call, long-context, chat, and refusal-adjacent/direct-answer coverage,
with expanded lexicons and per-domain templates so nearby records do not
share the same 5-gram frames. It is
split before rendering into disjoint calibration, search, and validation
partitions with a provenance manifest. Calibration plus original fact cards is wrapped
in the source GGUF’s chat special tokens (ChatML, Llama 3, Gemma, Mistral,
Phi-3, or Harmony/Glimmer `<|start|>user<|message|>…`) so `--parse-special`
sees the same role tokens as Chat. Calibration records are round-robined by
domain into one mixed `llama-imatrix` pass — averaging three overfitted
domain matrices is not the same as mixed activations. Custom
`calibration_path` is wrapped as one file.
The planner combines confidence-weighted evidence with architecture-neutral
fallbacks and enforces SwiGLU within the byte budget. Preview
includes an `adaptive` object with the tensor mix and estimated size. Dynamic
jobs always generate an importance matrix when `llama-imatrix` is present
and force `parse_special` and `process_output` so the output tensor is
included in the matrix. Standalone imatrix jobs still leave `process_output`
to the request.

`effort` selects the optimization depth of a Dynamic
(`kind=adaptive_quantize`) job:

| `effort` | What it does |
|---|---|
| `fast` | heuristic solve + mandatory 2-chunk KLD gate |
| `profiled` (default) | exact-loss table + per-role sensitivity probes (2-chunk KLD each) calibrating the solver + 4-chunk KLD validation |
| `deep` | exact-loss table + per-role sensitivity probes (4-chunk KLD each) calibrating the solver + 8-chunk KLD validation |

Sensitivity probes quantize one tensor role at a time (attention Q/K/V/O,
FFN gate/up/down, embeddings, output head, ...) to an aggressive rung with
everything else at Q8_0 and measure the KLD cost of each on the run's own
validation corpus. The solver then allocates bits between roles on those
measurements rather than on fixed priors. Roles below 0.2% of the weights
are pinned to top fidelity and skipped.

Every effort validates the quantized model against the source before it is
published. Default KLD gates scale with `target_bpw` / the named quant tier:
a Q5 job still uses mean ≤ 0.15 and p95 ≤ 1.0; a Q3 job uses a Q3 bar
(mean ≤ 2.0, p95 ≤ 16). Exceeding a gate is a **warning** on the job
(`gates_pass=false`); the GGUF is still added to the library. Only a failed
quantization (corrupt output, missing tools, cancelled job) fails the job.

Dynamic runs checkpoint each completed stage and can resume from the first
unfinished stage without repeating recorded measurements. They retain working
artifacts until a successful publish; allow substantial scratch disk for
anchors, candidate GGUFs, calibration data, baseline logits, and (for
`profiled`/`deep`) the Q8_0 background model the sensitivity probes share.

Deprecated compatibility fields: `adaptive_mode` is an alias for `effort`
(same three values; an explicit `effort` wins). `adaptive_preset` is
translated to `target_bpw` and the result carries a deprecation warning:

| `adaptive_preset` | `target_bpw` | OID label (achieved-BPW tier) |
|---|---|---|
| `quality` | 6.0 | OID-Q5_K_XL |
| `balanced` | 4.5 | OID-Q4_K_XL |
| `compact` | 3.8 | OID-Q3_K_XL |
| `aggressive` | 3.0 | OID-Q3_K_XL |

Adaptive job results report the effort, gate outcomes with measured values,
the measurements, the sidecar recipe path, and any warnings:

```json
{
  "model_id": "local--my-model",
  "dest_path": "/…/models/local--my-model/files/my-model-OID-Q4_K_XL.gguf",
  "ftype": "OID-Q4_K_XL",
  "effort": "profiled",
  "quant_tier": "q4",
  "gates": [
    {"metric": "kld", "pass": true, "measured": true, "value": 0.09, "maxDelta": 0.40},
    {"metric": "p95-kld", "pass": true, "measured": true, "value": 0.62, "maxAbsolute": 3.0}
  ],
  "measurements": {"…": "…"},
  "recipe_path": "/…/models/local--my-model/files/my-model.oid-plan.json",
  "report_path": "/…/models/local--my-model/files/my-model.quantlab-report.json",
  "warnings": ["adaptive_preset is deprecated; translated to target_bpw=4.5"]
}
```

`report_path` points to the emitted `.quantlab-report.json` summary, including
the effective budget, gate outcomes, measurements, and search details.

Events: `quant.progress` (`id`, `stage`, `current`, `total`, `message`,
`progress` for the full pipeline, `stage_progress`, `stage_eta_seconds`,
`eta_seconds`, and `estimated`). Job rows persist the same details as
`progress_current`, `progress_total`, and `progress_message`, so reconnecting
the frontend does not lose ETA or stage state. Long `llama-imatrix` passes are
interpolated from the runtime's reported seconds-per-pass between checkpoints.
`quant.state_changed` (`id, state, kind, source_model_id, dest_path, model_id, ftype, error`).

## Media (Image Studio)

Image / video generation jobs (stable-diffusion.cpp `sd-server`). `POST
/models/{id}/media/generate` returns **202** with a queued job; progress
arrives as `media.progress` events. Job rows carry `urls` (control-API paths,
need the bearer token) and `file_urls` / `local_paths` (local `file://` URLs and
paths) — the desktop UI loads `file_urls` only.

| Method & path | Purpose |
|---|---|
| GET `/media/servers` | live sd-server processes with state and log tail; a `starting` one may carry `detail` (e.g. `restoring tensor shapes (45%)`) |
| GET `/media/jobs[?model_id=]` | recent jobs |
| GET `/media/jobs/{id}` | one job |
| POST `/media/jobs/{id}/cancel` | cancel a queued/running job |
| POST `/media/jobs/{id}/save` | `{"dest_path": "/…/photo.png"}` copy outputs out of the managed media dir to a user-chosen absolute path. A single-output job lands exactly on `dest_path`; batch extras get `-1`, `-2`, … before the extension. Returns `{ok, saved:[…]}` |
| GET `/media/file/{rel}` | serve one stored output (media-root-relative only) |
| GET `/models/{id}/media/capabilities` | samplers, schedulers, formats, defaults for the running server |
| GET `/media/servers/{id}/capabilities` | normalized loaded-model capabilities; `id` is the library model id |
| GET `/media/capabilities?model_id=` | the same normalized document; discovery never starts or reloads a model |
| POST `/models/{id}/media/server/start\|stop` | manage the model's sd-server |
| POST `/models/{id}/media/generate` | `{kind, prompt, negative_prompt, width, height, steps, cfg_scale, seed, sampler, scheduler, guidance, output_format, batch_count, strength, init_image_path, mask_image_path, control_image_path, control_strength, ref_image_paths, lora, video_frames, fps}` |

The normalized capabilities document reports `known`, `reason`, `model_id`,
`runtime_id`, `current_mode`, `supported_modes`, `features_by_mode`, `samplers`,
`schedulers`, `output_formats_by_mode`, `defaults_by_mode`, `loras`, `upscale`,
`upscalers` and `limits`. Model-dependent features come from the running
server's `/sdcpp/v1/capabilities`, separately from launch flags parsed from
`--help`. Unknown discovery does not enable advanced features. Legacy
single-mode fields apply only to the advertised `current_mode`.

Managed SD endpoints use a unique in-memory bearer key for each process.
Builds advertising `--api-key` enforce it natively. Stock builds use a Go
authentication adapter on a random loopback port, forwarding only to that
process's separate runtime-internal loopback port. The adapter closes on
stop, crash or failed startup; keys never enter settings, history or logs.

`defaults_by_mode` uses workflow parameter names (`width`, `height`, `batch`,
`steps`, `sampler`, `scheduler`, `cfg`, `guidance`, `strength`, `frames`, `fps`)
and includes only values actually returned by the runtime. The editor can apply
these defaults to a sampler and its connected size in one undo step.
Native sampler/scheduler `default` sentinels map to the empty automatic choice;
step count `0` also means automatic. Literal seed `0` and explicit zero CFG or
distilled guidance remain zero in native requests.

Inpainting needs `init_image` and `mask_image` support in `img_gen`; white mask
pixels are regenerated and black pixels preserved. Control images, reference
images, structured LoRAs, and image-to-video are accepted only when the active
mode advertises them. `lora` is an array of
`{path, multiplier, is_high_noise?}` entries with absolute local paths. The
backend maps them into the configured advertised catalog; legacy prompt tags
are converted to structured entries when they resolve there. Graph LoRA
loaders configure the selected files' shared catalog directory, including
subfolders, and reload the server when necessary. Native upscaling uses only
advertised RGB model upscalers.
Unsupported fields, sampler/scheduler choices, formats and limits produce
validation errors rather than silently dropping the requested behavior.

Diffusion `POST /models/{id}/preview` returns `can_load` with the component
report. A preparation failure returns HTTP 200, `can_load:false`, empty
`args`/`command`, and the reason in `warnings`; malformed request bodies still
return HTTP 400. Components can have `status:"incompatible"` and a `reason`.
This status is distinct from a missing download. The desktop displays these
reasons and disables loading until preparation succeeds. `can_load:true`
means no known preparation blocker was found, not verified runtime execution.

Launch preparation checks the effective VAE's tensor header (including raw
`--vae` overrides) before starting sd-server. LTX-2.5 diffusion-decoder VAEs
are rejected with instructions to use the convolutional variant; converting
the unsupported decoder to GGUF does not make its architecture compatible.
Local pairing prefers alternatives without a known conflict, and download
plans prefer the published LTX convolutional video VAE when available.
Startup diagnostics use only the latest launch in the append-only model log.

GGUFs converted with ComfyUI-GGUF store some tensors reshaped (flattened, or in
rows of 256 for k-quants) and keep the real shape in `comfy.gguf.orig_shape.*`
metadata. stable-diffusion.cpp reads the stored shapes, so it rejects such a
file with "wrong shape" errors. Before launching sd-server, Studio swaps every
such GGUF in the argv (model, text encoders, …) for a restored copy under
`media/restored/`: tensors whose bytes already have the original layout only get
their dims back, quantized ones whose original rows cannot hold whole k-quant
blocks are decoded to F16. The copy is written once (needs free space equal to
the file), reused while the source is unchanged, and the source file is never
modified. The load preview lists each such file under `warnings`.

On CUDA/HIP, LTX-2.5 diffusion GGUFs with F16/BF16 keyframe embeddings and
modulation tables get a separate cached compatibility copy under
`media/restored/`. Only those small parameters are losslessly promoted to F32;
large quantized matrices, tensor shapes, metadata, and the source file are
preserved. This avoids the GPU broadcast assertion that runtime tensor-type
rules cannot fix because sd.cpp skips conversion of embedding/modulation
parameters. Preparation reports a percentage, checks free disk space, supports
cancellation, validates the copy, and reuses it while the source is unchanged.
The load preview warns about the one-time copy and its disk requirement.

On HIP, an unset Max VRAM reserves 2 GiB because ROCm's free-memory report
can omit desktop allocations. An explicit `max_vram` (including `"0"`) or raw
`--max-vram` overrides that reserve. Studio applies this only if the runtime
advertises `--max-vram`; CPU computation is excluded.

HIP launches of LTX diffusion GGUFs also set `GGML_CUDA_DISABLE_GRAPHS=1`
to avoid ROCm graph-instantiation crashes in video decoding. Kernel execution
remains on the GPU. Other models, CUDA runtimes, and explicit CPU computation
are unaffected. The load preview warns about this workaround and includes the
launch `environment` alongside its argv.

Active `media.progress` events and media job responses can carry `progress`:
`{job_id,phase,message,current?,total?,unit?,sampling_current?,sampling_total?,elapsed_ms,quiet_ms,server_responding?}`.
Counters come from sd-server's log: `unit:"tensors"` measures weight loading;
`unit:"steps"` measures completed sampler iterations, and `unit:"tiles"`
measures VAE decoding tiles. Counts are never inferred
from elapsed time. Sampling counts remain available during weight offloading
between iterations. `quiet_ms` measures time without new log output, while
`server_responding` reflects the native job poll and is absent before polling;
a quiet responsive server
does not prove that GPU work is advancing. Unknown phases have no percentage.
Workflow node snapshots and `workflow.node_state` events forward this same
progress for the specific stage's job. Live progress is kept in memory.

Native job submissions have a thirty-second acknowledgement deadline. Polls
have a five-second request deadline, including response-body reads, and a
bounded consecutive-error window. A fatal assertion observed in
the current job's log stops that server's process group and fails its jobs
with the assertion as the cause, without waiting for debugger/core-dump work.
On Linux, supervision also detects the kernel's `CoreDumping` state and fails
the server's jobs immediately; a process still writing its dump is already
crashed, even if process exit has not yet arrived.
The graph periodically reconciles run state so a missed finish event cannot
leave its nodes permanently marked running.

Events: `media.progress` (`id`, `state`, `message`, `sd_status`, `progress`, `outputs`),
`media.server_state` (`detail` while starting), `media.server_starting`, `media.server_ready`,
`media.server_error`, `media.server_stopped`.

## Workflows (Image Studio Graph view)

A workflow is a JSON node graph the QML canvas edits. The backend owns the node
registry, validation, planning and running; QML only draws. Runs go through one
FIFO queue (one GPU, one run at a time; at most 20 waiting). Run snapshots and
terminal node results persist in SQLite, and outputs remain ordinary media
files and `media_jobs` rows. Interrupted queued/running work is recorded as
canceled after restart and is never silently replayed.

Fixed-seed stages can reuse results when their graph parameters, input files,
dependency outputs and verified runtime/model/load configuration match.
Missing or modified outputs invalidate reuse. Random-seed stages and their
dependent stages are volatile; Save always produces a fresh copy. Unknown
runtime identities skip generation caching. `force:true` bypasses reuse.

| Method & path | Purpose |
|---|---|
| GET `/workflow/node-types[?runtime_id=&model_id=]` | `{node_types, port_types, runtime, api_capabilities}`. Ports, parameters and availability for the selected runtime and loaded model. The canvas draws sockets, widgets, palette and inspector from this |
| GET/POST `/workflows` | list `{workflows:[{id,name,node_count,created_at,updated_at}]}` / create `{name?, graph}` → **201** record |
| GET/PUT/DELETE `/workflows/{id}` | load a record `{id,name,graph,created_at,updated_at}` / `{name?, graph?}` replace either part / delete |
| POST `/workflows/import` | `{path}` import an absolute native workflow JSON path → **201** record |
| POST `/workflows/{id}/export` | `{path}` atomically export to an absolute `.json` path |
| POST `/workflow/masks` | `{image_path, strokes:[{points:[[x,y],…],radius,erase?}]}` → **201** `{path,file_url}` |
| POST `/workflows/validate` | `{graph, only?, runtime_id?}` → `{ok, errors[], warnings[], plan, runtime}`. `only` plans a node and everything upstream ("Run to here") |
| POST `/workflow/runs` | `{graph, workflow_id?, only?, force?, runtime_id?}` → **202** `{run, warnings}`. A graph with problems is **400** `{error, errors[], warnings[]}` and nothing is queued; a full queue is **429** |
| GET `/workflow/runs` | up to 200 recent durable runs, newest first, including global queued/running work |
| GET `/workflow/runs/{id}` | `{id, state, error?, workflow_id?, graph?, source_graph?, only?, nodes:{<node id>:{state, cached?, seed?, progress?, message?, outputs?, file_urls?, job_id?, ms?}}, created_at, started_at?, finished_at?}` |
| POST `/workflow/runs/{id}/cancel` | cancel any queued or running run; generation forwards native job cancellation. Active GPU work may continue when the runtime cannot abort it; synchronous upscaling discards canceled results |

Workflow exports are `{format:"openinfer-workflow",version:1,name,graph}`.
Imports also accept raw version-1 OpenInfer graphs. These are native OpenInfer
documents; model references remain library ids and file references remain local
paths, so recipients must have those resources available.

Mask points are normalized coordinates in `[0,1]`. Radius is a fraction of the
longest source-image dimension, greater than zero and at most `0.5`. Limits:
1000 strokes, 20000 total points, source dimensions at most 4096 each. Raster
work is limited to 300 million candidate pixels; excessive complexity returns
a visible error. Painting observes request cancellation and writes a managed
grayscale PNG. PNG, JPEG and GIF source images are supported.

Saving never requires a valid graph (drafts are normal); only the document
shape is checked (`version: 1`, at most 500 nodes / 2000 edges). A bad
document is **400**, an unknown id **404**.

Graph document: `{version:1, name?, nodes:[{id, type, title?, pos:[x,y],
params?, collapsed?}], edges:[{from:[node,port], to:[node,port]}], groups?, view?}`. Models
are referenced by library id (`{"library_id": "…", "name": "…"}`), never by
path; local files (LoRA, VAE, text encoder, input image) by absolute path.
Groups retain their title, node membership, color and note text.

Issues are `{severity, code, node?, port?, param?, message}` so the canvas can
mark the exact socket. Codes: `node.*`, `edge.*` (`type`, `multiple`,
`endpoint`, `self`), `input.missing`, `param.*` (`unknown`, `required`, `type`,
`range`, `enum`), `graph.cycle`, `capability.missing`, and planner errors
`plan.*` (`model_missing`, `file_missing`, `prompt_empty`, `clip_source`,
`vae_source`, `image_size`, `api_capability`, `mask_start`, `mask_size`, …).

Events: `workflow.run_queued` (`run_id`, `nodes`), `workflow.run_started`,
`workflow.node_state` (`run_id`, `node_id`, `state` pending|running|done|failed|
canceled, `cached?`, `seed?`, `message?`, `outputs?`, `file_urls?`, `job_id?`, `ms?`) and
`workflow.run_finished` (`run_id`, `state` complete|failed|canceled, `error?`).
Loaders, prompts and sizes have no work of their own: they take the state of the
stage that consumes them. A random seed (`-1`) is resolved to a concrete one
before submitting and recorded on the node and in the resolved run `graph`.
`source_graph` preserves the original submission, including `seed:-1`, so
editor matching and rerunning random workflows remain correct. Inspection
and restore use the resolved graph. A stage's `outputs` are media-root-relative
paths and `file_urls` are local `file://` URLs for previews.

`plan` is `{stages, servers, warnings?}`. Stages are `generate` (one sd-server
request, with the full `GenerateParams` it will send), `resize`, `image` (CPU
crop, padding, rotate/flip, blend or batch-image selection), `upscale` (native
RGB upscale) or `save`. CPU operations use PNG, JPEG and GIF inputs and write
PNG outputs; image transforms are limited to 4096 on each side. Unknown
upscaler dimensions are checked when the output arrives. Each stage carries a content-hash `key` (`volatile` when a seed
is random, so it must never be cached). `servers` lists each sd-server the plan
uses by load `signature` with `action`: `reuse` (a running server already has
the graph's VAE / text encoder), `start`, or `restart` (sd-server
only reads those at launch, so changing one reloads the model).

## Chat

| Method & path | Purpose |
|---|---|
| GET/POST `/chat` | list / create conversations |
| PATCH `/chat/{id}` | title, model_id, system, archived, params |
| DELETE `/chat/{id}` | delete |
| GET `/chat/{id}/messages` | full message tree (branches included) |
| POST `/chat/{id}/generate` | `{parent_id?, content?, params?, audio?}` → streams `chat.token`. `params.reasoning_effort` is a template-native level (`low`/`medium`/`high`/`xhigh`/…) or `off` when the model can disable thinking. Translated to llama.cpp `chat_template_kwargs` from GGUF chat-template detection (`metadata.reasoning`). `params.reasoning_budget` caps think tokens for that request (`-1` unlimited, `0` suppress thinking) and is forwarded as llama.cpp `reasoning_budget_tokens` / `thinking_budget_tokens` (no model reload). `params.tools_enabled` toggles tool calling for this chat when globally enabled. `audio` requires Settings `experimental.audio_models=1` and a `has_audio` model (`{path\|data, format?, name?}`) |
| POST `/chat/{id}/stop` | cancel generation (and any pending tool approvals) |
| POST `/chat/{id}/tools/{call_id}/approve` | `{approved, allow_session?}` → approve or deny a paused tool call |

## Tools & MCP

All chat tool calling and built-in system capabilities are **disabled by default** and must be enabled via Settings (`tools.enabled=1`). When `tools.enabled=1`, chat model loads automatically default `--jinja` on (when supported by the runtime) so `llama-server` can format OpenAI `tools` and parse `tool_calls`.

| Method & path | Purpose |
|---|---|
| GET `/tools` | `{config, builtin_groups, active_tools, pending_approvals}` |
| PUT `/tools/config` | update `{enabled?, approval_mode?, allowed_roots?, command_timeout_sec?, max_iterations?, builtins?}` |
| GET `/mcp/servers` | list configured MCP servers with live state (`disconnected\|connecting\|connected\|error`), tool count, discovered tools, and masked secret key lists |
| POST `/mcp/servers` | create a `stdio` (argv only, supervised via `internal/processes`) or `http` (Streamable HTTP + legacy SSE fallback) MCP server |
| PUT `/mcp/servers/{id}` | update an MCP server (preserves existing OS keychain secrets when omitted or set to `__KEYCHAIN__`) |
| DELETE `/mcp/servers/{id}` | disconnect, remove keychain secrets, and delete server |
| POST `/mcp/servers/{id}/connect\|disconnect\|test` | connect/discover tools or disconnect |
| POST `/mcp/import` | import standard `{"mcpServers": {...}}` JSON (Claude Desktop / Cursor / LM Studio format) |
| GET `/mcp/servers/{id}/logs` | redacted stderr and connection log tail |

Events: `mcp.server_state` (`id`, `name`, `state`, `error?`, `tool_count`), `tools.updated`, `chat.tool_call` (`conv_id`, `message_id`, `call_id`, `name`, `source`, `server_name?`, `arguments`, `dangerous`, `requires_approval`, `status`), and `chat.tool_result` (`conv_id`, `message_id`, `tool_message_id`, `call_id`, `name`, `source`, `server_name?`, `output`, `is_error`, `denied`, `duration_ms`, `status`).

Setting keys of note: `experimental.audio_models` (`"0"`/`"1"`, default off) gates audio discovery labels and chat audio attachments (stays experimental while upstream llama.cpp marks audio as such). `onboarding.completed` (`"0"`/`"1"`) tracks whether the first-run setup wizard has been finished or skipped. Tool policy keys: `tools.enabled`, `tools.approval_mode` (`ask`\|`ask_all`\|`auto`), `tools.allowed_roots`, `tools.command_timeout_sec`, `tools.max_iterations`, and `tools.builtin.{filesystem_read,filesystem_write,run_command,system_info,web_fetch}`. Sensitive MCP env vars and HTTP headers live only in the OS keychain.

## Public server

| Method & path | Purpose |
|---|---|
| GET/PUT `/server` | config (port, bind, allow_lan, cors, autostart) + running state |
| POST `/server/start|stop|regenerate-key` | |
| GET `/server/requests` | recent public requests |

The public OpenAI-compatible server itself (separate port, separate key):
`GET /v1/models`, `POST /v1/chat/completions`, `POST /v1/completions`,
`POST /v1/embeddings`, `POST /v1/responses` (subject to runtime support).
`reasoning_effort` (or Responses `reasoning.effort`) is mapped to the loaded
model's native `chat_template_kwargs` (for example Muse Glimmer
`reasoning_strength`, Qwen `enable_thinking`). Models that cannot disable
thinking ignore `off` / `none`.

Library models include `metadata.reasoning` when the GGUF chat template
exposes a control: `style`, `efforts` (including `off` when thinking can be
turned off), `default_effort`, `can_disable`, and `can_preserve` (the
template can keep prior-turn reasoning via `--reasoning-preserve`).

Dedicated GGUF embedders (and rerankers) are detected on library scan
(`metadata.is_embedding` / `is_reranker`, optional `pooling_type`). Loading
them auto-enables embedding mode so the instance serves
`POST /v1/embeddings` rather than chat. They are omitted from the Chat model
picker; load from Library and call the Developer API.
