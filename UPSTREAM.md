# Relationship to upstream

## Sources

| What | Where | Version |
| --- | --- | --- |
| Hy4-Flash text runner, S-quant codecs and native container reader | [Niko1221/Strata](https://github.com/Niko1221/Strata/tree/6e38f588a646c0ee6948a74afbe670eb75896106/engine/src/hy4flash) | `6e38f588a646c0ee6948a74afbe670eb75896106`. Build changes, file mapping and measurements are in [docs/HY4.md](docs/HY4.md). |
| Engines (`strata`, `strata-poly`), tools, docs | https://github.com/VecSzn/PolyStrata | tag `v0.1.45-poly.1`, commit `d0cd84dc6bd009d1d9e2191e4e28cc76b80f1ee3` |
| ggml, llama, common, mtmd, cpp-httplib | https://github.com/robertkarl/llama.cpp, branch `UnbiasedStrata`, as the submodule `third_party/llama.cpp` | commit `385445fad49e42fa718b5e1f71668f35b7a08559`: ggml-org `3cf03257f219afbe7334045ff7c6a06ac68c627d` (the commit upstream pins) plus the six parser commits below |
| DeepSeek-V4.1 engine (`strata-dsv41`: `src/dsv41`, `include/strata/dsv41`, `tests/dsv41`, `tools/dsv41`, `data/dsv41`, `tools/trellis/tqenc.*`), the trellis and `iq*x_rows` CPU kernels it needs | https://github.com/Niko1221/Strata | tag `v0.2.4`, commit `96ca4383` (2026-10-24); see "DeepSeek-V4.1 engine" below |
| llama.cpp's DeepSeek V4.1 chat template detection and DSML parser | https://github.com/ggml-org/llama.cpp pull 30817, head `b72050d0` | the `common/chat.cpp`, `common/chat.h`, `common/parsers/deepseek.cpp` hunks only, as commit `44072a1` on the submodule branch `deepseek41-parser` (on `385445f`) |
| Inkling 2 Mini CUDA engine | [Project Maya fork](https://github.com/alesha-pro/maya-inkling-mini/tree/e819852f822479af783638a467bfdfe2ed6882ec) | `src/ik2`, integrated with the GGUF shard reader and the front-end protocol |
| Inkling 2 Mini Metal engine | [Strata v0.2.19](https://github.com/Niko1221/Strata/tree/c6f6427d9de9016fd92d13e29740f65625261df7/engine/src/inkling2) | `third_party/strata-inkling`, the native Metal runner, SQ reader, codecs and dependencies. The fork accepts projected image rows from the front end and bounds multi-row logit requests to its output buffer. |
| Inkling 2 vision projector | [llama.cpp b12590](https://github.com/ggml-org/llama.cpp/tree/34ff2e047ce520b1d83bd274bf3ff0bfbc72a69b/tools/mtmd) | mtmd backport and typed image blocks on the llama.cpp submodule branch `strata-inkling2-vision`, commit `db1f382bb` |

Commit `0197ae86` ("Import PolyStrata v0.1.45-poly.1 (d0cd84dc) unmodified") is the upstream tree, every tracked
file, with the same tree hash as upstream's commit. `git diff 0197ae86 HEAD` is the whole story of this fork;
`git diff 0197ae86 HEAD -- src include` is every change to the engines.

The history before that commit is UnbiasedStrata 1, a fork of Niko1221/Strata 0.1.39, ended at the tags
`unbiasedstrata-1` and `unbiasedstrata-1-muse-spark-native`.

## Rules

A thing is removed only when it (1) reaches the network during setup, build or start-up, (2) puts Python
between a request and a token, (3) breaks or complicates the one-command build, or (4) is marketing.
Everything else stays, built or not. Engine changes are bug fixes for the target (Linux x86-64, one NVIDIA
GPU, Pascal or newer, CUDA 12.x), each recorded below with the file, the reason and the measurement.

## Build (`CMakeLists.txt`, `Makefile`, `.gitmodules`, `.gitignore`)

- **ggml from the submodule, not a fetch.** `STRATA_GGML_DIR` defaults to `third_party/llama.cpp` and the
  configure stops with the `git submodule update --init` line if `ggml/CMakeLists.txt` is missing. Upstream's
  `FetchContent` of llama.cpp (the only network access of its build) is deleted. The three later
  `if(STRATA_GGML_DIR)` blocks are unchanged; their `else()` branches are now dead. `.gitignore` no longer
  ignores `/third_party/llama.cpp*`.
- **llama.cpp changes are commits on a fork, not configure-time patches.** The submodule points at
  robertkarl/llama.cpp, branch `UnbiasedStrata`: ggml-org `3cf03257` plus the two commits under "Changes to llama.cpp"
  below. Until 2026-10-19 the same changes were `patches/*.patch`, applied to the submodule's working tree by CMake at
  configure (UnbiasedStrata 1 did it in `make` and in CMake both), which left the submodule dirty after every build and
  meant the pinned commit alone did not name the sources compiled. The pin now does; `git status` is clean after a build.
- **llama.cpp's libraries for the front end.** A second `add_subdirectory` of the submodule with
  `LLAMA_BUILD_COMMON` and `LLAMA_BUILD_MTMD` on and tests, tools, examples, server, app, UI, prebuilt UI,
  OpenSSL and llguidance off. It reuses the ggml targets configured above. Gated by `STRATA_FRONTEND` (default on),
  not by CUDA, so the front end also builds on a machine without a GPU.
- **The front end, `unbiased-strata`.** Seven of llama.cpp's `tools/server` files are compiled unmodified from the
  submodule into a static library (`server-http`, `server-queue`, `server-task`, `server-common`, `server-chat`,
  `server-schema`, `server-stream`): the HTTP layer, the task queue, the OpenAI request and result types, SSE
  framing, the request schema. The eighth, `server-context.cpp`, is bound to `llama_context` and is replaced by
  `frontend/strata_context.cpp`, which runs the engine as a child process over its line protocol (`docs/BACKENDS.md`)
  and uses a vocab-only `llama_model` for tokenizing, the chat template and the output parsers. `server-http.cpp`
  references the web UI's asset table (`ui.h`, generated by `tools/ui` at build time, which downloads); `frontend/
  ui_stub/` provides an empty one. No patch to llama.cpp was needed for this; the undocumented internal API of
  `tools/server` is used as it is at the pinned commit.
- **`Makefile`.** `make build` configures once and builds `strata`, `strata-poly`, `strata_kq` and `unbiased-strata`
  into `build/bin/`, not upstream's `all`, which also builds about 70 parity and bench programs. `make frontend`
  builds the front end alone without CUDA into `build-frontend/`; `make test` builds and runs the front end's tests
  there against a fake engine (`frontend/tests/`): the adapter's cases and the HTTP surface a coding agent touches.
  The nvcc check applies only to the `build` and `configure` goals.
  `CUDA_ARCHS` defaults to `61;75;86;89`; an arch below 75 adds upstream's `STRATA_EXPERIMENTAL_SM60`
  (upstream's default is `120`, which needs CUDA 13). `PORTABLE=1` gives the AVX2 baseline instead of
  `-march=native`. One GCC for the C, C++ and nvcc host sides: the Makefile probes `g++-15`, `g++-14`, ... with
  `nvcc -ccbin` and passes the newest accepted one as `CMAKE_C_COMPILER`, `CMAKE_CXX_COMPILER` and
  `CMAKE_CUDA_HOST_COMPILER`. Without that, on a box whose default `g++` is newer than nvcc accepts (Debian 13 with
  CUDA 12.4: GCC 14 against a GCC 13 limit), the C++ files were compiled by GCC 14 and the CUDA files by GCC 13, and
  `strata` failed to link on `__cxa_call_terminate` (upstream's installer handles the same case, its #1645).
  `HOSTCXX=/usr/bin/g++-13` overrides the probe.

## Front end behaviour (`frontend/`), where it differs from llama-server or from upstream's server

Recorded here because a client written for one of the two may notice.

- **`/health`** returns llama.cpp's `{"status": "ok", "busy": ...}` plus upstream's `"service": "strata"`,
  `"loaded": true`, `"model"`, `"max_context"` (commit 453d3015). Upstream's `tools/strata_bench.py` refuses a server
  without the first two; the first step-9 fork arm was lost to that
  (the step-9 record's README; records are in history at 7551f138, `bench/unbiased/`).
- **Streams always end with a usage chunk** (empty `choices`, `usage`, `timings`), as upstream's server does,
  whether or not the client sent `stream_options.include_usage`; llama-server sends it only on request (96f4ef1f).
  Same reason: the bench client reads `prompt_tokens` from it.
- **One slot.** Requests are served one at a time in arrival order, as upstream's server does with one engine.
- **No constrained decoding.** `response_format` and tool schemas are parsed and used for output parsing, not
  enforced at the sampler, because the engine samples; logged once per such request.
- **Pictures are encoded in the front end** (`--mmproj FILE`, commit 71886db0 and after): llama.cpp's mtmd runs the
  projector and the front end writes upstream's `SVE1` record file and sends `GENI … image_pad=<id> <file>`, the
  protocol upstream's Python server spoke to `strata-vision`. Projector width is checked against the model's
  embedding width at start. The default row budget is upstream's installer's (300 on the CPU, 1024 on the GPU;
  `--image-max-tokens` overrides). The encoder runs on the CPU: the front end's ggml is built without CUDA, and
  `--mmproj-gpu` is refused when ggml has no GPU device (17e27213). Measured in
  2026-10-18 on the A6000 (record in history at 7551f138).
- **`--sse-ping-interval`** is llama-server's (default 30 s); the measured Flash-Next runs used 10.
- **SIGTERM exits 1**, not 0, after stopping the engine: the engine child dies with the process group and the front
  end reports it as an engine death with an empty message. Open; matters only to a service manager.
- **Default `min_p`** is llama-server's 0.05 when a request omits it; upstream's server sends none. pi sends 0.

## Changes to llama.cpp (robertkarl/llama.cpp, branch `UnbiasedStrata`)

Six commits on top of ggml-org `3cf03257`; `git -C third_party/llama.cpp diff 3cf03257 HEAD` is exactly these.

- `9547d8d` (`common/parsers/qwen3-coder.cpp`): the Qwen3-Coder
  tool-call grammar accepts a call's arguments in any order. Upstream takes the required ones first and the
  optional ones after; Qwen3.8 Flash-Next often writes the optional ones first (`limit`, `offset`, `path`), and
  because the grammar's tool-call group is optional and has no end anchor, such a call was dropped silently:
  the client got `finish_reason=stop` and an empty answer (UnbiasedStrata 1, 2026-10-08, REGINA-104). Qwen3.6's
  template routes to the same parser. Carried over from UnbiasedStrata 1 unchanged.
- `a6de9af` (`common/chat-auto-parser-generator.cpp`, `common/parsers/deepseek.cpp`): the same for every
  template the auto-generated PEG grammar serves (DeepSeek V4 Flash's DSML, GLM 5.3 Flash's `<arg_key>` form, and
  the rest). Upstream accepts the required arguments only in the schema's order, which holds when its own sampler
  is constrained by the grammar; this engine samples unconstrained, and both models wrote `content` before `path`
  for a `write` tool that declares `path` first, so a finished, well-formed call was reported to the client as
  "output does not match the expected peg-native format" (PLAN.md step 13, 2026-10-19, USTRAT-7). Whether every
  required argument is present is left to the tool, as upstream already leaves it for optional-only tools.

- `1421694` (`tools/server/server-task.cpp`): a partial re-parse that reports fewer tool calls than the previous
  one no longer throws (the request died with a 500 mid-stream, "Invalid diff: now finding less tool calls!"); the
  previous message is kept, nothing is emitted for that token, and the raw generated text is logged. A non-partial
  parse failure returns the raw text as content instead of failing the request (issue #17, 2026-10-20).
- `638a7e2` (`common/parsers/qwen3-coder.cpp`, `tests/test-chat.cpp`): the Qwen3-Coder grammar skips a stuttered
  `</parameter>` close tag. Qwen3.8 Flash-Next Coder IQ1_M, sampled without the grammar, wrote the tag twice before
  `</function>` in 7 of 673 requests of a BBW run (2026-10-20); each one failed the whole call and, through the diff
  check above, the request. The value still ends at the first close. Test in the Qwen3-Coder section of test-chat.
- `4174b21` (`common/parsers/qwen3-coder.cpp`, `tools/server/server-task.cpp`, `tests/test-chat.cpp`): the same
  shard also leaves a blank line between the last `</parameter>` and `</function>` (memcached-bisect-deep,
  2026-10-21); the grammar now skips blank lines between arguments and before `</function>` and `</tool_call>`.
  And the final, non-partial parse gets the same guard as the partial one: when it finds fewer tool calls than were
  streamed, the streamed calls stand (arguments as last parsed) and the raw text is logged, instead of the diff
  check throwing and the request ending in a 500 after the hold-delta guard had kept it alive. Two blank-line cases
  in test-chat.
- `385445f` (`common/parsers/qwen3-coder.cpp`, `tests/test-chat.cpp`): the third shape (prime-frontend, 2026-10-21):
  `</content>` and `</invoke>` after the real `</parameter>`, a blank line, `</parameter>` again. The stuttered-close
  rule becomes general: any close tag that is not `</function>` or `</tool_call>` is skipped between arguments.
## Engine source (`src/`, `include/`)

No changes: `git diff 0197ae86 HEAD -- src include` is empty (checked 2026-10-18). The engines measured in step 9 are
these sources built in this tree; their binaries differ from upstream's build of the same sources, and the step-9
record says so where it matters.

Step 12 (harness `bench/correctness/`; record in history at 7551f138, `bench/unbiased/correctness/`; 2026-10-18) checked these builds against llama.cpp `3cf03257`: upstream's
parity programs that cover the kernels in use (38 pass, `poly_expert_parity` fails its own bound on one UD-Q3_K_M expert),
and teacher-forced per-step distributions on 16 sequences per model (within llama.cpp's own CPU-vs-GPU spread on every set
and arm). Two upstream claims did not hold and are not repeated here: the draft block is not bitwise inert above 4-token
windows, and `strata`'s output is not reproducible across starts unless the expert cache is pinned. Tickets USTRAT-1 to 5.

One test-only hunk since (2026-10-19, correctness checks of DeepSeek V4 Flash and GLM 5.3 Flash): `src/poly/main.cpp`
`--tokens`, `--eos-ids` and `--follow` accept `@FILE` (the comma-separated ids read from that file), because a 31K-id
list is over Linux's 128 KiB single-argument limit. `tools/qwen35/q36_llama_dump.cpp` (upstream's llama.cpp-side parity
program, not part of the build) takes the same `@FILE` for `--tokens` and `--force`. Nothing on the serve path changes.

### Back-port from InsanelyBiasedRusty_Strata (branch `backport/rusty-4.4`, 2026-12-10)

The C++ engine work of Rusty (the Rust-engine fork; its `main` @ `88f262a`) is brought back here in steps; the C ABI,
DLL and Rust parts are not ported. Rusty's own commit ids are given because the two trees were identical at Rusty's
`464c810` and IBS `3604824`. Each entry: file, reason, measurement.

Step A (baseline infrastructure and correctness fixes):

- **I1, `--version`, the startup line, `--vram-cap-mib` / `STRATA_VRAM_CAP_MIB`** (`src/poly/main.cpp`, `engine.cpp`,
  `engine.hpp`; Rusty `dea4479`, `a9a4519`). `--version` prints `strata-poly version=...`. After load, stderr gets
  `strata-poly: startup cached_experts= total_experts= vram_free_mib=`. `cap_vram_info()` limits the card's total and free
  VRAM figures to a cap, so the expert split does not move with what else is on the card; the token-identity checks need
  that. The cap applies where the engine reads the card's free VRAM for sizing (`vram_free_mib`, `fill_expert_cache`,
  `mind_card_vram`, the layer-split check). The `--vram-cap-mib` flag exists only here: Rusty reaches the option through
  its `apply_option_kv` (I14). Rusty's `engine=cpp` banner is not ported. No speed effect (unmeasured; no hot path).
- **F1, `iota_` padded by 128 ints** (`engine.cpp`; Rusty `42bcb39`). `mmq.cuh` loads full tiles (up to 128 ids) from the
  ids buffer unconditionally; without the padding the load reads past the allocation. Rusty's sanitizer report
  (`runs/phase4.4/M-sanitizers.md`) goes from 896 to 0 and from 100+ to 0 errors across F1 and F2; unmeasured here (no
  sanitizer run). On IBS the change is checked only as token-identical to the pre-change build (frozen, Qwen4).
- **F2, zeroed `mq_`/`mq2_`/`mqx_` MMQ scratch** (`engine.cpp` `alloc()`; Rusty `ba5f955`, adapted: IBS has no
  `take_prompt()` yet, so only the allocation half). `dmalloc` does not zero and the MMQ kernels read the regions past the
  last row written. Unmeasured here beyond the same token-identity check.
- **F10, total order in `Engine::shrink_cache`** (`engine.cpp`; Rusty `82a7f58`, C++ half). The two sorts used a priority
  comparator with no tie-break, so which of hundreds of tied cold slots was evicted came from `std::sort`'s unspecified tie
  order (it differs between MSVC STL, libstdc++ and libc++). A final `(il, e)` tie-break makes it identical everywhere.
  Changes which tied cold experts a live run evicts; frozen runs are unaffected. Unmeasured here beyond the frozen
  identity check. Rusty's `STRATA_POLY_CACHE_TRACE` (`32a04ea`) is not ported: it exists to compare against the Rust engine.

Step B (shared engine work that does not depend on Turbo, E0 items):

- **I2, Phase 1 expert staging** (`src/poly/engine.cpp`, `engine.hpp`, `runtime.hpp`, `main.cpp`; Rusty `555c631`, staging
  hunks only, plus the freeze guard of `d95a0f6`). The expert staging buffer (the VRAM the experts outside the cache pass
  through) is a VMM mapping that is 128 MiB wide while decoding, so the expert cache keeps the rest, and widens to 2048 MiB
  for a multi-batch prompt read by lending VRAM from the cache (`widen_stage` / `narrow_stage` / `end_read`; the cache gets it
  back at the next decode call). `--stage-mib 0` (the new default) means auto, `--stage-read-mib N` sets the widened size
  (-1 auto, 0 off). `kChunkBytes` goes from 512 to 64 MiB (one pinned upload chunk). `widen_stage` does nothing while
  `STRATA_FREEZE_EXPERTS` holds the placement fixed. Falls back to the narrow buffer when the map fails (WDDM
  fragmentation). Not ported here: the draft-model precedence, `draft_w` removal, `expert_swaps` and `recent_` hunks of
  the same commit (I4, step B8) and the thread default (I3, B2). Measurement: Rusty has none in isolation (it is part of
  its 16k prefill 3,543 vs 1,190 tokens/s over old IBS); PolyStrata's `--stage-read-mib 0` costs 4k prefill 2,740 to
  1,753-1,778. Unmeasured on IBS yet. Checked here as token-identical against the Step A binary on the frozen Qwen4 runs,
  which only shows the narrow-buffer path (the guard keeps frozen runs off the widening path).
- **I3, default CPU thread count from the topology** (`src/poly/cpu_topology.hpp` new, `engine.cpp`, `main.cpp` usage text;
  Rusty `555c631`). With no `--threads`, Windows uses about 70% of the logical CPUs, with a cap on hybrid CPUs (it reads
  `GetLogicalProcessorInformationEx`); Linux uses about 70% of the usable CPUs (cgroup quota respected) or, with several NUMA
  nodes and `stay_near`, 70% of the one node's CPUs. Before, the default was every usable CPU. `cpu_topology.hpp` has no
  attribution header in Rusty either (Rusty's paper credits PolyStrata's `4918713` for the idea); none was added here.
  Measurement (Rusty): `--threads 22` on this 16C/32T desktop gives 4k decode 124 vs 114 tokens/s
  (`runs/audit-20261208/review.md`). Unmeasured on IBS. The Linux branch cannot be built or run on the PC; it is only read.
- **I13, additive native MMVQ kernels** (`src/kernels/cuda/native_mmvq.cu`, `include/strata/kernels/native_mmvq.hpp`;
  Rusty `3f498bd`, these two files only). `native_mmvq_many` / `native_mmvq_mixed` / `native_mmvq_mixed_rows` (1-8 matrices of
  one width in one launch, one column each or 2-8 columns, each row's block the same arithmetic as the existing kernel), and
  `n_out2` on `native_mmvq_pair` (a second matrix with its own row count). No existing caller changes, so the poly engine's
  behaviour is the same until the Qwen4 block (Step C) calls them. Rusty's `std::atomic` knob setters from its DLL commits
  (`5619164`) are not ported: they exist for the Rust host. Measurement: none by itself.
- **I6 + F6 + F9 + F2 (`take_prompt` half), prompt-buffer lending** (`engine.cpp`, `engine.hpp`; Rusty `dda424e`, with the
  final-state forms from `d95a0f6` and `d0d6d1b`; the `two_scratch_` Qwen4 half waits for Step C). The prompt batch's
  buffers (the MMQ rows `gu_`/`hx_`/`dx_`, the quantized rows `mq_`/`mq2_`/`mqx_`) now live in one VMM mapping. Decoding
  hands it to the expert cache (`lend_prompt()`, from `end_read()`: the cache grows by that much) and a prompt batch takes
  it back (`take_prompt()`, from `run()` for 32 or more tokens and from `read()`; it shrinks the cache if the card lacks the
  VRAM, and zeroes the MMQ scratch again, the `take_prompt` half of F2). Lending is on for VMM single-card engines where
  every non-prompt call stays under `kStageRows` and `--stage-rows` is not lowered (F9: the final Rusty condition includes
  `opt_.stage_rows >= kStageRows`). F6: `shared_scratch()` sizes `ff` with `max(n, kSumRows)` so `moe_card()` with 32 rows
  cannot overrun `g_` when `buf_rows_` is 31. `scratch_layouts()` is false for every engine until Step C, so there is one
  scratch layout and no `two_scratch_` (the Qwen4 half arrived in Step C, below). Nothing lends under `STRATA_FREEZE_EXPERTS` or when every expert is cached. Rusty's
  measurement: none alone (part of its 16k prefill gain). Unmeasured here; checked as token-identical on frozen runs, which
  do not take the lending path.
- **I7, GPU argmax for greedy decoding (`eval_picks`)** (`engine.cpp`, `engine.hpp`, `kernels.cu`, `kernels.hpp`, `main.cpp`;
  Rusty `528dc8c`, with the `STRATA_POLY_CARD_PICKS` switch and the `logits_stale_` guard of its later commits; the halves
  hunk of `528dc8c` is I8, Step B11, and is not here). For a greedy, unpenalized request with no `--follow` and no
  `--top-probs`, `eval(n=1)` and `window()` have the card pick each row's likeliest token (`likeliest_rows`, one block of
  1024 per row, ties to the lowest index as the host argmax does) and copy back 8 bytes a row instead of the vocabulary's
  logits; `picked(i)` reads it. `logits()` / `logits_of()` throw after such a call until a call copies the logits again.
  A separate recorded tail graph (`tail_picks_`) serves it. `STRATA_POLY_CARD_PICKS=0` turns it off. Rusty measures +3.9% at
  4k, unfollowed (149.3 vs 143.7 tokens/s, `docs/paper/QWEN4_RUSTY_STRATA_REPORT.md`). Unmeasured on IBS. The frozen identity
  check passes `--top-probs`, which turns this path off, so it is also run without `--top-probs` (tokens only).
- **I9, streaming stage copy (`STRATA_POLY_STREAM_STAGE`)** (`src/poly/stage_copy.hpp` new, `engine.cpp`; Rusty `528dc8c`, the
  `d95a0f6` form with the switch in one place). The CPU copies of an expert into the pinned staging buffers (the prompt
  batch's `stage()` and the cache-swap worker's copy) use SSE2 non-temporal stores, 64-byte lines, one `sfence` per
  copy, so the copy does not push the CPU's own working set out of its caches; x86 only (other targets compile the
  `memcpy` fallback, which cannot be checked on this PC). On by default; `STRATA_POLY_STREAM_STAGE=0` turns it off.
  Rusty measures +6.6% to +7.0% on 1k/4k MTP against off (`runs/phase4.3/P4-swap-pipeline.md`). Unmeasured on IBS.
  `stage_copy.hpp` has no attribution header in Rusty; none was added here.
- **I6 deviation, Qwen4 does not lend yet** (`engine.hpp`, `engine.cpp`, `qwen4exp.hpp`; found by running
  `poly_draft_race_test`, which hit an out-of-bounds write in the draft block's `lin()`). Rusty's `dda424e` lends the
  prompt buffers to the expert cache between prompts on every engine, and keeps Qwen4 safe with its `two_scratch_`
  layout (decode rows and the draft block's `m * hc_` rows use a separate compact scratch). The two-scratch half is
  Step C, so here `Engine::lends_prompt_buffers()` is false for `Qwen4Exp` and its prompt buffers stay mapped. Every
  other engine lends as in Rusty. Removed again in Step C, where `two_scratch_` is ported (`lends_prompt_buffers()` is gone).
- **I14, `apply_option_kv` and per-instance options** (`engine.cpp`, `engine.hpp`, `main.cpp`; Rusty `a9a4519`, the
  host-side parts, with the later `card_picks` / `halves` / `stream_stage` / `freeze_experts` keys). Every engine option
  now goes through one `apply_option_kv(Options&, key, value, &err)` (a flag's name, dashes or underscores), which checks
  the value strictly: a flag whose value is not a number, an unknown `--kv` format or a bad boolean stops with exit
  code 2 and a message, where the old `atoi` read garbage as 0. `Options` gains `freeze_experts`, `card_picks`, `halves`
  and `stream_stage`, so the greedy-picks and streaming-copy switches and `STRATA_FREEZE_EXPERTS` can be set per engine
  instance, not only by process-wide environment (env remains the fallback). `halves` is parsed and kept, but the halves
  gate that reads it arrives with I8 (step B11). `--vram-cap-mib` (an IBS-only flag, step A) goes through the same
  parser. Rusty's `draft_head_q4` / `draft_vocab_file` keys wait for the Qwen4 block (Step C). No speed effect; checked as
  token-identical and by running every flag in the usage text through both parsers.
- **I4 + I11 + I12, cache policy, MTP front-pinning and `follow(1)` after a prompt** (`engine.cpp`, `qwen4exp.cpp`; Rusty
  `555c631` for the policy (draft-model precedence, `draft_w` removed, the `!freeze_experts_` guard on `recent_`,
  `expert_swaps` up to 256, the `draft block from` line), `d0d6d1b` for the front-pin, `eea43e5` for `follow(1)`; one commit because the policy
  alone leaves the MTP layer ranked last). An explicit `--draft-model` now beats a draft block embedded in `--model`
  (`Engine::load_shape`, `Qwen4Exp::load_geometry`), the draft layer no longer gets a 4x prior weight when the cache is
  first filled, and `recent_` is no longer raised at all under `STRATA_FREEZE_EXPERTS` (it was already raised by answers
  only, not by prompt rows). In place of the 4x prior the draft layer is pinned: when MTP drafting is on and the arena holds at
  least twice the layer, `fill_expert_cache` places all of its experts first (offset 0), `grow_cache` lets them take new
  slots before any other expert, and `follow()` keeps the layer whole like any fully cached layer. After a prompt
  batch `eval()` and `read()` call `follow(1)` when experts can still move (swaps on, not frozen, not all cached), so the
  cache starts trading for what the prompt used before the first answer token. `--expert-swaps` accepts up to 256 (the
  default stays 64). Class E1 (placement only). Rusty's report cites the MTP front-pin at 16k unfollowed MTP decode 132.0 -> 145.8
  tok/s on its own build (`docs/paper/QWEN4_RUSTY_STRATA_REPORT.md`); the other parts have no isolated measurement.
  Unmeasured on IBS in isolation; see the sprint report for the frozen identity and unfrozen speed checks.
- **I10 + F7, draft-layer priority in `shrink_cache` and parallel pinned `grow_cache`** (`engine.cpp`; Rusty `d95a0f6` and
  `d0d6d1b`). `shrink_cache` ranks a layer that is fully cached and GPU-routable (`keep_full`, which includes the MTP
  layer) above every other slot, and counts a draft-layer expert as used at least once (the draft block's `moe_card()` /
  `draft_step_pick()` never bump `use_`), so a tail cut evicts cold main-layer slots first. `grow_cache` gives the same
  floor to the draft layer and uploads the new slots the way the prompt staging does: worker threads fill the two pinned
  chunk buffers (streaming copies when `STRATA_POLY_STREAM_STAGE` is on), one async copy per slot, falling back to the old
  one-by-one `h2d` when the pinned buffers or workers are missing. F7: `grow_cache` ends with `cudaStreamSynchronize(st_)`,
  because a later `follow()` upload on `swap_st_` could otherwise land before the freshly grown slots (Rusty's
  `runs/verify-phase4.1-20261208.md` finding A: silent wrong weights). Class E1: it changes which experts a cut keeps and
  only when a cache is resized, so a frozen run (which never resizes) is unaffected. Rusty cuts the time to the first token
  after a prompt refill (boundary review item 3); not measured in isolation there or here.
- **Engine::draft() boundary fixes** (`engine.cpp`; Rusty `d95a0f6`, Phase 4.1 boundary audit, found by the Step D review). `draft()` calls
  `end_read()` before `cover()`, because the draft block's scratch is the prompt buffers Qwen4Exp lends to the expert cache between
  prompts (a draft after a long read could otherwise write into a lent `mqx_`); and the stream sync before `draft_step_pick` runs only for
  `i == 0` (later draft calls follow a draft step on the same stream; the sync after the step stays). Class E0: strict frozen identity
  9/9 vs the Step D build, `poly_draft_race_test` pass, memcheck clean (BELL=0). Unmeasured for speed in isolation.
- **I5 + F3, speculation Gate and pinned frozen draft timing** (`src/poly/guesses.hpp`, `main.cpp`, `engine.hpp`; Rusty
  `dda424e` for the Gate, `b796b33` and `b3f2410` for F3). Gate: the block is asked for the first 24 rounds (was 16),
  switches off after 2 rounds without it (was 4), keeps asking while it is within 10% of paying (hysteresis: `pays`
  stays true down to 0.90 of the rate without), and re-probes every 4 rounds when it does not pay (was 8) and every 32
  when it does (was 24; 96 when it pays by more than 5%, was 10%). A round's verify time no longer includes the time the
  block took to guess, so asking is not counted twice, and a round that recorded launches restores the block's
  previous cost estimate. F3: under `STRATA_FREEZE_EXPERTS` (or the per-instance option) the Gate sees fixed times, 10 + 2 x
  (window - 1) ms for a round and 0.5 ms for a guess, so a frozen run's windows, and with them its draft acceptance counts,
  no longer depend on how fast the machine is; the serve VRAM resize puts the freeze back through an RAII guard even when
  the resize throws. Class E1: the Gate changes the default draft count for every architecture that drafts (MTP, DFlash,
  lookup), and the GPU-cached window rows differ from `eval(n=1)` near ties. Rusty reports no isolated speed number for the
  Gate; the IBS measurement is in the sprint report. `poly_guesses_test` was run.
- **F1 follow-up, `iota_` padding sized to the widest tile read** (`engine.cpp` `alloc()`; IBS-only, not in Rusty). The
  128-int pad from F1 (Rusty `42bcb39`) is not enough once a layer's experts reach the card in several staging rounds: the
  stream-k fixup of the MMQ kernel reads `ids_dst[col_low + jt*128 + j]` for every tile an expert has up to the widest
  expert's, so an expert with few rows late in the call reads up to `roundup(most, 128) + 127` ids past its own rows. With
  the narrow default staging of Phase 1 (I2, `--stage-mib 128`), compute-sanitizer memcheck of an unfrozen Qwen4 4k-prompt
  run reported 3,102 invalid 4-byte reads, 1 to 129 bytes past the 33,280-byte `iota_` (the same errors appear on step A
  with `--stage-mib 128`, and not with its 2048 MiB default, which hid them). `iota_` is now `rr + roundup(n, 128) + 128`
  ints (`n` = most rows one expert can have); memcheck of the same run: 0 errors. No effect on results (the extra ids are
  never written to), no measurable cost (about 5 KiB).
- **I8, adaptive halves gate** (`engine.cpp` `window()`, `engine.hpp`; Rusty `3f498bd` for the `STRATA_POLY_HALVES` hook,
  `528dc8c` for the residency gate, `d0d6d1b` for the hysteresis). A window with experts on the CPU used to time the
  two ways (whole, or in two halves one behind the other) and pick the faster. Now `STRATA_POLY_HALVES=0|1` (or the
  per-instance `halves` option, which wins over the env) forces a way and stops the timing. Otherwise a gate watches
  the share of a window's experts that ran on the CPU (`win_miss_ema_`, EMA 0.75/0.25 per window, counted from
  `stats_.gpu_experts` / `cpu_experts`): it starts gated off when at least half the routed experts are cached (EMA
  0.10, else 0.50), turns the gate on below 0.20 and off above 0.30, and while it is on the window goes through the
  layers whole, with no way timing, because halves break the contiguous full-VRAM CUDA graph and double the attention,
  GDN, HC and router bandwidth for little CPU overlap. Frozen runs (`STRATA_FREEZE_EXPERTS`) never take this path, as
  before. Class E1: it changes which way a window takes in live runs (frozen runs never reach it, so frozen
  identity says nothing about it). Rusty's BELL check `!bell_on(t)` on `timed` is left for Step D. Rusty has no isolated
  speed number for the gate; the IBS measurement is in the sprint report.
- **I15, staged tile classes, `STRATA_POLY_STAGED_TILES` (default OFF here)** (`engine.cpp`, `engine.hpp`; the staged-class
  part of Rusty `d95a0f6`: `staged_tile_bounds()`, `staged_tile_class()`, `kMaxStagedClasses`, `sb_row`, the round layout
  and per-class launches in `moe_rows()`, `round_row_`). The experts of a staging round used to go through one MMQ
  launch whose tiles are as wide as the widest expert's; with the toggle on they go in one launch per row-count class
  (the value is the ascending class bounds, `16,32,64` being Rusty's default), as the cached experts already do. Rusty
  turns it on by default; this tree leaves it off (unset, empty or `0`), and sizes the extra rows of the layer table in
  `alloc()` only when it is on, so with it off the allocation and the launches are what they were. It changes the order
  the MMQ stream-k kernel sums in, so the result is not bit-identical with it on (Rusty: same class as staging-width
  dependence). Class E2 toggle: off is E0 (frozen 9/9 against the previous step, acceptance counts included), on is
  quality-gated. IBS measurement, Qwen4 UD-IQ4_NL, frozen, 256 tokens, teacher-forced on the toggle-off text: KLD mean
  0.0001 to 0.0051 (max 0.157), top-1 agreement 96.9% to 100% (`runs/backport-20261210/results/quality-B12-staged-tiles.json`;
  KLD is estimated from the top-1024 lists). No isolated speed number yet. The BELL hunks of the same Rusty functions
  are not part of this entry (Step D).
- **I16, CCD-local CPU expert workers, `STRATA_CPU_CCD_LOCAL` (opt-in, Windows only)** (`cpu_experts.cpp`; Rusty `1de3584`,
  adapted: Rusty's version sits on `9440a8f`/`96d17ef` (fused CPU tiles, spin-yield, tickets), which are not ported, so the
  `g_spin_yield` branches and the fused-tile code in `cpu_experts()` are left out). With the variable set to 1, 2 or 3,
  and a CPU whose Windows CPU Sets show two or more groups of at least four logical processors that share a last-level
  cache (a Ryzen 9 9950X: two CCDs of 16 threads), the CPU-expert `Workers` pool runs on the second CCD and the process
  and the calling thread on the first (`SetProcessDefaultCpuSets`, `SetThreadSelectedCpuSets`, looked up at run time from
  kernel32). 1: the calling thread takes no task and runs the card's part (`meanwhile`) while the workers compute; 2: the
  same placement with the calling thread also taking tasks; 3: every other worker on the first CCD. The last pool to go
  gives the process its cores back. Unset or 0, or no such CPU, or any non-Windows build: nothing changes (the only
  difference is `Workers::run` doing a batch on the calling thread when it has no workers, which gives the same values).
  Which thread computes a row does not change its value, so class E0 toggle: frozen identity (tokens, top-probs, cached
  experts, acceptance counts) was checked off and on. Rusty measured +2.40% to +12.36% decode at 6 and 8 GB VRAM caps and
  -6.76% to -8.53% at 16 GB (`runs/phase4.4/Phase4.4-Summary-StopPoint.md`), hence opt-in; not measured on IBS yet.

Step C (the Qwen4 Turbo block, E2 against the previous Qwen4 path; toggle `STRATA_QWEN4_TURBO=0` restores that path):

- **K1, Qwen4 Turbo** (`src/poly/qwen4exp.cpp/.hpp`, `qwen4_fused.cu/.hpp` new, `kernels.cu`, `include/strata/poly/kernels.hpp`,
  `include/strata/kernels/q8_1_finite.hpp`, `engine.cpp/.hpp`, `qwen4_test.cu`, `CMakeLists.txt`; Rusty `eea43e5`, itself a
  port of PolyStrata `eb5ff835a`, `316008cc7`, `0e9f8b600`; the files are Rusty's state at `d0d6d1b`, before its BELL / QSA_V3 /
  GDN_PROMPT / GR_FUSED / MOE_FUSED hooks). It replaces the Qwen4 (`qwen4exp`, `qwen4exp_loop`) forward pass for decode,
  verify and the draft block: fused GR norm + quantize + write + split-SiLU + down/up projections (`q4_gr_*`), a fused GDN
  decode, `q4_moe_combine_gr_write` doing the MoE sum, shared-expert gate and the residual write in one launch (`moe_sum_later()`
  / `in_card_moe_` in `Engine`), `q4_mul_sigmoid_q8_1`, a tiled QSA indexer score and radix top-k, a split-K sparse attention
  `q4_qsa_attend` (FP16 and Q8_0 KV only; the other KV formats keep `qwen4_attend_sparse`), `draft_step_pick()` (draft head
  and the likeliest-token pick inside the draft graph), the layer-major `read()` for PLE (`on_read_layer_call()`),
  `swiglu_clamp_q8_rows` (SwiGLU and the Q8_1 quantization in one kernel, used by `moe_card()` where `swiglu_q8_` is set;
  it divides with `div.full.f32` through `q81_div` when `STRATA_Q81_FASTMATH_DIV` is defined, which `kernels.cu` and
  `qwen4_fused.cu` do) and `B6_MMVQ_ROWS=2` (`STRATA_B6_MMVQ_ROWS=0` turns it off). `qwen4_fused.cu/.hpp` carry Rusty's
  "Ported from PolyStrata" comment and no copyright line; none was added. The draft-head files `draft_head_q4.*` (K9, B1) are
  Rusty's, converted to UTF-8, with `--draft-head-q4` / `--draft-vocab-file` opt-in as there. The Turbo files omit
  `qwen4_gr_fused` (GR_FUSED, not ported). Measurement on IBS: see below; Rusty never gated Turbo on its own (it is part of its
  1.62x MTP decode and 2.98x 16k prefill over old IBS).
  - **F5** (Rusty `094c190`): the MoE graphs (`L.shared`, `L.tail`, `L.card_moe`) are keyed `(rec << 1) | in_card_moe_`, since
    Turbo records two combine modes for the same `rec`.
  - **F4** (Rusty `c6c56fc`): `Qwen4Exp::shift_rows` also shifts `sg_` (only matters for a multi-row `step()` with the fused gate).
  - **F8** (Rusty `d0d6d1b`): the batch QSA kernel is `__launch_bounds__(256,2)` (162 to 118 registers, two blocks per SM).
- **K2, Phase 3 Qwen4 linear fusions** (Rusty `3f498bd`; `qwen4exp.cpp`, `engine.cpp/.hpp`, `kernels.cu`): `Engine::lin_pair`
  (F32/BF16 `gemv_pair`, or `native_mmvq_pair`), `Qwen4Exp::lin_mixed` (up to five matrices on one input through the I13
  `native_mmvq_many/mixed/mixed_rows`), the fused router + shared-expert gate (`fuse_sh_gate()`, `router_scores()` writing
  `sg_`), and `lin(reuse_mqx)` / `lin_fits_mmq` (a prompt batch quantizes `xn_` once for matrices of one type; Rusty
  `d95a0f6`). `lin_mixed` takes different kernels for n = 1 and n = 2..8, so a kept window row is not bit-equal to `eval(n=1)`
  for IQ4_NL weights (boundary review item 10). IBS-only: `moe_shared()` throws `std::logic_error` if the fused gate is used
  for a layer whose `router_scores()` never ran (boundary review item 12; a host flag cannot see which call wrote `sg_` once
  the head replays from a graph, so it only catches a layer that never ran it).
- **K3, `gdn_mma` tensor-core chunked GDN prefill, `STRATA_GDN_MMA` (default on)** (`src/kernels/cuda/gdn_mma*.cu/.cuh`,
  `include/strata/kernels/gdn_mma*.hpp`, `src/poly/gdn_mma.hpp`, the `strata_gdn_mma` CMake library; Rusty `3f498bd`).
  Adapted from ggml-org/llama.cpp `7182ef71` (PR #29353, MIT; the notices in the files are Rusty's and unchanged). Used by
  `Qwen4Exp::run_gdn` for n >= 64 without snapshots; `STRATA_GDN_MMA=0` turns it off. The prompt split changes the GDN state
  (boundary review item 11), so a cold prompt, a prefix-cache resume and a checkpointed resume are not bit-equal.
- **K4, QSA `load_v` vectorization, `reuse_mqx`, `xq_` reuse** (`qwen4_fused.cu`, `qwen4exp.cpp`; Rusty `d95a0f6`, `dda424e`):
  in Rusty's `d0d6d1b` files as they are.
- **I6, Qwen4 half: `scratch_layouts()` / `two_scratch_`** (`qwen4exp.cpp/.hpp`; Rusty `dda424e`): the decode and draft calls
  use a compact scratch (`buf_rows_` = `kStageRows - 1` rows; the draft block's `m * hc_` rows are cut to `buf_rows_ / hc_`) and
  the prompt batch's scratch is lent to the expert cache between prompts, as for the other engines. This replaces the I6
  deviation above: `Engine::lends_prompt_buffers()` and its `Qwen4Exp` override are removed.
- **Toggle `STRATA_QWEN4_TURBO=0`** (IBS only; `qwen4exp.cpp/.hpp`, `engine.cpp/.hpp`): keeps the previous HC/GR forward pass
  compiled next to Turbo. With it, `Qwen4Exp` does the old `hc_mix` and `qwen4_hc_combine` launches, `lin_mixed`,
  `lin_pair`, the fused GDN decode, the fused QSA score/top-k/attend, the fused output gate, `draft_step_pick` and `gdn_mma` are
  off, `swiglu_q8_` and `B6_MMVQ_ROWS` stay off, and the PLE `read()` runs every call whole as before. It does not undo
  the shared pieces of Step B (staging, lending, cache policy) or the scratch layout (I6), so `cached_experts` is about 30
  smaller than on the previous binary with the same reserve; compare with `--vram-reserve-mib` matched (see the C1 report).
- **Turbo quality on IBS, quick probe** (`STRATA_POLY_STAGED_TILES` off, frozen, cap 15360, 256 tokens, teacher-forced on the
  previous binary's text, KLD estimated from the top-1024 lists as in the I15 entry; previous binary = `bin\B13`): 4k no-draft
  KLD mean 0.00375, max 0.0736, top-1 agreement 97.7% (250/256); 4k MTP KLD mean 0.00457, max 0.0902, top-1 97.3% (249/256).
  Rusty's accepted range for a kernel change is KLD mean about 0.004 to 0.010 and top-1 of at least 95%. The wider matrix (1k and
  16k, other KV formats, `qwen4exp_loop`, Q4_K_M) is the next session's job.
- **`poly_draft_race_test`: one discarded warm-up run** (`src/poly/draft_race_test.cpp`; IBS only, Step C): with Turbo the Qwen4 read
  takes the layer-major path and gives the draft block 4 calls, so the test no longer skips (it skipped on the previous binary,
  exit 3). It then failed: the first engine a process opens caches 13 more experts (6817 against 6804) than the later ones, because
  the process keeps some of the VRAM it allocated, so a few experts run on the card instead of the CPU and its probabilities
  differ from the later runs'. Runs 2 and 3 matched each other bit for bit, the failure was the same under
  `CUDA_LAUNCH_BLOCKING=1`, and filling free VRAM and pinned memory with a pattern before each engine changed nothing: a cache
  difference, not a race and not stale memory. The test now runs one engine first and does not compare it. With that, 7 of 7
  later runs match the reference bit for bit in guesses, probabilities and state (also frozen, and with a 15360 MiB cap).

Step D (the Phase 4.4 kernels as toggles; each one's OFF state is token-identical to the step before):

- **K7, `STRATA_POLY_MOE_FUSED`, fused grouped MoE** (`src/poly/moe_grouped.cu/.hpp` new, `engine.cpp/.hpp`, `CMakeLists.txt`; Rusty
  `2e9a530`, a port of PolyStrata `4b6b7aa`, source commit `3649b66`; file headers are Rusty's: Niko1221 and the Strata
  contributors, VecSzn and the PolyStrata contributors, MIT). Two launches (gate + up + SwiGLU + clamp + Q8_1 in
  `poly_gu_fused_kernel`, then an LDS-staged `poly_down_lds_kernel`, with GPU expert dedup for a few tokens) replace the
  three launches of `Engine::moe_card()` where the formats and widths are supported (`poly_moe_fused_supported`). **IBS default
  differs from Rusty**: Rusty turns it on for every architecture (`a10c62c`); here, unset means on only where `swiglu_q8_` is set
  (`Qwen4Exp` with Turbo, where `moe_card()` already fuses the SwiGLU into Q8_1 through the same `q81_div` quantization), off for
  every other architecture; `STRATA_POLY_MOE_FUSED=0` is off everywhere, any other non-empty value forces it on for every
  architecture the kernels support (not checked for KLD outside Qwen4). The decision is `Engine::moe_fused_`, set in `alloc()`,
  which also allocates the 1 KiB dedup table `d_grp_` only when on; `moe_grouped.cu` is Rusty's file unchanged. Rusty
  measured +1.09% to +4.17% on top of BELL. IBS check: frozen strict identity against the Step C binary 9/9, with the default
  and with `STRATA_POLY_MOE_FUSED=0` (the kernel ran in a short nsys trace, but `moe_card()` only runs for fully cached layers
  and the draft block, so without BELL a frozen run calls it once in 48 tokens; the real exercise is under BELL, below).

- **K5, `STRATA_QWEN4_BELL`, `STRATA_POLY_BELL`, `STRATA_POLY_BELL_MULTI`, the GPU doorbell** (`src/poly/bell.cuh` new, `kernels.cu`,
  `include/strata/poly/kernels.hpp`, `engine.cpp/.hpp`, `qwen4exp.cpp/.hpp`; Rusty `73d930f` and the defaults of `a10c62c`, a port of
  PolyStrata `762a86d`, `1385941`, `35bb9a7`, source commit `3649b66`; `bell.cuh` carries Rusty's header, VecSzn and the
  PolyStrata contributors, MIT). A layer of which only some experts are cached now runs on the card too: `moe_card()` takes the
  card's routing, points the experts that are not in VRAM at a zero slot (`d_zslots_`, `zero_slot_`), and `bell_ring` copies the
  layer's input to a mapped pinned buffer (`hmalloc(..., live = true)`, `cudaHostAllocMapped`) and rings the CPU workers, which
  compute the missing experts while the card works on the cached ones (`bell_serve()` on the host, `bell_job()` per ring);
  `bell_add` folds their result into the layer output. `count_picks` keeps the per-(layer, expert) pick counts in `d_use_`,
  which `follow()` drains into `use_`/`recent_`. `STRATA_POLY_BELL_MULTI` lets a window of up to `kCpuRows` rows ring at
  once (`card_rows()` sizes `g_`, `h_`, `d_`, `q8_`, `d_ids_`, `d_wts_`, `h_ids_`). The MoE graphs are keyed `(rec << 2) |
  (in_card << 1) | bell_` (F5 extended), the fused-pass graph key gains `bell_`, `window()` leaves the halves gate off and
  `eval()` does not time a doorbell call. Qwen4Exp turns it on through `bells()` (`bells_on_`, `STRATA_QWEN4_BELL=0` off) and
  `defer_moe_combine()` is off while ringing. IBS differences from Rusty: (1) `bells()` is `turbo_ && bells_on_`, because the early ring
  rides on Turbo's `in_card_moe_` layout, so `STRATA_QWEN4_TURBO=0` never rings; (2) `d_use_` is allocated only when
  `bells()`, so every other architecture, and Qwen4 with BELL off, keeps its previous VRAM layout (Rusty allocates it
  everywhere for `STRATA_POLY_CACHE_TRACE`, which is not ported); (3) the `iota_` padding keeps IBS's `94514f01a` form
  (`card_rr + roundup(n, 128) + 128`), which is Rusty's own later fix (`92e517e` on `fix/iota-pad`) written with `card_rr`;
  (4) `STRATA_POLY_CACHE_TRACE` hooks of `32a04ea` are not ported. Default: Rusty's final (`a10c62c`), BELL and BELL_MULTI on,
  `=0` off; for IBS this is only ever on for `qwen4exp` / `qwen4exp_loop` with Turbo. Rusty measured +3.85% to +18.12% decode
  (six cells, non-overlapping, `runs/phase4.4/U-BELL.md`) and KLD mean 0.0040 to 0.0101, top-1 95.3% to 99.6% against off. IBS
  check (frozen, cap 15360, 256 tokens, teacher-forced on the BELL-off text, KLD from top-1024 lists): BELL and BELL_MULTI on
  against `STRATA_QWEN4_BELL=0`, 1k / 4k / 16k x no-draft / MTP: KLD mean 0.0023 to 0.0051 (max 0.138), top-1 96.9% to 99.6%
  (MTP acceptance 75.7 to 79.2, 73.8 to 69.5, 78.5 to 70.7); BELL without MULTI at 4k and 16k: KLD 0.0023 to 0.0033, top-1 95.7% to
  98.8%. Off is token-identical to the step before (9 of 9) and on is bit-repeatable (9 of 9 against itself). Speed on IBS:
  see the Step D report.

- **K6, `STRATA_QSA_V3`, tensor-core QSA** (`src/poly/qwen4_qsa_tc.cu/.hpp`, `qwen4_kv_nvfp4.hpp` new, `qwen4exp.cpp`, `CMakeLists.txt`;
  Rusty `f557917` and the default of `a10c62c`, a port of PolyStrata `71ceb11`, `becd21d`, source commit `3649b66`; headers are
  Rusty's: VecSzn and the PolyStrata contributors, MIT, with the Basalt (jesdga95) and Infernix / NInfer Apache-2.0 notice; the NVFP4
  codec in `qwen4_kv_nvfp4.hpp` is the one Rusty carries, from Niko1221/Strata#7983 by EscobozaEstrada). A warp-specialized
  tensor-core prompt attention, a split-K `attn_chunk_v2` and a tensor-core `verify_attn` (G = 8, head dim 256) for the FP16 and
  Q8_0 KV caches (and an unrotated NVFP4-G16 pool that this tree never builds, since no IBS code stores one), called from
  `Qwen4Exp::run_qsa` ahead of Turbo's split-K attend, with the sigmoid output gate and the Q8_1 quantization fused in when
  `dense_rows == 0`. Default on (`STRATA_QSA_V3=0` off, `=2` forces `attn_chunk_v2`); it needs sm80+: the kernels carry
  `__CUDA_ARCH__ >= 800` guards and `q4_qsa_attend_v3` returns false on an older device (`device_is_sm80`), which falls back to
  the Turbo kernel. IBS: the sources and the hook are CUDA only (`STRATA_POLY_TC_KERNELS`, set by CMake when `STRATA_ENABLE_CUDA`,
  so HIP, Metal and SYCL builds leave them out), and the hook needs Turbo (`STRATA_QWEN4_TURBO=0` keeps the old attend). Rusty
  measured +13.43% / +13.88% prefill at 16k and +5.51% / +4.96% at 4k, KLD mean 0.0035 to 0.0087, top-1 95.7% to 100%. IBS check
  (as for K5; on against `STRATA_QSA_V3=0`): 1k no-draft and MTP bit-identical (KLD 0), 4k no-draft KLD 0.0031 (top-1 96.1%), 4k MTP
  0.0039 (97.3%), 16k no-draft 0.0034 (99.2%), 16k MTP 0.0050 (97.7%), max 0.080. Off is token-identical to the step before (9 of 9) and on is
  bit-repeatable (9 of 9 against itself). Speed on IBS: see the Step D report.

- **K8, `STRATA_POLY_GDN_PROMPT`, fused GDN prompt recurrence (opt-in, default OFF)** (`src/poly/qwen4_gdn_prompt.cu/.hpp` new,
  `qwen4exp.cpp`, `CMakeLists.txt`; Rusty `a13a89f`, a port of PolyStrata `15ad372`, `b218be3`, source commit `3649b66`; headers are
  Rusty's: VecSzn and the PolyStrata contributors, MIT, with the Infernix / NInfer (Ian Ranson, Neroued and contributors) and Basalt
  Apache-2.0 notice). A NInfer-style chunk-16 fused conv, gate and delta-net recurrence for prompt batches of `n >= 16` (Qwen4
  geometry: `s_dim` 128, 16 k heads, 32 or 48 v heads, conv kernel 4; sm80+), called from `Qwen4Exp::run_gdn` without capture or
  snapshots; it reads the strided `qkvz` / `ba` projections itself, so the two `qwen4_split_2` launches move behind the hook, and
  it reuses the `qkv_` scratch. `STRATA_POLY_GDN_PROMPT=1` turns it on. Like K6 it is CUDA only (`STRATA_POLY_TC_KERNELS`) and
  needs Turbo. Rusty measured +1.63% to +2.55% prefill at 4k and 16k (5 reps; its own R2 rule says confirm below 3% at 10 reps)
  and KLD mean 0.0060 to 0.0106, top-1 95.3% to 99.2%. IBS check (as for K5; on against off): KLD mean 0.0040 to 0.0119 (1k no-draft
  0.0119, 1k MTP 0.0040, 4k 0.0046 / 0.0048, 16k 0.0050 / 0.0068; max 0.22), top-1 96.1% to 98.1%; Rusty's own binary on the 1k no-draft
  cell gives 0.0116 and the same 249 of 256, so the one cell above Rusty's usual 0.010 is the kernel's, not the port's. Off (the
  default) is token-identical to the step before (9 of 9) and on is bit-repeatable (9 of 9 against itself). Not turned on.

- **B3, credit and records for the PolyStrata ports above** (`LICENSE`, this file). `LICENSE` gained "Copyright (c) 2026 VecSzn and the
  PolyStrata contributors" in Step C. Rusty's section "Opt-in Ports from PolyStrata (`4918713..3649b66`, default OFF)" lists the five
  switches below; here is what each is in IBS (all C++ and CUDA only, no C ABI shim and no Rust):
  - `STRATA_POLY_MOE_FUSED` (PolyStrata `4b6b7aa`, source commit `3649b66`, MIT): `src/poly/moe_grouped.{cu,hpp}`, wired into
    `Engine::moe_card` (`src/poly/engine.cpp`); IBS default: on only where `swiglu_q8_` is set (see K7).
  - `STRATA_QSA_V3` (PolyStrata `71ceb11`, `becd21d`, source commit `3649b66`, MIT, Apache-2.0 Basalt and Infernix / NInfer notices
    carried): `src/poly/qwen4_qsa_tc.{cu,hpp}`, `src/poly/qwen4_kv_nvfp4.hpp`, wired into `Qwen4Exp::run_qsa` with the fused output sigmoid
    gate and Q8_1 quantization when `dense_rows == 0` (see K6).
  - `STRATA_POLY_GDN_PROMPT` (PolyStrata `15ad372`, `b218be3`, source commit `3649b66`, MIT, Apache-2.0 Infernix / NInfer and Basalt
    notices carried): `src/poly/qwen4_gdn_prompt.{cu,hpp}`, wired into `Qwen4Exp::run_gdn` for `n >= 16` without capture or snapshots
    (see K8).
  - `STRATA_QWEN4_BELL` and `STRATA_POLY_BELL_MULTI` (PolyStrata `762a86d`, `1385941`, `35bb9a7`, source commit `3649b66`, MIT):
    `src/poly/bell.cuh`, `count_picks` / `bell_ring` / `bell_add` / `bell_ack` in `kernels.{hpp,cu}`, wired into `Engine` and `Qwen4Exp`
    (see K5); `STRATA_WORKER_SPINS` is untouched.
  - **Not ported**: `STRATA_POLY_GR_FUSED` (PolyStrata `a964020`, `becd21d`; Rusty `b8e41a1`), which Rusty measured at -1.29% to -9.35%
    and dropped. `qwen4exp.cpp` does not need `qwen4_gr_fused.*`, so the files are not in this tree. Also not ported: FUSED_TILES and
    SPIN_YIELD (Rusty `9440a8f`), task TICKETS (`96d17ef`), DiffLing, the C ABI shims and the DLL build, and `STRATA_POLY_CACHE_TRACE`.
  - Files with no copyright header in Rusty, left as they are: `qwen4_fused.cu/.hpp` (only "Ported from PolyStrata"), `cpu_topology.hpp`,
    `stage_copy.hpp`, `draft_head_q4.hpp/.cuh` (a feature description only). `qwen4_qsa_tc.hpp`, `qwen4_gdn_prompt.hpp` and
    `moe_grouped.hpp` still say "default OFF" in their header comments, as in Rusty, where the defaults moved afterwards (`a10c62c`).

## DeepSeek-V4.1 engine (`src/dsv41`, from Strata v0.2.4)

Added 2026-10-24 to run DeepSeek-V4.1-Flash-1017 (ISTA-DASLab's GSQ-RCO GGUF sets) on the A6000 VM. Neither engine of
this fork reads a `deepseek41` GGUF (`strata-poly` knows `deepseek4`, V4 Flash), and the pinned llama.cpp predates the
architecture, so the engine is upstream Strata's third one, `strata-dsv41` - itself a port of Project Maya's `maya-ds4`
(MIT; `third_party/project-maya/NOTICE.md`, the vendored EXL3 / sampler / window kernels under `src/dsv41/vendor/`).

- **Taken unmodified from Niko1221/Strata `v0.2.4` (96ca4383):** `src/dsv41/`, `include/strata/dsv41/`, `tests/dsv41/`,
  `tools/dsv41/{pack_gguf,smoke,tune}.py`, `data/dsv41/` (the shipped hot-expert profiles), `tools/trellis/tqenc.{cpp,hpp}`
  (the tests' encoder), `third_party/project-maya/`, `third_party/ggml/ggml-common-tq.h`, and upstream's `docs/DEEPSEEK41.md`
  (rewritten for this fork afterwards). `diff -r` against the tag's tree is the check.
- **`src/kernels/cpu` and `include/strata/kernels/cpu`:** upstream's `iq_avx2.{cpp,hpp}`, `iq_avx2_rows.inl`,
  `iq_avx512.{cpp,hpp}` replace this fork's v0.1.45-poly.1 copies - they add the engine's CPU lane rows `iq256x_rows` /
  `iq512x_rows` (ggml's float order, so a token's dot is ggml-cpu's bit for bit) and, upstream states, leave `iq256_*` /
  `iq512_*` as they were (`iq_avx2_parity` is the check here) - and the trellis CPU lane `tq_cpu.{hpp,cpp}`,
  `tq_avx2.cpp`, `tq_avx512.cpp`, `tq_states.hpp`, `tq_computed.hpp` is new in `strata_kernels_cpu`. `expert_layout.hpp`
  stays at layout version 4: upstream's 5 only adds Hadamard-folded packs, which nothing here makes or reads.
  `iq_avx512.cpp` is built with `-mavx512vpopcntdq -mbmi2` as upstream does (`iq512x_rows` uses them).
- **`CMakeLists.txt`:** upstream's `strata-dsv41` block as it is, but ggml.h / ggml-cpu.h come through
  `strata_kernels_cpu`'s `ggml-cpu` link from the submodule (no FetchContent, rule 1), and the option is turned on by the
  `Makefile` (`STRATA_BUILD_DSV41=ON`; `strata-dsv41` is in `TARGETS`). The engine is compiled with
  `STRATA_DSV41_TQ_CPU=1`, the ggml-cpu lane the IST-DAS sets' experts beyond VRAM run on.
- **Not taken:** upstream's `setup.py` / `strata launch` plumbing (rules 1 and 2), the signed engine-package feed, the
  Python server's `serve/dsml.py` (this fork's front end parses DSML with llama.cpp's `common/parsers/deepseek.cpp`,
  below) and the fixture template `serve/fixtures/deepseek41/chat_template.jinja` (the GGUF's own template is used).
- **Serving:** the front end starts it like the other two, `--engine strata-dsv41 -m <shard 1> ... -- --pack <pack>
  --max-context N --dspark auto`; `--serve` is added. Its line protocol is the one `frontend/engine.hpp` speaks
  (`READY`, `INFO`, `T`, `DONE`, `ERR`); its extra `STAT` and `NOTE` lines are ignored as `OTHER`. The front end's
  vocabulary load falls back to the `general.architecture` override (USTRAT-6's path) because the pinned llama.cpp
  does not know `deepseek41`.

## Removed

Each entry names the rule above that it satisfies.

- **Rule 1, installers and downloaders:** `setup.py` (8,223 lines: hardware detection, pip, CUDA, llama.cpp zips,
  prebuilt engines from GitHub releases, model files from Hugging Face or ModelScope, pack and MTP orchestration,
  run-config JSON, start), `setup.sh`, `SETUP.bat`, `START-HERE.bat`, `UPDATE.bat`, `update.sh`, `Dockerfile`,
  `docker-entrypoint.sh`, `.dockerignore`, `flake.nix`, `flake.lock`, `requirements.txt` (replaced by
  `tools/requirements.txt`: numpy and regex, for the offline tools only), `conftest.py` (pytest root for
  `setup.py`'s tests), `tools/strata_mcp.py` (an installer driven over MCP), `tools/image/` (stable-diffusion.cpp,
  Vulkan SDK and model downloads), `tools/hip/package_windows.py` (AMD nightly wheels), and their tests
  (`tools/test_setup_*.py` with two golden JSONs, `test_strata_mcp.py`, `test_qimage.py`,
  `test_docker_entrypoint.py`, `test_poly_prebuilt.py`). The jobs of `setup.py` that were not downloads (choosing
  engine flags per card, RAM and context) become documented flags in `README.md`.
- **Rule 2, Python in the serving path:** `serve/` (92 files, 33.9k lines: the HTTP server with the OpenAI,
  Anthropic and Responses dialects, the jinja2 chat templating, the Python tokenizer path, the per-family
  reasoning and tool-call parsers, MCP, structured output, replicas, Prometheus, the hardware monitor, the web
  UI and 58 test files) and `polystrata.py` (the terminal front end, which imports `serve/`). Replaced by the C++
  front end in `frontend/`, built from the pinned llama.cpp's `common`, `mtmd`, `cpp-httplib` and the
  engine-agnostic files of `tools/server`. The engines' stdin/stdout protocol is unchanged.
- **Rule 4, marketing:** the six translated READMEs (383 KB), `docs/media/` (12 MB: a 9.6 MB demo video still,
  a 1.8 MB GIF, the figure SVGs and their generator), `.github/` (issue and PR templates), `SECURITY.md` (the
  upstream project's advisory process) and `AGENTS.md` (contributor notes for upstream's tests and installers).
  `README.md` is rewritten for this fork (PLAN.md step 10); the fork's model-file record is `docs/MODEL-FILES.md`,
  its measurements are the "Measured" section of `README.md` (records in history at 7551f138).
- **Documents only removed components (decided 2026-10-17):** `docs/INSTALL.md`, `AI_SETUP.md`, `MCP_SERVER.md`,
  `IMAGES.md`, `LLAMA_SWAP.md`, `COMMUNITY_BENCHMARKS.md`, `FAQ.md`; `chat.py` (a terminal client) and
  `tools/calibrate.py` (imports `setup` and `serve.server`), with their tests.
- **Scripts that imported removed modules (decided 2026-10-17):** the engine gate scripts that drove the engine
  through the Python server's `StrataEngine` class (`tools/batch_groups_cache_test.py`, `cancel_park_test.py`,
  `conversation_cache_*.py`, `conversation_restore_speed.py`, `logit_bias_english_example.py`,
  `logit_bias_http_probe.py`, `session_pressure_test.py`), `tools/strata_bench.py` with `bench.sh` and `BENCH.bat`
  (one helper from `setup`), `tools/make_poly_release.py`, and the tests that imported `setup` or `serve`
  (`test_mtp_fetch.py`, `test_shards.py`, `test_strata_tokenizer.py`, `test_effort_end_args.py`,
  `test_research_run.py`, `test_benchmark_prompt.py`, `test_dll_closure.py`, `test_windows_amd_gpu.py`, the
  `test_conversation_cache_*` and `test_strata_bench.py`). Upstream's copies run against upstream.
- **Per-machine results and logs (decided 2026-10-19):** upstream's `bench/results/` (23 MB, one directory per
  community machine) and the fork's own `bench/unbiased/` run directories (57 MB). A result from one machine is a
  record, not source; the numbers that matter are in `README.md` "Measured", and the directories are in history at
  7551f138. `bench/` keeps what is reusable: `bench_vs_llama.py` with `profile_corpus.json`, the kernel probes, and
  `bench/correctness/` (the step-12 harness, moved from `bench/unbiased/correctness/scripts/`).
