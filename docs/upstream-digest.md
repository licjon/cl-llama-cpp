# llama.cpp Upstream Digest

Pin at last update: 4988f6e866057afd130c1515ecef0c9bab9a15f8
Last covered upstream commit: 2ce91a907516f72be176f3bd9eb39a578b033060

---

## 2026-08-15 — 812 commits since pin

### New Features

- **DeepSeek V4 architecture** (#24162): Full support for the DeepSeek V4 model family, including hyper-connections, lightning indexer, and fused ops. This is a large new architecture with custom attention patterns and MoE routing.
- **DeepSeek V4 MTP + DSpark speculative decoding** (#25784, #25173): Adds speculative decoding via "DSpark" sidecar draft models for DeepSeek V4, plus MTP (multi-token prediction) layers.
- **DFlash speculative decoding** (#22105): New speculative decoding method using "DFlash" draft models, supported across several architectures including Nemotron 3.5 (#26905).
- **Eagle3 speculative decoding** for Qwen3.5/3.6 (#24593), GPT-OSS (#25794), Minimax2, and others. A tree-based draft approach.
- **MiniMax-M3 (MSA)** (#24908): MiniMax Sparse Attention architecture — a new sparse attention mechanism with dedicated memory implementation (#26338).
- **MiniMaxText01 / MiniMaxM1** (#27018): Recurrent + attention hybrid model with logits masking.
- **GLM 5.2 with DSA Indexer** (#25407, #25980): GLM model with a learned indexer for dynamic sparse attention, plus vision support (#26126).
- **Granite-Switch** (#25107): IBM's mixture-of-experts switch architecture.
- **Granite Speech Plus** (#24818): Speech-capable Granite model.
- **Hy3 (hy_v3) with MTP** (#25395): Hunyuan V3 model with multi-token prediction speculative decoding.
- **Qwen3-TTS** (#26254): Text-to-speech model for Qwen3 family (note: breaking change to llama-tts binary).
- **Qwen3-Next MTP** (#25589), **DeepSeek V3.2 MTP** (#26457), **GLM-4.7-Flash MTP** (#24868), **Step3.5/3.7 Flash MTP** (#24340), **Nemotron MTP** (#26725), **MiMo V2 MTP** (#26412): Multi-token prediction layers added to many existing model architectures.
- **Muse Glimmer** (#26841): New model architecture with tool-calling support.
- **Laguna XS.2, M.1, S-2.1** (#25165, #26232): New Laguna model family.
- **Nanbeige4.2** (#25994), **LFM2.5 variants** (#24913, #25008), **pocket-tts** (#26871): Additional new model support.
- **Q2_0 quantization** (#24448): New 2-bit quantization type with CPU, CUDA (#25707), Metal (#25419), Vulkan (#25430), and OpenCL (#25160) backends.
- **Multi-output backend sampling** (#25532): Allows samplers to run on GPU for multi-output decoding. The penalties sampler got a CUDA backend (#25262).
- **Load mode refactoring** (#20834, #26081): The old `use_mmap`/`use_mlock`/`use_direct_io` booleans in `llama_model_params` are replaced by a single `llama_load_mode` enum with values AUTO, NONE, MMAP, MLOCK, MMAP_MLOCK, DIRECT_IO. AUTO avoids mmap on integrated GPUs.
- **`llama_version()` API**: Returns the library version string at runtime.
- **`llama_ftype_name()` / `llama_model_ftype()`** (#25134): Query and display a model's quantization type as a human-readable string.
- **`llama_vocab_get_suppress_tokens()`**: Access model-specific suppress tokens from GGUF metadata.
- **`llama_sampler_copy()`**: Copy mutable sampler state between two sampler instances of the same type, without cloning.
- **`llama_model_n_layer_nextn()`**: Query the number of MTP (next-N) layers in a model.
- **Semantic versioning** (#26839): llama.cpp now uses semantic versioning via CMake.
- **Server: MCP stdio support** (#26062): The server can now act as an MCP (Model Context Protocol) tool provider.
- **Server: tool isolation via Docker/Podman/SSH** (#26507, #26774): Run tool calls in sandboxed containers.
- **Server: LRU scheduler** (#26572): Multi-model router with LRU-based model eviction.
- **Server: model management API** (#23976): Download, load, and unload models via REST API.
- **Server: /responses API streaming** (#25348): Timings and progress in the /responses endpoint.
- **Server: real-time model load progress** (#24828): SSE feed for model loading status.
- **CLI: HTTP-based implementation** (#24948): The CLI tool now connects to a local server over HTTP instead of linking the library.
- **`llama` app with download subcommand** (#24982): A unified `llama` binary with model downloading.
- **`n_outputs_max_per_seq` context param**: New field in `llama_context_params` to limit outputs per sequence.

### Bug Fixes

- **Sampler `n_vocab` parameter added to penalties** (#26520): `llama_sampler_init_penalties` now takes `n_vocab` as its first argument, decoupling it from the sampler data struct. The old `-1 = context size` option for `penalty_last_n` is removed.
- **DRY sampler drops `n_ctx_train`** (#26524): `llama_sampler_init_dry` no longer takes `n_ctx_train`; the "full-context windows" concept is removed from history-based samplers.
- **SWA not enabled for EXAONE 4.5** (#26848): Sliding window attention was incorrectly disabled.
- **KV cache quantization fix for DSV4** (#25202): Quantized KV caches could produce incorrect results.
- **Flash attention precision on Gemma E4B MTP** (#25148): Wrong precision settings caused bad outputs.
- **Speculative decoding crash on long prompts for Eagle3** (#24707): Out-of-bounds access fixed.
- **OOB reads in UGM tokenizer** (#18750): Out-of-bounds reads in precompiled_charsmap handling.
- **Seq-rm fix for DeepSeek V4** (#25588): Cache sequence removal was incorrect.
- **Metal NORM/RMS_NORM for partial simdgroups** (#26708): Incorrect results for certain row lengths.
- **CPU affinity mask ignored on Android** (#26838): Thread affinity settings were not being applied.
- **CUDA thread/block count in quantized copy kernels** (#26731): Incorrect launch parameters.
- **Integer overflows in binary ops CUDA** (#24706): Large tensors could trigger truncation.
- **CUDA data races in block_reduce** (#26385): Shared memory reuse race condition.
- **Grammar: degrade max repetition >= 2000 to unbounded** (#26613): Prevents pathological grammar performance.
- **Various SYCL, Vulkan, OpenCL, Metal, and HIP backend fixes** across dozens of commits.

### Capability Gaps

These upstream changes touch the llama.cpp public API but are **not present** in `src/bindings.lisp` or `*binding-deps*`:

- **BREAKING — `llama_sampler_init_penalties` signature changed**: Now requires `n_vocab` as its first argument: `(n_vocab, penalty_last_n, penalty_repeat, penalty_freq, penalty_present)`. The existing CFFI binding has the old 4-argument signature and **will crash or produce wrong results** when called against a new build.
- **BREAKING — `llama_sampler_init_dry` signature changed**: The `n_ctx_train` parameter was removed. Old signature: `(vocab, n_ctx_train, dry_multiplier, ...)`. New: `(vocab, dry_multiplier, ...)`. The existing binding passes an extra argument.
- **BREAKING — `llama_model_params` struct layout changed**: `use_mmap`, `use_direct_io`, `use_mlock` (three bools) replaced by `load_mode` (enum `llama_load_mode`). A `load_mtp` bool was added. The struct size and field offsets have shifted.
- **BREAKING — `llama_context_params` struct layout changed**: `n_outputs_max_per_seq` (uint32_t) was inserted after `n_outputs_max`, shifting all subsequent fields.
- **New function `llama_version()`**: Returns a version string. Not bound.
- **New function `llama_ftype_name()`**: Converts `llama_ftype` enum to human-readable string (e.g. "Q8_0"). Not bound.
- **New function `llama_model_ftype()`**: Returns the model's quantization type as enum. Not bound.
- **New functions `llama_load_mode_name()` / `llama_load_mode_from_str()`**: Convert between the new `llama_load_mode` enum and strings. Not bound.
- **New function `llama_model_n_layer_nextn()`**: Returns the number of MTP (next-N prediction) layers. Not bound.
- **New function `llama_vocab_get_suppress_tokens()`**: Returns model-specific suppress tokens from GGUF metadata. Not bound.
- **New function `llama_sampler_copy()`**: Copies mutable sampler state from src to dst without cloning. Not bound.
- **New enum `llama_load_mode`**: AUTO/NONE/MMAP/MLOCK/MMAP_MLOCK/DIRECT_IO. Not defined in bindings.
- **New enum value `LLAMA_FTYPE_MOSTLY_Q2_0` (= 41)**: For the new Q2_0 quantization. Not in enum definition.
- **New op `GGML_OP_LIGHTNING_INDEXER`** (#24231): Implements DSV4 lightning indexer. Not in ggml-op enum if bindings track ops.

### Other / Internal

- **Build**: Semantic versioning via CMake (#26839); GGML versions bumped to 0.15.2 through 0.20.0; BoringSSL updated multiple times; cpp-httplib updated to 0.48–0.53; subprocess.h vendored and patched.
- **CI**: ROCm 7.14 target (#25775); Ubuntu-ROCm disabled (#26969); Windows ROCm in check-release (#26897); SYCL in check-release (#24583); thread sanitizer fixes; ccache removed.
- **CUDA**: CUDA graphs on Volta+Turing (#25749); virtual device support (#25228); fused RMS_NORM+MUL+ROPE (#26767); WKV7 warp-per-row kernel (#26111); various MMQ refactors.
- **Metal**: Q2_0/TQ2_0 support; BF16 repeat/concat; depthwise conv2d; rope_back; FWHT kernel; lightning indexer; snake activation fusion; col2im_1d.
- **Vulkan**: Q2_0 support; gated_delta_net; POOL_1D; col2im_1d; CONV_3D; GET_ROWS_BACK; numerous MoE and FA optimizations.
- **SYCL**: Flash attention via oneDNN; fused GLU/RMS_NORM+MUL; Q2 mul_mat; conv_2d/3d; tensor split mode; MoE reorder support; various type support expansions.
- **OpenCL (Adreno)**: Extensive Adreno GPU optimization: MoE prefill GEMM, FA decode, dp4a dense kernels, compiled kernel binary caching, noshuffle format fixes.
- **Hexagon**: MUL_MAT tiling rework, flash attention rewrite, L2 cache dirty-bit tracking, CLAMP/VISION_ROPE ops, op-trace support.
- **WebGPU**: FA improvements for quantized KV; NVFP4 support; conv2d_dw kernel; MTP inference optimization.
- **Server UI**: Major UI refactoring (stores, constants, contexts, styles); agentic features (filesystem mentions, CWD, slash commands); MCP servers settings; conversation import/export; model load progress bar; symbolic math sandbox; mobile improvements.
- **Converters**: Many converter fixes for new models; split MTP export; endianness conversion for Q1/TQ2; per_layer_config handling.
- **Docs**: AI-generated code policy updated; conda-forge instructions; maintainer PR link.
- **Refactoring**: Fused ops refactor (#24646); model loading refactor (#24980); prompt cache state ownership (#25649); batch construction refactor (#24843).

---

## 2026-08-21 — 134 commits since last digest

### New Features

- **Kimi-K3 text model** (#26185): Moonshot's Kimi K3 — a hybrid architecture combining KDA (linear/recurrent) attention with MLA (full) attention. Introduces five new mechanisms over Kimi-Linear: cross-layer residual attention, latent MoE (1024 experts, up from the previous max of 512), "situ" activation (replaces SwiGLU), MLA output gating, and a full-rank KDA gate. Includes full chat template with reasoning and tool-call support.
- **BailingMoE3** (#26608): ByteDance's Bailing MoE v3 architecture with speculative decoding support, Q-LoRA (Ling-3.0-tiny), and SwiGLU activation clamping. Includes both flash and tiny model variants.
- **GraniteSWA / GraniteMoeSWA** (#25505): IBM Granite models with sliding window attention and per-layer rope pattern control. Adds a new `has_rope` hparam and `rope_pattern` array for models that mix RoPE and NoPE layers.
- **dots3-note** (#27060): New model architecture with DSA-iSWA (dynamic sparse attention with interleaved sliding window attention) KV cache.
- **DSpark speculators-format support** (#26275): The DSpark speculative decoder now accepts SpecForge-exported drafts with reduced vocabulary, bonus-anchor block layout, and d2t remapping tables.
- **`--mmproj-device` argument** (#23255): Lets you place the vision projector (multimodal) on a specific GPU device instead of the default.
- **`--models-dir` MTP loading** (#24431): The models directory auto-discovery now finds MTP (multi-token prediction) assistant models for speculative decoding.
- **`ggml_rope_set_offset()`** (#27120): New ggml operation that applies RoPE with an explicit position offset, supported on CPU, Metal, CUDA, Vulkan, OpenCL, SYCL, WebGPU, and Hexagon backends.
- **llama.cpp version 0.2.0** (#27498): Major version bump with semantic versioning now enforced via CMake. Includes a `release.sh` script for release preparation.
- **Server: model endpoint auth** (#26347): The `/models` endpoints are now private (require API key) when authentication is enabled.
- **Server: sleep refactor** (#27376): The `/metrics` endpoint remains accessible while the server is sleeping. Sleep state handling cleaned up with cached responses.
- **Server: dedup-cache-models preset** (#27346): New preset option for deduplicating cached models in multi-model setups.
- **LLAMA_MAX_EXPERTS raised to 1024**: Up from 512, needed for Kimi K3's latent MoE.

### Bug Fixes

- **Unicode '~' missing from symbol class** (#26972): The tilde character was not included in the collapsed `\p{S}` (Symbol) Unicode class, so input like `" ~"` was split into separate pre-tokens. This broke the `Ġ~` BPE merge used by DeepSeek V4, causing re-tokenized prompts to diverge from sampled tokens and preventing KV cache reuse.
- **Metal mat-mul OOB read for K not a multiple of 32** (#27450): The Tensor API mat-mat kernel used a static K=32 tile width on every iteration, reading past the K extent on the last partial tile. Could corrupt results or produce NaN.
- **Backend split scheduler race condition** (#26040): Graph splits without inputs were running concurrently with other splits that reused the same memory, causing data corruption.
- **LoRA tensor bounds check** (#27056): LoRA adapter loading now validates that tensor data regions fall within file bounds, preventing OOB reads on malformed adapter files.
- **GGUF array type validation** (#27075): Array element types are now checked before reading, preventing type-confusion bugs on malformed GGUF files.
- **gguf-py size guards** (#27188): The Python GGUF reader now validates kv_count, tensor_count, string length, and array length against crafted values that could cause unbounded allocation or hangs (security fix).
- **Nemotron 3 Ultra block count** (#27101): The converter was miscounting blocks for the Nemotron 3 Ultra architecture.
- **LFM2 image tiling threshold** (#27057): The multimodal preprocessor was using an incorrect threshold for deciding when to tile LFM2 images.
- **SYCL mlock loading** (#27250): Loading models with mlock was broken on SYCL backends.
- **SYCL zero device crash** (#27291): llama-quantize (and other non-compute tools) crashed on hosts with no SYCL devices instead of gracefully falling back.
- **Vulkan null queue cleanup** (#27353): Missing null checks in queue cleanup caused crashes on some Vulkan drivers.
- **Vulkan FA precision for Q types** (#27413): The flash attention MMQ path could overflow when computing `1/qd` for denormalized Q scale values; now uses fp32.
- **OpenCL q6_K on Adreno A6x/A7x** (#26476): Four compiler codegen defects in the q6_K flat mul_mat kernel on older Adreno E031 compilers, worked around with version-gated code paths.
- **OpenCL norm local size** (#27339): Incorrect workgroup size for normalization kernels.
- **OpenCL FA tile kernel race** (#26434): Write-after-read race condition in the generic flash attention tile kernels when the workgroup spans multiple subgroups.
- **Hexagon FA queue ordering** (#27042): Incorrect HMX queue ordering in the pipelined flash attention path, plus D matrix packing fix.
- **Server `--docker-repo` mode detection** (#27416): The `--docker-repo` flag was incorrectly triggering router mode.
- **JSON schema regex fallback** (#26939): Unsupported regex patterns in JSON schema now gracefully degrade instead of failing.
- **Thread pool sharing reverted** (#27337): The "share thread pools when `n_threads` differ" change (#27138) caused issues and was reverted.
- **HIP UMA memory reporting** (#27083): AMD APUs report accurate memory via `hipMemGetInfo`; the UMA override was over-promising available VRAM on small-carveout systems.
- **SYCL quantized copy kernel dimensions** (#27160): Thread/block counts were not proportional to quant size; q4_0→f32 throughput improved from 20 to 158 GB/s on Arc 70.
- **Integer tokenizer scores** (#27260): Tokenizer scores stored as integers in GGUF are now handled correctly.
- **Speculative decoding null reference** (#27404): Binding a reference to a null pointer in the speculative decoding path.

### Capability Gaps

All previously identified breaking API changes (from the 2026-08-15 digest) remain unresolved in `src/bindings.lisp`:

- **`llama_sampler_init_penalties`** still uses the old 4-argument signature (upstream now requires `n_vocab` as the first argument).
- **`llama_sampler_init_dry`** still passes `n_ctx_train` (upstream removed it).
- **`llama_model_params` struct** still has `use_mmap`/`use_direct_io`/`use_mlock` bools (upstream replaced them with `load_mode` enum and added `load_mtp`).
- **`llama_context_params` struct** is missing the `n_outputs_max_per_seq` field.
- **`llama_version()`**, **`llama_ftype_name()`**, **`llama_model_ftype()`**, **`llama_load_mode_name()`/`llama_load_mode_from_str()`**, **`llama_model_n_layer_nextn()`**, **`llama_vocab_get_suppress_tokens()`**, **`llama_sampler_copy()`** — all still unbound.
- **`llama_load_mode` enum** and **`LLAMA_FTYPE_MOSTLY_Q2_0`** — still not defined.

No new llama C API surface changes were introduced in this batch of commits. The migration of `--mmap`/`--no-mmap` CLI flags to `--load-mode` (#26934) is a CLI-level change that reinforces the already-noted struct-level break.

### Other / Internal

- **Build**: llama.cpp version bumped 0.1.1 → 0.1.2 → 0.2.0; ggml bumped 0.20.1 → 0.20.2 → 0.21.0; release workflow overhauled with deploy keys, attestation, configurable commit targeting, and pre-release changelog generation; `release.sh` script added; xcframework builds parallelized and made configurable; BoringSSL updated to 0.20260813.0; cpp-httplib updated to 0.53.1; hash library moved to vendor directory with CMake alias targets.
- **CI**: Windows ARM64 CUDA 13.4 added; OpenVINO updated to 2026.3; release attestation; ccache-clear as last release step; cmake pkg check via shell script; duplicate flags removed; SYCL release dependency re-enabled.
- **CUDA**: Per-hardware MMVQ→MMQ crossover switch points for Blackwell, Ada (RTX 4090), and DGX Spark (#26079); MMVQ nwarps=8 for bs=1 on DGX Spark (#26843); static cuBLAS workspace (#26574).
- **Metal**: Dequantize quantized KV cache (q8_0, q4_0, q4_1, q5_0, q5_1) to F16 before flash attention (#27390) — improves FA on quantized KV by running the proven F16 kernels on a dequantized scratch buffer; dequantize q8_0 with packed types (#27370); dequant only for large batches (#27438).
- **Vulkan**: Tiled transpose for 0↔2 permuted CONT (#26585) — 84% faster DeepSeek V4 prefill on RDNA; dequant q8_0 KV once in coopmat1 (#25494); shader source groups (#26666); Intel Xe SLM padding/reshape for coopmat mul_mm (#25380).
- **SYCL**: FWHT (Fast Walsh-Hadamard Transform) kernel (#27298) — 3.3–6x speedup; OPT_STEP_ADAMW/SGD ops (#25268); Q2_K MMVQ+ESIMD kernels (added then reverted); Q5_K ESIMD kernel (#26376); Alchemist GPU oneDNN gate logic (#26635); warning fixes (#26713).
- **OpenCL (Adreno)**: MoE per-expert bias fusion (#26431); SSM_SCAN kernel for Mamba-2 (#26439); deterministic MoE expert scatter (#26464); Adreno A7X compiler SIGSEGV workaround for mixed-type FA programs; vocab-scale K-quant lm_head kept on CPU for A7X (#26440).
- **Hexagon**: FA HMX queue fix and D matrix packing (#27042).
- **WebGPU**: MulMat with overlapping src0/src1 for MiniMax-01 (#27321).
- **Server UI**: Major multi-PR refactoring — stores split into domain namespaces (#27240), services consolidated (#27239), stores consolidated (#27238); settings navigation cleanup (#27241); built-in tools renamed to server/browser tools (#27271); `get_datetime` tool moved to frontend (#27255); browser `get_info` tool added (#27251); MCP tool result `structuredContent` support (#26691); API key field masking (#26562); settings persistence ordering fix (#27365); alphabetical enum ordering enforced (#27272).
- **Converters**: `@ModelBase.example` decorator for model registration (#27208); speculators-format DSpark (#26275); Kimi K3 MXFP4 repack (#26185); BailingMoE3 Q-LoRA (#26608); Nemotron 3 Ultra fix (#27101).
- **Quantization**: Memory usage optimization — weights are evicted from memory after processing each layer (#22877), reducing peak RSS during quantization.
- **Other**: ggml `__fp16` gated on `__ARM_FP16_FORMAT_IEEE` for 32-bit ARM (#26860); RPC use_count populated for fusion (#27142); multimodal SHA-256 hashing (#27274); LFM2 non-tiled thumbnail skip (#27246); Granite preprocessor hardened (#27235); chat format refactoring for string/typed content (#27130); `ggml_concat` usage reduced (#27176); duplicate metadata load removed (#27378).

---

## 2026-08-28 — 108 commits since last digest

### New Features

- **Qwen3.8-Flash-Next (qwen4exp) architecture** (#27742): A large new hybrid model from Alibaba combining gated delta net (recurrent) layers with full attention layers, hyper-connections (wide residual stream), MoE with gated shared experts, QSA sparse attention with block-level top-k indexing, and a PLE (per-layer embedding) n-gram hash table. Includes quantized KV cache support, tensor parallelism, multi-slot server support, and multimodal image handling. This is a substantial architecture addition (~1200 lines of model code).
- **DFlash2 speculative decoding** (#27816): A new speculative decoding method that uses local convolution for candidate selection instead of a separate draft model, offering a different speed/quality tradeoff from DFlash1 and DSpark.
- **DSpark support for Nemotron3.5** (#27804) and **BailingMoE3** (#27508): Extends the DSpark speculative decoding method to two more model families.
- **dots3-note vision+audio** (#27524): Multimodal support (both image and audio input) for the dots3-note model.
- **nanbeige4.2-3B** (#27730): New model support for the Nanbeige 4.2 3B architecture.
- **MTP for GLM-4.5-Air** (#26534): Multi-token prediction speculative decoding added to the GLM-4.5-Air model.
- **Lazy tensor reading** (#27794): New `LLAMA_LAZY_MODE` option that reads large tensor rows on demand via mmap instead of loading them upfront, reducing memory usage for models with very large gather tables (e.g. qwen4exp's 26 GiB PLE table).
- **`--video-*` CLI arguments** (#24318): New CLI flags for video input in multimodal models, plus a `mtmd_helper_init_opt` API function.
- **`--n-cpu-ffn` option** (#26622): CPU-offload dense FFN weights for the first N layers, complementing the existing `--n-cpu-moe`.
- **`--kv-unified-per-slot`** (#24124): Server option controlling how many KV cache slots each client connection gets in unified cache mode.
- **Token ID tracking in KV cells** (#27762): KV cache cells now record which token ID produced them, enabling `get_prev_tokens()` for n-gram history lookups without separate bookkeeping.
- **Synthetic speculative acceptance** (#27711): Benchmark-only option to simulate speculative decoding acceptance rates without an actual draft model, useful for measuring overhead.
- **RPC async backend APIs** (#18626): The RPC (remote procedure call) backend now supports event-driven and asynchronous tensor operations, reducing latency for distributed inference.
- **Apple RDMA as RPC transport** (#26421): On Apple Silicon Macs, the RPC backend can now use RDMA for low-latency inter-node communication instead of TCP sockets.
- **`LLAMA_SERVER_SLOTS_N_DIFF` env var** (#27600): Controls the number of slot differences the server tracks.
- **llama.cpp version 0.3.0** (#27696): Version bump with semantic versioning enforced. ggml bumped to 0.22.0.
- **Metal per-op source split + parallel compile** (#26561): Metal shader sources are split per-operation and compiled in parallel, significantly reducing Metal backend initialization time.
- **Metal per-device flash-attention tuning** (#26570): Flash-attention vector kernels are now tuned per Apple GPU model (M1 Pro through M5 Max) for optimal (Q, NE) tile dispatch, with an offline tuning tool.

### Bug Fixes

- **Vulkan view-alias dependency ordering** (#27812): The Vulkan graph optimizer failed to treat two views of the same tensor as dependent, silently reordering reads and writes across aliased state. This produced wrong tokens under greedy decoding with no error logged, hitting recurrent-state models (like Qwen3.8) on AMD and NVIDIA Vulkan.
- **conv_transpose_2d multi-batch** (#26132): Only the first batch was computed in transposed 2D convolution; all subsequent batches were left as zeros. Fixed on both CPU and Metal.
- **DeepSeekV4 rollback with multi-sequence** (#26756): Cache rollback in multi-sequence mode was incorrect, causing state corruption.
- **ggml_clamp** (#27644): The clamp operation produced incorrect results in certain cases.
- **Metal OOM crash** (#25371): A null Metal buffer allocation (e.g. out-of-memory on iOS) caused a hard crash (EXC_BAD_ACCESS) instead of a recoverable error.
- **Metal memory leaks** (#27758): Missing autorelease pools caused memory leaks during Metal operations.
- **Meta tensor split state propagation** (#27574): Tensor-parallel mode on the Meta backend dropped split state, causing assertion failures.
- **Grammar `\-` in character classes** (#27591): The GBNF grammar parser rejected `\-` (escaped hyphen) in character classes even though the grammar generator produced it, breaking tool-call grammars.
- **Server: prefilled assistant + tool calls** (#27626): When `--prefill-assistant` was enabled and the last assistant message contained tool calls, the tool calls were silently stripped. Now rejects this combination with a clear error.
- **Draft-MTP with embeddings** (#27400): MTP speculative decoding crashed when the input batch used embeddings instead of token IDs.
- **Video moov atom parsing** (#27596): Videos with the moov atom at the end of the file failed to load in multimodal processing.
- **Nemotron 3.5 Lightning conversion** (#27729): The converter miscounted attention layers when using transformers >= 5.6, producing incorrect head_count_kv metadata.
- **GLM conversion regression** (#27655): A regression in index_tensors broke GLM model conversion.
- **Mamba-2 single-token GEMV** (#27513): Mamba-2 in/out projections dispatched GEMV (one row at a time) instead of GEMM (batched), hurting prefill performance. Now flattened for batch dispatch.
- **KV cache whole-context restore** (#qwen4exp series): Restoring a whole-context state with multiple streams cleared already-restored streams on each iteration, losing all but the last sequence.
- **Quantizer memory** (#27795, qwen4exp series): The quantizer's working buffer was sized at `nelements * 4` bytes regardless of target type, wasting ~150 GB on models with very large tensors. Now sized exactly, and large tensors are processed in row bands capped at 1 GiB.
- **Various backend fixes**: Vulkan warp-size clamping (#27726), SYCL tq2_0 unsupported marking (#27660), WebGPU infinity handling in ARGSORT/TOP_K (#27538), Hexagon RMS_NORM_MUL weight-offset for grouped norms (#27798), OpenCL binary kernel additions (#27768).

### Capability Gaps

All previously identified breaking API changes (from the 2026-08-15 digest) remain unresolved in `src/bindings.lisp`:

- **`llama_sampler_init_penalties`** still uses the old 4-argument signature (upstream now requires `n_vocab` as the first argument).
- **`llama_sampler_init_dry`** still passes `n_ctx_train` (upstream removed it).
- **`llama_model_params` struct** still has `use_mmap`/`use_direct_io`/`use_mlock` bools (upstream replaced them with `load_mode` enum and added `load_mtp`).
- **`llama_context_params` struct** is missing the `n_outputs_max_per_seq` field.
- **`llama_version()`**, **`llama_ftype_name()`**, **`llama_model_ftype()`**, **`llama_load_mode_name()`/`llama_load_mode_from_str()`**, **`llama_model_n_layer_nextn()`**, **`llama_vocab_get_suppress_tokens()`**, **`llama_sampler_copy()`** — all still unbound.
- **`llama_load_mode` enum** and **`LLAMA_FTYPE_MOSTLY_Q2_0`** — still not defined.

New gaps introduced in this batch:

- **BREAKING — `llama_model_params` struct layout changed again**: A new `lazy_mode` field (enum `llama_lazy_mode`) was inserted after `load_mode`, further shifting all subsequent field offsets. The bindings' struct definition is now two fields behind upstream (`load_mode` + `lazy_mode` replacing three bools, plus the new insertion).
- **BREAKING — `llama_model_quantize_params` struct layout changed**: A new `max_buf_size` field (`size_t`) was appended, changing the struct size. Code passing this struct by value may read uninitialized memory for the new field.
- **New enum `llama_lazy_mode`**: Values `LLAMA_LAZY_MODE_OFF` (0), `LLAMA_LAZY_MODE_AUTO` (1), `LLAMA_LAZY_MODE_ON` (2). Not defined in bindings.
- **`LLAMA_SESSION_VERSION` bumped to 10**, **`LLAMA_STATE_SEQ_VERSION` bumped to 3**: Session state files from newer llama.cpp builds are incompatible with older versions. Not reflected in bindings constants.

### Other / Internal

- **Build**: llama.cpp version 0.2.0 → 0.3.0; ggml 0.21.0 → 0.22.0; release workflow improvements; ccache moved to HF buckets (#27699); ccache-clear improvements (#27504, #27602); CI cache bucket made public (#27728).
- **CI**: Windows ARM64 ROCm DLL bundling (#26973); ROCm Ubuntu job restored (#27399) with content-based compiler check; Metal tensor-split test added (#27598); test-llama-archs now runs test-save-load-state across all architectures (#27755); UI build restructured — npm build disabled by default, prebuilt artifact reused (#27706); OpenVINO updated to 2026.3.1 (#27843).
- **CUDA**: MMQ unblocked for MoE on sm_60/Pascal (#26264); POOL_1D support (#27573).
- **Metal**: Per-op source split with parallel compilation (#26561) — 8→20 metal libraries compiled in parallel; per-device FA-vec tuning for M1 Pro, M2 Ultra, M3 Max, M4, M4 Pro, M5, M5 Max, M5 Pro (#26570, #27824, #27863, #27875); chunked SSD MMA for Mamba-2 prefill optimization (#26647); null-check OOM fix (#25371); memory leak fixes (#27758).
- **Vulkan**: LIGHTNING_INDEXER op for DSV4 (#27453); hoisted row IDs and expert count in shaders (#26686); cross_entropy_loss and back (#27216); PAD_REFLECT_1D (#26586); warp-size clamping for >64 warps (#27726); tiled transpose for permuted CONT.
- **SYCL**: Q2_K reordered MMVQ+ESIMD kernels re-added (#27490); quantized KV decode on BMG via TILE (#26689); F16 KV cache bind-in-place for oneDNN SDPA (#27468); tq2_0 marked unsupported (#27660).
- **Hexagon**: Multi-NPU support (IQ9, IQ10) with fully async backend (#26501) — non-host buffers, DMA pipelining, fence-based synchronization, ALLREDUCE with fused ADD, multi-device profiling; ABS and LOG unary ops (#27786).
- **OpenCL**: Binary kernels for MoE q4_0/mxfp4 dp4a (#27768).
- **RPC**: Event and async backend APIs (#18626); Apple RDMA transport (#26421).
- **KleidiAI**: Build system reworked (#26077) for ARM CPU acceleration.
- **Server UI**: Major overhaul — browser-style conversation tabs (#27263); settings and MCP servers moved to dialog-based views (#27744); per-conversation tool policy replacing MCP overrides (#27745); chat form actions UI/UX improvements (#27746); dialog component restyling (#27743); ESLint config updates (#27700).
- **Converters**: Nemotron-H LoRA GGUF fix (#27356); Nemotron 3.5 Lightning layer fix (#27729); GLM index_tensors regression fix (#27655); qwen4exp PLE streaming with LazyChunkedTensor; ndarray conversion guard (#27869).
- **Quantization**: Working memory cap to avoid loading huge tensors into RAM (#27795); output buffer sized exactly (#qwen4exp); row-band dequantize/quantize for >1 GiB tensors; tensor_type_fallback for 32-block types with odd ncols.
- **Other**: DeepSeek V4 tensor split (`-sm tensor`) support (#26490); MiniMax-01 graph simplification (#27790); ggml_clamp fix (#27644); concat op row-level memcpy optimization (#24575); JSON abstraction layer (#27511); repetition_penalty from generation_config.json (#27659); Pillow-accurate resize algorithm for multimodal (#27594); WebP via ffmpeg (#27520); ggml_rope_set_offset usage (#27521); subprocess.h update (#27409); common device_info loop skip when not printing (#26692); KV cache context-per-slot (#24124).

---

## 2026-09-04 — 136 commits since last digest

### New Features

- **Tencent Hy 4 (hy_v4) architecture** (#28127): Full support for Tencent's Hy 4 model (HYV4ForCausalLM), including conversion, GGUF constants, arch enum, model graph, and tests. Notably, this architecture uses per-layer `n_ff_exp` values, meaning each layer can have a different MoE FFN size.
- **NVIDIA Nemotron-3-Puzzle-75B (NemotronHPuzzle)** (#25444): Adds the Puzzle variant of Nemotron-H, which has heterogeneous MoE layers — each layer can have a different number of active experts and FFN size. Introduces per-layer `n_ff_exp(il)` and `n_expert_used(il)` accessors throughout the codebase, replacing the old scalar fields.
- **DFlash2 speculative decoding improvements** (#27310): The DFlash encoder is now fused into the KV cache injection decode, eliminating a device-to-host round trip and a second graph build per round. Separately, missing NVFP4 scale parameters for Q/K/V projections in DFlash2 drafts were fixed (#28000), which was causing near-zero speculative acceptance.
- **Metal sparse flash attention** (#28098): A new sparse attention path for Metal that compacts the finite entries of the attention mask into an index list, letting the FA kernel skip masked-out KV positions entirely. Particularly useful for models with QSA (block-level sparse attention) like Qwen3.8-Flash-Next.
- **Metal 4.0 Tensor API** (#27461): On M5+ and A19+ hardware, Metal 4.0 tensor operations are now available, compiled into a separate metallib.
- **Metal top-k radix implementation** (#28073): A radix-based top-k selection on Metal for large k values (needed by models like Qwen3.8 with 512+ experts).
- **CUDA sparse flash attention for DSV4/GLM** (#27970): GPU-accelerated sparse attention similar to the Metal path, targeting DeepSeek V4 and GLM architectures.
- **CUDA MoE weighted expert reduction fusion** (#25952): Fuses the multiply-view-add chain in the MoE combine tail into a single kernel, eliminating intermediate global memory traffic. Handles k=2..15 in a single runtime-k kernel.
- **CUDA MoE fusion extended to speculative decoding** (#27621): The earlier MoE GLU fusion and topk-router fusion were limited to single-token batches; now they work for multi-token speculative decoding as well.
- **CUDA XOR swizzle for flash attention K/V tiles** (#25635): XOR-swizzled shared memory layout for flash attention K and V tiles, reducing bank conflicts on NVIDIA GPUs.
- **AVX2 batched GEMM for IQ models** (#27402): Large-batch prompt processing for grid IQ quantization types on x86 CPUs is substantially faster, using a new panelized decode and 8x8 GEMM kernel.
- **Qwen3.8-Flash-Next (qwen4exp) improvements**: Recurrent state rollback support (#28123) — makes MTP speculative decoding practical by avoiding full state serialization on each round (183 vs 123 tok/s measured). Indexer head summation optimized (#28023) — prompt processing improved ~9% by eliminating redundant transposes. KV cell n-gram history lookup (#28040) uses the sequence position index directly instead of rebuilding a hash map each ubatch (+4.9% generation speed). Sequence scan early-exit (#28011) for 32-51% generation speed improvement at long contexts.
- **`n_expert_used_max()` helper** (#28323): A new internal function that returns the maximum `n_expert_used` across all layers, needed for models with heterogeneous MoE like Puzzle.
- **`SWIGLU_CLAMP` op** (#27930): New ggml operation for SwiGLU with activation clamping, used by BailingMoE3. Implemented on CPU and Vulkan.
- **Vulkan top-k radix select for k >= 1024** (#28032): Vulkan shader for radix-based top-k, specifically for Qwen3.8-Flash-Next's 512-expert routing.
- **ROCm top-k radix for long rows** (#27466): Same radix top-k approach on AMD GPUs.
- **OpenCL Adreno xmem SDPA path** (#26331): A new scaled dot-product attention path for Adreno GPUs using extended memory access patterns.
- **OpenCL extended elementwise and data-movement ops** (#27633): Nine new unary ops (sgn, step, elu, hardswish, hardsigmoid, floor, ceil, round, trunc), vectorized f32 copy, and multi-type CONCAT support on OpenCL.
- **CUDA concurrent streams for multi-GPU graph splits** (#28198): Multi-GPU setups can now optimize graph splits concurrently, previously blocked by a single-GPU guard.
- **llama.cpp version 0.4.0** (#28386): Version bump with ggml 0.23.0.

### Bug Fixes

- **Gemma4 vision handling** (#28335): Fixed incorrect vision input processing for the Gemma4 model.
- **Metal GLU dispatch with ne00=1** (#28306): The GLU kernel dispatch crashed when the first dimension was 1.
- **Metal memory leaks from missing autorelease pools** (#27883): Additional leak fixes in Metal operations beyond the prior batch's fixes.
- **Metal memory query under low-memory conditions** (#27701): The available-memory query could return incorrect values or crash when the system was low on memory.
- **Metal null-pipeline crash for F16 src1** (#25648): Missing F16 mul_mat kernels caused a null pipeline dereference instead of a clean error.
- **Vulkan FA dequant path engagement** (#28190): The flash attention dequant path only engaged when the KV cache was completely full due to an incorrect stride check; now activates correctly for single-stream queries.
- **Vulkan `VK_KHR_shader_bfloat16` extension** (#28155): The extension was requested even on devices that don't support it.
- **OpenCL out-of-bounds reads in Adreno image kernels** (#27632): The q4_K decode GEMV fetched past valid rows on a padded grid, and the image KQ/KQV GEMM tile contracts were not enforced at the dispatch level.
- **Hexagon CPY fence bug** (#28033): Incorrect fencing in the copy operation.
- **s390x q5_1 uninitialized accumulator** (#28332): The `v_acc` variable in the q5_1 dot product was used uninitialized.
- **conv_transpose_2d multi-batch** (#26132): Only the first batch was computed; all subsequent batches returned zeros. Fixed on CPU and Metal.
- **Hadamard matrix copy crash during context shift** (#27967): Copying the Hadamard matrix to the k_rot tensor crashed when the unquantized K cache had no buffer assigned.
- **Grammar generation for empty object schemas** (#28279): GBNF grammar generation produced invalid output for empty `{}` JSON schemas.
- **Server data: URL handling for video/audio** (#27735): `input_video` and `input_audio` rejected data: URLs that worked fine for images, and only image MIME types were accepted.
- **Server `--docker-repo` mode detection regression** (#27416): (Carried from prior batch, now landed.)
- **ggml backend crash on inaccessible search path** (#28271): An inaccessible directory (e.g. a WebDAV mount or removed CWD) in the backend search path caused an uncaught `filesystem_error`, now gracefully skipped.
- **Qwen3.8-Flash-Next (qwen4exp) fixes** (#27941): Sequence copy, block position keying, multimodal input, CUDA abort, and KV cache NaN collapse all fixed. Tensor split mode disabled for this arch since it doesn't work correctly.
- **WebGPU crash on non-4-aligned offset** (#28045): `ggml_backend_tensor_get` crashed when the buffer offset wasn't a multiple of 4.
- **KV cache non-contiguous restore performance** (#27991): Restoring state into fragmented KV cells took 25-63 seconds (1.4M tiny copies); now batched into contiguous runs (224 copies, 221-424ms for same data).
- **Quantizer row-slab streaming** (#27830): Fixes thread starvation during quantization.
- **Finetune: no KV cache** (#27199): Training mode crashed when no KV cache was allocated.

### Capability Gaps

All previously identified breaking API changes (from the 2026-08-15 and 2026-08-28 digests) remain unresolved in `src/bindings.lisp`:

- **`llama_sampler_init_penalties`** still uses the old 4-argument signature (upstream now requires `n_vocab` as the first argument).
- **`llama_sampler_init_dry`** still passes `n_ctx_train` (upstream removed it).
- **`llama_model_params` struct** still has `use_mmap`/`use_direct_io`/`use_mlock` bools (upstream replaced them with `load_mode` enum, then added `lazy_mode` enum — two fields behind).
- **`llama_context_params` struct** is missing the `n_outputs_max_per_seq` field.
- **`llama_model_quantize_params` struct** is missing the `max_buf_size` field.
- **`llama_version()`**, **`llama_ftype_name()`**, **`llama_model_ftype()`**, **`llama_load_mode_name()`/`llama_load_mode_from_str()`**, **`llama_model_n_layer_nextn()`**, **`llama_vocab_get_suppress_tokens()`**, **`llama_sampler_copy()`** — all still unbound.
- **`llama_load_mode`**, **`llama_lazy_mode`** enums and **`LLAMA_FTYPE_MOSTLY_Q2_0`** — still not defined.

No new llama C API surface changes (`include/llama.h`) were introduced in this batch of 136 commits. The per-layer `n_ff_exp(il)` / `n_expert_used(il)` refactoring (#25444) is an internal C++ change that does not alter the public C API.

### Other / Internal

- **Build**: llama.cpp version 0.3.0 → 0.4.0; ggml 0.22.0 → 0.23.0; ggml compile definitions replaced with `version.h.in` to avoid full recompilation on version bumps (#28364); BoringSSL updated to 0.20260903.0; cpp-httplib updated to 0.54.0/0.54.1; `ggml_op_alloc_size_may_expand()` made private (#28379); xcframework metallib build support (#28163).
- **CI**: More jobs moved to ccache-buckets (#28375); OpenVINO tests disabled (#28347); ccache-action bumped to v1.2.24 (#28083); autorelease pool check added (#27884); unzip check (#28082); Snapdragon CI updated to new run script (#28293); HF-jobs enabled on server-cuda (#28258).
- **CUDA**: MMVQ→MMQ crossover tuned for SM87 (#28285); `GGML_CUDA_PEER_MAX_BATCH_SIZE` removed (#28177); fast `mm_ids_helper` path generalized to any `n_expert_used` by rounding to next power-of-two (#27978); MoE weighted reduction fusion (#25952); concurrent streams per split for multi-GPU (#28198); XOR swizzle FA tiles (#25635).
- **Metal**: Extensive per-device FA-vec tuning contributions — M1/M1 Max/M1 Ultra, M2/M2 Pro/M2 Max, M3/M3 Pro/M3 Max/M3 Ultra, M4 Pro, A18 Pro (#27932, #28078, #28088, #28122, #28015, #28017, #27940, #28236, #28152, #27915, #27999, #27963, #28373, #28396); sparse FA (#28098); Metal 4.0 Tensor API (#27461); top-k radix (#28073); concat support for quantized types (#28116); null-pipeline safety (#25648); shared-memory padding assertions (#27951); fix GLU ne00=1 (#28306); fix memory query under low memory (#27701); more autorelease pool fixes (#27883).
- **Vulkan**: FA dequant path fix (#28190); top-k radix select for k≥1024 (#28032); IQ3_S larger batch support (#27449); mat-vec row tuning for Strix Halo RDNA3 (#27909); `mul_mat_id` K-padding fix (#27925); fastdiv function consolidation (#27526); `VK_KHR_shader_bfloat16` conditional request (#28155); QSA fusion for qwen4exp (#28032).
- **SYCL**: Fused `RMS_NORM+MUL+ADD` and `ADD+ADD` residual chains (#27610); MKL FA refactored to global var (#26863); peer-to-peer copy API (#27550); Q4_K multi-column MMVQ optimization (#27062); TOP_K split for long rows (#27847); Intel GPU free memory via L0 API (#27968); host-pinned memory 2GB limit (#27559); `--fit` algorithm improved for SYCL (#27629); Kronecker FWHT for sizes 384/640/768/1280 added then reverted (#28016, #28184).
- **HIP/ROCm**: ROCm updated to 10.0.0 (#27803); RDNA3 MMQ config tuned (#26284); Q2_0 dot-product optimized with native perm on gfx1201 (#26753); radix TOP_K for long rows (#27466).
- **OpenCL (Adreno)**: xmem SDPA path (#26331); extended elementwise/data-movement ops (#27633); quant lm_head / decode GEMV optimizations for speculative decoding (#26477); Intel Xe-LP quant path tuning (#26438); better matmul paths for A7X and X2E generations (#27640); out-of-bounds fix in image kernels (#27632).
- **Hexagon**: MUL_MAT and MUL_MAT_ID fusion (#28202); F16 unary op support (ABS) (#28228); CPY fence fix (#28033); device discovery and on-demand session allocation (#27785); missing FARF logs (#28217).
- **WebGPU**: Non-4-aligned offset crash fix (#28045); MUL_MAT added to ops needing extra alloc (#28071).
- **CPU**: AVX2 batched GEMM for IQ models (#27402); SpacemiT IME kernel sources conditionally added (#27961); s390x q5_1 fix (#28332); KleidiAI documentation updated (#26078).
- **RPC**: Avoid serializing buffers from other servers in multi-server setups (#26500); Apple RDMA teardown error spew fixed (#27908); pre-RDMA macOS version fix (#27815); `ggml_backend_op_alloc_size_may_expand` helper (#27960).
- **KV cache**: Non-contiguous restore batched per contiguous run (#27991) — 100x faster state restore into fragmented caches; n-gram lookup via sequence position index (#28040); sequence scan early-exit (#28011); Hadamard matrix null-buffer guard (#27967).
- **Server**: `preserve_reasoning` kwarg enabled by default (#28174); data: URL support for video/audio (#27735); pytest-xdist for parallel server tests (#28298); build info output stream configurable (#28322); const propagation in mtmd API (#28307, #28310); `mtmd_tokenize_from_parts()` added (#28250).
- **Server UI**: MCP image attachment fix (#28089); conversation export from database (#27432); copy button for grouped agentic responses (#27832).
- **Converters**: DSpark bias_vl tensor skip for DSV4 (#28294); NemotronHPuzzle per-block MoE config and official BF16 checkpoint support (#25444); idefics3 preproc fix (#28273); Qwen3-TTS 0.6B proj_in and FFN precision fixes (#28231).
- **Quantization**: Row-slab streaming to avoid thread starvation (#27830); RAM peak prevention at model loading (#27483).
- **Other**: GBNF grammar fix for empty object schemas (#28279); `n_expert_used_max()` helper (#28323); model layer arrays loaded with `n_layer_all` (#28173); `n_layer_nextn` loaded early (#28159); lazy tensor handling improved (#27837); `--lazy-mode` CLI rename (#27969); YaRN `n_ctx_train` autoscaling (#28030); finetune no-KV-cache fix (#27199); DeepSeek V4 vision support (#28154); gemma4-assistant fix (#28183); ssm_a tensor noscan flagging (#28121); whole-source rebuild on commit fix (#28278); `npx` removed from package.json scripts (#28270).

---

## 2026-09-11 — 101 commits since last digest

### New Features

- **Spark 2.5 (Spark2_5ForCausalLM)** (#27868): Full support for iFlyTek's Spark 2.5 model architecture, including conversion, GGUF constants, and model graph.
- **Metal fusion table + fusion debug framework** (#28164): All fusable op patterns for Metal are now declared in a single table instead of scattered across the codebase. Includes a new gated_delta_net + cache-copy fusion that writes recurrent state snapshots directly into the KV cache, eliminating a trailing copy. Also adds a generic fusion-stats API for counting how many times each fusion pattern fires, and a regression test framework with a committed per-device baseline (MTL.csv) to catch silent fusion regressions.
- **Metal idle-thread fix for IQ mul_mv kernels** (#28086, #28692): When a row has fewer than 32 chunks, most threads in a simdgroup were idle. A new row-split dispatch path via function constants divides work among threads, improving utilization for small models and short rows. Applied to iq3_xxs, iq1_s, iq1_m, iq2_xxs, iq2_xs, iq2_s, and iq3_s kernels.
- **Vulkan UNARY+MUL fusion** (#27220): Fuses GELU/SIGMOID/SILU/SOFTPLUS activations with a following MUL into a single kernel dispatch, eliminating intermediate global memory traffic. Handles broadcast shapes, views between the pair, and the "OP-on-B" pattern where the activation is on the smaller operand (e.g. shared-expert gating). Includes gap-tolerant scheduling that hoists zero-compute view nodes to make the pair adjacent.
- **Vulkan DeepSeek-V4 hyper-connection fused ops** (#26578): Three new Vulkan shaders — `dsv4_hc_comb` (full 20-iteration Sinkhorn normalization in registers), `dsv4_hc_pre`, and `dsv4_hc_post` — replacing ~137 strictly-ordered node executions per site. The Sinkhorn comb alone was 32% of decode op time on Strix Halo.
- **Vulkan TQ1_0 quantization support** (#27765): Complete TQ1_0 (ternary 1-bit) support for Vulkan — mat-mul, mat-vec, mat-vec-id, dequant, and get_rows. Includes a coopmat2 path and optimized trit decoding using packed powers-of-3 in a 32-bit constant.
- **Vulkan RMS_NORM fusion extensions** (#28024): Supports RMS_NORM+MUL+ADD(+MUL) and RMS_NORM+VIEW+SET_ROWS patterns, plus IMROPE extension for ROPE+VIEW+SET_ROWS fusion. ~4% improvement on Gemma4.
- **SYCL batched L2_NORM kernel** (#28222): Batches consecutive L2_NORM operations in the graph dispatch, cutting L2_NORM dispatches in half (12480→6240) and device time by 43% on Arc Pro B70.
- **SYCL Kronecker FWHT support restored** (#28016/#28254): Re-adds Kronecker product Fast Walsh-Hadamard Transform support for sizes 384, 640, 768, and 1280, after a previous revert.
- **Convert: `--fuse-qkv` flag** (#22780): New converter flag that fuses separate Q/K/V weight tensors into a single QKV tensor during HF-to-GGUF conversion, potentially improving inference efficiency for compatible architectures.
- **Convert: explicit `recurrent_layers` for Qwen3-Next/3.5** (#28208): Writes the full boolean array of which layers are recurrent vs. full-attention, fixing a bug where non-uniform layer patterns were silently reconstructed incorrectly from the interval-based fallback.
- **Precompiled headers + unity build** (#28091): Build system now uses precompiled headers for common includes and a unity build for model sources, reducing full build times from ~1503s to ~993s (34% faster).
- **`--log-jsonl` argument** (#28437): New CLI option for structured JSON Lines logging output.
- **Kimi-K3 recurrent-state rollback** (#28466): Enables efficient speculative decoding by supporting rollback of recurrent state without full serialization.
- **`ggml_prec` specification update** (#26675): Adds `GGML_PREC_BF16` and reworks the precision API with new functions for querying and setting precision on MUL_MAT and MUL_MAT_ID operations.

### Bug Fixes

- **Vulkan argsort data race and OOB access** (#28705): The inner loop of argsort had a data race caught by Vulkan Validation Layers, and argsort_large had out-of-bounds accesses.
- **Vulkan FA dequant path on PowerVR** (#28341): Vulkan shader compilation failed with `VK_ERROR_UNKNOWN` on Imagination PowerVR GPUs for every dmmv shader using subgroup reduction with size ≥16. Falls back to shared-memory reduction.
- **Vulkan FILL exceeding maxComputeWorkGroupCount** (#28592): On Intel GPUs running Qwen 3.8 Flash Next, the FILL operation exceeded the maximum workgroup count limit. Fixed by distributing workgroups in 2D.
- **Vulkan 32-bit platform handle usage** (#22892): On 32-bit platforms, Vulkan non-dispatchable handles caused compilation errors due to disabled implicit conversions in Vulkan-Hpp.
- **CUDA divergent barrier in F16 flash attention** (#27870): A divergent barrier (where not all threads in a warp reach the same sync point) was fixed.
- **CUDA races in mmid and mmf** (#28475): Data race conditions fixed in matrix-multiply-id and matrix-multiply-fused kernels.
- **Metal memory leak in early return** (#28399): Missing autorelease pool on an early-return path caused a memory leak.
- **Metal mul_mm_id token tile skip** (#28301): The MoE matrix multiply kernel now correctly skips the empty half of a 32-row token tile when an expert doesn't fill it, avoiding wasted computation.
- **MTP context KV cache allocation** (#28630): Fixed incorrect KV cache allocation for MTP (multi-token prediction) contexts on deepseek2, glm4moe, and cohere2moe architectures.
- **Server: speculation after an image** (#28715): The speculative decoder received the token count instead of the actual position after an image input, breaking all drafters (not just DFlash).
- **Server: DFlash with vision models** (#28587): DFlash speculative decoding failed to decode multimodal chunks because images reported a fixed offset, preventing the drafter from allocating new tokens.
- **Server: LRU hang on multiple requests for same model** (#28539): When a waiter abandoned the queue while its model was still loading, subsequent requests for the same model would hang forever due to uncounted free slots.
- **Server: checkpoint min-step eviction** (#28302): For prompts shorter than `checkpoint_min_step`, the spacing eviction rule dropped the checkpoint needed for resumption, forcing hybrid/recurrent models to re-prefill from scratch.
- **GDN normalization fix** (#28068): Gated delta net Q/K normalization was using `max`-based clamping (torch.nn.functional.normalize) instead of the correct `rsqrt`-based formula with epsilon inside the root, matching the flash-linear-attention reference. This was a silent correctness bug that affected all GDN models.
- **Grammar max repetition threshold** (#28469): Fix for the max repetition handling in GBNF grammars.
- **`llama_sampler_chain_n` return type** (#28631): Changed from `int` to `int32_t` for consistency. This is ABI-compatible on all mainstream platforms.
- **Jinja null `in` operator** (#28620): Templates defaulting an optional variable to `none` and then testing membership in a map hit an error instead of returning false as Jinja does.
- **ggml backend crash on inaccessible search path** (#28271 carry): An inaccessible directory in the backend search path (WebDAV mount, removed CWD) now gracefully skipped.
- **OpenCL non-contiguous conv2d** (#28503): Non-contiguous input strides were not handled correctly in conv2d.
- **Lazy tensor loading disabled on iGPUs** (#28326): Lazy tensor loading was causing a regression on integrated GPUs; now defaults to off for iGPUs in AUTO mode.
- **0-sized ids tensor crash** (#28739): Offloading selected experts with a zero-sized ids tensor caused a crash.

### Capability Gaps

All previously identified breaking API changes (from the 2026-08-15, 2026-08-28, and 2026-09-04 digests) remain unresolved in `src/bindings.lisp`:

- **`llama_sampler_init_penalties`** still uses the old 4-argument signature (upstream now requires `n_vocab` as the first argument).
- **`llama_sampler_init_dry`** still passes `n_ctx_train` (upstream removed it).
- **`llama_model_params` struct** still has `use_mmap`/`use_direct_io`/`use_mlock` bools (upstream replaced them with `load_mode` enum, then added `lazy_mode` enum — two fields behind).
- **`llama_context_params` struct** is missing the `n_outputs_max_per_seq` field.
- **`llama_model_quantize_params` struct** is missing the `max_buf_size` field.
- **`llama_version()`**, **`llama_ftype_name()`**, **`llama_model_ftype()`**, **`llama_load_mode_name()`/`llama_load_mode_from_str()`**, **`llama_model_n_layer_nextn()`**, **`llama_vocab_get_suppress_tokens()`**, **`llama_sampler_copy()`** — all still unbound.
- **`llama_load_mode`**, **`llama_lazy_mode`** enums and **`LLAMA_FTYPE_MOSTLY_Q2_0`** — still not defined.

The only API-level change in this batch is `llama_sampler_chain_n` changing its return type from `int` to `int32_t` (#28631). The existing binding declares `:int` which maps to the same underlying C type on all platforms where llama.cpp builds, so **no binding update is needed** for this change.

### Other / Internal

- **Build**: Precompiled headers and unity build for models (#28091) — 34% build time reduction; `release.sh` sed fix for macOS (#28700); container image semver tagging workflow (#28394); missing headers added (#28566); nix expressions updated (#28145).
- **CI**: test-backend-ops moved to dedicated ci/run.sh step (#28740); Metal fusion regression test framework (#28164); sanitizer tests fixed (#28583); cache keyed to sanitizer matrix (#28708); npm GHA cache disabled (#28600); pytest workers set to 1 for server-self-hosted (#28603); Windows ARM64 CUDA updated to 13.4.1 GA (#28687); `ty` bumped to 0.0.78 (#28548); hf-jobs expanded (#28693).
- **CUDA**: Flash attention tuning for gfx1201/RDNA4 (#28102); branchless Q4_K/Q5_K unpack with L2 prefetch on DGX Spark (#26705); MoE MMQ N-tile sizing for RDNA3 (#28552, reverted then re-landed); configurable FA quant compilation (#28079); gfx90c HIP support (#26454).
- **Metal**: FA-vec tunings for M2 Max (#28458); mul_mm_id token tile skip (#28301); memory leak in early return (#28399); fusion table and debug framework (#28164); IQ kernel idle-thread fixes (#28086, #28692).
- **Vulkan**: UNARY+MUL fusion (#27220); DSV4 hyper-connection fused ops (#26578); TQ1_0 support (#27765); RMS_NORM fusion extensions (#28024); spec constant for mul_mat type_a (#25773); argsort race/OOB fix (#28705); iq4_xs dedicated mat-vec (#28426); f16 B-type matmul for Intel coopmat1 (#27471); FILL 2D workgroup distribution (#28592); CPU writes for idle context (#28618); topk_moe fusion for prefill (#28422); small-M optimizations for Qwen (#28457); PowerVR shared-memory reduction fallback (#28341); command-buffer debug labels (#28101); type-aligned GET_ROWS (#28253); 32-bit handle fix (#22892).
- **SYCL**: Batched L2_NORM kernel (#28222); Kronecker FWHT restored (#28254); memory allocation tracing (#27631); test-backend-ops special-casing dropped (#28688).
- **OpenCL (Adreno)**: A8 Q4_0 mm binary kernel (#28268); non-contiguous conv2d fix (#28503); Q4_K/Q5_K weights pack selection (#28402).
- **Hexagon**: Vectorized RoPE theta cache, NEOX rotate, and inplace mode (#28628); RELU and LEAKY_RELU ops (#28585).
- **CPU**: s390x Q1_0 vector intrinsic support (#28606); s390x q4_0 repack (#28667); MSVC+Clang ggml_vld1q_u32 fix (#28284).
- **Server UI**: Major chat rendering performance overhaul (#28460) — lazy viewport-based message mounting, turn-section caching, sibling-map memoization, tool-block parse deferral, compositor-based animations; UI assets embedded via CMake (#28445).
- **Converters**: Nemotron H conversion expanded (#28689); Hy4-preview HC tensor mapping refactored (#28451); Granite family parameter counts fixed (#28643); Qwen3-Next/3.5 explicit recurrent_layers (#28208); `--fuse-qkv` flag (#22780).
- **Models**: GDN normalization corrected to rsqrt (#28068); dead switch branches cleaned up (#28669); MTP context KV cache fix (#28630); Kimi-K3 recurrent-state rollback (#28466); Granite3 MoE parameter count fix (#28632).
- **Other**: `ggml_prec` reworked with BF16 and new query API (#26675); chat parsers split into per-template files (#27764); L2_NORM batch array initialization (#28553); quantize-fns test extended for nrc=2/i8mm (#16234); lazy loading disabled on iGPUs (#28326); HIP prop.integrated revert (#28604); `--mmap`/`--mlock`/`--dio` officially deprecated (#28334); numpy pinned to 2.2.6 (#28654); jinja null `in` fix (#28620); fusion test tolerance adjustments (#28691); server test tolerance for shared pool abort (#28759).

---

## 2026-09-18 — 127 commits since last digest

### New Features

- **HrmTextForCausalLM (DFM Mimir 1B)** (#27625): A novel dual-stack architecture where two transformer stacks (low, high) alternate over the same token stream. Includes sigmoid-gated attention, SwiGLU FFN, parameterless RMS norms, a learned embedding scale, and pointer-deduplicated tensor saving for looped architectures. The KV cache holds one entry per pass (128 blocks for Mimir 1B), so memory cost and decode speed scale with loop depth.
- **Maple 20B-A1B** (#27000): New ternary MoE architecture with 256 experts (8 active), sliding-window attention interleaved with global attention at 3:1 ratio, partial rotary embeddings, and SwiGLU gate clamping. Uses TQ1_0/TQ2_0 ternary quantization. Registered between MAMBA2 and JAMBA in the architecture list.
- **Model Saver: 15 more architectures roundtrip** (#29042): The model saver now writes SWA (sliding window attention) patterns and MLA SWA geometry for all SWA-using models, enabling bit-exact save/reload roundtrips for plamo3, gemma3, cohere2, cohere2moe, olmo2, exaone-moe, afmoe, mimo2, spark2_5, muse-glimmer, mellum, laguna, granite_swa, dots3note, and maple.
- **LoRA loading from FILE pointer** (#28993): New `llama_adapter_lora_init_from_file_ptr()` API function that loads a LoRA adapter from an already-open FILE pointer, supporting GGUFs embedded at arbitrary offsets within larger files. Also fixes data-section alignment for embedded GGUFs.
- **SYCL radix top-k select** (#28670): GPU-resident TOP_K for large k values (up to 2048+), replacing the CPU fallback that was triggered for k > 32. Uses a radix-select algorithm whose memory footprint is independent of k. Particularly important for Qwen3.8-Flash-Next which uses k=2048 in 12 layers per token. Multi-workgroup parallelization added for single-row cases.
- **OpenVINO stateful decode + GPU MoE optimization** (#28638): Major OpenVINO backend update — stateful decode for Gemma-4 with per-layer head sizes, GPU MoE expert fusion, requantized grouped 8-bit experts, shared compiled models across contexts, cacheless encoder model support on NPU, RoPE/norm translation optimization, and SoftPlus decomposition.
- **Vulkan sparse Flash Attention** (#28105): Sparse FA support for DeepSeek V4 and GLM architectures on Vulkan, including decode vector support with CM2 f16vec4 binding.
- **HIP AllReduce for ROCm** (#27825): Enables multi-GPU AllReduce operations on AMD ROCm.
- **CUDA graph support for MTP draft** (#28549): CUDA graphs are now used for MTP (multi-token prediction) speculative decoding, reducing launch overhead.
- **Metal FA kernels for HSK=96, HSV=64** (#28599): New flash attention kernel instantiation for MiniCPM3, which has asymmetric key/value head dimensions (96 and 64 respectively). Without this, `-fa auto` would abort on the missing kernel.
- **Qwen4exp hyper-connection ops** (#28901, #28988): Hyper-connection operations and RMS_NORM+MUL fusion enabled for Qwen3.8-Flash-Next on Vulkan.
- **JSON schema internal representation** (#28736): New `common_chat_schema` type system for JSON schemas with an optimizer, replacing raw JSON manipulation in grammar generation. Supports proper type resolution, `$ref` handling, and empty schema semantics.
- **LOG_JSON macro** (#28586): Structured JSON logging macro for server-side structured data output.
- **DeepSeek V3.2/V4 chat parser delimiters** (#29008): Message delimiters added to the DeepSeek V3.2/V4 chat template parser.
- **Qwen3-coder complex type parsing** (#28742): Improved schema support and grammar handling for complex types in the Qwen3-coder chat template.
- **llama-bench --version** (#28971): The benchmark tool now supports `--version` to print build info.
- **Server: model downloads at model limit** (#28530): The server now allows downloading models even when the model count limit is reached.
- **llama.cpp version 0.4.1** (#28900): Version bump; ggml bumped to 0.24.0.

### Bug Fixes

- **SECURITY: RPC use-after-free → remote code execution** (#24292): The RPC server cached compute graphs with direct pointers to backend buffers. After a buffer was freed, the next GRAPH_RECOMPUTE would dereference dangling pointers. An unauthenticated remote client could reshape the freed memory via ALLOC_BUFFER/SET_TENSOR to leak libc addresses and hijack buffer vtable pointers for arbitrary code execution. Fixed by discarding all cached graphs when any buffer is freed.
- **ggml-cpu heap corruption from PCH include order** (#28882): The precompiled header included `<new>` before `ops.h`, making CACHE_LINE_SIZE resolve to 256 in C++ but 64 in C. This undersized the rope work buffer, causing a heap-buffer-overflow that corrupted the heap and crashed in `ggml_compute_forward_rope_flt`. Fixed by disabling the ggml-cpu PCH and removing the `std::hardware_destructive_interference_size` branch.
- **Metal NaN in mul_mm_id for activations exceeding f16 range** (#26223): The MoE matrix-multiply kernel narrowed src1 to half precision for simdgroup MMA. Activations above 65504 overflowed to inf, and the accumulator propagated NaN across entire 8x8 tiles. Affected Mistral Small 4 (128 experts) which has activations reaching ~1e5. Fixed with a power-of-two rescaling that is exact in binary floating point and a no-op when values already fit.
- **ggml allocation failure crash prevention** (#28149): Added null checks after memory allocation calls to prevent hard crashes on allocation failure.
- **ggml graph buffer reservation failure** (#26070): Graph buffer reservation failures are now handled gracefully instead of crashing.
- **GGUF embedded alignment** (#28993): A GGUF embedded at a non-zero file offset had its data section padded from file offset 0 instead of the GGUF start, returning wrong tensor data. Also adds bounds-check error instead of assert for unaligned mmap.
- **SpacemiT int16 transpose** (#25161): Copy-paste bug called the int32 transposition function for int16 data, reading 2x bytes per element and producing corrupted results in 14 of 16 matrix positions.
- **Vulkan im2col buffer_reference alignment** (#28996): Missing explicit alignment annotation caused 16-byte aligned writes through a pointer advanced by 2 or 4 bytes, triggering Vulkan validation errors.
- **Vulkan argsort_large NV driver bug workaround** (#28975): Workaround for an NVIDIA driver bug in the argsort_large compute shader.
- **RPC hash-cache polluting disk with activations** (#28789): The RPC file cache was hashing and storing every transferred tensor above a threshold, including activations — accumulating 1.4 TB/day of useless cache. Now restricted to weight tensors only, and saves only on confirmed hash misses. Wire format changed (RPC_PROTO_MAJOR_VERSION bumped).
- **TP split state for fused QKV on gemma4, qwen35** (#28965): Tensor-parallel split state was calculated from `n_embd` instead of `n_head * n_embd_head_k`, which differs for models like Gemma4 (5376 vs 8192).
- **cmake build with GGML_CPU=OFF and GGML_CUDA=ON** (#29026): Build was broken when CPU backend was disabled.
- **gguf-py Q8_1 block size** (#29036): Incorrect block size (was wrong, now corrected to 2+2+32).
- **WebGPU GET_ROWS supports_op condition** (#28978): Source stride checking was missing for vec4 alignment in GET_ROWS.
- **Nemotron-H expert FFN zero divisor** (#28779): When MTP tail layers had 0 for both n_ff and n_expert_used, the division-by-zero killed the process at load time with SIGFPE. Now reports the malformed metadata.
- **SYCL function signature for split buffer type** (#28981): Incorrect function signature corrected.
- **SYCL oneDNN scratchpad pool free order** (#28704): The scratchpad memory pool was being freed in the wrong order.
- **CUDA/HIP im2col access patterns** (#28013): Improved memory access patterns for the im2col operation.
- **ggml-cuda BF16 fallback** (#28846): Devices without BF16 hardware acceleration (pre-Ampere NVIDIA, pre-RDNA3 AMD) now fall back to F32 instead of using broken BF16 paths.
- **OpenCL abort bugs** (#27630): Several conditions where the OpenCL backend would abort instead of handling errors gracefully.
- **WebUI /tools endpoint polling** (#28646): When `--tools` was disabled, the UI re-fetched the tool list before every chat message (returning 403 each time). Now detects the disabled state and stops retrying.
- **Server router child state framing** (#28747): Logger color-reset escape sequences leaked into the command pipe, breaking state command parsing and leaving model downloads stuck.
- **Grammar find+insert optimization** (#26885): Replaced two consecutive O(log n) lookups with a single insert-attempt and switched copy-then-move to move-then-copy for intermediate states, significantly reducing allocations during grammar parsing.
- **Various**: cmake PCH removal (#28892), models get_key_or_arr fixes (#28868), mimo2 SWA pattern load (#28865), Vulkan MUL_MAT_ID BN/2 tail (#28923), OpenCL warnings (#28984), jinja integer dot properties (#28817), cmake timestamp fix for PCH on clang (#28816), RPC skip ACCEL devices (#29020).

### Capability Gaps

All previously identified breaking API changes (from the 2026-08-15, 2026-08-28, 2026-09-04, and 2026-09-11 digests) remain unresolved in `src/bindings.lisp`:

- **`llama_sampler_init_penalties`** still uses the old 4-argument signature (upstream now requires `n_vocab` as the first argument).
- **`llama_sampler_init_dry`** still passes `n_ctx_train` (upstream removed it).
- **`llama_model_params` struct** still has `use_mmap`/`use_direct_io`/`use_mlock` bools (upstream replaced them with `load_mode` enum, then added `lazy_mode` enum — two fields behind).
- **`llama_context_params` struct** is missing the `n_outputs_max_per_seq` field.
- **`llama_model_quantize_params` struct** is missing the `max_buf_size` field.
- **`llama_version()`**, **`llama_ftype_name()`**, **`llama_model_ftype()`**, **`llama_load_mode_name()`/`llama_load_mode_from_str()`**, **`llama_model_n_layer_nextn()`**, **`llama_vocab_get_suppress_tokens()`**, **`llama_sampler_copy()`** — all still unbound.
- **`llama_load_mode`**, **`llama_lazy_mode`** enums and **`LLAMA_FTYPE_MOSTLY_Q2_0`** — still not defined.

New gap introduced in this batch:

- **New function `llama_adapter_lora_init_from_file_ptr()`**: Loads a LoRA adapter from an open FILE pointer, analogous to the existing `llama_model_load_from_file_ptr()`. The bindings have `llama_adapter_lora_init` (path-based) but not this new FILE*-based variant. Not breaking — this is additive.

### Other / Internal

- **Build**: llama.cpp version 0.4.0 → 0.4.1; ggml 0.23.0 → 0.24.0; precompiled headers removed after causing heap corruption (#28892); cmake switched from CMAKE_SOURCE_DIR to PROJECT_SOURCE_DIR for add_subdirectory compatibility (#28771); cpp-httplib updated to 0.56.0 (#28787); API/ABI compatibility check added to release workflow (#28947, #28579).
- **CI**: ubuntu-latest changed to ubuntu-24.04 (#29079); android-actions/setup-android bumped to 4.0.4 (#29065); GHA cache disabled for copilot (#29068); KleidiAI runners bumped 22.04 → 24.04 (#28885); CUDA Windows x64 builds updated to 13.4.1 (#28930); MUSA build reduced to 1 arch (#28944); editorconfig/code-style checks moved to ubuntu-slim (#28854); self-hosted CI triggered on ci/run.sh changes (#28859); test-backend-ops parallel capped at 2 with 3600s timeout (#28833); various cache and runner fixes.
- **CUDA**: i16/i32 DUP enabled (#28897); row-contiguous SUM_ROWS support (#26308); BF16 fallback on unsupported hardware (#28846); CUDA graphs for MTP draft (#28549); HIP MoE ncols_opt heuristic broadened to RDNA3.5 (#28935); HIP fattn-mma fp32 accumulation on MFMA/CDNA (#28576); HIP AllReduce enabled (#27825).
- **Metal**: FA kernels for HSK=96/HSV=64 for MiniCPM3 (#28599); NaN fix in mul_mm_id via power-of-two rescaling (#26223); FA test sizes reduced (#28842).
- **Vulkan**: IQ3_S MMQ matmul kernels (#28822); sparse Flash Attention for DSV4/GLM (#28105); qwen4exp hyper-connection ops (#28988, #28901); mul_mat_id expert limit raised to 1024 (#28501); MUL_MAT_ID BN/2 tail unconditional (#28923); buffer and debug code split into separate files (#28732); im2col alignment fix (#28996); NV argsort_large workaround (#28975); NV queuesubmit mutex workaround (#28830); MoE ncols_opt noshuffle alignment for q4_K/q5_K/q8_0 (#28575).
- **SYCL**: Radix top-k select for large k (#28670); ssm_conv SiLU fusion (#28929); oneDNN scratchpad fix (#28704); split buffer type signature fix (#28981); mem error fix for unsupported zes API (#28227); tq1_0 graceful unsupported handling (#28681).
- **OpenCL (Adreno)**: A8 Q6_K and Q4_K non-MoE binary kernels (#28678, #28677); generic ssm_scan (#28881); noshuffle row-alignment for q4_K/q5_K/q8_0 (#28575); various warning fixes (#28984); abort bug fixes (#27630); MoE expert matmul batch-size gating for speculative decoding (#27637).
- **Hexagon**: K-quant Q4_K/Q6_K kernel implementation (#28994); im2col update for 1D and padded ops (#29103); HMX flash-attention head_dim padding for non-64-multiple sizes (#26539); multi-device model split support (#28589); rope probe zeroed-param acceptance (#28995); contiguous fast-path and hvx_copy_uu fix (#28886); DMA-based contiguous copy (#28906).
- **WebGPU**: GET_ROWS vec4 alignment fix (#28978); tensor binding block-size alignment (#28382); Dawn updated to recent version (#28683).
- **CPU**: F16 input support for FWHT (#27779); s390x non-VXE build guard (#28775); ggml-cpu PCH/CACHE_LINE_SIZE fix (#28882).
- **RPC**: Use-after-free security fix (#24292); hash-cache restricted to weights (#28789); ACCEL device skip (#29020); linking fix for BUILD_SHARED_LIBS=OFF (#28492).
- **Server**: Subproc handling refactored (#28555); model downloads at model limit (#28530); router child state framing fix (#28747); missing headers added (#28795); UI cache added (#28802).
- **Converters**: Maple ternary MoE converter (#27000); HrmTextForCausalLM converter with fused gqkv remapping (#27625); model saver SWA pattern for 15 architectures (#29042).
- **Other**: Grammar find+insert coalescing (#26885); common_chat_schema internal representation (#28736); vocab ufakzeka pre-tokenizer (#29033); jinja dot property integer literals (#28817); Nemotron MTP support extended (#29018); llama_n_rs_seq moved before llama_decode (#28749); models get_key_or_arr fixes (#28868); mimo2 SWA pattern fix (#28865); nemotron-h layer_norm_epsilon-only metadata (#28989); qwen4exp rms_norm+mul fusion (#28896); cmake PCH timestamp fix for clang (#28816); pi model disclosure env var (#28853).

---

## 2026-09-25 — 147 commits since last digest

### New Features

- **`llama_batch_ext` API** (#24669): A new extended batch API that provides richer batch construction — tokens and embeddings can be mixed in a single batch, with explicit functions for setting embedding state. Supplements the existing `llama_batch` API and adds `llama_batch_ext_init`, `llama_batch_ext_free`, `llama_batch_ext_add_embd`, and `llama_batch_ext_set_embd_state`.
- **`llama_prec_policy` + model-driven W4A4** (#24364): New precision policy API allowing models to specify W4A4 (4-bit weight, 4-bit activation) quantization paths. Adds the `llama_prec_policy` type for model-level precision control with MXFP4 dispatch on supported CUDA hardware.
- **Ling 3.0 VL (vision-language)** (#29151): Multimodal image input for the Ling 3.0 (Bailing V3) model family, integrated into the BailingMoeV3 architecture with mRoPE sections for vision tokens.
- **DFlash for HunyuanOCR** (#28890): DFlash speculative decoding now works with HunyuanOCR models, with layer-input tap registration and converter fixes for HunYuan targets. Includes DFlash/DSpark vision target conversion (#29339).
- **MiMo-V2.6 conversion** (#29257): Converter support for the MiMo-V2.6 model, including hoisting the K3 mxfp4 repack into the base converter.
- **Gemma4 DSpark draft** (#29226): DSpark speculative decoding support for Gemma 4, including SWA/full-attention inference and tied output weights.
- **Ling 3.0 chat parser** (#28682): Dedicated chat template parser for Ling 3.0 (Bailing V3) that handles the pre-opened `<think>` block and tool calls appearing before `</think>`, matching the vLLM/SGLang behavior.
- **Server: bind to multiple addresses** (#28690): `llama-server` can now listen on multiple network addresses simultaneously for high-availability setups.
- **Server: OpenAI video_url content type** (#27921): Accepts the standard OpenAI `video_url` content type and `data:` video URIs for video input, not just the non-standard `input_video`.
- **Server: input_image in function_call_output** (#22575): Images can now be included in function call output messages in the chat API.
- **Server: env vars for sampling params** (#27380): Temperature, top-p, min-p, repeat-penalty, presence-penalty and frequency-penalty can now be set via `LLAMA_ARG_*` environment variables for systemd-style configuration.
- **Server: dedup draft HF model** (#27934): The `dedup-cache-models` preset now correctly deduplicates draft models downloaded from Hugging Face.
- **Metal MoE + SSM_CONV fusion** (#28948): Major Metal kernel fusion additions — top-k MoE routing (softmax+argsort+get_rows), MoE weighted expert reduction (mul+view+add chain), RMS_NORM+SCALE, and SSM_CONV+SILU. All use Metal function constants for zero-overhead selection. Reduces kernel launch count significantly for MoE models.
- **Metal FWHT for block widths > 512** (#29095): Fast Walsh-Hadamard Transform extended to block widths 1024–8192 using a threadgroup-based kernel with 256 threads per row.
- **Metal F16 FWHT input** (#29094): FWHT kernels now accept F16 source data directly instead of requiring an F32 conversion copy.
- **Metal sparse FA optimization** (#29377): Sparse flash attention index caching in shared memory with unrolled loads for better occupancy.
- **Metal arbitrary hc in dsv4_hc_pre** (#29169): The DSV4 hyper-connection pre-op now supports any head count (not just hc=4), needed for Kimi-K3's variable layer-depth residual stack.
- **CUDA fused RMS_NORM+SCALE** (#29393): Fuses the RMS_NORM + SCALE pattern into a single kernel, reducing host-side launch overhead by ~96 launches per ubatch on GDN models (Qwen3.8-27B). +4.2–4.8% on speculative decoding cold prefill.
- **CUDA conv3d implicit GEMM** (#29137): New 3D convolution kernel using implicit GEMM for GPU-accelerated volumetric operations.
- **CUDA conv2d implicit GEMM** (#29135): Accelerated 2D convolution via implicit GEMM, complementing the existing direct convolution.
- **CUDA F16 CONV_2D_DW** (#29064): Half-precision kernel for depthwise 2D convolution.
- **CUDA contiguous tensor conversion** (#29155): A new vectorized kernel converts contiguous tensors four elements at a time (512 bytes per warp vs 128), yielding ~1.3% prefill improvement.
- **Vulkan int8 coopmat1 matmul for AMD RDNA3/4** (#27952): Integer 8-bit cooperative matrix matmul covering q4_0, q4_1, q5_0, q5_1, q3_k, q4_k, q5_k, q6_k, iq4_nl, iq4_xs, mxfp4, and nvfp4 quantization types. Includes double-buffering and workgroup scheduling for cache proximity.
- **Vulkan IQ4_XS MMQ/MMV kernels** (#28415): Dedicated matmul and matvec kernels for IQ4_XS quantization.
- **Vulkan Intel Xe FA optimization (2/3)** (#24406): Split-k flash attention optimization kernels for Xe-LPG Plus, Xe2, and Xe3 Intel GPUs.
- **Vulkan Adreno cooperative matrix tuning** (#29328): KHR cooperative matrix support tuned for Qualcomm Adreno mobile GPUs.
- **Hexagon HMX-optimized GATED_DELTA_NET** (#29199): Hardware matrix extension-optimized GDN with HVX threading, DMA pipelining, and f16 exp() for better HVX utilization.
- **Hexagon 64-bit DMA + buffer overhaul** (#29197): Major rework of buffer management and DMA handling for 64-bit address mappings, secondary DMA ring fallback, and per-op DMA audit.
- **Hexagon TOP_K** (#29113), **GEGLU_QUICK** (#29114), **I32 GET_ROWS** (#29116), **ROLL** (#29105), **I32 CPY/CONT** (#29379), **Q5_K quant** (#29123): Several new operations and quantization type support for the Hexagon DSP backend.
- **llama.cpp version 0.5.0** (#29333): Version bump with ggml 0.25.0–0.25.3.

### Bug Fixes

- **CUDA CUB argsort corruption** (#28389): The CUB radix sort was using the same buffer for both input and output keys, causing the sort to partially overwrite its own input during ping-pong passes. This produced corrupted permutations that manifested as garbage indices in downstream get_rows, particularly on Maxwell/CUDA 12.5.
- **LFM2 audio mel preprocessor** (#29403): The mel spectrogram preprocessor used a clamped log floor instead of `log(x + 2^-24)`, a periodic Hann window instead of symmetric, and epsilon inside the sqrt instead of added to stdev. This caused 4.5–6.5% of transcription outputs to differ from the reference implementation.
- **Tensor split for fused QKV with uneven K/V heads** (#29294): Tensor splitting was incorrect when Q/K/V are fused and K and V have different head sizes, producing wrong results in tensor-parallel mode.
- **Server token counting crash on sleep** (#29309): The `/tokenize` and `/detokenize` endpoints crashed when the server was in sleep mode instead of waking it up.
- **Server router eviction races** (#29217): Models loaded via the fast path had no queue entry, so the tick loop evicted them immediately. Also, requests for a model being stopped were sent to the dying child process.
- **Server --api-key-file forwarding** (#28938): In router mode, `--api-key-file` was forwarded to children, causing `--api-key` clients to get 401 errors and internal router calls (stream lookup/delete) to fail silently.
- **Grammar numeric truncation** (#29382): Large token IDs were truncated during grammar rule parsing due to integer narrowing.
- **Mamba time-step projection** (#28832): The input to the time-step projection was not made contiguous, potentially producing incorrect results for non-contiguous tensors.
- **Metal graph capture + empty graphs** (#29390): Graph capture had a redundant reset and did not handle empty (zero-node) graphs, causing assertion failures.
- **Metal mask bounds in FA** (#29220): Incorrect mask bounds in the flash attention block pre-pass could read out of bounds.
- **Metal FA support checks** (#29122): The flash attention support detection had incorrect conditions.
- **Vulkan build with legacy GLSLC** (#29373): Build failed with older GLSLC versions lacking the `cooperativeMatrix` API. Added preprocessor guards and filtered unsupported FA kernels.
- **Vulkan hidden internal symbols** (#29139): After #28732, internal symbols were exported, so a duplicate dlopen/dlclose by `ggml_backend_load_all()` interposed them and destroyed the live `vk_instance`, causing assertion failures.
- **Vulkan conv_2d/conv_3d misalignment** (#29365): Misaligned data access in convolution shader operations.
- **CUDA sm_70 tile compilation** (#29224): A 5-argument `load_ldmatrix` template only defined `tile<16,8>`, so Volta's `tile<8,4>` failed to compile.
- **ggml_permute dimension/stride truncation** (#29227): Value truncation in `ggml_permute` could corrupt tensor dimensions and strides for large tensors.
- **Jinja unary +/- before variables** (#29244): Expressions like `items[:-n]` and `indent[:-indent_factor]` now parse correctly — unary operators bind at multiplicative precedence.
- **Jinja dangling reference** (#29279): A lambda held a local cast pointer, triggering `-Werror=dangling-reference`.
- **JSON enum handling** (#28518): Missing `common_json_value` handling for enum values caused silent failures.
- **Muse Glimmer tool-call parser** (#29242): Tool calls appearing first in the model output were not parsed correctly.
- **Gemma4 required tool grammar** (#29115): Incorrect grammar generation for required tools in Gemma4 chat templates.
- **PEG invalid UTF-8** (#29161): Invalid UTF-8 sequences in the AST caused crashes; now returns maximal subparts per Unicode recommendations.
- **JSON schema escaped hyphen** (#29127): `\-` in regex patterns within JSON schemas was rejected.
- **ggml ubsan error in graph_nbytes** (ggml/1644): Undefined behavior sanitizer error fixed.
- **MUSA PH1 operator failures** (#29193): Six fixes for the Moore Threads PH1 (MTT S5000) — 16-byte copies, CUB enablement, cooperative launch, shared memory limit, MMQ disablement for correctness, and GATED_DELTA_NET enablement. pp512 went from 964 to 2119 t/s with GDN on GPU.
- **HIP IQ2/IQ3 optimization** (#27962): SWAR-based `__vsub4`/`__vcmpne4` replacements for the broken HIP built-in implementations.

### Capability Gaps

All previously identified breaking API changes (from the 2026-08-15, 2026-08-28, 2026-09-04, 2026-09-11, and 2026-09-18 digests) remain unresolved in `src/bindings.lisp`:

- **`llama_sampler_init_penalties`** still uses the old 4-argument signature (upstream now requires `n_vocab` as the first argument).
- **`llama_sampler_init_dry`** still passes `n_ctx_train` (upstream removed it).
- **`llama_model_params` struct** still has `use_mmap`/`use_direct_io`/`use_mlock` bools (upstream replaced them with `load_mode` enum, then added `lazy_mode` enum — two fields behind).
- **`llama_context_params` struct** is missing the `n_outputs_max_per_seq` field.
- **`llama_model_quantize_params` struct** is missing the `max_buf_size` field.
- **`llama_version()`**, **`llama_ftype_name()`**, **`llama_model_ftype()`**, **`llama_load_mode_name()`/`llama_load_mode_from_str()`**, **`llama_model_n_layer_nextn()`**, **`llama_vocab_get_suppress_tokens()`**, **`llama_sampler_copy()`** — all still unbound.
- **`llama_load_mode`**, **`llama_lazy_mode`** enums and **`LLAMA_FTYPE_MOSTLY_Q2_0`** — still not defined.
- **`llama_adapter_lora_init_from_file_ptr()`** — still unbound (additive, not breaking).

New gaps introduced in this batch:

- **New `llama_batch_ext` API**: `llama_batch_ext_init()`, `llama_batch_ext_free()`, `llama_batch_ext_add_embd()`, `llama_batch_ext_set_embd_state()`, and the `llama_batch_ext` type are not present in `bindings.lisp` or `*binding-deps*`. The existing bindings use `llama_batch_get_one`/`llama_batch_init`/`llama_batch_free` which still work, but the new API provides richer functionality (mixed token+embedding batches, embedding state control). Not breaking — additive.
- **New `llama_prec_policy` type** (#24364): A new precision policy type for controlling W4A4 quantization paths at the model level. Not present in bindings. Not breaking — additive, and only relevant for models with MXFP4 activation quantization on supported hardware.

### Other / Internal

- **Build**: llama.cpp version 0.4.1 → 0.5.0; ggml 0.24.0 → 0.25.0 → 0.25.1 → 0.25.2 → 0.25.3; cpp-httplib updated to 0.57.0 then 0.57.1; cmake `find_package` now allows repeated calls for llama (#29228).
- **CI**: Python jinja tests enabled (#29302); build-self-hosted refactored into backend-specific workflows (#28991); HF-jobs runners updated; CUDA upgraded to 13.4 for Ubuntu release builds (#29202); Level Zero SDK updated to v1.33.1 for SYCL (#29230); Snapdragon builds published in release workflow (#29007); MUSA CI moved to PH1/MTT S5000 (#29193).
- **CUDA**: Fused RMS_NORM+SCALE (#29393); conv2d and conv3d via implicit GEMM (#29135, #29137); F16 CONV_2D_DW (#29064); vectorized contiguous tensor conversion (#29155); sparse FA re-enabled for DSV4 prefill with templated scan (#29298); MMVQ→MMQ crossover tuned for SM70/Volta (#28912); FA tuned for Gemma 4 on Ampere+ (#29152); FA shared memory swizzle refactored (#28536); top-k MoE always-fire fix (#28432).
- **Metal**: MoE+SSM_CONV fusion (#28948); FWHT >512 and F16 input (#29095, #29094); sparse FA optimization (#29377); FA per-dtype library split (#29329); FA-vec table keyed by GPU family instead of SKU (#29075); arbitrary hc in dsv4_hc_pre (#29169); f32×bf16 mul_mv (#28741); qwen4exp hc ops (#29000); gate mul_mm_id src1 rescale behind ggml_prec (#29029); graph capture fix (#29390); mask bounds fix (#29220); FA support checks fix (#29122); macOS 27 SDK deprecation warnings (#29136); fusion pattern op list simplified (#29206); IQ1_M prefix sums per block (#28706).
- **Vulkan**: Int8 coopmat1 for RDNA3/4 (#27952); IQ4_XS kernels (#28415); Intel Xe FA split-k (2/3) (#24406); Adreno coop matrix tuning (#29328); hidden symbols fix (#29139); conv_2d/conv_3d misalignment (#29365); legacy GLSLC build fix (#29373).
- **SYCL**: Sparse FA (#28796); extended MMVQ GLU fusion + rms_norm+scale + ssm_conv+silu fusions (#28931); get_rows_back op (#25266); gated DSV4_HC_PRE/HC_POST (#29132); MKL-FA softmax coalesced loads (#28918); pinned memory device context fix (#28895); mul_mat_hadamard fp16 UT support (#29218); compile warning fixes.
- **OpenCL (Adreno)**: Binary kernels for Q4_0, Q4_K, Q5_K, Q6_K non-MoE dp4a (#29055, #29056, #29057, #29401); flash_attn_f32_f16 binary kernel (#29046).
- **Hexagon**: HMX-optimized GATED_DELTA_NET (#29199); 64-bit DMA overhaul (#29197); TOP_K, GEGLU_QUICK, I32 GET_ROWS, ROLL, I32 CPY/CONT, Q5_K quant; direct-mapped DMA cache (#29282); dynamic quantizer improvements (#29395); multi-sequence concat_2d (#29344); DMA for contiguous dim1 CONCAT (#29404).
- **HIP/ROCm**: IQ2/IQ3 SWAR optimization (#27962); HIP_VERSION bump for fp8 (#29231).
- **CPU**: ARM NEON/I8MM repack kernels for Q1_0 (#23492).
- **WebGPU**: Fused GDN+CPY (#28976).
- **RPC**: get_alloc_size cache key includes nb (#29283); fs_create_directory_with_parents simplified (#29432).
- **Server**: Default pytest workers changed to 4 (#29376); log file configurable via preset (#29334); no log file forwarded to children (#29212); model-conversion causal-compare-logits recipe (#29305); improved startup logs (#29125).
- **Server UI**: SVG use/animation elements in preview (#28962); close button for toasts (#28246); WEBM video upload (#28622); mobile breakpoint and overflow fixes (#29108).
- **Converters**: MiMo-V2.6 (#29257); Gemma4 DSpark (#29226); DFlash/DSpark vision targets (#29339); fuse-qkv for muse-glimmer (#29203); causal-compare-logits recipe (#29305).
- **gguf-py**: ByteLevel processing defaults bos/eos to False (#29422); TemplateProcessing final word on add_special_token (#29417).
- **Other**: Sampler probe size reduced (#29285); Gemma4 FA shape perf tuning (#28450); test-backend-ops regex -o filter (#29204); test-llama-archs configurable stdev and --arch regex (#29133); test-save-load-state per-model results table (#29316) and NMSE logits comparison (#29238); env vars for sampling params (#27380); llama-context graph input reporting (#26625); common unicode path helpers extracted (#29415).

---

## 2026-10-02 — 179 commits since last update

### New Features

- **GLM-5.3-Flash (GLM5-Next) architecture** (#27773): A large new hybrid architecture combining recurrent layers (conv + delta-net state) with attention and a learned k-pool sparse indexer for dynamic sparse attention. Includes multi-stream support, sparse FA for DSA prefill, and a custom HyperConnections (mHC) graph builder. A significant addition to the model zoo.
- **Qwen4Exp MTP** (#29761): Adds multi-token prediction speculative decoding layers to the Qwen4Exp architecture, allowing faster generation through draft-then-verify.
- **Nimble decision model** (#29844): New model architecture support for the "nimble decision" model family.
- **MiMo DFlash support** (#29650): Enables DFlash speculative decoding for MiMo models, including conversion and feature extraction.
- **Probabilistic speculative sampling** (#27694): Replaces greedy argmax drafting with probabilistic sampling and rejection-sampling verification for simple draft and MTP speculative decoding. Falls back to greedy for grammar-constrained requests. Should improve output quality during speculative decoding.
- **SystemOne API** (#29818): New `/v1/systemone` server endpoint for the "laya", "julia-1", "lev", "openjev", and "kev" model families, including vision support and shared prompt prefix handling.
- **`llama_get_causal_attn()`** (#28876): New public API function to query whether a context is currently using causal attention. Used by the server to decide whether RANK-pooling reranking requests can be split across batches (causal LLM rerankers like Qwen3 can, bidirectional cross-encoders cannot).
- **`llama_prefetch_rows()`** (#29599): Internal API to prefetch model weight rows ahead of computation, improving throughput when using memory-mapped models. Supports both POSIX and Windows.
- **Classifier pooling for rerankers** (#29627): Adds `pooling_type_cls` to model parameters, allowing ModernBERT-style rerankers to use CLS-token or mean pooling. Previously all rerankers were forced into a single pooling strategy.
- **Multimodal embeddings endpoint** (#29556): The server's `/v1/embeddings` endpoint now accepts OpenAI-style typed content arrays with image, video, and audio inputs (useful for models like Qwen3-VL-Embedding).
- **LLM-jp-4.1 Harmony chat handler** (#29681): Dedicated chat template handler for the Japanese LLM-jp-4.1 model family, which uses a GPT-OSS format variant with different special token handling.
- **Jinja template improvements**: `dict()` builtin (#29477), `sameas` test (#29448), coerced array attributes (#29574), noncall test statements with arg (#29443), loop scope copy optimization (#29776).
- **BF16 unary/GLU/binary/scale ops** (#29675): BF16-native compute paths on CPU and CUDA for unary ops (relu, silu, gelu, etc.), GLU variants, binary ops (add, mul, sub), and scale. Avoids FP32 conversion round-trips for BF16 models.
- **Tiled mul_mat for k-quants on CPU** (#27851): Major CPU performance improvement (3-6x for large matrix multiplies) using a tile-based matmul strategy that unpacks quantized weights into int8 tiles and computes 16x16 micro-kernels. Optimized for both AVX2 and AVX-512.

### Bug Fixes

- **Transposed tensor copy corruption** (#27663): Fixed a CUDA bug where copying transposed tensors could corrupt non-contiguous destination buffers.
- **Quantization rounding crash** (#29817): Fixed a crash/assertion failure during imatrix-based quantization when degenerate input groups produced infinite or NaN scale values. Affects q2_K, q4_K, q5_K, q4_1, and q5_1 quant types.
- **soft_max_back aliasing bug** (#27096): Fixed incorrect output in the CPU soft_max_back kernel when the destination tensor aliased src1 (the softmax output). The old multi-step sequence overwrote src1 before reading it.
- **Recurrent memory invalid assert** (#29799): Fixed an assertion failure in recurrent memory management.
- **Integer overflow in GGUF** (#29384, #26979): Fixed integer overflow when computing tensor sizes, and added validation to reject tensors whose padded size wraps around to zero. Prevents potential buffer overflows from crafted GGUF files.
- **K/V state cleanup after failed restores** (#27530): Fixed dangling data left in KV cache and recurrent state after a failed sequence restore, which could cause NaN propagation in subsequent inference.
- **Speculative decoding token order** (#29019): Fixed incorrect layer-input ordering during speculative decoding that caused wrong results when batch tokens were reordered internally.
- **Kpool re-pool bound overflow** (#29805): Fixed an off-by-one that caused graph reallocation abort when the KV cache was completely full.
- **CUDA IQ4_NL short row overflow** (#29683): Fixed out-of-bounds reads in the IQ4_NL dequantization kernel for rows shorter than QK_K.
- **Vulkan cache slice wrong results** (#28956): Fixed incorrect results when a mul_mat read a batched slice of a larger KV cache buffer on Vulkan, affecting every head past the first.
- **CUDA Volta FA breakage** (#29803): Fixed two broken flash attention cases on Volta (V100) GPUs.
- **Model loading speed** (#29598): Fixed a performance issue where crafted GGUF files with many keys could hang the server for a very long time during loading.
- **Server service worker stale UI** (#29565): Fixed an issue where browsers kept showing a cached built-in UI even after switching to a custom `--path` or `--no-ui`.
- **LoRA conversion crash for Qwen3.5** (#28324): Fixed a crash when converting LoRA adapters targeting V-head reorder layers in Qwen3.5.
- **Causal attention scheduler thrash** (#28751): Fixed expensive unnecessary scheduler re-reserves when toggling `causal_attn` for vision inputs (up to 7.6x speedup for multi-image Gemma 4 inputs).
- **get_rows_back bounds check** (#29575): Added row bounds checking to prevent out-of-bounds access.
- **C++ ODR violation** (#29504): Fixed a One Definition Rule violation in common declarations that could cause subtle linking bugs.

### Capability Gaps

New API surface NOT present in `src/bindings.lisp`:

- **`llama_get_causal_attn(ctx)`** (#28876): Returns whether the context is currently using causal attention. This is a new getter added to `llama.h`. The bindings already have `llama_set_causal_attn` but lack the corresponding getter. **Actionable**: straightforward one-line `defcfun` addition.

Previously noted gaps that remain:

- **`llama_batch_ext` API**: `llama_batch_ext_init()`, `llama_batch_ext_free()`, etc. still not bound. The old `llama_batch` API continues to work.
- **`llama_prec_policy` type**: Still not bound. Only relevant for MXFP4 activation quantization paths.

### Other / Internal

- **Build**: cpp-httplib updated to 0.58.0 (#29407); BoringSSL updated to 0.20260929.0 (#29669); CCCL pinned to 3.4.3 for CUDA CI (#29792); oneAPI toolkit updated to 2026.1 (#29273); Windows ARM64 MSVC builds enabled (#28362); MUSA `__CUDA_ARCH__` definition fixed (#29508).
- **CI**: Models backend check added (#29651); `GGML_SCHED_DEBUG_REALLOC=1` enabled for ctest (#29514); MUSA Docker images rebuilt from SDK base (#29624, #29481); zdnn backend CI added (#29541); t4-medium used for CUDA jobs (#29842); Python `ty` bumped to 0.0.84 (#29529).
- **ggml**: `alloc_buffer_n` and `get_alloc_size_n` added to buffer type interface (#23671) for multi-buffer splitting; graph inputs now collected from all input leafs (#29634) to fix scheduler instability; input tensors required to be `GGML_OP_NONE` (#29647); F16 dot products accumulated in F32 on AVX512-FP16 (#29545).
- **CUDA**: Fused shared experts into MMVQ (#29184); sm_70/Volta routed to Turing MMVQ tuning table (#29753, ~3% V100 speedup); FP16 tile FA configs tuned for head sizes 40-112 (#26289); NVFP4 compute type handled on cuBLAS path (#29173); bitonic argsort extended beyond 1024-wide rows (#28957); F16 input added to FWHT (#29096); Nemotron 3 Puzzle SSM state size 96 (#28717); BF16 ops added (see New Features).
- **Metal**: Tensor API flash attention kernel for F16 KV (#29570) with 512/576-wide heads, attention sinks, ALiBi and logit softcap; bf16 math for mxfp4 mul-mat (#29770); FWHT perf optimizations (#29602); temporary private transfer buffers released (#29777); 0-element fusion nodes allowed (#29426); left/circular padding in PAD op (#29561).
- **Vulkan**: MoE-aware mul_mat_id tile selection (#29182); fused qwen4exp SCALE→SIGMOID→SCALE→hc_post chain (#29520); descriptor set reuse for constant bindings (#29280); F32 2-aligned A matrix loads (#29254); GDN shader tuning + Intel fix (#29476); Samsung 32KB shared memory large tile disabled (#28531); Adreno argsort fix (#29469); logging for pipeline compile issues (#29794).
- **SYCL**: Large register file for D=512 FA vec kernels (#29062); slow oneDNN reference matmul/fattn avoided (#28985); Q8_0 ESIMD DMMV and wide-load MMVQ (#29186); FWHT kernels for widths above 512 (#29243); tensor allreduce sync with pinned host buffers (#29604).
- **OpenCL**: BF16 sigmoid for bf16 models (#29787); Adreno E17 subgroup broadcast (#29698); A8 Q8_0 non-MoE dp4a binary kernel (#29439); binary kernel loading condition refined (#29503); Q5_K Adreno gemm_nonshuffle fix (#29555).
- **Hexagon**: Q2_K and Q3_K quant support (#29717); shared strided DMA for CPY/CONCAT (#29685); ALLREDUCE scatter mode optimization (#29757); F16 activation ops (#29209); GELU_ERF/GEGLU_ERF (#29631); tiled Q4_0/Q8_0 GET_ROWS (#29511); backend sampler support (#29502); concat optimization (#29673); software divide detection tooling (#29449); workqueue race fix (#29785).
- **HIP**: HIP packed byte subtraction optimized (#29478); fattn-mma enabled on CDNA for DKQ>256 large batches (#28907); template skip fix for DKQ>256 mfma (#29559); DGX Spark guard for gqa_ratio 20 (#29572).
- **CPU**: BF16 in src1 of mul_mat accepted (#28937); tiled flash attention for non-vector-multiple head dims on x86 (#29423).
- **WebGPU**: BF16 support for MUL_MAT/MUL_MAT_ID/GET_ROWS (#29358); SSM_SCAN binding aliasing fix (#29750); unaligned writes fix (#29471).
- **OpenVINO**: GET_ROWS on weight views from base Constants (#28381); unaligned batch-stride views rejected (#29603).
- **RPC**: RDMA completion channel to avoid spinning (#29440).
- **Server**: HTTP 400 for invalid embedding requests (#29060); service worker cleanup for custom UIs (#29565); causal LLM reranker batch splitting (#28876); Muse Glimmer JSON schema fix (#29615); wake_fd warning fix on Windows (#29479); pytest workers=1 skip fix (#29610).
- **Server UI**: Model download pipeline (#27959); model memory-fit estimation (#27957); Hugging Face Hub data layer (#27947); model id grammar for sidecars/quants (#27946); shared model display primitives (#29644); type-safe API types (#29582).
- **Converters**: PLaMo-2/3 BOS/EOS settings honored (#29734); PLaMo-2/3 `</s>` kept NORMAL (#29580); PLaMo-3 YaRN scaling parameters exported (#29528); Gemma embedding scale for DFlash drafts (#29802); `--add-bos` option for run-org-model (#29558); LoRA conversion fix for Qwen3.5 V-head reorder (#28324).
- **Batch API migration**: Server, speculative decoding, and multimodal migrated to `llama_batch_ext` (#29385, #29601).
- **Tests**: Recurrent state rollback refactored (#29426); causal_attn toggle test (#29724); models backend check (#29651); `GGML_SCHED_DEBUG_REALLOC` enabled (#29514); ggml init fixes (#29554); failed state restore cleanup coverage (#27530).
- **Other**: Memory-mapped model loading optimized to avoid double tensor copies (#29749); speculative decoding stops accepting draft tokens at EOG (#29638); CLI exits on stdin EOF (#29722); model loading speed fix for many-key GGUFs (#29598); fs_write_atomic for safe downloads (#29642); HF cache path fixes on Windows (#29475); qwen4exp mask construction optimized (#29824); graph input collection stabilized (#29634).

---

## 2026-10-09 — 169 commits since last digest

### New Features

- **K2 Horizon dense and MoVA** (#29535): Full support for the K2 Horizon model family, including dense and MoVA (Mixture of Visual Adapters) variants. Adds a custom Unicode pre-tokenizer, Jinja `selectattr`/`rejectattr` sequence indices, reasoning and tool-call chat template parsing, and response schema enforcement. A large architecture addition with extensive converter, model graph, and test coverage.
- **Clef decision model (text-only)** (#29831): Adds the Clef decision model architecture — a classifier that outputs option probabilities rather than generating text. Includes server integration via a `/v1/systemone` endpoint.
- **Clef vision input** (#29969): Extends the Clef decision model to accept image input alongside text, with multi-dimensional position handling in the server batch.
- **Cohere2 vision** (#30062): Adds image processing support for the Cohere2 model family.
- **EmbeddingGemma2 (text+vision+audio)** (#30054): New model supporting text, vision, and audio modalities for the EmbeddingGemma2 architecture.
- **LiquidAI d1-3B** (#30110) and **d1-omni-600M** (#30114): Two new LiquidAI decision models, the latter with audio input and conformer-based speech processing.
- **LFM2.5-Encoder-350M/230M** (#29862): Registers the `Lfm2BidirectionalForMaskedLM` architecture for bidirectional LFM2.5 encoder models.
- **PPLX-Decider** (#30044): New model architecture support for the PPLX decider model.
- **GLM5-Next MTP speculative decoding** (#29928): Adds a multi-token prediction graph for GLM5-Next (GLM-5.3-Flash), including headless NextN optimization (6.9ms→0.33ms kernel time for catch-up), MTP-only and trunk-only GGUF file loading, and crop helpers shared across architectures.
- **PLaMo-3 tokenizer** (#30045): Implements PLaMo-3's pre-segmentation rules (boundary insertion before runs of identical characters or spaces), adds `LLAMA_VOCAB_TYPE_PLAMO3` to the API, and fixes PLaMo-3 token configuration (#29843) and FIM tokens (#30090).
- **GPU MoE expert cache** (#29887): A new GPU-side LRU cache for MoE experts kept in host memory, avoiding repeated host-to-device copies when the same experts are reused. Controlled by a new `moe_cache_size` field in `llama_context_params`. Multi-GPU support added in #30112.
- **Mixed token+embedding batches** (#29622): Allows a single batch to contain both token IDs and raw embeddings, with a constant-topology graph using `ggml_build_forward_select` for the mixed case. Previously tokens and embeddings had to be in separate batches.
- **Greedy sampling for temperature-zero chains** (#29797): When temperature is zero and no grammar, dynamic temperature, or probability output is requested, the sampler now uses direct greedy selection instead of going through the full distribution sampling pipeline. Also greedily selects after a final top-k with k=1.
- **Classifier activation support for rerankers** (#29692): Adds `classifier_activation` metadata in GGUF for reranker models, allowing ModernBERT to use exact GELU (#30108) instead of the default tanh GELU.
- **Server: context checkpoints in slot save/restore** (#26004): Checkpoints are now preserved across slot save/restore, so a restored slot can roll back to a checkpoint instead of re-processing the entire prompt.
- **Server: models manager UI** (#29583, #30228): A full model management interface in the server web UI — model discovery, downloading, favoriting, context length display, and filtering. Includes drawer/sheet overlay components, a grouped list, and a searchable input.
- **Server: default port changed to 9931** (#30159): The server now defaults to port 9931 instead of 8080.
- **Server: accumulated text/token parse input** (#29876): The server now collects both generated text and raw token sequences for parser input, with a new tokenize helper that aligns tokens with bytes.
- **RPC: tensor split mode** (#26610): Adds `-sm tensor` support for the RPC backend, enabling tensor-parallel splitting across RPC servers.
- **Imatrix: activation-based statistics** (#14891): A new `--activation-statistics` mode for imatrix computation that calculates entropy, cosine similarity, L2 norm, and Euclidean-Cosine Score from activations rather than just weight statistics.
- **Selective expert copying refactored** (#29943): Expert copying logic moved from ggml backend internals to user-space code, with a new `ggml_backend_sched_set_alloc_deps` API for declaring allocation dependencies.
- **llama.cpp version 0.6.0** (#29997): Version bump; ggml bumped to 0.26.0.

### Bug Fixes

- **SECURITY: ggml_acc OOB write with negative offset** (#30135): `ggml_acc_impl` narrowed a `size_t` offset to `int32_t` without checking that it fits, so a large offset truncated to a negative value. The sign-extension then wrapped the bounds assertion and allowed an out-of-bounds write below the destination buffer.
- **CUDA MMQ out-of-bounds reads** (#29953): Fixed out-of-bounds memory reads in the matrix-multiply-quantized kernels.
- **CUDA MMQ memory fault when n_expert >> n_ubatch** (#29941): When the number of experts greatly exceeded the micro-batch size, the MMQ kernel could access invalid memory.
- **CUDA CCCL version guard overflow** (#29453): The CCCL (CUDA C++ Core Libraries) version check compared major and minor independently, so CCCL 4.x evaluated as "< 3.1" even though it's newer. This silently disabled the strided-iterator path and caused a quiet performance loss.
- **CUDA round issue under MSVC** (#30229): Fixed a rounding disagreement between CPU and GPU code paths when compiled with MSVC.
- **CUDA PAD kernel row overflow** (#30147): The PAD kernel failed for more than 65535 rows or slices due to exceeding CUDA grid dimension limits. Fixed with a looped kernel.
- **CUDA norm family kernels for large ne[2]/ne[3]** (#28175): Fixed incorrect results when tensor dimensions 2 or 3 exceeded CUDA grid dimension limits.
- **CUDA FWHT block widths > 512** (#29100): Extended the CUDA Fast Walsh-Hadamard Transform to handle block widths 1024–8192 with a new block-level kernel.
- **Vulkan rms_norm workgroup count overflow** (#30145): Fixed a workgroup count overflow in the RMS normalization kernel.
- **Vulkan TOP_K for +inf/NaN inputs and k=1** (#30107): Fixed three bugs — NaN and +inf were never counted, leaving ballots empty and causing hangs or wrong indices; the k=1 path compared float bits as signed integers, ordering negative values backwards.
- **Vulkan stale prealloc_y reuse** (#29591): Fixed incorrect results from stale buffer reuse across flash attention and soft_max operations.
- **Vulkan AMD iGPU slow checkpoint read** (#30049): Fixed a performance regression reading checkpoints on AMD integrated GPUs.
- **Metal MUL_MAT+ADD fusion when residual is a MUL_MAT** (#30100): When both operands of a fused ADD were mat-mul outputs (e.g. W1@u + W2@v), the fusion logic picked the wrong operand as the residual, adding garbage data. This caused Clef decision model probabilities to collapse toward uniform.
- **Metal excess threadgroup memory in quantized FA** (#29340): Fixed incorrect threadgroup memory allocation in quantized flash attention.
- **K-pool scatter data race** (#29994): When sequences shared KV cache cells, pooled keys were written from multiple scatter entries concurrently, causing a data race on the CPU backend.
- **K-pool unexpected graph reallocation** (#29958): Both qwen4exp and glm5-next built graph shapes dependent on runtime state that the worst-case reserve couldn't predict, causing decode-time re-reserves that could abort under `GGML_SCHED_DEBUG_REALLOC`.
- **KV cache rotation metadata** (#28498): Rotation metadata is now saved exactly and validated on restore, preventing silent corruption when restoring state with mismatched KV cache rotation settings.
- **Chat PEG parser use-after-free** (#29942): A `TOOL_ID` node arriving after `TOOL_CLOSE` wrote through a dangling pointer to a destroyed optional, causing a double-free.
- **Chat parser infinite recursion** (#30088): A tool named `call` caused infinite recursion in the parser due to a naming collision with grammar rules. Rules are now indexed by position.
- **N-gram speculative drafts rejected at temp > 0** (#29924): After truncation, n-gram draft tokens were being rejected due to incorrect position handling.
- **Server: laya abort** (#29903): Fixed an abort crash by limiting `n_batch` to `n_ubatch` for embedding models.
- **Recurrent state rollback test** (#29923): Fixed a test that was incorrectly resetting the anchor cell during recurrent rollback.
- **Sampling graph kept static** (#30223): The sampling graph's topology now stays constant across ubatches, preventing GGML_SCHED_NO_REALLOC aborts during decode.
- **ggml CLAMP on non-contiguous views** (#29517): Both CUDA and CPU CLAMP operations now respect tensor strides for dimensions 1–3.
- **DFlash output head sharing** (#30111): Fixed incorrect weight sharing in the DFlash output head.
- **Jinja TranslateGemma parser** (#30096): Fixed the Jinja parser to handle the TranslateGemma chat template correctly.
- **OpenCL kernel compilation for A6x GPUs** (#30176): Workarounds for Adreno A6x shader compiler crashes on kernels with many arguments and `get_local_size` constant-folding.
- **Graph embedding reorder** (#30160): Fixed embedding construction logic for `get_rows` in models like Gemma4.

### Capability Gaps

All previously identified breaking API changes remain unresolved in `src/bindings.lisp`:

- **`llama_sampler_init_penalties`** still uses the old 4-argument signature (upstream now requires `n_vocab` as the first argument).
- **`llama_sampler_init_dry`** still passes `n_ctx_train` (upstream removed it).
- **`llama_model_params` struct** still has `use_mmap`/`use_direct_io`/`use_mlock` bools (upstream replaced them with `load_mode` enum, then added `lazy_mode` enum — two fields behind).
- **`llama_context_params` struct** is missing `n_outputs_max_per_seq` and now also **`moe_cache_size`** (see below).
- **`llama_model_quantize_params` struct** is missing the `max_buf_size` field.
- **`llama_version()`**, **`llama_ftype_name()`**, **`llama_model_ftype()`**, **`llama_load_mode_name()`/`llama_load_mode_from_str()`**, **`llama_model_n_layer_nextn()`**, **`llama_vocab_get_suppress_tokens()`**, **`llama_sampler_copy()`** — all still unbound.
- **`llama_load_mode`**, **`llama_lazy_mode`** enums and **`LLAMA_FTYPE_MOSTLY_Q2_0`** — still not defined.
- **`llama_adapter_lora_init_from_file_ptr()`**, **`llama_batch_ext` API**, **`llama_prec_policy` type**, **`llama_get_causal_attn()`** — all still unbound (additive, not breaking).

New gaps introduced in this batch:

- **BREAKING — `llama_context_params` struct layout changed again**: A new `moe_cache_size` field (`size_t`) was inserted after `type_v`, further shifting all subsequent fields (abort callback, etc.). Combined with the already-missing `n_outputs_max_per_seq`, the struct layout is now two fields behind upstream.
- **`LLAMA_VOCAB_TYPE_PLAMO3` (= 8)** added to the vocab type enum. The bindings define this enum but only go up to `:plamo2 6`, missing both `:test 7` and `:plamo3 8`.
- **`LLAMA_SESSION_VERSION` bumped to 11**, **`LLAMA_STATE_SEQ_VERSION` bumped to 4**: Session/sequence state file format versions incremented (checkpoint appendix support). The bindings do not track these constants.

### Other / Internal

- **Build**: llama.cpp version 0.5.0 → 0.6.0; ggml 0.25.x → 0.26.0; cpp-httplib updated to 0.58.0 → 0.60.0 → 0.60.1; LibreSSL updated to 4.3.3; `ggml_backend_sched_set_alloc_deps` API added for selective expert copy (#29943); API/ABI compatibility checks limited to libllama and libmtmd (#30038).
- **CI**: Release workflow improvements — `run-name` for publish release (#30214), deploy key for tag pushing (#29937), Docker workflow permissions (#29979), winget URL formatting (#29978); Windows LLVM builds require Ninja multi-config (#29959); Windows ARM64 Vulkan release added (#29954); test-llama-archs backend init for GGML_BACKEND_DL (#30034); Metal virtual device test disabled (#29993); HIP quality check ignoring 320/256 FA kernel spill (#30212); AGENTS.md revamped (#29656).
- **CUDA**: Improved top-k algorithm selection with radix/bitonic/DeviceTopK decision boundary (#28713); per-thread stream for buffer-init padding memset (#28782); BF16 XIELU support (#29955); MMVF for thin f16/bf16 mul_mat at small batch (#29633); whole-tile FA scheduling for two-stage kernels (#29435); swizzling code refactored (#29612); removed redundant copies after SSM_SCAN (#29807); GDN state columns per warp (#30087); byte-stride ROLL (#29547); BF16/FP16 conversion chunking (#29442); arbitrary-stride unary ops (#29781).
- **Metal**: Few-row MMA mat-mul for all src0 types (#29869, #30065); MUL_MAT+ADD fusion fix (#30100); 128/96 FA kernels (#30209); excess threadgroup memory fix in quantized FA (#29340).
- **Vulkan**: Sparse FA for quantized K/V (#29639); sparse FA extended to coopmat2 (#30003); TOP_K fix for inf/NaN (#30107); stale prealloc_y fix (#29591); AMD iGPU checkpoint read fix (#30049); RMS_NORM workgroup overflow (#30145); FA shmem write bounds (#29988); null vkEnumerateInstanceVersion check (#29872); RDNA4 mat_vec tuning (#29934); revert mul_mat_id tile selection (#29936).
- **SYCL**: GLM MLA prefill acceleration with MKL flash attention (#29171); Q5_K reorder-layout MMVQ and fused GLU (#29375); grouped MoE XMX GEMM (#29245); IQ3_S multi-column MMVQ (#29500); FWHT optimizations (#29605); fattn_kv_buffers cleanup (#27689); duplicate block-size defines removed (#29507); pinned ring buffer for bulk uploads (#29608); fused delta-net alpha gate (#29687); mixed GPU FA fix (#29071).
- **OpenCL (Adreno)**: A6x kernel compilation workarounds (#30176); OOB read fix in xmem GEMM (#30041); webgpu flash_attn supports_op fix (#28205).
- **Hexagon**: IM2COL DMA ring overflow fix (#30189); CPY/CONCAT/CONT/DUP overhaul to use DMA/HVX (#30067); Q6_K weight dequant speedup (#30121); tiled Q4_K and Q6_K GET_ROWS (#30115); improved GELU accuracy (#30104); alloc_buffer_n support (#30126); SSM_CONV DMA pipelining (#29971); pool_1d/pool_2d support (#29995); matmul and flash-attention scalability (#29974).
- **WebGPU**: 2D workgroup dispatch for 1D ops (#30219); DUP support via CPY path (#30216); f16 support for fill/set_rows (#29897); flash_attn supports_op fix for overlapping KV (#28205); no Dawn native features on WASI (#27069).
- **CPU**: Q8_0 IME1 matrix kernel for SpacemiT X60 (#28479); BF16/FP16/FP32 K tails in tinyBLAS on x86 (#29806).
- **HIP**: -O0 for host code in debug builds (#29795).
- **OpenVINO**: Major update to 2026.4.1 (#29852) — stateful execution, GPU MoE fusion, fused gate_up experts, requantized 8-bit experts, per-device enumeration, memory reporting, remote context abort, reshaping view tensors, rebinding cached decoders, MTMD ops; CI fixes (#30037) — skip unselected graph branches, inp_scale_rows token dim, Q4_1/Q4_K GPU skip, FILL output type, CONCAT quantized reject, build_rs single gather.
- **Server**: Port default to 9931 (#30159); models manager UI (#29583, #30228); checkpoints in slot save/restore (#26004); accumulated text/token parse (#29876); partial media truncation rejection (#24076); vision for Clef (#29969); laya abort fix (#29903); dead preset key fix (#29938); port 9931 UI settings (#29668); webui locale formatting (#27990).
- **Converters**: K2 Horizon conversion (#29535); Clef conversion (#29831); Cohere2 vision (#30062); compressed-tensor mixed-precision NVFP4 (#28636); Qwen3.5 embedding models (#27920); Qwen3-TTS CustomVoice variant guard (#29179); PLaMo-3 token config (#29843, #30045, #30090); text_config fallback for transformers 5.18 (#30040); LFM2.5-Encoder registration (#29862).
- **Models**: NextN row cropping consolidated into shared helpers (#30017); nextn tensor flags shared (#30097); gather path removed from glm5-next sparse attention (#30042); nextn extraction re-reserve (#30020); recurrent state gather refactored (#29856); DFlash output head sharing fix (#30111).
- **KV cache**: Rotation metadata saved exactly and validated on restore (#28498); non-contiguous restore batched for performance.
- **Sampling**: Greedy selection for zero-temperature chains (#29797); sampling graph kept static across ubatches (#30223).
- **Other**: Chat API refactored (#30210); chat rule indexing (#30088); chat parser UAF fix (#29942); TranslateGemma parser fix (#30096); vendor deep nested JSON patch (#30253); ilocale include for imatrix (#30079); meta backend host views (#30217); ALLOC_DEPS batch-independent (#29986); ModernBERT exact GELU (#30108); classifier_activation support (#29692); llama-bench -fitc respect (#28331); server model I/O modalities reporting (#29987).

---

## 2026-10-16 — 162 commits since last digest

### New Features

- **Beam (Reflection) architecture** (#30670): New model architecture for the Beam/Reflection model family.
- **Granite Switch Decision** (#30676): Granite Switch models can now serve as decision models with full chat support, including server integration via the `/v1/systemone` endpoint.
- **Muse Spark Open (text, vision, audio)** (#30616): A latent-space MoE model with 256 experts (8 active), sigmoid routing with a correction bias, interleaved 3:1 sliding-window/global attention, and a weightless QK-norm. Vision reuses the Muse Glimmer tower. Audio is a causal convolutional pyramid (four stages, no attention, no spectrogram) embedding 24 kHz audio at one token per 80 ms.
- **Maion-Coder** (#29778): New model architecture with draft model support for speculative decoding.
- **MTP for Mellum2.1** (#30612): Multi-token prediction speculative decoding layers added to the Mellum 2.1 model.
- **Nemotron Super 3.5 VL + Nemotron Bolt 74B-A9B** (#30520): Vision-language support for Nemotron Super 3.5 and a new Bolt 74B active-9B variant, with LiliCorr draft fixes.
- **Prism Bonsai 2 27B** (#29600): New model architecture support.
- **MiniCPM-V 4.7** (#29416): Vision-language model support for MiniCPM-V 4.7, including attention mask building for multimodal input.
- **vllm d3 and vllm decision 2** (#30383, #30378): Support for two vLLM decision model variants.
- **LiliCorr speculative decoding** (#30506): A new speculative decoding method that provides context embeddings from the target model's transformer layers to the draft model, different from MTP's approach.
- **mtmd_audio_stream + voxtral-realtime** (#30629): New streaming audio input API for multimodal models, plus support for voxtral-realtime (streaming speech-to-text).
- **llama-eval benchmarks** (#26174): Three new code evaluation suites — HumanEval (164 function-level problems), ClassEval (100 class-level tasks), and SACB (60 agentic multi-turn coding tasks) — all running in a sandboxed environment (bwrap/unshare/rlimit tiers) without requiring Docker.
- **`--spec-draft-n-ubatch`** (#30459): New CLI option to control the micro-batch size for speculative draft models independently from the main model.
- **HTTP_PROXY/HTTPS_PROXY support** (#21752): The built-in HTTP client now honors standard proxy environment variables, including NO_PROXY and automatic loopback bypass.
- **Unicode NFC normalization** (#30390): Opt-in NFC normalization for Unigram tokenizers, detected automatically by the gguf-py converter (#30540).
- **Vulkan BF16 activation matmul** (#29069): BF16 activations are now supported in Vulkan mul_mat operations.
- **Metal BF16 tensor API flash attention** (#30491): BF16 variant of the Metal 4.0 tensor API flash attention kernel.
- **Graph reallocation reporting** (#30329): Two new fields (`n_reallocs_same`, `n_reallocs_diff`) in `llama_perf_context_data` count how many times the compute graph was reallocated during inference, aiding performance debugging.
- **Mellum MoE gating from GGUF** (#30578): Mellum now reads expert gating function and weight normalization from GGUF metadata instead of hardcoding.
- **Server: draft state in slot files** (#30574): Slot save/restore now includes the draft speculative context, so restored slots don't start with empty/stale draft KV caches.
- **Server: prefer empty slots** (#30567): Free slot selection now orders empty slots first, then LRU. Also preserves states overwritten by child tasks by saving them to the prompt cache first.
- **llama.cpp version 0.7.0** (#30603): Version bump; ggml bumped to 0.27.0.

### Bug Fixes

- **Vulkan concurrent first device init crash** (#29766): When multiple threads loaded models in parallel, the first Vulkan device initialization raced, causing crashes. Fixed with proper synchronization and fence creation order.
- **Vulkan gpu-visible host memory issues** (#30468): Log spam when host pointer import failed, MoltenVK exclusion, and AMD performance issue with shared host memory — disabled on AMD due to amdgpu perf regression.
- **Metal mul_mm error for large tensors** (#28748): The metal tensor kernel_mul_mm failed for very large tensors.
- **Metal mul_mat_id with duplicate expert ids** (#30373): Incorrect results when the same expert was selected multiple times in a batch.
- **CUDA/HIP flash_attn_ext_f16 race** (#30103): A race condition in the flash attention tile processing when `nbatch_combine != DKQ/2`.
- **ggml conv_1d result layout for batched input** (#28738): The output layout for batched 1D convolution was incorrect.
- **Unicode overlong UTF-8 rejection** (#30485): Overlong UTF-8 sequences and out-of-range codepoints are now rejected instead of silently accepted.
- **Jinja loop body variable scoping** (#30533): Variables set inside a Jinja loop body leaked into the outer scope incorrectly.
- **Jinja NaN/inf in tojson** (#30483): `tojson` now writes `NaN`, `Infinity`, `-Infinity` (matching Python's `json.dumps`) instead of the lowercase variants.
- **KV cache PARTIAL_ONLY ignored** (#30514): A plain (non-SWA) KV cache ignored the PARTIAL_ONLY flag during state serialization, causing draft contexts to copy their entire KV into every server checkpoint unnecessarily.
- **Server: save only restorable slot states** (#30498): Prevents saving slot states that can't actually be restored.
- **Server: leave busy slot untouched when pinned** (#30295): A request pinning a specific slot no longer risks disrupting another request already using it.
- **Server: SWA reuse threshold off-by-two** (#30580): The sliding window attention reuse threshold was two cells too high, causing valid SWA states from slot files and prompt cache to be rejected and re-prefilled.
- **CPU AVX2 not using F16C** (#30270): AVX2 CPUs with F16C capability were not using the faster F16-to-F32 conversion.
- **SYCL memory errors** (#29889): Memory errors in mul_mat, split buffer, and host pool on SYCL backends.
- **Hexagon HMX FA sinks** (#30581): Incorrect handling of attention sinks in Hexagon HMX flash attention kernels.
- **Draft sampling and rejection handling** (#30095): Incorrect draft token sampling and rejection in speculative decoding examples.
- **OpenCL Adreno noshuffle gemv OOB** (#30421): Out-of-bounds tail access in Adreno noshuffle GEMV kernels.
- **OpenCL flash attn softcap ordering** (#30546): Softcap was applied after the mask instead of before, producing incorrect attention scores.
- **vllm d3 multi-sequence case** (#30408): Fixed incorrect handling in vllm d3 models with multiple sequences.
- **Vulkan matmul dispatch exceeding maxComputeWorkGroupCount** (#29533): Split dispatch when workgroup count exceeds the device limit.
- **Vulkan stale prealloc buffer on 32-bit platforms** (#30326): Buffer logging crash after source file split.
- **k-pool selection in causal mask layout** (#30480): k-pool selection is now built directly in the causal mask, improving correctness and graph structure.

### Capability Gaps

All previously identified breaking API changes remain unresolved in `src/bindings.lisp`:

- **`llama_sampler_init_penalties`** still uses the old 4-argument signature (upstream now requires `n_vocab` as the first argument).
- **`llama_sampler_init_dry`** still passes `n_ctx_train` (upstream removed it).
- **`llama_model_params` struct** still has `use_mmap`/`use_direct_io`/`use_mlock` bools (upstream replaced them with `load_mode` enum, then added `lazy_mode` enum — two fields behind).
- **`llama_context_params` struct** is missing `n_outputs_max_per_seq` and `moe_cache_size`.
- **`llama_model_quantize_params` struct** is missing the `max_buf_size` field.
- **`llama_version()`**, **`llama_ftype_name()`**, **`llama_model_ftype()`**, **`llama_load_mode_name()`/`llama_load_mode_from_str()`**, **`llama_model_n_layer_nextn()`**, **`llama_vocab_get_suppress_tokens()`**, **`llama_sampler_copy()`** — all still unbound.
- **`llama_load_mode`**, **`llama_lazy_mode`** enums and **`LLAMA_FTYPE_MOSTLY_Q2_0`** — still not defined.
- **`llama_adapter_lora_init_from_file_ptr()`**, **`llama_batch_ext` API**, **`llama_prec_policy` type**, **`llama_get_causal_attn()`** — all still unbound (additive, not breaking).
- **`LLAMA_VOCAB_TYPE_PLAMO3`** (= 8) and **`LLAMA_VOCAB_TYPE_TEST`** (= 7) — missing from enum.
- **`llama_context_params` struct** is now two fields behind upstream (`n_outputs_max_per_seq` + `moe_cache_size`).

New gap in this batch:

- **`llama_perf_context_data` struct extended**: Two new `int32_t` fields (`n_reallocs_same`, `n_reallocs_diff`) appended (#30329). This struct is returned by value from `llama_perf_context()`. The existing bindings may access the struct by pointer or by field offset, so the new fields are additive and non-breaking — they just won't be visible from Lisp.

No new breaking API changes were introduced in this batch. The `llama.h` diff contains only the perf struct extension and documentation comment improvements.

### Other / Internal

- **Build**: llama.cpp version 0.6.0 → 0.7.0; ggml 0.26.0 → 0.27.0; cpp-httplib updated to 0.61.0 (#30494); ggml symbol visibility changed to hidden by default (#30014); link each test against only needed libraries (#30299).
- **CI**: `ty` bumped to 0.0.88 (#30587); OpenVINO release builds with GGML_NATIVE=OFF and CPU backend variants (#30324); SYCL builds now use DLE+oneDNN instead of full oneAPI (#30131); SYCL SSL enabled by default (#30456); Metal fusion baseline regression testing improved (#30618); s390x z17 target disabled for unsupported compilers (#30297); ci-status.sh helper added (#30586).
- **CUDA/HIP**: RMS_NORM float4 vectorized variants (#29720); GDN chunked kernel (#29353); SIMT implicit GEMM conv2d on AMD without WMMA (#30325); 64-row MMQ tiles for RDNA3.5 (#28195); always use MMVQ for MUL_MAT_ID on sm_60 (#27828); CUDA pinned host buffer capped at 4 GB (#30449); CUDA_GRAPH_DEBUG and one-time env var reads (#30327); various warnings cleanup.
- **Metal**: BF16 tensor API FA kernel (#30491); fusion baseline testing framework improvements (#30618); mul_mm fix for large tensors (#28748); mul_mat_id duplicate ids fix (#30373).
- **Vulkan**: L2-friendly workgroup scheduling for cm2 mulmat (#30215); strided f16/bf16 KV copy on AMD for better memory channel utilization (#27703); BF16 activation matmul (#29069); pool_2d optimization for large pooling windows (#30119); matmul dispatch splitting for exceeding workgroup limits (#29533); concurrent first device init fix (#29766); FMA packing for f16 accumulation (#29877); ternary expressions for CM2 quant block size (#30164); Intel Arc Pro B65/B70 shader counts (#30431); Intel Windows memory workaround (#29835); multiple devices accessing gpu-visible host memory (#29741).
- **SYCL**: DLE+oneDNN replaces full oneAPI package (#30131); IQ3 reorder (#29107); Q4_K/Q5_K wide-store dequant (#29696); reordered Q8_0 MoE weights (#29337); MXFP4 MoE acceleration with arithmetic decoding (#29809); DMMV row tail guard (#29338); memory error fixes (#29889); SSL enabled by default; build threads halved (#30236).
- **OpenCL (Adreno)**: Flash attn softcap ordering fix (#30546); CLAMP on non-contiguous views (#30186); noshuffle gemv OOB fix (#30421); Q4_K/Q6_K MoE binary dp4a kernels (#30187); Q4_0 broadcast and rms_norm image limit fixes (#30310); MoE expert sort using buf+offset (#30418); Q8_0 dp4a mul_mat_id and PREC_F32 fix (#30365); flash attention improvements for dk512/dk64 (#30266).
- **Hexagon**: Tensor repacking rework with support for tiled and flat quantized/fp weights (#30635); CPY/CONCAT short-rows optimization (#30341); IM2COL_3D (#30305); q2_k bpw and activation optimization (#30035); HMX FA sinks fix (#30581); scalar DMA broadcasting for binary ops (#30245); configurable HTP DCVS/HMX power mode (#30423); shared k-pool input views between layers (#30613).
- **CPU**: AVX2 tiled accumulator reduction (#30296); s390x repack refactoring (#30588); AVX2 Q2_0 dot product (#30447); F16 SWIGLU_OAI reference implementation (#29200); F16C fix for AVX2 CPUs (#30270); fp32-to-fp16 vectorized conversion (#30157); pad_f32 optimization (#30526); FP16→FP32 lookup table kept on x86 with F16C (#30342); set_rows conversion buffer sized for all threads (#30454).
- **KleidiAI**: SME2 Q4_K and Q6_K matmul support for ARM (#29219).
- **WebGPU**: mul_mat_id with duplicate expert ids fix (#30451).
- **RPC**: Debug logging verbosity levels (#29544); tensor transfer log improvements (#30481).
- **Server**: Component tests added (#30312); draft state in slot files (#30574); empty slot preference (#30567); SWA reuse fix (#30580); only save restorable slot states (#30498); busy slot pinning fix (#30295); special token escaping without std::regex (#30243); UI agentic turns default fix (#30582); text attachment preview overflow fix (#29898); `--slot-save-path` env var (#30272).
- **Converters**: Granite Switch Decision (#30676); Muse Spark Open (#30616); model endian conversion speedup (#30647); PPLX decider text-only checkpoints (#30575); Granite Switch block_count fix (#30621); Granite speech tensor regression (#30628); Mistral format for DeepseekV2 (#30669); LoRA conversion with --outtype auto fix (#30433); YaRN truncation config export (#30288); lightonocr native resolution default (#30600).
- **Jinja**: NaN/inf serialization (#30483); float repr matching Python's str() (#30362); loop body variable scoping (#30533); context copy constructor performance (#30562).
- **Other**: gguf-py Q1_0/Q2_0 de/quantization (#30630); gguf-py NFC detection (#30540); Unicode overlong UTF-8 rejection (#30485); Unicode NFC normalization (#30390); graph embedding reorder dropped (#30461); no-cache graph reallocation avoidance (#30439); skip logits buffer when graph produces none (#30255); layers split evenly when no device reports memory (#29677); foreign ranges not mapped into backend buffers (#30405); llama_prefetch split into merge and prefetch steps (#30532); graph subgraph recreation on arena reallocation (#30453); KQ bias padding for no-cache attention (#30446); k-pool selection in causal mask (#30480).

---

## 2026-10-23 — 148 commits since last digest

### New Features

- **Kolibri-1 (Aleph Alpha) 78B MoE** (#30673): A bilingual German/English model with 384 routed experts plus one shared expert. Interleaves four sliding-window attention layers (window=513) with one full attention layer, uses NeoX RoPE for SWA and NoPE for full layers, and routes via sigmoid-weighted logits with an expert bias. Includes QK-RMSNorm and post-attention/post-FFN normalization.
- **Flint model (FlintForCausalLM)** (#30928): New model architecture support with conversion, GGUF constants, and model graph.
- **SenseNova U1 understanding model** (#28919): Dense SenseNova U1 with temporal/spatial Q/K normalization, 4-axis RoPE, and a vision encoder with patch embedding, GELU, adjacent-pair 2D RoPE, spatial downsampling, and dense projection for dynamic-resolution images.
- **H2O-Lightning-4B decision model** (#30361): A Qwen3.5-4B-based decision/classifier model that outputs option probabilities via the `/v1/systemone` endpoint. Supports up to 255 labels with single-token option markers.
- **Granite Switch Decision 256 options** (#30693): Extended the Granite Switch decision models from 66 to 255 option markers by discovering single-token sequences at conversion time.
- **Nemotron-3(.5)-Embed** (#30877): Embedding model support for the Nemotron 3/3.5 embed family.
- **MiniCPM-OCR 1.0** (#30979): Multimodal OCR support for the MiniCPM-OCR model.
- **Qwen3 bidirectional attention + dense_2 output** (#30607): Qwen3 models can now use bidirectional (non-causal) attention and an optional `dense_2` output projection, supporting embedding and encoder model variants.
- **Fused QSA mask op (`ggml_top_k_mask`)** (#30640): A new ggml operation that generalizes the k-pool sparse attention mask construction into a single kernel. Replaces hand-built fill+set_rows+add chains for DSA, QSA, and DeepSeek V4 CSA attention, reducing kernel launches on models with sparse attention patterns.
- **Server: POST /tts endpoint** (#26603): Text-to-speech API endpoint for TTS models (e.g., pocket-tts, Qwen3-TTS), with streaming PCM output, speaker reference upload, and seed control.
- **Server: realtime transcription API** (#30636): WebSocket-based streaming audio transcription following the OpenAI Realtime API shape, with API key auth at handshake, proper slot management, and committed-item tracking (#30994).
- **Server: `--connect` for peer-to-peer access** (#28277): New `--connect` flag that tunnels the server for remote access outside the LAN, with a connect code shown in the UI and `/props`.
- **Server: typed content input for RERANK** (#29625): The `/rerank` endpoint now accepts multimodal (image/video/audio) inputs alongside text for models that support it.
- **Server: logprobs with speculative decoding** (#27196): Accepted draft tokens now report the target model's log-probabilities, fixing an omission where speculative decoding returned empty logprobs.
- **UI: Discover & Download Models from HF Hub** (#29584): A full model discovery and download interface in the server web UI — browsing curated catalogs, searching HuggingFace, downloading with automatic draft sidecar pairing, resumable downloads, progress tracking, and a detailed model info pane with readme and metadata.
- **MoE SLRU expert cache** (#30637): The GPU MoE expert cache (for experts kept in host memory) now uses a 50/50 Segmented LRU policy instead of plain LRU, improving hit rates for frequently reused experts.
- **MoE down-projection per-expert-token scaling** (#30861): Replaces global amax rescaling with per-expert-token factors computed via POOL_1D max reduction, improving precision for MoE models. Supports tensor parallelism.
- **Probabilistic sampling for DFlash2 drafts** (#30663): Extends the rejection-sampling speculative verification to DFlash2 draft models, matching the earlier probabilistic sampling added for simple and MTP drafts.
- **Dynamic ngram cache persistence** (#22055): The dynamic n-gram cache used for n-gram speculative decoding is now saved to disk on exit and reloaded on startup, so n-gram statistics accumulate across sessions.
- **CUDA: chunked CUDA graphs** (#30804): Amortizes CUDA graph launch overhead by chunking graph captures, improving throughput for multi-kernel sequences.
- **CUDA: grouped experts top-k fusion** (#29181): Fuses the grouped expert top-k routing selection into a single kernel, reducing dispatch overhead for models with grouped MoE.
- **SYCL: graph record and replay** (#28725): Adds SYCL graph recording and replay support, reducing kernel dispatch overhead on Intel GPUs.
- **SYCL: multi-column XMX refactored** (#29864): Major rework of Intel XMX (matrix engine) kernels for 2–80 activation columns, targeting speculative decoding verification and short prompt batches. Includes a fused gate/up kernel covering up to 16 columns for all six XMX quant types. +5.9% tg128 Q4_K_M on Arc B70.
- **Hexagon v85 support** (#30854): Updated to Snapdragon toolchain v0.8 with Hexagon v85 architecture support.
- **Hexagon: extensive op additions**: SGN (#30346), CEIL (#31006), Q1_0/Q2_0 quant and MUL_MAT (#30122, #30627), hadamard MUL_MAT and GET_ROWS (#30627), multi-stream flash attention (#30218), vectorized softplus (#30435), neon-vectorized repack/tiling (#30901), and major fusion refactoring with BINARY_NX, GELU+MUL, REPEAT+GET_ROWS, SSM_CONV+SILU fusions (#30843).
- **zdnn: flash attention** (#30512): Flash attention support for the IBM z/Architecture Data and Neural Network backend (s390x), with a scratch buffer pool.

### Bug Fixes

- **Metal moe_reduce fusion race** (#30795): When the graph allocator recycled input memory as the fused kernel's destination, a threadgroup-vs-threadgroup race produced rare non-deterministic wrong results. The fusion is now rejected when dst overlaps either input.
- **CUDA shared-memory WAR hazard in flash_attn_ext_vec** (#30573): A write-after-read race on KQ data in the flash attention vector kernel.
- **CUDA/HIP reduction in mmf for widths not divisible by 64** (#30836): Incorrect tile width handling in fused matrix-multiply reduction.
- **CUDA graphs after legacy memory pool flush** (#26771): Cached CUDA graphs held dangling pointers after a pool flush.
- **HIP bf16 WMMA operand type for gfx11/gfx12** (#30885): The WMMA builtin took `short` vectors, not `__bf16`, fixing compilation on RDNA3 and RDNA4.
- **SYCL CONV_2D wrong results for non-contiguous input** (#30363): The kernel assumed contiguous input layout, silently producing wrong results for permuted inputs.
- **SYCL flash attention crash for head dimension mismatch** (#30286): Crash when query head dimension didn't match the expected HSK.
- **SYCL prompt-processing regression after Q4_0/Q8_0 weight reorder** (#30374): Weight reordering broke prompt processing on certain configs.
- **SYCL get_rows on reordered quantized weights** (#30430): Incorrect row fetching from reordered quantized weights.
- **OpenCL rope build error with newer Clang** (#30893): Newer Clang diagnosed an incompatible pointer type error in the RoPE kernel.
- **Server: SWA checkpoint invalidation logic** (#30666): Incorrect sliding-window attention checkpoint validation caused unnecessary re-prefilling.
- **Server: usage.completion_tokens undercount with n > 1** (#29486): Token counts were undercounted when generating multiple completions.
- **Server: router client disconnect propagation** (#29707): Client disconnects weren't fully propagated to child processes, causing delayed cancellation.
- **Server: repeated mmproj memory margin on sleep/resume** (#28233): The multimodal projector memory margin was added again on each sleep/resume cycle.
- **ggml: time overflow in ggml_time_us** (#30969): Integer overflow in microsecond time computation; now uses double precision.
- **ggml-cpu: NEON fp32→fp16 conversion not selected** (#30505): The ARM NEON branch defined the fast conversion function but never selected it, silently falling back to software conversion.
- **model: qwen4exp layer inputs for DFlash drafters** (#30927): The hyper-connection-wide residual had the wrong shape for DFlash draft encoders, causing an abort on the first request.
- **mtmd: Gemma 4 FFN activation** (#30882): Incorrect FFN activation function for the Gemma 4 vision encoder.
- **mtmd: LFM2 tiles and layout** (#30261): Image tiling differed from the transformers reference — images were aspect-ratio-preserved instead of stretched to the grid, and rounding used std::round instead of Python's half-to-even rounding.
- **Vocab: Nemotron-3.5-Embed tokenization** (#30974): Fixed pre-tokenizer selection for Nemotron embedding models.
- **Vocab: hybrid DNA tokenizer** (#30825): Fixed tokenization for Carbon HybridDNA models — N-padded tail tokens, whitespace stripping inside `<dna>` tags, and special token handling for older Carbon checkpoints.
- **Jinja: namespace attributes shadowed by dict methods** (#30941): Namespace attribute access was blocked by dict method names.
- **GGUF-split: truncated tensor data** (#30497): The tool silently produced corrupted output when the input GGUF file was truncated; now validates tensor data bounds and rejects short reads.

### Capability Gaps

All previously identified breaking API changes remain unresolved in `src/bindings.lisp`:

- **`llama_sampler_init_penalties`** still uses the old 4-argument signature (upstream now requires `n_vocab` as the first argument).
- **`llama_sampler_init_dry`** still passes `n_ctx_train` (upstream removed it).
- **`llama_model_params` struct** still has `use_mmap`/`use_direct_io`/`use_mlock` bools (upstream replaced them with `load_mode` enum, then added `lazy_mode` enum — two fields behind).
- **`llama_context_params` struct** is missing `n_outputs_max_per_seq` and `moe_cache_size`.
- **`llama_model_quantize_params` struct** is missing the `max_buf_size` field.
- **`llama_version()`**, **`llama_ftype_name()`**, **`llama_model_ftype()`**, **`llama_load_mode_name()`/`llama_load_mode_from_str()`**, **`llama_model_n_layer_nextn()`**, **`llama_vocab_get_suppress_tokens()`**, **`llama_sampler_copy()`** — all still unbound.
- **`llama_load_mode`**, **`llama_lazy_mode`** enums and **`LLAMA_FTYPE_MOSTLY_Q2_0`** — still not defined.
- **`llama_adapter_lora_init_from_file_ptr()`**, **`llama_batch_ext` API**, **`llama_prec_policy` type**, **`llama_get_causal_attn()`** — all still unbound (additive, not breaking).
- **`LLAMA_VOCAB_TYPE_PLAMO3`** (= 8) and **`LLAMA_VOCAB_TYPE_TEST`** (= 7) — missing from enum.
- **`llama_perf_context_data` struct** missing `n_reallocs_same`/`n_reallocs_diff` fields (additive, not breaking).

No new `include/llama.h` API changes were introduced in this batch of 148 commits. The diff against `llama.h` is empty.

### Other / Internal

- **Build**: LibreSSL updated to 4.4.0 (#31049); cpp-httplib updated to 0.62.0 (#30785); BoringSSL updated to 0.20261020.0 (#30889).
- **CI**: Behavior check workflow added (#31036); WASI CI and docs (#30754); big-endian conversion tests (#30705); ABI reports as GitHub artifacts (#30619); Snapdragon device matrix updated (#30620); superfluous WebGPU jobs removed (#30868); type/lint-check for skills re-enabled (#30713); API check `--strict` mode fixed (#30623).
- **CUDA**: DP4A MMQ tile height assertion (#30837); chunked CUDA graphs (#30804); fused qwen4exp SCALE→SIGMOID→SCALE→hc_post (#30602); grouped experts top-k fusion (#29181); faster MMVQ for low-bit types (#30517); MMQ Stream-K block capping (#30553); CUDA graphs cleared after legacy pool flush (#26771); ssm_conv kernel size 7 (#30873); fattn OOB check optimization (#30572).
- **Metal**: Optimized argmax and pool_1d with two-pass reduction (#30862); moe_reduce fusion race fix (#30795); missing MoE kernel variant for 9 experts (#30699); memory leaks and cleanup in GPU capture (#30890); fusion baseline updated for Beam (#30764).
- **Vulkan**: `std::aligned_alloc` replaced with `posix_memalign` for Termux (#30828).
- **SYCL**: Graph record and replay (#28725); multi-column XMX refactored with fused gate/up kernel (#29864); ESIMD on FFN path restored (#30239); CONV_2D non-contiguous fix (#30363); FA crash fix for head dim mismatch (#30286); Q4_0/Q8_0 weight reorder regression (#30374); get_rows on reordered weights fix (#30430); IQ3 crash fix (#30604); q8 fast dequant (#30775); memset ordering fix (#30812); fp16/fp32 dequant switch merge (#30740); MKL fattn explicit dependencies (#30684); compiler warnings cleanup (#30271); duplicate mmq launch bodies collapsed (#30739).
- **Hexagon**: v85 support with toolchain v0.8 (#30854); extensive fusion refactoring with BINARY_NX, GELU+MUL, REPEAT+GET_ROWS, SSM_CONV+SILU fusions (#30843); Q1_0 and Q2_0 support (#30122); hadamard MUL_MAT and GET_ROWS (#30627); SGN (#30346) and CEIL (#31006) ops; flash attention improvements for longer context and SWA (#30731); multi-stream FA (#30218); neon-vectorized repack (#30901); vectorized softplus (#30435); VTCM size query fix (#30655).
- **OpenCL (Adreno)**: Depthwise conv2d (#30900); IM2COL_3D (#30895); F32-to-I32 ARGMAX (#30897); cooperative-k dp4a GEMM for q4_0/q4_k/q6_k (#30741); small batch GEMM variants (#30850); dp4a GEMM with vector activation loads (#30753); i32 GET_ROWS, i32/f32 CPY (#30756); MxFP4 MoE bin kernel for X1 (#30691); rope Clang fix (#30893).
- **zdnn (s390x)**: Flash attention with scratch buffer pool (#30512).
- **CPU**: NEON fp32→fp16 conversion selected (#30505); vectorized silu and expf (#30791); gelu_quick without fp16 table (#30737); non-contiguous SUM support on CPU/CUDA/Vulkan/WebGPU (#28851).
- **KleidiAI**: Q8_0 SVE dotprod GEMV and SVE i8mm GEMM kernels for ARM (#30808).
- **WebGPU**: Q2_0 support (#30914).
- **HIP/ROCm**: bf16 WMMA operand type fix (#30885); `__builtin_amdgcn_perm` for q1_0 unpacking (#29927).
- **Server**: TTS endpoint (#26603); realtime transcription API (#30636); `--connect` for p2p access (#28277); typed content for RERANK (#29625); forwarding sampling params on /v1/messages (#30856); id_slot on /v1/messages (#28554); logprobs with speculative decoding (#27196); realtime committed audio draining (#30994); Responses API output_index fix (#30863); router disconnect propagation (#29707); SWA checkpoint invalidation fix (#30666); completion_tokens undercount fix (#29486); mmproj memory margin fix (#28233); rerank placeholder substitution (#30864).
- **Server UI**: Discover & Download Models from HF Hub (#29584) — full model browsing, search, download with sidecar pairing, resumable downloads; "Show tool call in progress" setting (#30681); markdown table/list mobile fixes (#30687); attachment preview overflow fix (#30806); search input native clear button hidden (#30719); draft sidecar badge deduplication (#30919).
- **Converters**: SenseNova U1 (#28919); Kolibri-1 (#30673); Flint (#30928); H2O-Lightning-4B (#30361); Granite Switch Decision 256 options (#30693); Nemotron non-standard GQA/BPE/domyn-small (#23343); Nemotron-3(.5)-Embed (#30877); Qwen3 bidirectional/dense_2 (#30607); hybrid DNA tokenizer fixes (#30825); LFM2 tiling params from GGUF (#30840).
- **Vocab**: Clean_spaces GGUF key (#30940); Tekken pre-tokenizer for pixtral (#30960); `\p{M}` lookaheads in Tekken/GPT-4o regexes (#30845); vocabulary loading optimization (#30679); metaspace prepend_scheme (#23343).
- **Jinja**: `unique` filter (#30819); hexadecimal string escapes (#30929); namespace shadowing fix (#30941).
- **Models**: qwen4exp QSA selection without kq_mask (#30965); qwen4exp DFlash layer input fix (#30927); qwen reshape output to 2d (#30823); glm5 input optimization (#30932); LFM2 shortconv/FFN moved to shared base (#30874); Kolibri-1 router precision cleanup (#30865); prism.hadamard folded LoRA weights (#30910); MoE down-projection per-expert-token scaling (#30861).
- **Other**: Concurrent downloads across processes (#29312); dynamic ngram cache persistence (#22055); MoE SLRU cache (#30637); d2t placed by set_rows use (#30912); ggml_time_us overflow fix (#30969); `ggml_top_k_mask` fused op (#30640); slice-model skill (#30677); `.pi/gg` system prompt addendum (#30762); test improvements for MoE router selection (#30818) and per-tensor filler table (#30674).

---

## 2026-10-30 — 168 commits since last digest

### New Features

- **OCP FP8 E4M3 quantization** (#27512): Full support for the Open Compute Project's 8-bit floating-point E4M3 format as a new quantization type (`LLAMA_FTYPE_MOSTLY_F8_E4M3 = 42`). Includes a fast CPU kernel, converter support for FP8-compressed checkpoints (including mixed compressed-tensor layouts), strided copy support, and dedicated encoder/decoder tests. Models already stored in FP8 precision on Hugging Face can now be converted directly without dequantizing first.
- **LiquidAI LFM3 model family** (#31252, #31257, #31275, #31283): A wave of LiquidAI models — LFM3-1.7B (text), LFM3-VL-2B (vision-language), LFM3-Audio-2B (speech), LFM3-Omni-2B (multimodal), d1-2B, and d1-omni-2B. LFM3 is a hybrid recurrent+attention architecture with sliding window attention, recurrent state rollback for speculative decoding, and vision/audio/video input support. The audio models include a codec decoder and TTS voice selection.
- **Limite 1B - Violetto** (#29433): New small-model architecture with full conversion, GGUF constants, and model graph support.
- **MiniCPM-OCR-Jev** (#30980): New OCR-capable multimodal model.
- **Soprano TTS** (#28607): Text-to-speech model support in the multimodal pipeline.
- **DeepSeek V4.1 flash** (#31086): Flash variant of the DeepSeek V4.1 architecture.
- **Mistral "Le Chonk"** (#31376): Extends DSA (dynamic sparse attention) and DSpark speculative decoding to a new Mistral model variant.
- **glm5-next QSA without kq_mask** (#31009): GLM 5 Next now uses QSA (query-side sparse attention) with a direct sparse index instead of reading from the dense attention mask, improving efficiency.
- **Server: realtime conversation and transcription** (#31269, #31287): The `/v1/realtime` WebSocket endpoint now supports full voice conversation (bidirectional audio streaming) and speech transcription, including tool calls during realtime sessions.
- **Server: reasoning effort levels** (#31271): The server now probes the chat template for supported reasoning effort levels (minimal through max) and exposes them in `/props`, letting clients offer a reasoning intensity selector.
- **Server: router device memory margin** (#21231): New parameter for the multi-model router that reserves GPU memory headroom before dynamic model unloading.
- **Deferred tools and tool_reference content parts** (#31256): The chat protocol now supports deferred tool definitions (tools declared but loaded later) and `tool_reference` content parts that reference tool outputs inline.
- **ggml: batched tensor copy API** (#30881): New backend API for copying multiple tensors between devices in a single call, reducing per-tensor dispatch overhead. Includes CUDA support and grouped operations by buffer type.
- **ggml: MUL_MAT_ID -1 index skip** (#26631): Expert-routing matrix multiplies can now use -1 as an expert index to skip the computation entirely, eliminating wasted work when an expert slot is empty.
- **Metal: TOP_K_MASK op** (#31230): New fused top-k-with-mask operation on Metal, used by models with block-level sparse attention routing.
- **SYCL: DPAS flash attention for quantized KV cache** (#31125): Flash attention now runs directly on q4_0 and q8_0 KV cache data on Intel XMX hardware, using s8×s4 and s8×s8 DPAS (dot-product accumulate systolic) instructions. On an Intel B580 with Llama 3.1 8B at 16K context, decode speed improved from 31.3 to 54.2 t/s — a 73% improvement.
- **SYCL: vectorized reordered-layout dequantization** (#30976): All reordered-layout quant types (Q4_0, Q2_K through Q6_K, IQ3, MXFP4) now use vector stores instead of scalar stores during dequantization. Measured improvements range from +6% (Q4_0) to +57% (MXFP4 MoE) on Intel Arc Pro B70.
- **SYCL: work-group argmax for short TOP_K rows** (#31110): A new kernel for rows with ncols ≤ max work-group size runs the entire top-k selection in work-group registers. Up to 18.5x faster than the previous path for short rows on Arc Pro B70.
- **CUDA: MoE gate/up + GLU fusion in MMQ** (#31188, #29948): The MoE feed-forward gate and up projections are now fused with the GLU activation into a single MMQ (matrix-multiply-quantized) kernel, including a variant with interleaved gate/up rows that eliminates a separate gather.
- **CUDA: qwen MRoPE + set-rows fusion** (#31025): Fuses the Qwen multi-resolution rotary position embedding with the subsequent set-rows operation into a single kernel.
- **CUDA: top-k MoE fusion for 384 experts** (#31288): Extends the fused MoE top-k routing kernel to handle 384 experts, needed by large MoE models.
- **OpenCL: extensive low-bit quant support** (#31341, #31267, #31340, #30999, #31172, #30412, #31026): Adds initial support for iq1_s, iq1_m, iq2_s, iq2_xs, iq2_xxs, q2_0, q2_k, and q3_k quantization types on OpenCL/Adreno, plus tiled q4_K GEMM and top-k/lightning indexer operations. Each type includes AOS mat-vec, SOA mat-vec/tiled-mm, noshuffle GEMM/GEMV for Adreno, and dp4a paths.
- **HIP/CUDA: sparse attention on CDNA** (#31259): Sparse attention (used by DeepSeek V4, GLM, etc.) is now enabled on AMD CDNA architectures (MI200/MI300 series).
- **HIP: RDNA4_M family** (#31373): Adds GPU family definitions for gfx1170/gfx1171 (RDNA 4 Mobile) with 128-bit WMMA support, distinct from desktop RDNA4.
- **Hexagon: conv2d, UPSCALE, IM2COL** (#30995, #31331, #31050, #31055): Qualcomm Hexagon DSP gains conv2d (including depthwise), UPSCALE with optimized nearest/bilinear paths, block-based HVX-parallel IM2COL, and KV-head team splitting for multicore HMX flash attention.
- **CPU: ARM SVE kernels** (#30585, #27472, #28141): New SVE 256-bit implementations for q8_0 GEMV (4×8), q6_K GEMM (8×8), and MXFP4 GEMV, improving performance on ARM servers with SVE support.
- **llama.cpp version 0.8.0** (#31309): Version bump; ggml bumped to 0.28.0.

### Bug Fixes

- **Memory rollback bounds enforced** (#31368): The recurrent memory and DSV4 cache now track how far back the last micro-batch's snapshots actually cover, and refuse rollbacks beyond that point. Previously, speculative decoding could roll back into snapshots that were never written, corrupting state.
- **KV-cache rotation constants kept on GPU** (#31073): The rotation constants used during KV cache context shifts were being transferred from host memory each time. They now stay resident on the GPU, eliminating host-device round trips during context shifts.
- **gemma3n/gemma4 doubled embedding memory** (#31394): The tied output tensor was created before the token embedding, so on CPU-only loads where both share a buffer, the embedding table was held twice. For Gemma 4 E2B-it Q4_K_M, this wasted ~216 MiB.
- **MiniMax-M3 quantized inference broken** (#31097): Quantization scales were not forwarded to the compute graph, producing wrong results for all quantized MiniMax-M3 models.
- **Grammar recursion stack overflow** (#31153, #29755): Grammar evaluation had no recursion depth limit, allowing crafted or deeply nested grammars to overflow the stack. A configurable depth limit is now enforced, and JSON nesting beyond 128 levels is rejected before walking (#30242).
- **DRY sampler CPU/memory exhaustion** (#31035): The DRY (Don't Repeat Yourself) sampler could enter a pathological loop consuming all CPU time and memory with certain sequence breaker configurations.
- **Vulkan coopmat1 int8 out-of-bounds prefetch** (#30283): The A-matrix prefetch in the cooperative-matrix int8 matmul was not clamped to the end of the K dimension, reading past valid data.
- **OpenCL KV-cache state restore dropped** (#30471): Writing KV-cache views via `set_tensor` did not propagate to the underlying storage, so a saved-and-restored KV cache silently lost its contents on OpenCL backends.
- **SYCL flash attention failures** (#30761): Several flash attention configurations crashed or produced wrong results on SYCL backends.
- **Metal unary kernels on older toolchains** (#31360): A recent change to launch unary/binary ops with full threadgroups used syntax that older Metal compilers rejected.
- **Metal large matrix output overflow** (#30072): Integer overflow in output offset calculation for very large matrix multiplications.
- **Server: speculative checkpoint for long drafts** (#31350): When speculative drafts exceeded the recurrent state sequence length, the checkpoint was not restored, causing the drafter to diverge.
- **Control vector OOB write** (#31336): A control vector with a layer index exceeding the model's layer count caused an out-of-bounds write via integer overflow. Layer indices are now bounds-checked. The same commit fixes M-RoPE position buffer overruns for non-aligned merge tile grids.
- **gguf-py np_roundf sign loss** (#31310): The Python GGUF round-to-nearest function dropped the sign of negative zero, causing bit-level differences in quantized weights.
- **4D tensor quantization** (#30820): Quantizing 4-dimensional tensors used the wrong row count calculation, and expert detection relied on fragile naming patterns.
- **Chat: qwen3-coder reasoning leak** (#30557): Reasoning content and regular content were not stopped before template separator tokens, causing template markup to leak into model output.
- **Jinja select/selectattr** (#31059): The `select` and `selectattr` Jinja filters did not handle their arguments correctly, causing template evaluation errors.
- **mtmd: LFM2 resize mismatch** (#30943): Image resizing for the LFM2 vision encoder did not match the torchvision reference implementation.
- **DSV4 batch splitting** (#31300): Removed a simple batch splitting path for DeepSeek V4 that computed incorrect compressor padding, causing graph reuse failures with odd-sized batches.
- **ggml-openvino SCALE view overrun** (#31334): A strided view input to the SCALE operation was not sliced, so the entire source tensor was scaled and the result overran the output buffer.
- **GGUF merge truncation** (#31044): The gguf-split merge tool silently produced corrupted output when tensor data was truncated; it now validates data bounds.
- **RPC safety fixes** (#31204, #30399): `recv_msg` now catches `std::length_error` from oversized messages, and `rdma_recv` bounds-checks the received length.

### Capability Gaps

All previously identified breaking API changes remain unresolved in `src/bindings.lisp`:

- **`llama_sampler_init_penalties`** still uses the old 4-argument signature (upstream now requires `n_vocab` as the first argument).
- **`llama_sampler_init_dry`** still passes `n_ctx_train` (upstream removed it).
- **`llama_model_params` struct** still has `use_mmap`/`use_direct_io`/`use_mlock` bools (upstream replaced them with `load_mode` enum, then added `lazy_mode` enum — two fields behind).
- **`llama_context_params` struct** is missing `n_outputs_max_per_seq` and `moe_cache_size`.
- **`llama_model_quantize_params` struct** is missing the `max_buf_size` field.
- **`llama_version()`**, **`llama_ftype_name()`**, **`llama_model_ftype()`**, **`llama_load_mode_name()`/`llama_load_mode_from_str()`**, **`llama_model_n_layer_nextn()`**, **`llama_vocab_get_suppress_tokens()`**, **`llama_sampler_copy()`** — all still unbound.
- **`llama_load_mode`**, **`llama_lazy_mode`** enums and **`LLAMA_FTYPE_MOSTLY_Q2_0`** — still not defined.
- **`llama_adapter_lora_init_from_file_ptr()`**, **`llama_batch_ext` API**, **`llama_prec_policy` type**, **`llama_get_causal_attn()`** — all still unbound (additive, not breaking).
- **`LLAMA_VOCAB_TYPE_PLAMO3`** (= 8) and **`LLAMA_VOCAB_TYPE_TEST`** (= 7) — missing from enum.
- **`llama_perf_context_data` struct** missing `n_reallocs_same`/`n_reallocs_diff` fields (additive, not breaking).

New gaps introduced in this batch:

- **New enum value `LLAMA_FTYPE_MOSTLY_F8_E4M3`** (= 42): The OCP FP8 E4M3 quantization type. Not in the bindings' ftype enum definition. Models quantized to this type cannot be identified by the Lisp bindings.
- **New define `LLAMA_DRY_MAX_SEQ_BREAKERS`** (= 64): Caps the number of distinct DRY sequence breakers accepted by `llama_sampler_init_dry`. Not exposed in bindings. The Lisp side has no way to query or respect this limit when passing sequence breakers.

### Other / Internal

- **Build**: llama.cpp version 0.7.0 → 0.8.0; ggml 0.27.0 → 0.28.0; cpp-httplib updated to 0.64.0 (#31400); Windows app manifest embedded in all executables via CMake (#31329); Windows `fs_path_to_utf8()` and argv reconstruction removed (now handled by the manifest); WASI spawn support gated (#30751); CMake WASI support.
- **CI**: Most Apple CI jobs extracted into daily workflow (#31408); s390x switched to Ubuntu 26.04 runners (#31317); Windows behavior check added (#31191); ccache-clear added to Windows behavior check (#31413); RISC-V timeout fix (#31265); CPU job assignments updated (#31136); server startup timeout bumped (#31174); macOS-latest-x64 job dropped (#31175); Snapdragon QDC API v2 (#31240).
- **CUDA**: MoE gate/up + GLU fusion in MMQ (#31188, #29948); top-k MoE fusion for 384 experts (#31288); qwen MRoPE + set-rows fusion (#31025); HIP/CUDA sparse attention on CDNA (#31259); pragma unroll removed from runtime-length conv2d loops (#31255); std::string replaces VLA for archName (#30463).
- **Metal**: Faster MXFP4 mat-vec with fp16 bit trick instead of LUT (#31075); full-threadgroup launch for contiguous unary/binary ops and GLU rows (#31075); TOP_K_MASK op (#31230); unary kernel compile fix for older toolchains (#31360); large matrix output offset overflow fix (#30072); mul_mm_id amax rescaling removed (#30924).
- **Vulkan**: RMS_NORM optimization using subgroup reductions (#29882); larger conv3d tile for coopmat2 (#29920); src1 precision support (#30656); coopmat1 int8 A-prefetch clamp (#30283); one warp tile per subgroup in small matmul tiles (#30106); MUL_MAT CI llvmpipe broadcast fix (#31239).
- **SYCL**: DPAS flash attention for quantized KV cache (#31125); vectorized reordered-layout dequant stores for all types (#30976); work-group argmax for short TOP_K rows (#31110); templated plain MMVQ launch triples (#31013); templated per-quant concat impls (#31008); set_tensor_2d for faster tensor-split loading (#30358); bound reorder temp memory to 32 MiB (#31062); flash attention failure fixes (#30761).
- **OpenCL (Adreno)**: Initial iq1_s/iq1_m (#31341), iq2_s/iq2_xs/iq2_xxs (#31267), q2_0 (#31340), q2_k (#30999), q3_k (#31172) support; tiled q4_k GEMM (#30412); topk and lightning indexer (#31026); KV-cache view write fix (#30471); mul_mat_id -1 index refinement (#31170).
- **HIP/ROCm**: RDNA4_M family for gfx1170/gfx1171 (#31373); byte permute fallback (#30915).
- **Hexagon**: conv2d and conv2d_dw with DMA pipelines (#30995); UPSCALE op with nearest/bilinear (#31331); block-based HVX IM2COL (#31050); KV-head team split for multicore HMX flash attention (#31055); DDR bandwidth optimization for transposed CONCAT (#31277); generic dims collapse for unary/binary/matmul (#31071); VTCM size define (#31221).
- **CPU**: SVE 256-bit gemv_q8_0_4x8 (#30585), gemm_q6_K_8x8 (#27472), and mxfp4 gemv (#28141) kernels; concat rewritten as one-row kernel for all types (#31179); SpaceMiT A100 core default threads (#30284); IQ4 quant creation speedup with pre-computed halfway points (#31201).
- **OpenVINO**: Slice view inputs of SCALE (#31334).
- **Server**: Realtime conversation and transcription on /v1/realtime (#31269); tool calls in realtime (#31287); reasoning effort levels from chat template (#31271); router device memory margin (#21231); spec checkpoint restore for long drafts (#31350); `--model` or `-hf` now required (#31242); entrypoint refactored (#31113).
- **Server UI**: Search dialog with Cmd+K spotlight (#31173); sidebar hover-reveal and resize improvements (#31307, #31119); reasoning menu built from template effort levels (#31273); OGG-to-WAV audio conversion (#31237); conversation compaction (#27401); model details drawer (#31176); MCP group checkboxes in tool settings (#31303); persistent storage requested on startup (#31299); system message draft fix (#31214); submit button visibility fix (#31324); chat scroll-to-bottom and stream-follow improvements (#31311); settings button visibility (#31248).
- **Converters**: Qwen tensor merge on convert (#31028); LFM3 family (#31252, #31257, #31275); LiquidAI d1 (#31275); Limite (#29433); MiniCPM-OCR-Jev (#30980); Soprano TTS (#28607); LFM3-Audio codec decoder quantization (#31386).
- **Models**: DSV4.1 flash (#31086); Mistral "Le Chonk" DSA/DSpark (#31376); glm5-next QSA without kq_mask (#31009); MiniMax-M3 quant scale forwarding (#31097); DSV4 simple batch splitting removed (#31300); moe amax rescaling denied for -sm tensor (#31081).
- **Other**: Batched tensor copy API (#30881); MUL_MAT_ID -1 index skip (#26631); grammar recursion depth limits (#31153, #29755, #30242); DRY sampler CPU exhaustion fix (#31035); deferred tools and tool_reference content parts (#31256); reasoning budget forcing on prompt end tag (#31374); chat qwen3-coder separator fix (#30557); jinja select/selectattr fix (#31059); gguf-py np_roundf sign fix (#31310); 4D tensor quantization fix (#30820); GGUF merge truncation check (#31044); RPC recv_msg length_error catch (#31204); RPC rdma_recv bounds check (#30399); mtmd LFM2 resize fix (#30943); model pin resolution on real HF repo layouts (#30548); test speed improvements (#31145); CODEOWNERS refresh (#31316).
---

## 2026-11-06 — 162 commits since last digest

### New Features

- **Version 0.9.0** (#31646): llama.cpp bumped to version 0.9.0; ggml bumped to 0.29.0.
- **Ripple model** (#31692): New architecture support for Ripple (ricursiveai), a recurrent model family.
- **Xing4_0 model** (#31589): New architecture for the xing4_0 model.
- **Metis-1.6 model** (#31134): Support for Metis-1.6 models, a new LLM architecture.
- **Clover model** (#31306): New architecture support for Clover.
- **GLM-5.3 next sm tensor** (#30499): Extended support for GLM-5.3 models with next-sm speculative decoding tensors.
- **Drama-3 TTS** (#31613): Text-to-speech support for the Drama-3 model family.
- **Chatterbox TTS + CFG** (#30993, #31698): Full Chatterbox TTS model support, including classifier-free guidance as GGUF metadata.
- **Pocket TTS voices without cloning** (#31429): Pocket TTS can now use preset voices without requiring voice cloning.
- **Nemotron 3.5 Transcribe** (#31471): Speech-to-text transcription support for Nemotron 3.5.
- **NCCL multi-node tensor parallelism** (#28967): Enables distributing inference across multiple machines using NCCL, a significant scaling capability.
- **MoE expert cache (LRFU/ClassLRU)** (#31233): Hybrid expert caching strategy combining least-recently/frequently-used eviction with class-aware LRU, reducing memory pressure for large MoE models.
- **MTP hidden state save/restore** (#30141): Multi-token prediction speculative decoding can now persist its hidden state across sessions.
- **Flash attention ext_rows for multi-seq** (#29510): More efficient unified KV handling when multiple sequences share a context, improving batched inference throughput.
- **Reference-counted server checkpoints** (#30137): The server now uses reference-counted checkpoints instead of deep-copying state, reducing memory usage during speculative decoding.
- **YaRN truncate=false** (#30206): The YaRN RoPE scaling extension can now be used without truncating context, allowing smoother long-context extrapolation.
- **Jinja map('filter')** (#24033): The template engine now supports `map('filter')`, improving chat template expressiveness.
- **NVFP4 LFM3 GGUFs** (#31608): LFM3 models can now be quantized to NVIDIA's FP4 format.
- **LFM3 tensor split** (#31431): LFM3 models can now be split across multiple GPUs.

### Bug Fixes

- **CLI crash on invalid UTF-8** (#31563): The CLI no longer crashes when fed prompts or files containing malformed UTF-8 sequences.
- **KV shifting correctness** (#31683): Fixed incorrect KV cache shifting that could produce garbled output after context rotation; also added per-model build_rope and tests.
- **On-device state copy for quantized KV** (#30541): State save/restore was copying wrong sizes when the KV cache used quantized types, potentially corrupting saved sessions.
- **BF16 computation fix** (#31609): Corrected a bf16 numerical issue affecting models using bfloat16 weights.
- **KV-cache 0-row sequences** (#31570): The KV cache no longer returns 0 rows for sequences without cells, which could cause division-by-zero in attention.
- **Shared-KV attention rotation** (#31406): Fixed incorrect rotation of attention tensors in layers that share KV heads across groups.
- **imatrix --nextn crash** (#31522): Fixed a segfault when running importance matrix generation with the --nextn flag.
- **InternVL CLS token order** (#30886): Corrected the CLS token ordering for InternVL vision models, which could degrade image understanding quality.
- **Gemma 4 image resize** (#30922): Gemma 4 images are now resized without letterbox padding, matching the model's expected input format.
- **ggml_roll signed overflow** (#30375): Avoided undefined behavior from signed integer overflow in the roll bounds check.
- **Q8_1 correction sum** (#31247): Potential fix for an accumulation error in Q8_1 dequantization on CUDA.
- **MoE NaN sanitization** (#31005): Post-bias NaN values in MoE expert selection on CUDA are now sanitized, preventing silent corruption in mixture-of-experts routing.
- **NVFP4 scale lookup OOB** (#31079): Fixed an out-of-bounds read in the Vulkan NVFP4 UE4M3 scale lookup table.
- **Maxwell CUDA build** (#31787): Fixed a build failure on older NVIDIA Maxwell GPUs.
- **Metal copy kernel non-contiguous** (#31581): Fixed a Metal kernel for copying to non-contiguous destination tensors in dimension 0.
- **Qwen3-coder think block stripping** (#31380): The think block is now correctly stripped from Qwen3-coder output when reasoning_format is set to none.
- **HF tag matching in quant names** (#31620): Fixed `-hf` model resolution when the quant tag appeared as a substring of a longer name (e.g. Q4_K matching Q4_K_S).
- **ggml view bounds** (#31584): Views are now bounded by the bytes their strides actually reach, catching out-of-bounds accesses earlier.
- **Server session update validation** (#31714): The server now rejects non-object payloads in session update requests, preventing crashes from malformed input.
- **SYCL CPY rounding** (#31120): Fixed incorrect rounding in f32-to-quantized copy operations on SYCL, which could introduce quantization errors.
- **CUDA graph eviction** (#30662): Prevented premature eviction of CUDA graphs that were about to be reused, avoiding unnecessary recompilation.
- **DSV4.1 partial offload tests** (#31292): Fixed context tests failing when DeepSeek V4.1 was only partially offloaded to GPU.

### Capability Gaps

No new public API functions were added to `include/llama.h`, `include/ggml.h`, or `include/ggml-backend.h` in this range. All changes were to internal implementation, backends, models, and tooling. **No new binding gaps introduced.**

### Other / Internal

- **Backend — Hexagon**: Conv_2d optimizations and conv_3d support (#31814); lightning indexer (#31289); TOP_K_MASK op (#31552); faster TOP_K for backend sampler (#31279); tiled HVX permute (#31446); DSV4_HC_PRE/POST ops (#30953); set_tensor_n and repacking robustness (#31744); DMA stride fix (#31442).
- **Backend — Vulkan**: ReBAR detection to avoid BAR allocations when unavailable (#31658); FWHT kernels for block widths above 512 (#29772); RDNA3/4 large-tile split-K optimization (#30280); tensor-parallel allreduce (#25051); small-n split-K tuning for RDNA3/4 (#30146); redundant scan avoidance (#31266); large coopmat matmul re-enabled on AMD proprietary driver 26.10.1+ (#31587); test-fusion interface (#30769); combined K+V f16 scratch size check in FA dequant (#30487); maxStorageBufferRange pre-check skip (#31114).
- **Backend — OpenCL**: q6_k multi-column tiled GEMV (#31758); q5_k GEMV for Adreno X2 (#31694); initial iq4_xs (#31339) and iq3 (#31338) support; q2_0 GEMV improvement (#31577); f16/i32/i16/bf16 repeat (#31782); non-contiguous sigmoid (#31687); DSV4_HC_PRE/POST (#31623); topk_mask (#31441); FWHT (#31434); FA decode performance improvement (#31633).
- **Backend — Metal**: Fused DeepSeek-V4/V4.1 and GLM MoE routing (#31615); mul_mm for 32 ≤ K < 64 (#30982); fusable node groups kept inside one command buffer (#31688).
- **Backend — CUDA/HIP**: MFMA lightning indexer for CDNA2/gfx90a (#29050); linearized MoE data layout for MMQ/MMF (#31047); fused NVFP4 gate/up matmuls and GLU in MMQ (#31296); gathered batched tensor reads into mapped host memory (#31391); highest compiled arch used in get_mmvq_mmid_max_batch (#31679).
- **Backend — WebGPU**: Batched tensor API (get_tensor_n/set_tensor_n) (#31473); MEAN support (#31591); ARANGE support (#31455); scratch alloc size monotonicity fix (#31422); maxBufferSize from get_max_size (#31348).
- **Backend — SYCL**: Fast comm_exchange on Intel Arc Pro B70s (#30956); dmmv code cleanup (#31325); PkgConfig for LevelZero (#31076).
- **Backend — z/Architecture (zdnn)**: Shared host buffers (#31481); fattn test fix (#31583).
- **Backend — CPU**: vm_allocate instead of posix_memalign on all Apple platforms (#31437); RVV code gated on target extension (#31607); clang-cl AVX512 BF16 build fix (#31276).
- **Conversion**: Resolved quantized_layers from source tensor names (#31611); original tensor names in _flush_nvfp4_experts (#31427); GGUF split merge shard mismatch rejection (#31579).
- **Server**: Simplified Windows MCP command resolution (#31728); realtime error events instead of crashes (#31632); /v1/responses extra_params fix (#30959); shared decision prefixes capped at first output (#30710); context setters simplified (#29730).
- **Server UI**: Right-click context menus for chats, tabs, messages and models (#31545); PDF attachment thumbnails (#31468); disabled server-refused model deletion (#31305); alert dialog styling alignment (#31312); queued steering message isolation (#31304); interrupted tool call state display (#31314); model pre-selection and reload fixes (#31326); sidebar click interception fix (#31712); Playwright demo video harness (#31318).
- **GGUF-py**: External chat templates now take precedence over tokenizer_config (#31717); merge pair validation covers all pairs (#31631).
- **Build/CI**: CUDA 13.5 for release builds (#31788); cmake RC file generation without .rc.in (#31718); explicit thread linkage (#31414); Python 3.14 wheel adjustments (#31534); numpy dependency fix (#31508); CI self-hosted CPU jobs on HF or GitHub (#31439); build-cmake-pkg ccache fix (#31705); unused model generation removed (#31412); HIP VGPR spill ignore list update (#31550); Gemma 4 enabled in test-llama-archs (#31401); isnan/signbit std:: qualification (#31791); hardware_concurrency override in CI (#31797).
- **Vendor updates**: BoringSSL to 0.20261105.0 (#31757); cpp-httplib to 0.65.0 (#31731); miniaudio to 0.11.26 (#31459).
- **Other**: HF token restricted to huggingface.co hosts (#31730); common_get_path_from_env() deleted (#31444); u8path() dropped in favor of generic_string() (#31681, #31682); RPC code aligned with common.cpp (#31684); sidecar underscore disallowed (#31639); Qwen4exp conv state tail optimization (#31443); LFM3 reshape for 2D mm (#30831); NVFP4 scales in Qwen2 build_ffn (#31657); Gemma4 assistant ctx_other/flash attention fix (#31635); delta_net_base conv state refactor (#30878); DFlash hidden feature device copies (#31506); constraint type after GPT-OSS final channel (#31556); models recursive fix (#31749); graph MTP conv snapshots in one set_rows (#31660); NextN layer skip accounting (#31569); docs fixes (#31530, #31463, #31249, #31487, #31546).

---

## 2026-11-20 — 420 commits since last digest

### New Features

- **llama.cpp 1.0.0** (#32190): Major version bump. The ggml tensor library also reached 1.0.0. Signals API stability commitment from upstream.
- **Batch API migration to `llama_batch_ext`** (#32306, #32356): The old `llama_batch` struct and `llama_decode`/`llama_encode` functions are now deprecated. The new `llama_batch_ext` API and `llama_process()` function replace them, supporting richer per-token metadata and extended embedding operations.
- **API pruning** (#30565, #29801): Dozens of long-deprecated compatibility shims were removed from the public headers, including `llama_new_context_with_model`, `llama_load_model_from_file`, `llama_free_model`, `llama_token_bos`, `llama_token_is_eog`, `llama_set_warmup`, `llama_sampler_init_grammar_lazy`, and many `llama_token_*` wrappers. The modern replacements (e.g. `llama_init_from_model`, `llama_vocab_bos`) are now the only path.
- **DFlash/NextN speculative decoding overhaul** (#32016): The DFlash speculative decoding system was refactored with a new public API surface including `llama_dflash_variant` enum, model query functions (`llama_model_dflash_variant`, `llama_model_dflash_selector_top_k`, `llama_model_target_layer_ids`), and a full set of NextN embedding/device buffer functions for chaining draft heads.
- **FP8 KV-cache support** (#28392): Adds the ability to use FP8 (E4M3) format for key-value caches, reducing memory usage for large contexts.
- **OCP FP8 for CUDA** (#28413): Adds Open Compute Project FP8 data type support to CUDA backends.
- **BF16 for ROPE, SET_ROWS, RMS_NORM** (#32387, #32135): BF16 (bfloat16) support extended to more core operations on CPU and CUDA, reducing precision loss in mixed-precision inference.
- **Fused NORM + MUL (+ ADD) on CUDA** (#32454): Kernel fusion combining normalization with element-wise multiply/add, improving inference throughput.
- **MoE cache CPU share** (#30966): New `moe_cache_cpu_share` parameter lets a fraction of MoE cache misses be computed on CPU instead of uploaded to GPU, with a tuning script.
- **Inkling 2 model family** (#32217, #32694, #32429, #32430): Full support for Inkling 2 text and vision, including attention mask fixes and mmproj conversion.
- **Domyn Edge 4B** (#32559), **Zaya1 8B** (#32071), **MiniMax-M3.1** (#32301), **Kimi-K3.1-Pro** (#31779): New model architectures.
- **DFlash2 for Recursive Ripple-65B** (#31904): DFlash2 speculative decoding support for the Ripple-65B model.
- **Gemma 4 optimized multi-seq prompt processing** (#32342): Faster prompt processing for multi-sequence Gemma 4 queries.
- **TTS expansion**: Kokoro TTS (#32413) with G2P template dictionaries (#32397), zonos3-mini TTS (#32020), drama3 voice cloning (#32586), Pocket TTS temperature via API (#31655), server `/v1/audio/speech` endpoint (#31763).
- **Multi-modal additions**: MageVL-Cowork (#31819), voxcpm2 (#32443), YuE2-3B (#32369), fish audio s2 (#32330), higgs v3 STT / vibevoice-ASR (#32329), tiny-voca (#32427), gemma 4 audio stream (#31965), Minimax-Music3 (#32435), Qwen3-TTS ICL/reference mode (#32438).
- **Metadata array access** (#32397): New `llama_model_meta_arr_n` / `llama_model_meta_arr_str` API for reading GGUF metadata string arrays (used for TTS dictionaries).
- **External PLE file loading** (#31185): Models can now load PLE (Positional Length Extension) data from external files.
- **Server: reasoning effort 400 response** (#32332): Server now returns HTTP 400 when a template rejects the requested reasoning effort level, instead of silently ignoring it.
- **Server: MCP proxy private URLs** (#32633): New `--ui-mcp-proxy-allow-private-urls` flag for the web UI's MCP tool proxy.
- **Server: responses API json_schema** (#26145): The responses API now supports `text.format.json_schema` conversion to completions grammar.

### Bug Fixes

- **Sticky NaN in recurrent state** (#31913): Fixed a bug where NaN values could persist in recurrent model hidden states, corrupting all subsequent generation.
- **GROUP_NORM for ne03 > 1** (#31852): Metal backend fix for group normalization with batched non-contiguous inputs.
- **MUL_MAT_ID abort on AMD** (#32385): Fixed crash with odd source column counts in MoE matrix multiplication on AMD GPUs.
- **Metal mul_mv overflow** (#32221): Fixed 32-bit destination offset overflow in Metal matrix-vector multiplication.
- **M-RoPE position warning** (#32287): Silenced false non-consecutive position warnings for multi-resolution RoPE.
- **SSRF protection** (#32115, #32098, #32113, #32120): Multiple server-side request forgery fixes for CORS proxy and media URLs, plus DNS rebinding protection.
- **Connection reuse after streaming** (#30492): Fixed HTTP connection reuse bug after streamed responses.
- **v1/realtime sleep state** (#32567) and **output lang** (#31982): Fixes for the realtime API endpoint.
- **output_config.effort dropped** (#32321): Fixed reasoning effort being silently dropped in `/v1/messages`.
- **imatrix GGUF metadata leak** (#32000): Fixed filepath information leaking into quantized model metadata.
- **json_schema not nested** (#28697): Fixed response_format when json_schema isn't wrapped in the expected container.
- **allOf with plain types** (#31834): Fixed grammar generation for JSON schema `allOf` containing simple types.
- **YuE2 projector loading** (#32606): Fixed multi-modal projector initialization for YuE2.
- **k-pool layout on sequence edits** (#32137): Fixed k-pool layout prefix being lost during sequence edit operations.
- **MoE regression on HIP** (#32344): Fixed a performance regression for MoE models on AMD HIP.
- **CUDA lightning indexer shared memory** (#31803): Fixed bank conflicts in the DeepSeek V4 lightning indexer kernel.
- **Metal SOLVE_TRI out-of-bounds** (#32103), **FA output buffer** (#31662), **NSMakeRange** (#32602): Multiple Metal kernel boundary fixes.
- **Vulkan fp32 FA shmem overflow** (#32244), **MoltenVK out-of-bounds** (#31890): Vulkan memory safety fixes.
- **Infinite recursion in PEG parser** (#32282): Fixed stack overflow in debug builds when dumping PEG grammar.
- **Empty stop strings** (#32093): Server no longer crashes on empty stop string arrays.
- **Escape control chars in tool arguments** (#31937): Fixed tool call argument strings containing control characters.
- **Invalid UTF-8 in PEG tool calls** (#31861): Sanitization of invalid UTF-8 in tool call argument parsing.
- **KV-cells O(n) scan** (#32380): Fixed a performance issue where sequence removal triggered an O(n_cells) scan.

### Capability Gaps

**CRITICAL — Bindings broken at next pin update:**

- **`llama_new_context_with_model` REMOVED**: Our `%llama:new-context-with-model` binding references a function that no longer exists. Must migrate to `llama_init_from_model` (which is already the upstream replacement).
- **`llama_set_warmup` REMOVED**: Our `%llama:set-warmup` binding references a function that was deleted entirely. No direct replacement; user code should do warmup runs manually.
- **`llama_token_bos` REMOVED**: Our `%llama:token-bos` binding references a removed deprecated wrapper. Must migrate to `llama_vocab_bos`.
- **`llama_token_is_eog` REMOVED**: Our `%llama:token-is-eog` binding references a removed deprecated wrapper. Must migrate to `llama_vocab_is_eog`.
- **`llama_sampler_init_grammar_lazy` REMOVED**: Our `%llama:sampler-init-grammar-lazy` binding references a removed function. Must migrate to `llama_sampler_init_grammar_lazy_patterns` (already in binding-deps).

**Deprecated — will break in a future release:**

- **`llama_batch_get_one`**, **`llama_batch_init`**, **`llama_batch_free`**: Our core batch operations (`%llama:batch-get-one`, `%llama:batch-init`, `%llama:batch-free`) are now deprecated. Must plan migration to `llama_batch_ext_init` / `llama_batch_ext_free` / `llama_batch_ext_add_token`.
- **`llama_decode`**, **`llama_encode`**: Our `%llama:decode` and `%llama:encode` are deprecated in favor of `llama_process()` with process type flags.

**New API surface not bound:**

- **`llama_process()`**: The replacement for decode/encode — not yet in our bindings.
- **`llama_batch_ext_*` family**: The full extended batch API — not yet bound.
- **NextN / speculative decoding API**: ~15 new functions for NextN embeddings, layer input access, device buffers, and context pairing (`llama_set_embeddings_nextn`, `llama_get_embeddings_nextn_ith`, `llama_set_ctx_state_src`, `llama_get_ctx_other`, etc.).
- **DFlash model query functions**: `llama_model_dflash_variant`, `llama_model_dflash_selector_top_k`, `llama_model_target_layer_ids`, `llama_model_target_layer_ids_n`.
- **Metadata array access**: `llama_model_meta_arr_n`, `llama_model_meta_arr_str`.
- **`moe_cache_cpu_share`**: New context parameter field.
- **`defrag_thold` removed from `llama_context_params`**: Struct layout change — if our bindings hardcode the struct, this will cause memory corruption.

### Other / Internal

- **Vulkan**: stream-k MUL_MAT (#28528); Intel FA prefill kernel (#29357); BF16 for various ops (#32202); TOP_K_MASK (#31544); GATED_DELTA_NET (#30207); deterministic tie selection in radix top-k (#31931); batched tensor copy API (#31418); RDNA3/4 FA optimization (#31323); narrow-N MUL_MAT (#31990); UMA Intel copies (#32024); tiled-transpose concat for Qwen (#30591); GROUP_NORM 2D workgroup (#31930); device keepalive (#29267); SPIRV-Headers include (#31416); mixed-signedness MMQ (#31045); CM2 dequantized KV (#31526); device fault buffer (#32008).
- **CUDA**: few-row MMQ (#32065, #31533); V100 MoE MMQ (#32504); duplicate expert IDs (#32505); cooperative softmax (#28982); Pascal DP4A tuning (#31352); quantized matvec fusion disabled on Pascal (#32239); 64-bit dst offsets (#32374); SKU-aware FP16/BF16 precision gating (#30672); Orin MMVQ optimization (#31268); MMQ precision in MoE fallback (#31345); conv2d fastdiv/F32 (#32492, #32482); pool_1d block reductions (#31855); sm70/sm103 FA configs (#27997, #30099); graph state refactored (#32001, #31919); CUDA graphs cluster dims compat (#31284); VMM pool halved (#30542); graph reuse skip compat check (#32004); BF16 MMVF (#31959); FA head sizes 40/72 (#30285); NVFP4 epilogue fusion (#26048); stream-k MoE MMQ fixup (#32067); RDNA tuning (#32389, #32308); HIP BLAS workspace (#31838); warp primitives refactor (#31617).
- **Metal**: implicit GEMM for CONV_2D (#28069); CONV_2D split-K for all chips (#32542); norm chain fused MUL/ADD (#32300); ggml_tri select (#30711); F8_E4M3 decode without ldexpf (#32477).
- **OpenCL**: decomposed FA for Adreno (#32046); multiple A7 binary kernels (Q4_K, Q5_K, Q6_K, Q8_0); f32 MUL_MAT_ID (#31783); f16/non-contig silu (#32319); dp4a for KQ mm (#32577); arange (#31829); spec verification (#31831); FA adjustable KV padding (#32522).
- **WebGPU**: timestep embedding (#31695); POOL_2D (#32250); COUNT_EQUAL (#31578); PAD_REFLECT_1D (#31877); COL2IM_1D (#31708); group norm (#31490); f32 FTZ dequant fix (#32140); per-head FA masks (#32394); 2D copy indexing fix (#32576).
- **Hexagon**: SSM_SCAN (#31921); TIMESTEP_EMBEDDING (#32228); Q5_0/Q5_1 (#32094); IQ2_XXS/NVFP4 (#31954); fused RMS_NORM_MUL (#31822); n_hvx cleanup (#31857); mmap stacking (#32144); 64-bit handle truncation fix (#30952); FA no-mask tail fix (#32243); auto HTP loading (#31781); clang-cl Windows ARM64 fix (#32011).
- **SYCL**: device-side MoE scheduler (#30156); oneDNN FA cache thread-safe (#31138); AOT >4GB fix (#31873); cached device-id (#31126, #32013); CLAMP strided view fix (#31784); exact rounding in CPY (#31465); VRAM overflow rejection (#31285); f16 SWIGLU_OAI (#30857); fast division in bin-bcast (#32213); FA MKL mask broadcast fix (#31536); nix package (#31066); oneDNN fused SDPA ungated for Alchemist (#31574); oneAPI 2026.2 / oneDNN 2026.1 (#31540).
- **CPU**: 4x4 simd_gemm on ARM NEON (#32128); x86 VNNI Q2_0 dot product (#26348); F32 flash attention V accumulation (#29810); SpacemiT IME2 MXFP4 repack (#31776); SpacemiT RVV GATED_DELTA_NET routing (#31897); all threads for large GET_ROWS (#32514); F32 src1 switch (#31854); llamafile BF16/Q8_0 vxe (#31866); s390x Q0/QK support (#32203, #32600).
- **OpenVINO**: expanded model support, NPU/GPU optimization (#32172); CI trigger updates (#32593); ops matrix docs (#32259).
- **RPC**: improved loading times (#29413); graceful endpoint failures (#30415).
- **Backend scheduler**: tests (#27258); prefetch only split inputs (#32100); reuse scheduler when params compatible (#32009); graph result reuse (#32089); new split at incompatible weight (#31775); don't upload unread inputs (#31419).
- **Build/CI**: Ubuntu 26.04 runners (#31529); LLVM 22 / 22.1.8 (#32548, #32565); Python 3.14/3.15 wheel support (#32199); docker vX.Y.Z tags (#32388); HIP quality check fixes (#32183, #32331); ROCm gfx1151 Strix Halo runners (#31567); spec dec CI testing trigger (#32281); dead snakes removed (#32084); Windows SYCL MKL DLLs (#32005); ccache sizes (#32185); qdc timeout reduction (#32148).
- **Vendor updates**: cpp-httplib to 0.66.0 and 0.67.0 (#32049, #32563); LibreSSL 4.4.1 (#32106); stb_image sync (#32305).
- **Jinja template engine**: scope-chain key lookup (#32396); json sort_keys=true (#32366); chained comparisons and argument unpacking (#32072); 4 missing features (#32352); reduced rendering overhead (#32023).
- **Server refactoring**: slot_sched module with prompt running hash (#32154); MCP discovery skip for router children (#32359); MCP tool call cancellation on disconnect (#32025); enable packing for d1-2B/d1-Omni-2B (#32553); slot cache cleared on lora change (#30367).
- **Tokenization/Grammar**: BPE rank loading extracted (#30962); PLaMo-2/3 tokenizer speedup (#32249); unicode continuation check (#31070); left factoring optimization (#29557); Sarvam byte fallback tokens (#32006).
- **UI overhaul**: Llama Chat moved to SvelteKit 3 with service worker; npm-publishable as `@ggml-org/llama-chat`; 63% first-load JS reduction; Storybook; design system tokens; voice messages with live waveforms; model discovery search dialog; full-screen diagram preview; live markdown editor; conversation tabs; collapsible sidebar sections; phone-native layout; dark mode fixes.
- **IQ2 creation speedup** (#31910): Caching optimization for IQ2 quantization.
- **MUL_MAT src1 precision tests** (#31896): New gating mechanism for src1 precision in matrix multiplications.
- **YaRN truncation on more backends** (#30802): Extended YaRN RoPE truncation config to OpenVINO, SYCL, Vulkan, WebGPU, RPC.
- **TRI backward pass** (#30712): Implements the backward pass for triangular operations (useful for training/fine-tuning).
- **Windows unbuffered model load** (#26014): Faster model loading on Windows by bypassing filesystem buffering.
- **Rotate K/V read order** (#32407): Better L2 cache hit rates by rotating the key/value read order during attention.
- **MoE random routing** (#29539): `LLAMA_MOE_RANDOM_ROUTING=1` env var for benchmark-only random expert selection.
- **`defrag_thold` removed from `llama_context_params`**: This deprecated field was removed from the context params struct.

---

## 2026-11-27 — 226 commits since last update

### New Features

- **RAON-1-mini-preview model** (#32176): Full support for the RAON hybrid attention architecture, including a new pre-tokenizer with NFC normalization, MXFP8 weight dequantization, and a custom chat template. A new hybrid model family from Krafton.
- **Hy4 Flash (hy_v4_flash) model** (#32960): Tencent's Hunyuan V4 Flash architecture — a hybrid attention model with sparse context selection via a pooled indexer, MLA layers, sliding-window attention, and Engram tables. Includes vision support.
- **Inkling 2 DSpark speculative decoding** (#32218): Speculative decoding support for the Inkling 2 architecture using DSpark draft models.
- **DFlash2 for Inkling 2 Mini** (#33073): DFlash2 speculative decoding support added to Inkling 2 Mini.
- **Hibiki real-time full-duplex audio** (#32491): Support for the Kyutai Hibiki model, enabling real-time full-duplex audio (simultaneous speech input/output) through the multimodal pipeline.
- **Automatic target-BPW/size quantization** (#15550): A major new quantization feature — `--target-bpw` and `--target-size` options let the quantizer automatically choose optimal per-tensor quant types to hit a file size or bits-per-weight target at lowest error, using Lagrangian optimization with imatrix data. Adds new fields to `llama_model_quantize_params`.
- **Named tool choice** (#31564): The server now supports selecting specific tools by name (not just "auto" or "none"), including tool choice subsets for constrained tool calling.
- **FP8/NVFP4 quantization scales** (#28898): Infrastructure for per-tensor, per-channel, and per-expert quantization scales, enabling native FP8 (E4M3) and NVFP4 inference with proper scale handling across all backends.
- **BF16 src1 for MUL_MAT/MUL_MAT_ID** (#32533, #32677): Matrix multiplications can now take BF16 activations on CPU, CUDA, and Metal, improving MoE decode throughput (up to +25% on Apple Silicon).
- **GDN replay instead of rollback** (#31669): Gated Delta Net recurrent models (Qwen3.5, Qwen3.6, BailingMoE3, Kimi K3, etc.) now use token replay instead of state snapshots for rollback, implemented across CUDA, Metal, Vulkan, WebGPU, OpenCL, and Hexagon backends. Removes the LLAMA_RS_REPLAY env flag.
- **Flash Attention indexed bias** (#32740, #33063): Compact position-bias support for Flash Attention, allowing models like Inkling 2 to use learned biases indexed into the attention scores. Supported on CPU, CUDA, and Vulkan.
- **Hexagon 2.0 backend overhaul** (#32582): Major upgrade to the Qualcomm Hexagon (Snapdragon) backend — adds INT-HMX W8A8 matmul, F16 support, DMA pipeline offload, fused GLU ops, and flash attention with W8A8 Q8_0 KV.
- **Async host input copies** (#30685): New `fast_async_host_input` backend capability lets CUDA batch host-to-device copies asynchronously instead of blocking per tensor, improving scheduler throughput.
- **Scratch memory in graph_optimize** (#31898): Backends can now reserve shared scratch memory across fused nodes during graph optimization, enabling more complex kernel fusion patterns.
- **Metaspace prepend_scheme "always" for BPE** (#33038) and SPM (#31986): Fixes tokenization for models that need the metaspace character prepended to every piece (e.g., Nanbeige4.3-33B).

### Bug Fixes

- **CUDA ADD_ID launch crash >65535 tokens** (#33162): The ADD_ID kernel's grid dimension exceeded the hardware limit when processing more than 65535 tokens, causing "invalid configuration argument" errors on both NVIDIA and AMD GPUs.
- **CUDA non-contiguous concat crash** (#33006): Similar grid dimension overflow in the concat kernel for large tensors, failing with "invalid configuration argument".
- **CUDA cooperative softmax >256 SMs** (#32897): The cooperative softmax kernel didn't reduce all partials on GPUs with more than 256 streaming multiprocessors, producing wrong results.
- **CUDA NVFP4 stream-k fixup over-read** (#33136): The NVFP4 MMQ kernel read y_scale out of bounds during the stream-k fixup pass.
- **CUDA int overflow in MMVF and MMF** (#32965, #33044): Integer overflow in matrix offset calculations for large tensors.
- **CUDA bin_bcast size-1 dim assert** (#32854): Stride assertion fired on tensors exceeding 2^32 elements when trailing dimensions had size 1.
- **HIP bf16 MFMA type mismatch** (#33086): LLVM 23 rejects the wrong operand type for CDNA bf16 builtins on gfx908/gfx90a/gfx942/gfx950.
- **HIP NVFP4 scale double halving** (#32790): NVFP4 scales were halved twice on CDNA3, producing wrong results.
- **Metal fused-node concurrency race** (#33175): The concurrency check for fused kernel groups only examined the last node, allowing a fused top-k kernel to run concurrently with the router matmul that writes its input, causing nondeterministic expert routing.
- **Metal iPhone GPU timeout** (#31815, reverted #33050): An earlier fix for iPhone GPU timeouts on Bonsai models was reverted after causing other issues.
- **Vulkan Windows RDNA1 misclassification** (#33123): The Vulkan backend misidentified RDNA1 GPUs on Windows drivers.
- **Vulkan conv3d validation error** (#33106): Validation error on empty conv3d kernels.
- **Vulkan fill for unaligned ranges** (#32725): memset failed for view offsets not aligned to minStorageBufferOffsetAlignment.
- **WebGPU softmax indexing** (#32691): Off-by-one in the softmax kernel produced wrong results.
- **WebGPU nonzero clear on non-UMA** (#32727): Buffer clearing failed on non-UMA WebGPU devices.
- **SpacemiT flash attention null mask/ALiBi/softcap** (#32182): Several flash attention edge cases were broken on the SpacemiT (RISC-V) backend.
- **Softplus precision for negative inputs** (#32655, #33017): `log(1 + exp(x))` had catastrophic cancellation for x < -16, returning 0 instead of the true value. Fixed across all backends (CPU, Metal, Vulkan, OpenCL, WebGPU) with a range-reduced log1p.
- **Sequence state restore with ON_DEVICE** (#30318): State restore was broken when using on-device KV cache.
- **MoE cache with experts on different backends** (#33133): Expert selection from a different backend than the cache caused failures when layer splitting.
- **Host weight partial expert copy** (#32807): When a host weight was shared by multiple MUL_MAT_ID nodes, only the experts needed by the first node were copied, producing stale data for subsequent nodes.
- **Tensor-split mode rejected for Hadamard models** (#33080): Prism Bonsai models crashed in tensor-parallel mode; now fails at load with a clear message.
- **Prompt cache lookup skip** (#28992): The server sometimes skipped prompt cache lookups, missing cache hits.
- **Prompt cache restore with idle slots** (#30997): A RAM-cached prompt could fail to restore because idle slots held the needed cells; now retries after clearing them.
- **Excessive CPU polling without OpenMP** (#32378): Without OpenMP, the CPU burned cycles polling while the GPU computed.
- **BPE tokenization speed** (#32859): Eliminated string allocations in the BPE tokenizer hot path.
- **CMake llguidance header path** (#32928): Cargo 1.100 changed the build directory layout, breaking the llguidance header include path.
- **Boolean JSON schema** (#32908): The server now accepts `"value": true` in JSON schemas, as sent by tools like RAGFlow.
- **GGUF invalid enum safety** (#32641): Untrusted GGUF files could create invalid enum values; now validated at parse time.

### Capability Gaps

- **`llama_model_quantize_params` expanded** (#15550): Nine new fields were added to the quantize params struct (`activations`, `statistics`, `stats_schema`, `target_bpw`, `target_size`, `state_file`, `target_exclude`, `abort_callback`, `abort_callback_data`). The bindings don't expose `llama_model_quantize_params` or `llama_model_quantize()` at all, so this widens the existing quantization gap but doesn't break anything. If quantization support is ever added, these fields will need to be included.
- **`ggml_gated_delta_net_ext`** (#31669): New op function for the GDN replay mechanism. This is a ggml-level op, not a llama API function, so it's below the binding surface — but projects using the ggml layer directly would need it.
- **Recurrent state read-in-place** (#30139): Internal graph optimization that reads recurrent states directly from cache instead of copying. No API change, but changes cache behavior that state save/restore code should be aware of.

### Other / Internal

- Version bumped to llama.cpp 1.1.0 and ggml 1.1.0, then ggml 1.1.1.
- Removed x86_64-darwin support from Nix (#33114); fixed Nix build on darwin (#32955) and webui (#32645).
- CUDA: moved fusion code to dedicated fusion.cu (#33087); cached device type at init to avoid repeated cudaGetDeviceProperties calls (#33142); fused RMS_NORM+MUL+MROPE/IMROPE (#32500); fused Inkling 2 conv/mix/controller/clip chains (#33060); fused top-k MoE weight norm with sum bias (#32943); NVFP4 dequant packs 8 blocks per CTA (#32875); refactored FA data loading (#32901).
- Metal: commit graph in chunks with one command buffer thread (#32947); vectorized concat rows (#32824); NVFP4 support (#32825); spread short mat-vec lanes over src1 rows (#33034); reserve top-k scratch only for short rows (#32942).
- Vulkan: FA compact bias (#32898); chunked GDN replay (#32721); ssm_scan state size 96 (#32162); non-contiguous SCALE support (#32735).
- OpenCL: coopmat GEMM for Adreno 850 across many quant types (#32686, #32716, #32909, #32971, #33069, #33098); xielu op (#32791); GDN QK offset fix (#32747).
- SYCL: GDN ESIMD kernel (#31762); fused recurrent convolution (#31355); FP8 E4M3 initial support (#31871); ROLL op for permuted sources (#31799); removed host-wait check in fattn-mkl (#31208); CONV_TRANSPOSE_1D bounded iteration for massive speedups (#31109); BMG D=256 FA vector kernel (#30606).
- OpenVINO: extensive CI fixes, NPU improvements including KV-only prefill, host gather for large embeddings, automatic weightless-bank cache, finer GPU KV rounding for decode, one compiled-model cache per graph, and many correctness fixes (#33088, #33002, #32861).
- CPU: SVE-optimized q5_0/q5_1 dot-product kernels (#30867); repack kernels for ARMv8.0 without dotprod (#32142); improved mul_mat memory access pattern (#30846); accept flash_attn_ext indexed bias (#33016).
- WebGPU: POOL_1D (#32254), ROLL (#31887), log1p for softplus (#33017), updated Dawn version (#32779), GDN supports_op update (#32782).
- RPC: typed request helpers with single validation step (#32651); reuse one context for request tensors (#32896); test-llama-archs RPC support (#33112).
- Server: CTRL_BREAK_EVENT handling on Windows (#32080); prompt cache preserved until restores succeed (#32828); MCP image/audio in tool results (#32064); exec_shell_command description field (#32894); /models/sse in single-model mode (#32398); offset pagination for grep_search (#32792); non-causal batch fitting (#32713); retry prompt cache after clearing idle slots (#30997).
- UI (Llama Chat): extensive updates including phone sheet layouts, model picker, agentic trace view, Hugging Face dataset sharing, drag-and-drop import/export, slash commands anywhere, demo harness, and many UX refinements.
- Tests: relaxed spec-dec acceptance floors (#33127); DEPTH_MIX tolerance (#33141); Metal fusion baselines updated for new architectures; GDN snapshot slot comparison (#32820).
- Build: fixed symlinked directory builds (#32903); kleidiai files treated as vendored (#32605); MSVC static build fixes (#32870); macro collision fix on Windows (#33014).
- Convert: BertForSequenceClassification pooler preservation (#33122); Inkling-2 LoRA tensor name mapping (#33055); qwen3-omni fix (#32941); Inkling 2 ignore_merges (#32799).
- Quantize: MSVC const fix (#32902); locale include fix (#33105).
- Misc: removed unused llm_tensor enums (#33179); YaRN hparams loading moved to base class (#33032); reasoning_effort=none passthrough (#32763); token-aware chat parsing (#29307); lazy grammar trigger on bare JSON tool calls (#32497); SIGMOID backward pass (#32126); TANH backward pass (#32136).

---

## 2026-12-04 — 174 commits since last digest

### New Features

- **Qwen4 architecture** (#33626): Full support for Alibaba's next-generation Qwen4 model family, including conversion, GGUF constants, arch enum, and model graph. A major new architecture addition.
- **Clef-Omni model** (#33354): Cloudflare's multimodal model supporting text, vision, and audio input, with a decision model API for media routing. Includes a dedicated chat template, vision pixel limits, and audio rejection for video media.
- **Amazon Ergo model** (#33485): Support for the Amazon FMR/Ergo architecture, with proper tensor mapping and conversion.
- **Apertus v1.5 text support** (#32880): Swiss AI's Apertus v1.5 model — text inference, chat template with tool-call parsing, and vocabulary validation. Multimodal support deferred to a separate PR.
- **Olala chat parser** (#33514): New chat template parser for the Olala model family, parsing analysis/final/tools channels and supporting XML tool calls with JSON arguments.
- **Internal ops framework** (#33000, #33600): A new mechanism for backend-specific operations that have no public ggml API function. An "internal op" is a custom op with a string identifier, implemented per-backend. The CPU and CUDA backends gained support, with `ggml_internal_saxpy` as the first internal op. This enables backend-specific kernel fusion and optimization patterns without polluting the public API.
- **Metal bf16 K/V flash attention** (#33608): BF16 key/value cache is now fully supported in Metal flash attention — the accumulator runs in bfloat, kv_rows gathering preserves the BF16 type instead of converting to F16, and vec kernels read bfloat directly from shared memory. Includes per-device tuned bf16 FA-vec variants.
- **Vulkan SSM_SCAN coopmat2 and prefill** (#32916): Major Vulkan optimization for Mamba-2 recurrent models — a prefill shader processes multiple rows at a time with shared-memory staging and vec4 loads, and a coopmat2 shader implements chunked matrix-form SSM scan. Includes log1p precision fix for softplus.
- **Vulkan flash attention kv_rows** (#33172): Vulkan flash attention can now read K/V through indexed rows, improving efficiency for unified KV caches and sequence management. Supports Xe, CM2, and standard shader paths.
- **Vulkan fp8 and scaled matmul** (#29791): Full FP8 (E4M3/E5M2) support for Vulkan, including fp8 copy pipelines, dequantization, get_rows, and scaled matrix multiplication with strided scale-view handling.
- **RPC SUPPORTS_OP command** (#32532): The RPC backend can now query remote devices for per-op support before scheduling graph splits, preventing ops from being routed to backends that cannot execute them. Answers are cached per device layout. Also adds `ggml_backend_dev_graph_preprocess` for batching the query in one round trip.
- **Server background tasks** (#33391): The built-in shell tool can now run commands in the background with task lifecycle management. Commands that exceed a timeout detach automatically, and a REST API (`/tools/tasks/*`) enables monitoring and stopping tasks. The UI surfaces background tasks under the chat form (#33211).
- **OpenVINO 2026.5 update** (#33505, #33652): Major OpenVINO backend update — adds Qwen3.5 and Gemma4 vision support, NPU MoE for Qwen3.6-35B-A3B, recurrent graph replay translation, Q2_0 quantization, MoE weight scale handling for Gemma 4 Q4_0, host-based RoPE for long NPU contexts, and 4D KV cache by default. Upgraded to Ubuntu 26.04 CI.
- **Decision model API refactor** (#33305): Internal refactoring of the decision model API, dropping `ggml_prec_set` and cleaning up the precision query interface.
- **Drama 3 streaming audio** (#33512): The first streaming audio frame for Drama 3 models is now emitted immediately, reducing latency for real-time audio generation.
- **llama.cpp version 1.1.1** (#33672); **ggml version 1.2.0** (ggml/1714).

### Bug Fixes

- **RPC stale alloc_size cache** (#33611): The RPC client's allocation-size cache omitted source tensor layouts from its key, so a size cached for a small source tensor could be reused for a larger one, overrunning the server-side compute buffer. The cache key now includes the full layout of the tensor and all its sources.
- **ggml view init skipped after buffer split** (#25584): When allocation was split on buffer type `max_size`, a view-only tail with size 0 was left out of the allocation plan, leaving persistent views (such as KV cache `k_stream`/`v_stream`) without `ggml_backend_view_init`. Could cause silent data corruption.
- **CUDA k_get_rows grid-stride loop** (#33140): The loop step was half what it should be (skipping the ×2 per-iteration element count), causing redundant iterations and overlapping writes when `ne00 > 256`.
- **CUDA FA vec reads before dependency wait with PDL** (#33384): `__restrict__` pointers let the compiler hoist Q loads above `ggml_cuda_pdl_sync()`, reading data before the producing kernel finished. Manifested as a Gemma-4 MTP draft acceptance drop on GB10 with F8 KV cache.
- **CUDA non-contiguous XIELU/LEAKY_RELU** (#33383): `supports_op` accepted strided views but the kernels asserted contiguous input, aborting the process instead of falling back to another backend.
- **CUDA unary_op_kernel_strided dst strides** (#33322): The strided unary kernel indexed `dst` without using its byte strides, so inplace unary ops on strided views overwrote padding bytes.
- **Metal MUL_MAT weight scale on skipped MoE slots** (#33430): A per-tensor weight scale was applied to zeroed slots of skipped experts, turning `0 × +inf` into NaN and corrupting expert routing results.
- **Vulkan large ROLL shifts** (#32876): Large shift values in the ROLL operation produced incorrect results.
- **Grammar builder crash on invalid minItems/maxItems** (#29462/#29497): When `minItems > maxItems`, unsigned subtraction underflowed, allocating quintillions of grammar rules and crashing with OOM. The JSON schema builder now caps `max_items = min_items` and the grammar parser rejects out-of-order bounds.
- **llama_decode: error instead of abort on oversized batch** (#30523): Submitting a batch larger than `n_batch` triggered `GGML_ASSERT` and aborted the process. Now returns -1 with an error message, as the API documents. Particularly important for applications embedding llama.cpp where an audio/image prompt could exceed the batch size.
- **KV cache: SWA cells shared by sequences** (#32309): In a unified KV cache, cells shared between sequences (from `llama_memory_seq_cp`) were never recycled by `find_slot`, which only considered single-owner cells. The SWA cache ran out of slots once the shared prefix grew past padding. Now reuses shared cells once masked for all owning sequences.
- **Server CORS origin list** (#33602): With multiple origins in `--cors-origins`, `Access-Control-Allow-Origin` sent the whole comma-separated list (which browsers reject). Now sends back only the matching origin with `Vary: Origin`.
- **Unicode \\p{Lu} and \\p{Ll}** (#33403): The uppercase and lowercase Unicode character class matchers were incorrect.
- **gguf-py alignment padding amplification** (#33378): A crafted GGUF with a large declared alignment and many aliased tensors could force `gguf-new-metadata` to write gigabytes of zero padding from a few-kilobyte input (CWE-400). The reader now rejects implausible alignments, and `write_padding` streams zeros in bounded chunks instead of materializing the full gap.
- **GPT-2 and StableLM conversion** (#33677): Conversion broke after the generator migration.
- **GPT-OSS silent expert weight corruption** (#32546): Expert weights were silently corrupted during GGUF conversion.
- **Clef-Flash model loading crash on ARM** (#32962): ARM CPUs crashed during model loading.
- **Hexagon F8_E4M3 INF scale** (#33497): INF values in FP8 scales were mishandled in the matmul epilogue.
- **Hexagon ET multi-line L2 flush** (#33313): `FlushVA` encodes `numlines - 1` in 4 bits (max 16 lines), so a 32-line flush silently dropped lines 16–31. Additionally, L2-SCP counter polling raced between kernel launches; replaced with FCC 0 semaphores (+5.6% throughput).
- **Jinja template fixes**: Python modulo semantics (#33336), functions made truthy with no attributes (#33419), string iteration in for loops (#33433), `replace` filter with `count=0` (#33319), negative string indexing (#33370), Unicode whitespace and multi-byte chars in strip/trim (#33461).
- **Qwen3-ASR transcription context placement** (#33075/#33135): Fixed incorrect placement of transcription context.
- **Misplaced layernorm_rms_eps metadata** (#33693): Workaround for models with metadata in the wrong location.

### Capability Gaps

All previously identified breaking API changes (from the 2026-08-15 through 2026-11-27 digests) remain unresolved in `src/bindings.lisp`:

- **`llama_sampler_init_penalties`** still uses the old 4-argument signature (upstream now requires `n_vocab` as the first argument).
- **`llama_sampler_init_dry`** still passes `n_ctx_train` (upstream removed it).
- **`llama_model_params` struct** still has `use_mmap`/`use_direct_io`/`use_mlock` bools (upstream replaced them with `load_mode` enum, then added `lazy_mode` enum — two fields behind).
- **`llama_context_params` struct** is missing the `n_outputs_max_per_seq` field.
- **`llama_model_quantize_params` struct** is missing `max_buf_size` and the nine new fields from #15550 (`activations`, `statistics`, `stats_schema`, `target_bpw`, `target_size`, `state_file`, `target_exclude`, `abort_callback`, `abort_callback_data`). The bindings don't expose quantization at all.
- **`llama_version()`**, **`llama_ftype_name()`**, **`llama_model_ftype()`**, **`llama_load_mode_name()`/`llama_load_mode_from_str()`**, **`llama_model_n_layer_nextn()`**, **`llama_vocab_get_suppress_tokens()`**, **`llama_sampler_copy()`** — all still unbound.
- **`llama_load_mode`**, **`llama_lazy_mode`** enums and **`LLAMA_FTYPE_MOSTLY_Q2_0`** — still not defined.

No new `include/llama.h` API surface changes were introduced in this batch of 174 commits. The `llama_decode` behavior change (#30523 — returning -1 instead of aborting on oversized batches) is an improvement that doesn't alter the function signature; the existing `:int` binding return type already accommodates the -1 return value.

### Other / Internal

- **Build**: llama.cpp bumped to 1.1.1; ggml bumped to 1.2.0; stb-image updated to 2.34 (#33337); cpp-httplib updated to 0.68.0 (#33259) then 0.69.0 (#33310); MSVC `PDB_NAME` collision fix for llama-app (#33156); static MSVC consts for tests (#33587).
- **CI**: HRX self-hosted runners added (#33489); RPC tests added to models-check workflow (#33452); Metal fusion baseline updated for apertus (#33453); OpenVINO CI moved to PTL runner with Ubuntu 26.04; mistral-large4 rope test flakiness fixed (#33519).
- **CUDA**: Few-row MMQ for NVFP4 (#32610) with 8-bit src1 by default; vectorized Inkling 2 `depth_mix` with float4 (#33507); short conv fusion with in-place state cells (#33504); K/V read through kv_rows in vec FA kernel (#32520); MMA FA for maskless attention on RDNA (#32930) with ALiBi slope fix; grid-stride k_get_rows fix (#33140); batch contiguous concat slices (#33463); flat 1D concat for small-ne0 (#33389); MMVQ nwarps tuned for Pascal DP4A (#25479); `__restrict__` PDL fix (#33384); non-contiguous XIELU/LEAKY_RELU rejection (#33383); f16 conversion optimized for kv_rows (#33427); graph nodes budgeted for KV cache rotation (#33382); dp4a MMQ compiler hint for CUDA 13 (#33064).
- **Metal**: bf16 K/V FA with vec kernels, per-type kv_rows gathering, and partial-chunk fixes (#33608); MoE weight scale kept off skipped slots (#33430); quantized FA kernels removed for non-32-multiple head sizes (#33534); apertus added to fusion baseline (#33453); Neural Accelerator detection without hardcoded chips (#33272); pipeline cache lookup avoided on reuse (#32977); Taylor series for ELU/EXPM1/XIELU (#33226); ADD chain fusion independent of batch size (#33217); one-thread-per-row soft_max/sum_rows for short rows (#33189).
- **Vulkan**: SSM_SCAN coopmat2 and prefill shaders (#32916); kv_rows FA support (#33172); fp8 and scaled matmul (#29791); K-quant dequant hoisted in MMVQ (#31022); topk_moe bias handling with log1p (#32957); POOL1D subgroup shader (#33221); split-K for GQA batches (#32097); IQ grid tables from storage buffer (#32915); cm1 int8 MMQ accumulate folding (#32528); one-thread-per-row soft_max/sum_rows (#33197); large ROLL shift fix (#32876); CONV_2D/3D performance (#32629); DSV4 indexer memory reduction (#33495); FA flip tuned for RDNA3/4 large ubatch (#33683); ELU Taylor series (#33226); verify tokens and GQA heads folded into one FA row tile (#30190).
- **SYCL**: GDN replay support (#32944) with pinned memory staging; K-type validation extended to V-types for FA (#32703); batched f16 mul_mat broadcast fix (#33214); f32-to-f8_e4m3 conversion without frexpf (#33035).
- **OpenCL (Adreno)**: Split backend implementation by operation (#29354); scaled MM support (#33240); log and non-contiguous scale (#33237); build fix (#33691).
- **Hexagon**: Fused GLU and W8A8 matmul optimization (#33581); CONV_2D/3D Cin chunking and cost-based tile solver (#32989); conv2d_dw kernels split to separate file (#32982) with 5x5 performance improvement (#32979); F8_E4M3 INF scale fix (#33497); ET multi-line L2 flush and FCC 0 semaphore fix (#33313); IQ2_XSS grid gather optimization (#33407); online FWHT-32 and quant scales (#33347); vectorized RoPE with NEOX and inplace on RVV extension (#28628 carry).
- **CPU**: SVE q6_K 8x8 GEMV implementation (#29256) for ARM; s390x optimized kernels (#33260); Mamba-2 SSM scan vectorized on RVV (#32448); BF16 inputs rejected for ops without BF16 kernel (CPU, CUDA) (#33190).
- **WebGPU**: GDN replay split into separate pipeline (#33289); mat-vec workgroup size by row length (#33308); mul_mat_scale expert slot -1 skip (#33515); CONV_TRANSPOSE_1D support (#32719); flash_attn prefill speedup (#33192); MUL_MAT weight scale applied (#33266).
- **HIP/ROCm**: DDP path for sum reduction (#32215); few-row MMQ with WMMA for RDNA3.5 (#32224); bf16 MFMA type fix for LLVM 23 carry; dp4a MMQ fix for CUDA 13 (#33064); UMA memory fix carry.
- **RPC**: SUPPORTS_OP command with caching (#32532); stale alloc_size fix (#33611); graph_preprocess for batch queries.
- **Server**: Background shell tasks with task management API (#33391); UI background task panel (#33211); named tool_choice in qwen3-coder (#33701); media marking via jinja bitmask (#33555); CORS origin list fix (#33602); `repetition_penalty` alias (#33439); signal handler made async-signal-safe (#33481); unblock response readers on termination (#33404); avoid re-verifying tokens on checkpoint replay at temp 0 (#33373); legacy mmproj_model event removed (#33676); small-test fixture for 95M multimodal server (#28815); `--json-schema` passthrough to chat parsing (#31862); Anthropic `/v1/messages` timings (#30244); KV arg parser shared with llama-bench (#32831).
- **Server UI**: Major settings overhaul — essentials-first with Advanced section (#32929); conversation archive (#33328); typed route navigation (#33539); image slideshow (#33622); background tasks under chat form (#33211); CORS credentialless for MCP server icons (#33598); PWA single history entry (#33535); stream reconnection with retry (#33615); code block auto-close (#33364); secondary badge lightened (#33599); conversation tab close with Cmd+W (#33152); inline SVG scaling (#33182); lint memory reduction (#33619); MCP server names in /tools (#33598).
- **Converters**: DeepSeek-V4 FP8 block scale recognition (#33510); GPT-2 and StableLM fix (#33677); GPT-OSS expert weight corruption fix (#32546); FP8 source scale warning (#33312); Qwen3-ASR fix (#33075/#33135).
- **Jinja**: Bitmask input marking (#33553); Python modulo semantics (#33336); functions truthy (#33419); string iteration (#33433); replace with count=0 (#33319); negative indexing (#33370); Unicode whitespace (#33461).
- **Models**: Explicit inplace ops avoided (#33721); control vectors for hy_v4/hy_v4_flash (#33644); Laguna/AFMoE last-layer crop optimization (#33557); LFM3 Hadamard-folded weights (#33387); PLE conv graph simplification for qwen4exp (#33380); Inkling 2 tau expansion (#33186); MiniCPM5 MoE (#32644); Sentence Transformers dense output for BERT (#33280); YaRN attn_factor getter (#33314); K2 Horizon tool call during thought (#32993); gemma4 12B size label fix (#33275).
- **ggml**: View init after buft max_size split fix (#25584); mul_mat scale arguments renamed (#33431); FA bias API cleanup (#33178); CONCAT backward pass (#32151); gguf NUL byte rule documented and enforced (#33443, #33355); gguf-py F64/integer tensor endian conversion (#33575); gguf-py bool parsing in set-metadata (#33548); gguf-py alignment padding streaming (#33378).
- **Other**: Unicode \p{Lu}/\p{Ll} fix (#33403); BPE tokenization speed improvement carry; Q4_K recognized in -hf default quant preference (#33686); perplexity --chunks honored with --kl-divergence (#32257); tokenization speedup (#33164); agents instruction rework (#33157); tensor-parallel single-device assignment (#32983); LOOP_CTRL fused tolerance (#33238).

---

## 2026-12-11 — 202 commits since last digest

### New Features

- **Spark2.5 model support** (#34316): Adds the DSpark Spark2.5 architecture, allowing inference with Spark 2.5 models.
- **cohere-transcribe-2.0** (#34034): Speech-to-text model support for Cohere's transcription model, expanding multimodal capabilities.
- **Mage-VL base model** (#34077): Vision-language model support for the Mage-VL architecture (convert + model).
- **Server service mode** (#31489): New long-running server mode controlled via a Unix domain socket (`.sock`), with endpoint control and orchestration support. Follow-up (#34328) adds respect for `--models-max` and `--models-memory-margin` limits.
- **Server `/models/unload?wait=1`** (#34351): Synchronous model-unload endpoint that blocks until the model is fully released — useful for memory-constrained deployments.
- **Anthropic named tool support** (#33931): Server's Anthropic-compatible endpoint now supports passing named `tool_choice`.
- **bilge pre-tokenizer** (#34408): Adds a new tokenizer variant used by certain model families.
- **PowerVR GPU Vulkan support** (#32400): Initial Vulkan backend support for Imagination PowerVR GPUs, expanding mobile hardware compatibility.
- **F8_E4M3 native Metal support** (#33533): Direct hardware-accelerated 8-bit float on Apple Silicon, with lightning indexer (#33911), optimized dequantization (#33999), Flash Attention support (#34025, #33990), and sparse FA path (#33990).
- **Sparse Flash Attention decode on CUDA** (#33682): Q8_0 K/V cache sparse flash attention, reducing memory bandwidth during decode.
- **DFlash attention biases** (#34254): DFlash speculative decoding can now load and apply optional attention biases.
- **rdma_cm for InfiniBand/iWARP** (#28494): RPC transport can now use RDMA Connection Manager for high-bandwidth networking.
- **d2t draft-vocabulary trim for Qwen3.5 MTP** (#29143): Draft-to-target vocabulary trimming reduces memory and improves speculative decoding for Qwen3.5's multi-token prediction.
- **ZenDNN Q4_0 quantization** (#32939): 4-bit quantization support on AMD's ZenDNN backend.
- **IQ4_XS for Hexagon** (#34280): New quantization format available on Qualcomm's Hexagon DSP.
- **Server RANK pooling rejection** (#30068): `/embeddings` endpoints now properly reject unsupported RANK pooling type with a clear error instead of silently returning wrong results.

### Bug Fixes

- **Adreno A7x 6x performance regression** (#34339): OpenCL copy kernels performed 64-bit division per element on Adreno 740, dropping Qwen3-4B Q4_0 decode from 11.9 to 1.8 t/s. Now unflattened once per work item; decode recovered to 11.2 t/s.
- **OpenCL GLU gate/up overlap** (#34337): Fused q4_K gate/up GLU wrote over its own input when output buffer overlapped input, producing wrong results.
- **argmax -1 on all-neg-inf rows** (#33974): Metal, CUDA, and WebGPU argmax returned -1 instead of a valid index when all logits were negative infinity.
- **Detokenize int32 overflow** (#33802): Very long token sequences could overflow the 32-bit byte-length counter, corrupting output or crashing.
- **qwen2vl RMS norm epsilon** (#34008): Model loader was not reading the RMS normalization epsilon, using an incorrect default that degraded output quality.
- **RPC stale graph uid caching** (#34054): RPC client kept stale graph UIDs after a buffer was freed, causing graph misidentification.
- **CUDA warp_reduce_sum for width != 32** (#34212): Integer warp reduction gave wrong results when warp width was not 32.
- **Vulkan scalar FA narrow KV tiles** (#33779): Flash attention produced incorrect results with certain narrow key/value tile sizes.
- **Vulkan ROUND precision** (#33528): `ROUND` returned wrong values for inputs just below 0.5 and for large odd integers.
- **Vulkan AMD allreduce slowdown** (#34027): A sync_fd synchronization path caused major slowdowns on AMD GPUs.
- **Vulkan rms_norm_mul_rope OOB read** (#33705): Fused kernel read past the end of the input buffer.
- **Vulkan misaligned rope tensors** (#33234): RoPE and fused RoPE crashed or computed wrong values on misaligned tensors.
- **Vulkan BDA on MoltenVK** (#33865): Buffer device address was enabled on MoltenVK which doesn't support it, causing crashes on macOS.
- **CUDA rms_norm_mul_rope fusion reuse** (#34163): Fused kernel ran when the norm or mul tensor was reused by another op, producing wrong values.
- **Metal NORM fusion reuse** (#34108): Norm fusion was applied when an intermediate tensor was read by multiple ops, corrupting shared results.
- **Metal FA kv_rows buffer sizing** (#33887): Extra buffer for quantized KV flash attention was undersized, risking out-of-bounds reads.
- **grovemoe routing** (#33071): Adjugate expert inputs and routing weights were computed incorrectly, causing wrong expert selection.
- **qwen4exp MTP hidden normalization** (#33778): Hidden input was normalized over the wrong width, reducing quality.
- **qwen4exp fused QKV** (#33853): Fused QKV path was broken for the qwen4exp architecture.
- **Chatterbox heap overwrite** (#33812): Tensor readback in Chatterbox multimodal could overwrite heap memory.
- **MiniCPM-V 4.7 image separators** (#32995): Image separator tokens placed at wrong positions.
- **jinja value_compare** (#33884): Comparison operator was ignored for some value pairs, always returning true.
- **Server template media marker** (#33933): Templates silently dropped media markers (images, etc.) from prompts.
- **Server slot cleanup on failed decode** (#33777): Slots aborted by a failed decode kept stale prompts, causing follow-up errors.
- **Server stop during model load** (#33901): A stop request received while a model was loading was silently dropped.
- **Anthropic prompt caching normalization** (#33948): Single text blocks were not normalized, breaking the prompt cache.
- **JSON schema oneOf/anyOf properties** (#33927): Shared root properties were lost when combining oneOf/anyOf schemas.
- **qwen3-coder empty string param** (#33772): Chat parser crashed on empty string parameters.
- **sycl convert_unary_nc overflow** (#33696): Range overflow with large ne01 dimensions in SYCL unary conversion.
- **sycl GQA ratio rejection** (#33323): Flash attention accepted unsupported group-query attention ratios that produced wrong results.
- **hex-conv2d fold path** (#33570): Fold computation was wrong when output had short rows (ow < 11).
- **Hexagon qf32 miscompile** (#34016): Compiler misoptimized a branch in f32-to-f16 conversion.
- **convert rope_freq_base** (#33451): rope_freq_base was missing from converted StableLM, Gemma, Gemma2 and Falcon models.
- **DSpark anchor input perf** (#34357): Using `ggml_cont_1d` for DSpark anchor input hurt performance significantly; now uses a direct tensor.
- **Vulkan RDNA3 MMQ bias** (#33651): cm1 MMQ magic bias was incorrect on RDNA3 with the RADV driver.

### Capability Gaps

- **`llama_model_n_layer_swa`** (new): Returns the number of sliding-window attention (SWA) layers in a model (`int32_t`, takes `const llama_model *`). **Not bound in `src/bindings.lisp`** — needs a `defcfun` added. Useful for introspecting models that mix SWA and full-attention layers (e.g., Mistral-family, Gemma 2). No other LLAMA_API functions were added or removed in this range.

### Other / Internal

- **Vulkan performance**: Dequant+transpose fast path for Q4_0 KV cache FA (#30738); round-robin split-K for sliding-window attention (#32585); BF16 support for ROPE, FILL, and fusions (#34028); partial last tile row in cm2 matmul (#34141); q8/q4 KV FA optimized for Intel Xe (#30641); dequantize-once-per-row mul_mat_vec on Mali (#33704); vision encoder on AMD RDNA3/4 (#33800); expert selection in topk_moe (#33170); IQ4_NL scalar MMQ (#31764); FA split_k and MLA optimizations (#33267); coopmat on Intel Alchemist (#32706); large tile for i-quant/K-quant matmul on GCN (#33784); fuse qwen4exp SIGMOID→SCALE→hc_post (#33710); strided F32 inputs for OUT_PROD (#33538); perf logger context reuse (#34256); RMS_NORM_MUL_ROPE write over norm input (#34092); LIGHTNING_INDEXER on devices without fp16 (#33937).
- **CUDA performance**: Fuse Inkling 2 relative-position bias (#33726); fuse hyper-connection pre/post weights (#34052); loop_ctrl fusion write into cur (#34098); fuse GDN conv state and prologue chains (#33868); fuse SIGMOID→SCALE→DSV4_HC_POST (#33707); MMQ stream-k column tiles outermost (#32921); read Inkling 2 loop-controller inputs in place (#33925); skip slots with id -1 in MUL_MAT_ID/ADD_ID (#33618); speed up small im2col (#33791); few-row MMQ for F8_E4M3 (#33584); fusion overlap checks (#34089); F8_E4M3 lightning indexer (#33913); GDN prolog fusion on non-warp32 (CUDA/HIP, #34076).
- **Metal performance**: Direct mul_mm for F16/BF16 src0 (#33917); skip FA F16 KV scratch on sparse path (#33978); skip FA F16 dequant scratch for non-quantized KV (#33915); F8_E4M3 lightning indexer (#33911); removed unused FA_TYPES macros (#33895).
- **Hexagon**: Vectorize scale loads in dequantize (#34257); Inkling 2 optimizations (#34144); mixed quant types in fused MUL_MAT_NX (#33861); optimized Gated Delta Net fusion (#33831); FlashAttention optimizations (#33741); DSV4_HC_COMB support (#33565).
- **OpenVINO**: Update to 2026.5.1 with GPU and NPU improvements, weight release on Windows, zero-point correction, device-routed MoE on NPU (#34374); CI fixes, NPU embeddings, GPU GDN and gemma-3 fixes (#34158).
- **SYCL**: XMX enablement stages 1 and 2 (#32728, #32730); optimize NVFP4 decode (#32981); weight scales in MUL_MAT/MUL_MAT_ID (#33385); top_k mask (#33697); non-contiguous src0 in SCALE (#32784); DLL dependency check script (#32134); Windows CRLF conversion (#32457).
- **HIP/ROCm**: DPP path for warp_prefix_inclusive_sum (#32867); tune Vega20 MMVQ-to-MMQ crossover (#33448); tune Q4_K/Q5_K MMVQ-to-MMQ on RDNA2 (#34209).
- **OpenCL**: Improved decomposed FA and bin FA selection (#34148); GPU driver threads off slow CPU cores (#26437); ELU with Taylor series for Adreno (#34338); f16 fill (#33678).
- **WebGPU**: Row strides in CUMSUM (#34005); Taylor series for ELU, XIELU, EXPM1 (#33867).
- **ggml core**: Grow scheduler in place instead of recreating it (#34398) — avoids losing backend assignments; separate host weight copy per split (#33256); reuse view parents in-place in allocator (#34030); in-place op backend scheduling fix (#33716); skip zero-size reads in tensor_get_async (#33709); BF16 for DSV4 hc_pre/hc_post ops (#34062).
- **ggml-cpu**: RVV dot products for F16 and F8_E4M3 (#33440); SVE q5_K 8x8 GEMV (#31736); round chunk size for MUL_MAT nrc=2 (#33541); gate RVV code with `__riscv_v` (#34094); f8_e4m3 implementation split (#33714, #33810); subnormal FP16 block scale conversion (#33694); inline-asm clobber fixes (#33689).
- **ggml-hrx**: Transpile kernels to `.loomb` at build time (#33754).
- **MOE cache**: Look up and fill cache within the graph (#33963); pipelined direct I/O reads (#33698); allow direct IO on macOS (#34038); don't re-fetch pinned experts (#33966); scripts support --ple and --shard (#34176).
- **Model internals**: qwen4exp QSA selection through K/V row lists (#33007); qwen4exp PLE conv as conv_2d_dw_direct (#34164); qwen4exp MTP eh_proj as one matmul (#33702); qwen4exp control vectors (#33786); deepseek41 prompt processing optimization (#33578); Gemma 4 assistant attention heads for -sm tensor (#33659); early token crop in last layer for 5 architectures (#33734); untied lm_head for command-r/cohere2 (#33896); Kolibri renamed to Bienenelfe (#34301); lfm2 logits in embeddings mode (#34407); lfm3a gen codebook indexing (#34349).
- **RPC**: Do not run custom ops on the server (#34302).
- **Server**: Thin out old context checkpoints (#34101); notify download progress for router clients (#33835); clear aborted slot prompts (#33777).
- **Jinja**: Empty and trailing-comma tuple literals (#34382); parse int filter strings like jinja2 (#33880); write floats as Python's str() (#33820).
- **Converters**: Mage-VL base model support (#34077); rope_freq_base for StableLM/Gemma/Gemma2/Falcon (#33451); gguf-py allow copying empty arrays (#34095).
- **Vendor updates**: BoringSSL 0.20261208.0 (#34162); cpp-httplib 0.70.0 (#33829).
- **UI (Llama Chat)**: Settings dialog rework (#34000); MCP as built-in extension (#34091); tool permission modes (#33962); context gauge (#33964); model list with folded quants and dictation (#33753); Hugging Face sharing in every build (#34178); tools extension point (#34112); auto-compaction (#33898); image/audio/video/PDF @ mentions (#33146); numerous small fixes and cleanups (#34192, #34195, #34196, #34193, #34188, #34184, #34183, #34182, #33982, #33983, #33984, #33980, #33845, #33796, #33795, #33805, #33750, #33539, #34107).
- **CI/Build/Docs**: Move cpu-x64-high-perf to devlab (#34295); fix HIP quality check report (#33653); remove macos-cpu x64 release job (#34402); Docker Llama MCP staging (#34143); Docker absolute paths (#33563); add contributor (#34021); fix CUDA-FEDORA.md typo (#33944); document HRX load reuse (#33766); add labels (#34223, #34120); MSVC build fix (#33811); remove agents CLAUDE.md (#34198); common: return freed state blobs on Apple (#34106).
