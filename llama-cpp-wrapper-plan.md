# llama-cpp-wrapper Implementation Plan

This plan covers `llama-cpp-wrapper`, a new standalone npm package: a Node.js native addon (built with `node-addon-api`) that is a straightforward wrapper of llama.cpp. It replaces `node-llama-cpp`, whose feature parity with llama.cpp and update cadence have fallen too far behind: model architectures, chat formats, and inference features land in llama.cpp long before they're usable through it, if they ever are.

## Goals

- **Parity with the llama.cpp CLI, by construction.** Every model architecture, model file format, chat template, tool-call format, and reasoning format that llama.cpp supports works with no code in this package. That includes Qwen4, native MTP (multi-token prediction) speculative decoding, reasoning budgets with `--reasoning-budget-message`, and native multimodal input (image, audio, video).
- **Minimal lag.** Updating to a new llama.cpp release is a submodule bump, a rebuild, and the test suite. Code in this package changes only when llama.cpp changes one of the few internal seams the addon touches.
- **Thin.** The addon re-implements nothing that llama.cpp already does. No chat formatting, no tool-call parsing, no sampling chain, no KV-cache management, no speculative decoding loop, no multimodal preprocessing in this package. It forwards requests to llama.cpp's own code and returns llama.cpp's own output.
- **Easy to extend.** A llama.cpp feature that the CLI already exposes is usable with zero or one line of code here (see "Adding a feature").
- **Platforms.** macOS arm64 (Metal) and Linux x64/arm64 (Vulkan) are supported with prebuilt binaries. CUDA is supported only by building from source. Intel Macs aren't supported: the package is GPU-only, and llama.cpp's Metal support targets Apple silicon. Other Unix-like systems (FreeBSD, etc.) can be built from a git checkout on a best-effort basis, since llama.cpp itself builds there. Windows isn't a target.
- **Prebuilt only; nothing is compiled at install or run time.** The published package contains finished binaries for every supported platform. It has no `install`/`postinstall` script, no build tooling among its runtime dependencies, never downloads anything, and never builds llama.cpp on the user's machine.
- **Platform-specific entry points.** `package.json` `"exports"` provides one subpath per platform (`llama-cpp-wrapper/darwin-arm64`, `llama-cpp-wrapper/linux-x64`, …). Each one loads its platform's addon with a single literal `require` and does no platform detection, so a bundler sees exactly one `.node` file and one directory of shared libraries to include.
- **Bundler-friendly packaging.** CommonJS, no `__dirname`/`__filename`, no `require.resolve`, and no dynamic `require` in the platform entry points. Native libraries resolve relative to the addon's own file, so the addon keeps working when a single-executable bundler extracts it, with its sibling libraries, to an arbitrary directory.
- **GPU-only.** Inference always runs on a GPU. If no usable GPU backend loads, or the arguments would put any part of the model, its KV cache, or its multimodal projector on the CPU, loading an engine fails with an error that says why. There's no silent CPU fallback and no partial offload. (The CPU backend library is still shipped, because llama.cpp needs it internally; see "GPU-only enforcement".)
- **Node.js ≥ 24.**

## Non-goals

- Anything llama.cpp's CLI/server doesn't do. Model-specific hacks (custom chat wrappers, custom tool-call grammars, template patching) are explicitly out of scope; if a model doesn't work in `llama-cli`, the fix belongs upstream.
- CPU inference, including partial offload (e.g. keeping MoE experts or some layers in system RAM). A model that doesn't fit on the GPU fails to load.
- An HTTP server, router mode, the web UI, model downloading, server-side tools/MCP, TTS/audio output, training, quantization, Windows.
- A JS-side reimplementation of any llama.cpp abstraction (no `LlamaText`, no chat-wrapper classes, no JS grammar builder).

## Requirements

The capabilities the first consumer needs, beyond the parity goals above. Each must be covered by an acceptance test (Phase 5).

**Models and loading**

- Load any GGUF llama.cpp can load, with: context size, KV cache quantization (e.g. `q8_0` for K and V), mmap/mlock control, GGUF metadata overrides, RoPE scaling (YaRN with factor and original context length), full GPU offload, an optional multimodal projector, and an optional MTP/draft head.
- Several models loaded at once in one process (a large chat model, a small utility model, an embedding model), each loaded and unloaded independently and repeatedly, for the life of a long-running process, without leaks or crashes. Unloading must actually return host and device memory.
- Loading can be cancelled. Unloading waits for, or aborts, in-flight work safely (tearing down under an in-flight decode must be impossible).

**Chat generation**

- Chat completion over a message history, rendered with the model's own chat template by llama.cpp (Jinja), with tools declared using a JSON-schema subset (string with optional enum, number, integer, boolean, array, object with required keys), and tool calls parsed by llama.cpp in the model's native format (e.g. Gemma 4's non-JSON call syntax, Harmony, Qwen XML-style calls).
- Assistant history turns carry reasoning text, visible text, and tool calls, and the caller decides which reasoning is kept in history (llama.cpp's `preserve_reasoning` template kwarg where supported).
- Reasoning control: on/off or effort level (via template kwargs), a token budget, and a budget message injected before the end-of-thinking tag when the budget runs out.
- Sampling per request: temperature, top-k, top-p, min-p, repeat/frequency/presence penalties, and DRY (multiplier, base, allowed length, last-n, sequence breakers).
- A response token cap. No context shift, ever: a prompt that doesn't fit fails with an error carrying the prompt's token count and the context size, and generation stops (it never shifts) when the context fills.
- Streaming deltas that distinguish reasoning text, visible text, and tool-call fragments, preserving their relative order within a response. A finish reason distinguishing natural stop, token cap, and tool calls.
- Abort, effective within one micro-batch during prompt processing and within one token during generation. An aborted generation's partial output is still available to the caller.

**Prompt measurement and caching**

- The exact token count of the prompt a chat request would evaluate (same template render, same tokenization), without generating. The token count of a plain text.
- KV-cache prefix reuse across consecutive requests on the same sequence, including on hybrid (recurrent + attention) and sliding-window models, which can only roll back to a context checkpoint. Checkpoints are taken at message boundaries; their count and spacing are configurable.
- Checkpoints at caller-chosen message boundaries, kept until replaced or invalidated.

**Constrained generation**

- Generation constrained by a JSON schema, or by a raw GBNF grammar, applied from the first generated token, continuing a prompt identical to the chat prompt (so the cached prefix is reused).

**Parallelism**

- A model serving a small pool of concurrent sequences (e.g. 2) for one-shot prompts at temperature 0, with a per-sequence context budget.
- A second engine on an already-loaded model's weights, with its own context, created and closed independently.

**Embeddings**

- Embedding a batch of texts (or token arrays) with the model's pooling, returning normalized vectors. Inputs can be truncated by the caller using the model's tokenizer.

**Multimodal**

- Images, audio, and video in user messages, for models with a multimodal projector, with whatever per-model preprocessing llama.cpp's `mtmd` applies. Video decoding uses llama.cpp's ffmpeg helper (a runtime `ffmpeg` binary; absent means video is unavailable, not an error elsewhere).

## Key finding: llama.cpp's CLI is a client of its server engine

As of the llama.cpp revision surveyed for this plan (`f5b4584`, December 2026), `llama-cli` no longer has its own inference loop. It starts `llama-server` on a thread and talks to it over a local HTTP port (`tools/cli/cli-server.h`). All of the behavior we want parity with lives in the server's engine, built as the static library `server-context` (`tools/server/`):

- `server_context`: loads the model from `common_params`, owns the `llama_context`, the slots (sequences), the prompt cache, context checkpoints, speculative decoding (including MTP via `common_speculative`), and multimodal chunk evaluation (via `mtmd`). `start_loop()` runs the engine; `terminate()` stops it.
- `server_routes`: the request layer. Each endpoint is a plain `std::function<server_http_res_ptr(const server_http_req &)>` member (`post_chat_completions`, `post_completions`, `post_chat_completions_tok`, `post_apply_template`, `post_tokenize`, `post_embeddings_oai`, `post_control`, …). These parse the OAI-compatible JSON (chat template application, tool-call grammar, reasoning-budget wiring from the template's thinking tags, sampling params), post tasks to the engine, and produce either a JSON body or a streaming `next()` generator. They have no dependency on the HTTP library; `server_http_req`/`server_http_res` are plain structs.
- Checkpoint placement is already what we need: the engine breaks prompt processing at user-message starts (from chat template spans) and a few tokens before the prompt's end, and keeps checkpoints per `--ctx-checkpoints`/`--checkpoint-min-step`.
- The reasoning budget is a sampler in `common/reasoning-budget.cpp`; the server wires its start/end tags from the chat template and its forced message from `--reasoning-budget-message` (or per request, `reasoning_budget_message`).
- Configuration is `common_params`, filled by `common/arg.cpp` from CLI arguments. Every CLI flag (`-c`, `-ctk`, `--mmproj`, `--spec-type draft-mtp`, `--reasoning-budget`, `--rope-scaling`, `--override-kv`, `--ctx-checkpoints`, `--embedding`, `--pooling`, `-np`, `--kv-unified`, …) is defined there once, including side effects like discovering an MTP sidecar file next to the model.

## Architecture

**The addon is an in-process `llama-server` without HTTP.** It links `server-context`, configures it with real llama.cpp CLI arguments parsed by `common/arg.cpp`, and invokes `server_routes` handlers directly with request bodies from JS, streaming their output back. This is the same seam llama.cpp's own CLI and unified `llama` app use, minus the socket.

```
JS caller
  │  engine.chat({ messages, tools, … })        (OAI-compatible JSON, exactly llama-server's schema)
  ▼
TypeScript layer (thin)                         typed sugar → argv; SSE frame parsing; delta accumulation; error mapping
  │  native.request(engine, 'chat_completions', bodyJson, onChunk, cancelFlag)
  ▼
Native bridge (node-addon-api, ~1–1.5k lines)
  │  builds server_http_req { body, should_stop }; calls routes.post_chat_completions(req)
  │  on a request thread; pumps res->next() chunks to JS via ThreadSafeFunction
  ▼
llama.cpp server-context (unmodified)           chat templates, parsing, sampling, slots, checkpoints, MTP, mtmd
  ▼
libllama / libggml / backends / libmtmd
```

Consequences:

- **New llama.cpp features are free.** A new CLI flag is reachable through the engine's argument list. A new request field (sampler, template kwarg, reasoning option) is reachable through the request body. A new model architecture or chat format just works.
- **Behavior can't drift.** Our requests go through the same parsing and the same engine as `llama-server` and `llama-cli`. The parity test (Phase 5) checks this end to end: same arguments, same request, same seed → same tokens as `llama-server` built from the same submodule.
- **The only internal surface we depend on** is: `server_context::{load_model, start_loop, terminate, get_meta}`, the `server_routes` constructor/`init_routes()`/handler members, `server_http_req`/`server_http_res`, and `common_params` parsing. These are C++ internals, not the stable C API, so they can change; the bridge confines them to two files (`engine.cpp`, `args.cpp`), and nightly CI against upstream `master` catches breakage before a release bump (Phase 7).

### Alternatives considered

- **Bind `llama.h` + `common` + `mtmd` directly and write our own generation loop** (node-llama-cpp's approach). Rejected: the slot loop, prompt-cache reuse, checkpoint placement and restore, the speculative/MTP draft-verify-accept cycle (with checkpointed draft state), multimodal chunk evaluation, and the glue between chat parsing and sampling all live in `server-context`. Reimplementing them is exactly the drift and lag we're escaping.
- **Spawn `llama-server` as a child process.** Perfect parity, but it adds a second executable to ship and keep in sync, a localhost port (or socket) that other local processes can reach, and another process lifecycle to manage. The in-process engine gives the same parity without those costs.
- **Use `server_response_reader`/`server_task` directly instead of route handlers.** Lower level than we need: the OAI parsing (template application, tool grammar, reasoning-budget tags) happens in the routes, and re-doing it would be drift again.

## Package layout

```
llama-cpp-wrapper/
    package.json
    THIRD_PARTY_LICENSES        -- llama.cpp, ggml, and vendored-library licenses (published)
    CMakeLists.txt              -- add_subdirectory(deps/llama.cpp) with our options; builds the addon target
    deps/llama.cpp/             -- git submodule, pinned to a release tag (bNNNN)
    patches/                    -- upstreamable patches applied at build time (target: zero; see "Upstream patches")
    scripts/
        build-native.mjs        -- dev/CI only: configure/build via cmake-js, apply patches, stage prebuilds/<platform>/
        check-prebuilds.mjs     -- prepublishOnly: every platform dir is present and complete
        bump-llama-cpp.mjs      -- moves the submodule to a tag, rebuilds, runs tests
    prebuilds/                  -- built by CI, published, never committed
        darwin-arm64/           -- llama-cpp-wrapper.node + every shared library it loads, and nothing else
        linux-x64/
        linux-arm64/
    src/native/
        addon.cpp               -- module init/exports, env cleanup hook
        backend.cpp/.h          -- process-wide llama_backend_init, backend loading from the addon's own dir
        args.cpp/.h             -- argv → common_params via common/arg.cpp (non-exiting), denylist
        gpu.cpp/.h              -- GPU-only enforcement: GPU device check, CPU-placement argument rejection
        engine.cpp/.h           -- Engine: common_params, server_context, server_routes, loop thread, close
        request.cpp/.h          -- Request: runs one route handler on its own thread, streams chunks, cancellation
        routes.cpp              -- the route table: name → server_routes member
    src/ts/
        api.ts                  -- makeApi(native): builds the public API around one native binding
        index.ts                -- "." entry: picks the host's platform, then delegates to makeApi
        darwin-arm64.ts         -- per-platform entries: makeApi(require('../prebuilds/darwin-arm64/llama-cpp-wrapper.node'))
        linux-x64.ts, linux-arm64.ts
        engine.ts               -- Engine class
        options.ts              -- typed EngineOptions → argv
        sse.ts                  -- SSE frame parser for streamed chunks
        chat-stream.ts          -- accumulates OAI chat deltas into an ordered result
        errors.ts               -- error types, mapped from llama.cpp's error JSON
        types.ts                -- request/response types (subset of llama-server's schema, open to extra fields)
    dist/                       -- compiled CommonJS + .d.ts (published, never committed)
    test/
        ts/                     -- pure TS unit tests (no native)
        native/                 -- integration tests against tiny GGUF models
        acceptance/             -- real-model suite (manual / self-hosted runner)
```

## Native bridge design

### Backend initialization (`backend.cpp`)

- Once per process, ref-counted across Node environments: `llama_backend_init()`, `llama_numa_init()` (default strategy), and backend loading. Never freed while any engine is alive; `llama_backend_free()` runs from the env cleanup hook after all engines have closed.
- Built with `GGML_BACKEND_DL=ON`, so compute backends are shared libraries loaded at runtime. The addon finds its own directory with `dladdr()` on one of its own symbols and calls `ggml_backend_load_all_from_path(dir)`. No path is passed from JS and no environment variable is read, so the addon works wherever its directory is extracted.
- `libllama`, `libggml-base`, `libmtmd` are shared libraries next to the `.node` file, found via an rpath of `$ORIGIN` (Linux) / `@loader_path` (macOS). Everything the addon needs is in one flat directory. On Linux the rpath is emitted as `DT_RPATH` (`--disable-new-dtags`), which takes precedence over `LD_LIBRARY_PATH`, so another llama.cpp installation on the library path is never picked up.
- llama.cpp's own `GGML_BACKEND_PATH` variable (an out-of-tree backend library to load in addition) is still honored by ggml's backend loading; the GPU-only checks apply to whatever devices it adds.
- Two copies of this package in one process (from different directories) don't work: the dynamic loader reuses already-loaded libraries with the same SONAME, so the second addon would run against the first copy's libraries.
- Logging: llama.cpp's own logging (stderr by default; `--log-file`, `--log-verbosity`, `--log-disable`, `--log-colors` etc. apply through the engine's arguments). There's no JS log callback in the first version.

### Arguments (`args.cpp`)

- An engine is configured by an argv array, exactly as for `llama-server`, parsed with `LLAMA_EXAMPLE_SERVER` so every server/CLI flag is accepted. As in `llama-server`, `LLAMA_ARG_*` environment variables and llama.cpp's `config.ini` files also apply.
- Parsing is serialized by a process-wide mutex: some option handlers touch process-global state (the logger's verbosity and log file, a static list of buffer-type names used by `--override-tensor`, the backend registry). `LLAMA_ARG_*` variables are read with `getenv` on the load thread, so callers shouldn't change `process.env` while an engine is loading (glibc's environment isn't thread-safe).
- `common_params_parse()` calls `exit()` on `--help`, `--completion-bash`, and on non-`invalid_argument` exceptions, which would kill the host process. The fix is an upstreamable patch exposing a non-exiting variant (returning an error string), rather than reimplementing the parse loop (which would lose env-var handling and post-processing such as MTP sidecar discovery).
- Options that print something and exit (`--help`/`--usage`, `--version`, `--completion-bash`, `--list-devices`, `-cl`/`--cache-list`) are reported as errors by the non-exiting parser (patch 1), wherever they come from: argv, `LLAMA_ARG_*` environment variables, or llama.cpp's user/system `config.ini`. A small denylist rejects download sources (`-hf`, `-hfd`, `-mu`, `--*-url`) before parsing. The addon is built without HTTPS support, so models are always local files. Server networking flags (`--port`, `--host`, `--api-key`, …) are harmless and simply ignored.

### GPU-only enforcement (`gpu.cpp`)

The package never runs inference on the CPU. That's enforced in three places, all before any weights are loaded, and each failure is a `NoGpuError` (a `LlamaCppError` subclass) whose message says exactly what's wrong.

1. **A GPU must exist.** After backend loading, the addon enumerates `ggml_backend_dev_*` and requires at least one device of type `GGML_BACKEND_DEVICE_TYPE_GPU` or `GGML_BACKEND_DEVICE_TYPE_IGPU` (Metal reports `GPU`; Vulkan reports `GPU` or `IGPU`, and already ignores software drivers like lavapipe). `CPU` and `ACCEL` (e.g. BLAS) devices don't count. If none is found, the error lists the backend libraries that loaded, and those that failed to load with their `dlerror()` text (e.g. "`libggml-vulkan.so`: `libvulkan.so.1`: cannot open shared object file"), so a missing driver or Vulkan loader is obvious. This check runs on every `loadEngine()`, not at `require()` time, so merely importing the package never fails.
2. **Everything is offloaded.** The addon appends `-ngl all` (and `-ngld all` for a draft model) after the caller's arguments, so it always wins. It rejects the configurations whose only purpose is placing work on the CPU: `-ngl`/`--gpu-layers` and `-ngld` with any value other than `all`, `--cpu-moe`/`--n-cpu-moe` and their draft variants, `--override-tensor` (and the draft variant) with a CPU buffer type, `--device none` or a CPU device, `--no-kv-offload`, `--no-mmproj-offload`, and `--no-op-offload`. These checks run on the parsed `common_params`, not on argv, so environment variables and `config.ini` can't bypass them.
3. **The model must fit.** With full offload forced, a model plus context that doesn't fit in GPU memory fails to load with llama.cpp's own allocation error, wrapped in a `LlamaCppError` that names the model and the requested context size. `--fit` can still shrink the arguments the caller left unset (such as the context size), but it can never move layers to the CPU, because the layer count is always set.

The CPU backend library itself still ships and loads, because llama.cpp requires it for host buffers and host-side work (sampling, multimodal preprocessing). These checks keep weights, KV cache, and the projector on the GPU; an individual operation that the GPU backend doesn't implement (e.g. flash attention with a KV cache type it can't handle) is still scheduled on the CPU by ggml, as in `llama-server`.

### Engine (`engine.cpp`)

- `Engine.load(argv)` runs on a dedicated thread: check for a GPU, parse args (with the GPU-only rules above), set `load_progress_callback` (returns `false` once the JS-side abort flag is set, which cancels the load inside llama.cpp), `server_context::load_model(params)`, construct `server_routes(params, ctx)`, `init_routes()`, `update_meta()`, then start `start_loop()` on the engine's loop thread. Resolves with `get_meta()` serialized to JSON (context size per slot, modalities, chat-template capabilities, vocab and training-context facts).
- `Engine.close()`: marks the engine closing (new requests fail), sets every in-flight request's stop flag, calls `server_context::terminate()` (which unblocks the loop and errors waiting readers), joins request threads and the loop thread, then destroys routes and context, freeing model, contexts, KV cache, checkpoints, and the mtmd context. Runs on its own thread; resolves when memory has been returned. Idempotent.
- Multiple engines per process are independent: each owns its model, loop thread, and slots. GPU contention between them is the caller's concern.
- An `Engine` that's garbage-collected without `close()` is closed on a background thread by its finalizer; the env cleanup hook closes and joins any remaining engines before process teardown, so llama.cpp is never torn down by static destructors mid-decode.
- The server's own idle "sleep" mode (`--sleep-idle-seconds`) is rejected: callers unload by closing the engine. (Closing during a wake-up can hang in llama.cpp's sleep wait, and a failed reload after sleeping aborts the process.)

### Requests (`request.cpp`, `routes.cpp`)

- `request(engine, routeName, bodyJson, onChunk) → { promise, cancel }`. The route table maps names to `server_routes` members (`chat_completions`, `completions`, `chat_completions_count_tokens`, `apply_template`, `tokenize`, `detokenize`, `embeddings`, `control`, `props`, `slots`), one line each.
- Each request runs on its own native thread (never the libuv threadpool: requests block for minutes). It builds a `server_http_req` whose `should_stop` reads the request's atomic cancel flag, calls the handler, then either resolves with `{ status, body }`, or, for a streaming response, loops on `res->next(chunk)` and delivers each chunk to `onChunk` through a `Napi::TypedThreadSafeFunction`, resolving when the stream ends. `res->on_complete()` runs before the request is released.
- Cancellation sets the flag; llama.cpp's reader notices and cancels the task, and the stream ends. Phase 0 measures the latency (the reader polls `should_stop` on an interval, and a slot is released at the next `update_slots()` iteration) and tunes it if it exceeds one micro-batch.
- No C++ exception crosses a thread or the N-API boundary: every thread entry point catches `std::exception` and turns it into a rejected promise. `GGML_ABORT` inside llama.cpp still aborts the process; that's upstream behavior, and the lifecycle tests make sure we never cause one.

## TypeScript layer

The TS layer is deliberately small. Request and response bodies are llama-server's OAI-compatible JSON, unchanged.

```ts
// Every entry point ("." and each platform subpath) exports the same API:
export const llamaCppBuild: string; // e.g. "b8xxx (f5b4584)"
export function loadEngine(options: EngineOptions, signal?: AbortSignal): Promise<Engine>;
export type { Engine, EngineOptions, ChatRequest, ChatResult /* … */ } from './types';

export interface Engine {
	readonly meta: EngineMeta; // from server_context::get_meta()
	chat(body: ChatRequest, options?: RequestOptions): Promise<ChatResult>;
	complete(body: CompletionRequest, options?: RequestOptions): Promise<CompletionResult>;
	countChatTokens(body: ChatRequest): Promise<number>;
	applyTemplate(body: ChatRequest): Promise<string>;
	tokenize(text: string, options: { addSpecial: boolean; parseSpecial: boolean }): Promise<number[]>;
	detokenize(tokens: ReadonlyArray<number>): Promise<string>;
	embed(inputs: ReadonlyArray<string | ReadonlyArray<number>>): Promise<Float32Array[]>;
	endReasoning(completionId: string): Promise<void>; // POST /control { action: "reasoning_end" }
	request(route: RouteName, body: unknown, options?: RequestOptions): Promise<unknown>; // escape hatch
	close(): Promise<void>;
}

export interface RequestOptions {
	readonly signal?: AbortSignal;
	readonly onChunk?: (chunk: ChatCompletionChunk) => void; // raw OAI deltas, as llama-server streams them
}
```

- **`EngineOptions`** is `{ args: string[] }` plus optional typed sugar for the flags in the requirements (`model`, `contextSize`, `cacheTypeK`/`cacheTypeV`, `loadMode` (mmap/mlock/direct I/O, llama.cpp's `--load-mode`), `mmproj`, `parallel`, `kvUnified`, `embedding`, `pooling`, `speculative`, `ropeScaling`, `overrideKv`, `contextCheckpoints`, `checkpointMinStep`, `reasoningBudget`, `reasoningBudgetMessage`, `chatTemplateKwargs`). `options.ts` only maps each to its flag; it never interprets or validates values, because llama.cpp does. `args` are appended last, so they win.
- **`chat()`** always streams internally and accumulates the deltas (`chat-stream.ts`) into `{ id, parts, toolCalls, finishReason, usage, timings }`, where `parts` is the ordered sequence of `{ type: 'reasoning' | 'content', text }` runs as the model produced them (OAI's final message would collapse that order). If the signal aborts, it rejects with an `AbortError` whose `partial` holds everything accumulated so far.
- **Errors.** llama.cpp's error JSON maps to `LlamaCppError { status, type, message }`, with subclasses only where a caller branches today: `ContextSizeExceededError { promptTokens, contextSize }` for `exceed_context_size_error`, and `NoGpuError` when an engine can't run entirely on a GPU. Everything else stays a plain `LlamaCppError`.
- **Types** cover the fields the requirements use and are open (`[key: string]: unknown`) so new llama.cpp fields pass through without a release of this package.

## Requirement → llama.cpp mechanism

| Requirement | Mechanism (no code in this package unless noted) |
| --- | --- |
| Context size, KV quantization, mmap/mlock, full GPU offload | `-c`, `-ctk`/`-ctv`, `--load-mode`; `-ngl all` (forced by this package) |
| Metadata overrides, YaRN | `--override-kv`, `--rope-scaling yarn --rope-scale N --yarn-orig-ctx N` |
| Chat templates, tool calls, reasoning parsing | `--jinja` (default) + `common/chat.cpp`, `common/chat-peg-parser.cpp`, `common/parsers/*` |
| Thinking on/off, effort, preservation | `-rea on|off`, `--reasoning-effort`, `--reasoning-preserve`, `chat_template_kwargs` per request |
| Reasoning budget + message | `--reasoning-budget`, `--reasoning-budget-message`; per request `reasoning_budget_tokens`, `reasoning_budget_message` |
| Sampling, DRY | per-request `temperature`, `top_k`, `top_p`, `min_p`, `repeat_penalty`, `dry_*` |
| Token cap, no context shift, overflow error | `max_tokens`/`n_predict`; context shift off by default; `exceed_context_size_error` |
| Exact prompt token count | `post_chat_completions_tok` (count tokens) and `post_apply_template` |
| Prefix reuse, hybrid/SWA checkpoints | slot prompt cache (`cache_prompt`, `id_slot`), `--ctx-checkpoints`, `--checkpoint-min-step`, `--cache-ram` |
| Named checkpoints at chosen messages | per-request `checkpoints: [{ after_message, name }]`, `--ctx-checkpoints-named` (patch 0014) |
| A second engine on loaded weights | `server_context::load_model(params, model)` + `release_model()` (patch 0015); the model's shared ownership and argument checks (this package) |
| JSON schema / GBNF from the first token | `post_completions` with `prompt` = rendered chat prompt, plus `json_schema` or `grammar` |
| Concurrent one-shot sequences | `-np N` (optionally `--kv-unified`, `--kv-unified-per-slot`) |
| Embeddings | `--embedding --pooling …`, `post_embeddings_oai` (`embd_normalize`) |
| Multimodal | `--mmproj`; image/audio/video content parts; video via `MTMD_VIDEO` + runtime ffmpeg |
| MTP | `--spec-type draft-mtp` (sidecar discovery in `common/arg.cpp`) |
| Abort with partial output | request cancel flag → `should_stop`; TS keeps streamed deltas (this package) |
| Load cancel, safe unload | `load_progress_callback`; `terminate()` + joins (this package) |

## Build and packaging

### Building (developers and CI only)

- **Build system:** `cmake-js` (a devDependency, used only by `scripts/build-native.mjs`) driving our `CMakeLists.txt`, which `add_subdirectory`s the submodule with: `LLAMA_BUILD_COMMON=ON`, `LLAMA_BUILD_TOOLS=ON` restricted to the `server-context` and `mtmd` targets (the addon depends on them; nothing else is built), `LLAMA_BUILD_SERVER`'s HTTP pieces off where separable, `LLAMA_BUILD_TESTS/EXAMPLES/APP/UI=OFF`, `LLAMA_OPENSSL=OFF` (no downloads), `BUILD_SHARED_LIBS=ON`, `GGML_BACKEND_DL=ON`, `GGML_NATIVE=OFF` with `GGML_CPU_ALL_VARIANTS=ON`, `MTMD_VIDEO=ON`. The CPU backend is still built even though inference never runs on it: llama.cpp always loads it for host-side buffers, and for the small amount of work that stays on the host (e.g. sampling, and image/audio preprocessing in `mtmd`). Building all of its variants keeps that work fast on any CPU, at a few MB each. Phase 1 confirms which `tools/server` sources `server-context` pulls in and whether any need excluding.
- **macOS:** `GGML_METAL=ON`, `GGML_METAL_EMBED_LIBRARY=ON` (no `.metallib` file to locate at runtime); arm64 only. Minimum deployment target set explicitly; ad-hoc codesign of the `.node` and dylibs.
- **Linux:** built in an old-glibc container so the binaries run on older distributions. Prebuilds include the CPU backends (all variants) and Vulkan (`GGML_VULKAN=ON`), built with the Vulkan headers and loader in the build container (ggml builds its own shader compiler, shaderc, from source, which needs network access during the build). musl isn't provided.
    - **Vulkan's runtime requirements:** `libggml-vulkan.so` links against the system's Vulkan loader (`libvulkan.so.1`) and uses the GPU vendor's installed driver. Neither is shipped. On a machine without them, the Vulkan backend fails to load, and loading an engine then fails with the error described in "GPU-only enforcement".
    - **Which GPU runs the work** is llama.cpp's normal device selection; `--device` in the engine's arguments picks a specific GPU. Software Vulkan drivers (e.g. Mesa's lavapipe, which runs on the CPU) are already ignored by llama.cpp's Vulkan backend, so they never count as a GPU.
- **CUDA (build from source only):** `npm run build:native -- --cuda` adds `GGML_CUDA=ON` and stages `libggml-cuda.so` beside the addon in `prebuilds/<host-platform>/`, alongside the CPU and Vulkan backends. The same entry points then load it, with no code differences. It needs the CUDA toolkit on the build machine, and a compatible NVIDIA driver and CUDA runtime on the machine that runs it. CUDA is never published: its runtime libraries and per-GPU-generation kernels would add hundreds of megabytes to every install, on every platform. Other GPU backends llama.cpp supports (ROCm/HIP, SYCL) work the same way through the build script's pass-through of CMake options, without being part of the supported set.
- **Output:** `scripts/build-native.mjs` builds for the host and stages the result into `prebuilds/<platform>-<arch>/`: `llama-cpp-wrapper.node` plus every shared library it loads (`libllama`, `libggml-base`, `libmtmd`, and the `libggml-*` backends), with their rpaths set to `$ORIGIN`/`@loader_path`. Each platform directory holds that platform's files and nothing else, so a bundler can safely take "the `.node` file and every shared library beside it".
- **Other Unix:** build from a git checkout with `npm run build:native`, which stages into `prebuilds/<host-platform>/`. Use the `"."` entry point there (see below). Nothing is published for these platforms.

### Published package

The published package is one npm package containing compiled JS, type declarations, and every platform's prebuilt binaries. This is the same layout `better-sqlite3` and `libripgrep` use. Installing it runs nothing.

```jsonc
{
	"name": "llama-cpp-wrapper",
	"type": "commonjs",
	"main": "dist/index.js",
	"types": "dist/index.d.ts",
	"exports": {
		".": { "types": "./dist/index.d.ts", "default": "./dist/index.js" },
		"./darwin-arm64": { "types": "./dist/darwin-arm64.d.ts", "default": "./dist/darwin-arm64.js" },
		"./linux-x64": { "types": "./dist/linux-x64.d.ts", "default": "./dist/linux-x64.js" },
		"./linux-arm64": { "types": "./dist/linux-arm64.d.ts", "default": "./dist/linux-arm64.js" },
		"./package.json": "./package.json"
	},
	"files": ["dist/**", "prebuilds/**", "THIRD_PARTY_LICENSES"],
	"engines": { "node": ">=24" },
	"os": ["darwin", "linux"],
	"cpu": ["x64", "arm64"],
	"dependencies": {},
	"scripts": {
		"prepare": "tsc",
		"build:native": "node scripts/build-native.mjs",
		"prepublishOnly": "node scripts/check-prebuilds.mjs"
		// no install/postinstall scripts, ever
	}
}
```

- **Platform entry points** (`src/ts/<platform>.ts`) are each two lines: a literal `require('../prebuilds/<platform>/llama-cpp-wrapper.node')`, passed to `makeApi()`. They do no platform detection, and nothing else in their `require` graph loads a `.node` file. A bundler resolves one entry point, statically finds one addon, and copies the shared libraries beside it.
- **The `"."` entry point** is for ordinary use without a bundler. It checks `${process.platform}-${process.arch}` against the supported list, throws a clear "unsupported platform" error otherwise, and requires `../prebuilds/${platformArch}/llama-cpp-wrapper.node`. That's a dynamic require, which is fine in this entry point because single-executable builds use the platform subpaths instead.
- **`files`** publishes only `dist/`, `prebuilds/`, and the third-party licenses (npm adds `package.json`, `README.md`, and `LICENSE` automatically). The llama.cpp submodule, native sources, patches, scripts, and tests aren't published, because nothing is built after install. `src/` isn't published either, since `dist/` carries the `.d.ts` types.
- **`dependencies` is empty.** `node-addon-api` is header-only and only needed at build time, so it's a devDependency, as are `cmake-js` and `typescript`.
- **One binary per platform covers every Node ≥ 24.** Node-API is ABI-stable across Node versions, so binaries aren't keyed by Node version. The addon targets `NAPI_VERSION` 10, which Node 24 supports. `engines.node` is `>=24`, and CI tests on Node 24 and the current release.
- **Release flow:** a CI matrix builds each platform on a native runner (macOS arm64, Linux x64, Linux arm64) and uploads its `prebuilds/<platform>/` directory as an artifact. A single release job downloads all of them into `prebuilds/`, runs `tsc`, runs `check-prebuilds.mjs`, and runs `npm publish`. `check-prebuilds.mjs` checks that every supported platform directory exists, contains the `.node` file and the expected libraries, and has no stray files. It also checks that the binaries' rpaths reference only `$ORIGIN`/`@loader_path` and system libraries, never the build machine's paths. A publish can't proceed with a platform missing.
- **Size budget:** all platforms ship in one tarball, so its size is tracked in CI. The Metal library is embedded, and the CPU-variant libraries are a few MB each. The Vulkan backend, with its precompiled shaders, is expected to be the largest part (likely tens of megabytes per Linux architecture); Phase 1 measures it, and CI flags any jump in the tarball's size between releases.
- **Versioning:** the package's semver is its own API version; the llama.cpp build number is exported as `llamaCppBuild`. Releases bump the submodule to a llama.cpp release tag, never an arbitrary commit.

## Upstream patches

`patches/` holds patches applied to the submodule at build time. Each must be small, upstreamable, and submitted upstream when added; the goal is an empty directory. Expected at the start:

1. A non-exiting `common_params_parse` variant, so bad arguments return an error instead of calling `exit()`. Options that print and exit (`--version`, `--list-devices`, `--cache-list`) now set flags like `--help` does, so only `common_params_parse` prints and exits, and the non-exiting variant reports them as errors even when they come from a `config.ini`.
2. `server_prepare_params()`: the instance-side parameter adjustments that `llama-server` applies before loading a model, moved from `server.cpp` into `server-context` so embedders apply exactly the same ones.
3. Sub-second polling in `server_response_reader` (50 ms instead of 1 s), so a cancelled request releases its slot within one micro-batch during prompt processing. All callers move to a `std::chrono::milliseconds` timeout.
4. Argument parsing loads backends from the default search paths (the executable's directory and the current directory) only if none are loaded yet, as `llama_backend_init()` already does. Without it, `--device`, `--override-tensor`, and `--rpc` would load whatever `libggml-*` files happen to be in the host process's working directory next to the addon's own.
5. `server_context::load_model` chains the caller's `load_progress_callback` (it used to replace it), so a load can be cancelled.
6. `--fit` demotes llama.cpp's logs through a thread-local scope in `common_log_default_callback` instead of temporarily swapping the process-global logger, which crashed when two models were loading at once. (An embedder with its own logger then sees fit's logs undemoted; llama.cpp's own tools all use the default callback.)
7. Chat-template date formatting uses `localtime_r`/`localtime_s` instead of `std::localtime`, whose shared buffer is raced on when templates are applied on several threads (found with TSan).
8. The log verbosity threshold and JSON-lines flag are atomics, since argument parsing sets them while other engines' threads read them on every log call (found with TSan).
9. `server_queue::start_loop()` sets its idle timer under the queue's mutex, since a request can be posted from another thread before the loop starts (found with TSan).
10. The Vulkan backend resets its device-lost diagnostics only with serialized submissions, the only mode that records or reads them, since contexts on one device compute concurrently (found with TSan).
11. mtmd's logger state is atomic, and measuring a projector's memory mutes logging on its own thread instead of swapping the process-wide logger out and back, which interleaved between concurrent loads and could leave mtmd's logging silenced for good (found with TSan).
12. The Vulkan backend sets the device state that contexts read without its lock (whether flash attention's sparse-index compaction uses subgroups, the matmul tile selectors and size enables, the FWHT rows per workgroup) only when it creates the device; it used to rewrite them on every lazy pipeline load while other contexts on the device read them (found with TSan and review).
13. `common_json_error` has an out-of-line destructor and default visibility, so its type info is a single exported copy. It was defined only in its header, so on macOS each library had a private copy, and an embedder's `catch (const common_json_error &)` never matched one thrown in `libllama-common`: a body that isn't JSON came back as a 500 instead of a 400.
14. Named context checkpoints: a chat request's `checkpoints` field names the end of chosen messages, whose checkpoints are kept past `--ctx-checkpoints`' eviction (up to `--ctx-checkpoints-named` names per slot) until replaced or invalidated, and survive the prompt cache.
15. `server_context::load_model` can use an already-loaded model it doesn't own, and `release_model()` gives up the one it loaded, so several server contexts share one model's weights.

Anything else Phase 0 uncovers (e.g. process-global state in `server-context` that breaks multiple engines per process) gets the same treatment: patch upstream, carry it temporarily, delete it when upstream lands.

## Adding a feature

The decision order, cheapest first:

1. **It's a llama.cpp CLI/server flag.** Nothing to do: pass it in `args`. Optionally add one line of typed sugar in `options.ts`.
2. **It's a request field** (a sampler, a template kwarg, a reasoning option). Nothing to do: put it in the body. Optionally add it to `types.ts`.
3. **It's a server route** (e.g. rerank, slot save/restore for persisting a prompt cache to disk across unloads). One line in `routes.cpp`, one method in `engine.ts`.
4. **It's in llama.cpp but not behind the server** (e.g. reading GGUF metadata without loading a model, listing backend devices and their free memory). A small function in `src/native/core/` that calls the upstream function (`gguf_init_from_file` with `no_alloc`, `ggml_backend_dev_memory`, …) and returns JSON, plus a TS wrapper. It calls upstream logic; it never re-implements it.
5. **llama.cpp can't do it.** Contribute it upstream. It doesn't go in this package.

## Testing

- **TS unit tests** (no native): options → argv, SSE parsing, delta accumulation (including interleaved reasoning/content and partial tool-call fragments), error mapping.
- **Native integration tests** with tiny GGUF models (cached in CI): load/close; chat (streaming and not); count tokens equals the prompt tokens the engine reports evaluating; tokenize/detokenize; completion with JSON schema and GBNF; embeddings; cancellation during prompt processing and generation; load cancellation; two engines at once; `-np 2` concurrent requests; every CPU-placement argument is rejected with `NoGpuError`. These tests need a real GPU, so they run on GitHub's macOS arm64 runners (Metal; Phase 1 confirms the runners expose a usable Metal device) and on a self-hosted Linux runner with a GPU (Vulkan). GitHub's GPU-less Linux runners only build, run the TS unit tests and packaging smoke tests, and check that loading fails loudly. There's deliberately no test-only CPU mode, because that would weaken the guarantee. On a GPU-less Linux development machine, the integration tests can still run on Mesa's software Vulkan device (lavapipe) by setting llama.cpp's `GGML_VK_VISIBLE_DEVICES` to select it; that exercises the real Vulkan backend, slowly.
- **Parity test:** for a fixed set of arguments and requests at a fixed seed, the addon's output tokens equal `llama-server`'s, built from the same submodule. This proves the bridge passes configuration and requests through unchanged.
- **Lifecycle stress** under ASan/UBSan and TSan builds (`LLAMA_SANITIZE_*`): hundreds of load → generate → close cycles; close during prompt processing, generation, MTP drafting, and multimodal encoding; GC without close; process exit with live engines. RSS (and, on Metal, `recommendedMaxWorkingSetSize` usage) returns to baseline after close.
- **Acceptance suite with real models** (manual, or a self-hosted runner with a GPU): Qwen3.5/3.6, Qwen4, Gemma 4, gpt-oss (Harmony), a hybrid model, an embedding model, a vision + audio model, and an MTP-capable model. Checks tool calls parse into structured calls, reasoning is separated from content, the budget message appears when the budget runs out, MTP drafts are accepted (acceptance rate > 0, speedup measured), multimodal inputs are understood, and prefix reuse on the hybrid model avoids re-evaluating history (via `timings.prompt_n`).
- **Packaging smoke test** per platform, run against the `npm pack` tarball before publishing:
    - Install it into an empty project with `--ignore-scripts=false`, and confirm that nothing compiles or downloads (install must work offline, with no compiler on the machine).
    - Load both `"llama-cpp-wrapper"` and `"llama-cpp-wrapper/<platform>"` on Node 24 and the current Node release.
    - Copy `prebuilds/<platform>/` to a random temp directory, then `require` the copied `.node` directly and load a model, which proves backend loading depends only on the addon's own location.
    - Check the tarball contains only the paths that `files` allows.
    - On Linux, load a model in a container with no Vulkan loader installed, and confirm loading fails with `NoGpuError`, naming the Vulkan backend's load failure.
- **Vulkan on real GPUs** (manual, or a self-hosted runner): run the native integration tests on at least one NVIDIA and one AMD or Intel GPU with the published Linux build, and confirm the model actually runs on the GPU (llama.cpp's device and offload log lines).

## Implementation phases

Each phase is a reviewable chunk; when one lands, its section gets a `> **Status: implemented (awaiting review).**` blockquote.

### Phase 0 — Spike: embed `server-context` without HTTP

A throwaway C++ harness (no Node) linked against the submodule's `server-context`:

- Load a tiny model from an argv; call `post_chat_completions` directly with a streaming body; read chunks; cancel mid-prompt and mid-generation; `terminate()`; destroy; repeat 100 times.
- Two `server_context` instances alive at once. Look for process-global state in `tools/server/` (e.g. the file-static stream session manager in `server-stream.cpp`, which only `server.cpp`'s `main` starts) and confirm routes work without it.
- Measure cancellation latency, and find where `polling_interval_seconds` comes from.
- Confirm: a `post_completions` request whose prompt is the `post_apply_template` output reuses the chat request's cached prefix on the same slot; checkpoints land at message boundaries on a hybrid model; the count-tokens route equals the evaluated prompt size; behavior when generation reaches the end of the context with context shift off.
- Decide the weight-sharing question (see "Open questions").
- Confirm Qwen4 is supported in the pinned revision. The surveyed tree only has an experimental `qwen4exp` architecture; the pin must include Qwen4's final architecture and chat-format parser.

Exit: a written note of results, the list of required upstream patches, and either confirmation of this architecture or the specific blocker.

> **Status: done (reviewed clean).**
>
> Results (pinned revision `b13298` / `4b6414f`, CPU build on linux-arm64; the spike was a throwaway harness and isn't kept):
>
> - **Architecture confirmed.** A harness that parses argv, constructs `server_routes`, calls `load_model()`, runs `start_loop()` on a thread, and invokes route handlers directly with `server_http_req { body, should_stop }` works with no HTTP code. 100 cycles of load → streamed chat → cancel mid-generation → cancel mid-prompt → `terminate()` → destroy ran cleanly (peak RSS 77 MB after 10 cycles, 93 MB after 100; Phase 5's sanitizer and memory-return checks must explain the growth). Two engines in one process ran concurrent chats correctly.
> - **Process-global state.** The only file-static state on the request path is `server-stream.cpp`'s session manager, and it's used only when a request carries an `X-Conversation-Id` header. The bridge never sends headers, so it's never touched and its GC thread isn't needed.
> - **`server_prepare_params` lives in `server.cpp`**, not in `server-context`, yet it applies adjustments every instance needs (auto `-np` → 4 unified slots, embedding batch = ubatch, encoder-decoder → 1 slot, `--kv-unified-per-slot` pool sizing, model alias). Patch 2 moves it into `server-context`.
> - **Cancellation latency.** Readers poll `should_stop` only when `recv_with_timeout` times out (`HTTP_POLLING_SECONDS = 1`); waking the condition variable doesn't help, because the loop re-waits until the deadline. Measured on a 4.4k-token prompt with 256-token micro-batches: unpatched, the handler returned 300–815 ms after the stop flag; with patch 3 (50 ms polling), 8–27 ms, and the slot was free for the next request within the current micro-batch. During generation every token wakes the reader, so cancellation there is already per-token.
> - **Prefix reuse across chat → completion.** A `post_completions` request whose `prompt` is `post_apply_template`'s output (same `chat_template_kwargs`, same `id_slot`) reused 39 of 40 prompt tokens (one must always be evaluated), and its `json_schema` constrained output from the first token.
> - **Token counting.** `post_chat_completions_tok` returned exactly the chat request's `usage.prompt_tokens`.
> - **Hybrid checkpoints (LFM2-350M).** Consecutive turns re-evaluated only the new turn. After editing an earlier assistant message, the request rolled back to the checkpoint at that message boundary (reused 180 of 211 tokens); with `--ctx-checkpoints 0` it re-evaluated all 211.
> - **Context limits.** With context shift off (the default), generation that reaches the end of the context stops with `finish_reason: "length"`; a prompt that doesn't fit fails with `exceed_context_size_error` carrying `n_prompt_tokens` and `n_ctx`. Handlers throw on malformed JSON (`llama-server` maps that in its HTTP-layer `ex_wrapper`), so the bridge must map exceptions the same way.
> - **More exiting flags.** `-cl`/`--cache-list` also calls `exit()`; it joins the denylist.
> - **Build number.** A shallow submodule checkout makes llama.cpp report build `b1`; the build passes `-DLLAMA_BUILD_NUMBER` from the submodule's tag.
> - **Qwen4.** Neither `b13298` (the newest release) nor `master` has Qwen4's final architecture yet, only `qwen4exp`. This needs no code here: it arrives with the submodule bump that includes it.
> - **Weight sharing (open question 1).** Can't be measured on Metal in this environment. Decision: (a) is the supported pattern (one engine, several `-np` slots, optionally `--kv-unified`); (b) works today wherever mmap sharing applies and is measured by the macOS acceptance run; (c) is deferred until a measured need exists.
> - **Update:** the decision became (c), once a consumer needed a utility engine with its own context size and lifetime next to a large main one: `EngineOptions.weightsFrom` (see `llama-cpp-wrapper-checkpoints-and-shared-weights-plan.md`).
> - **Testing without a hardware GPU.** llama.cpp's Vulkan backend ignores CPU-type devices by default, but `GGML_VK_VISIBLE_DEVICES` selects devices explicitly, and a selected software device (Mesa's llvmpipe/lavapipe) then reports as a GPU. Native tests on GPU-less Linux machines set it to use lavapipe: everything still runs through the real Vulkan backend, and the package itself still has no CPU mode.
>
> Required upstream patches: (1) non-exiting `common_params_parse`; (2) `server_prepare_params()` exposed from `server-context`; (3) sub-second result polling in `server_response_reader`; (4) argument parsing keeps already-loaded backends (found in review).

### Phase 1 — Package skeleton and build

- Repository, submodule pinned to a release tag, `patches/` with the args patch, `CMakeLists.txt`, `scripts/build-native.mjs` (cmake-js) staging into `prebuilds/<platform>/`, TS compile to CommonJS, the `package.json` described in "Published package" (`exports`, `files`, `engines`), lint/format, and CI building macOS arm64 and Linux x64 on Node 24.
- The addon exports only `llamaCppBuild` and a no-op `ping()`; backend loading via `dladdr` works from a copied directory.

> **Status: done (clean after seven review rounds).**
>
> - `ping()` loads the backends and returns the registered backend names, which the tests use to check backend loading (including from a copied directory, where `process.report`'s list of loaded shared objects confirms every llama.cpp library came from the copy).
> - Verified on linux-arm64 (Vulkan + all arm64 CPU variants): every staged binary has an rpath of `$ORIGIN` only and needs only system libraries (and `libvulkan.so.1` for the Vulkan backend). `libggml-vulkan.so` is 13 MB and the whole linux-arm64 directory 38 MB.
> - Verified on macOS arm64 too: every binary's only rpath is `@loader_path`, and `check-prebuilds.mjs` accepts the staged directory. Whether GitHub's macOS runners expose a usable Metal device is still to be confirmed on the first CI run.
> - The Vulkan backend builds shaderc as a nested CMake build; `build-native.mjs` caps its parallelism (`CMAKE_BUILD_PARALLEL_LEVEL`) and the outer job count by available memory, since compiling llama.cpp needs ~1.5 GB per job.
> - `scripts/fetch-test-models.mjs` downloads the tiny test models, pinned by revision and SHA-256.
> - `server-context` is a static library of all of `tools/server`'s engine sources (including `server-mcp.cpp` and `server-tools.cpp`); only the objects the addon references are linked, so nothing needed excluding.

### Phase 2 — Native bridge

- `backend.cpp`, `args.cpp` (with denylist), `gpu.cpp` (GPU-only enforcement), `engine.cpp` (load with progress-callback cancellation, loop thread, close, finalizer, env cleanup hook), `request.cpp` + `routes.cpp` (threaded requests, TSFN streaming, cancel flag).
- Native integration tests for load/close/request/cancel.

> **Status: done (clean after seven review rounds).**
>
> - The native layer exposes an `Engine` class: `load(args)` (resolves with the metadata JSON), `cancelLoad()`, `request(route, body, onChunk?)` → `{ promise, cancel }`, and an idempotent `close()`. Each runs on its own thread (load, loop, one per request, close); results reach JS through thread-safe functions. Rejections carry llama-server's `status` and `type` (plus `no_gpu_error`, and `abort` for a cancelled load). A request stopped by `cancel()` resolves with 499 (`abort`), one stopped by `close()` with 503 (`unavailable_error`); a cancel wins over a later close, and a request that finished before either keeps its result.
> - GPU-only rules are checked on the parsed `common_params` (so `LLAMA_ARG_*` variables and `config.ini` can't bypass them): an automatic layer count becomes "all", any explicit count is rejected, as are `--device none`, CPU devices, CPU tensor overrides (`-ot …=CPU`, `--cpu-moe`, `--n-cpu-moe`, `--n-cpu-ffn`), `--no-kv-offload`, `--no-op-offload`, `--no-mmproj-offload`, a CPU projector device, and `--moe-cache-cpu-share`. Download sources are rejected after parsing as well.
> - Found and fixed while testing:
>   - `--fit` swaps llama.cpp's process-global logger for one pointing at a stack object; two engines loading at once crashed. Patch 6 makes that log demotion thread-local (in `common_log_default_callback`), and the addon calls `common_init()` once, as `llama-server` does, which also makes `--log-verbosity` apply to llama.cpp's own logs.
>   - `server_context::load_model` replaced the caller's `load_progress_callback`, so loads couldn't be cancelled; patch 5 chains it.
>   - `process.exit()` skips Node's environment cleanup hooks, so engines kept decoding while C++ exit handlers destroyed state llama.cpp still used (function-local statics such as the Vulkan shader cache, and the GPU driver's own handlers): crashes or hangs at exit. Every engine is closed first, from a prepended `'exit'` listener and a `process.reallyExit` wrapper (installed once per Node environment, holding only native state); an `atexit` handler is the last resort.
>   - A worker exiting or being terminated with work in flight could abort the whole process (node-addon-api errors that couldn't be thrown); result delivery tolerates a dead environment and the addon builds with `NODE_API_SWALLOW_UNTHROWABLE_EXCEPTIONS`.
>   - `--sleep-idle-seconds` is rejected (a close during the wake-up could hang); patch 7 fixes a `localtime` race found with TSan.
> - Native integration tests run on Mesa's software Vulkan device here (`GGML_VK_VISIBLE_DEVICES=0`), covering load/close, streamed and plain requests, cancellation (generation, prompt, load), close during load and during requests, two engines at once, `-np 2`, every CPU-placement setting (also via environment variables), invalid and exiting arguments (also from `config.ini`), no-GPU failure, backends loaded only from the addon's own directory, GC without close, process exit (also mid-load, during the first request's shader compilation, via uncaught exceptions, other exit listeners, and `reallyExit`), and engines in workers that exit, throw, or are terminated with work in flight.

### Phase 3 — TypeScript layer

- `api.ts` (`makeApi`), the `"."` and per-platform entry points, `Engine`, `options.ts`, `sse.ts`, `chat-stream.ts`, `errors.ts`, `types.ts`. TS unit tests.

> **Status: done (clean after two review rounds).**
>
> - `Engine.close()` stops in-flight work and resolves once the native engine is closed and every in-flight request has settled. A request stopped by a signal rejects with `AbortError` (with `chat()`'s partial result); one stopped by `close()` rejects with a `LlamaCppError` of type `unavailable_error`, as does a load stopped by `close()`.
> - Unit tests cover the SSE parser, chunk accumulation, error mapping, option mapping, and `Engine` against a fake native engine; `test/native/api.test.ts` runs the public API against a real model.

### Phase 4 — Feature coverage

Wire and test each requirement, in this order (each is small, because the mechanism already exists upstream): chat with tools; reasoning effort/budget/message and `endReasoning`; token counting; structured output on the chat prompt; checkpoints and prefix reuse on hybrid/SWA models; `-np` concurrency; embeddings; multimodal (image, audio, video); MTP.

> **Status: done (clean after four review rounds).**
>
> - `test/native/features.test.ts` runs each requirement that a model small enough for CI can show, through the public API: Qwen3 0.6B for tool calls (and a tool-result round trip), reasoning on/off, the reasoning budget and its message, `endReasoning`, exact prompt token counts with tools, per-request sampling (DRY included), and a JSON-schema/grammar completion of the chat prompt that reuses its cached prefix; LFM2 (hybrid) for checkpoint rollback after an edited message; bge-small for embeddings (texts and token arrays); SmolVLM for images and video (a 1.7 KB solid-red MP4 fixture, decoded by a runtime `ffmpeg`; without one only that request fails); stories15M for concurrent slots, each with its own share of the context (an oversized prompt fails with `ContextSizeExceededError`, and a full context stops generation). `reasoning_effort: "none"` is shown on Qwen3.
> - `--context-shift` is rejected, like `--sleep-idle-seconds`. Named effort levels, SWA models, audio, and MTP need larger models; the acceptance suite (Phase 5) covers them.

### Phase 5 — Verification

- Parity test against `llama-server`; the acceptance suite with real models; the sanitizer and lifecycle stress suites; memory-return checks.

> **Status: done (clean after seven review rounds); verified on Linux arm64 (lavapipe) and macOS arm64 (Metal).**
>
> - `test/native/parity.test.ts` compares the addon with `llama-server` built from the same submodule: greedy chat, seeded sampling with DRY, a tool call, a schema-constrained completion, and token counts.
> - `test/stress/lifecycle.test.ts` (`npm run test:stress`) runs load → generate → close cycles, closes during prompt processing and generation, cancels loads at random points, and drops engines without closing them; it checks that RSS doesn't grow in both of two consecutive windows of cycles (on macOS, allocator pools and Metal caches keep filling for 50–100 cycles, in steps, then plateau), and that dropped engines' threads end.
> - `scripts/test-sanitized.mjs` (`npm run test:asan`, `test:tsan`, `test:ubsan`) builds with the sanitizer, runs the native and stress suites with its runtime preloaded into Node, and restores the release build. All three pass on Linux arm64 (GCC 15, lavapipe) and macOS arm64 (Apple clang 17, Metal), TSan with an empty suppressions file. On macOS the runtimes are kept in `DYLD_INSERT_LIBRARIES` (`strip_env=0`) so that tests' child processes inherit them. The races TSan found in llama.cpp are fixed by patches 8–12 (listed under "Upstream patches"), and child-process tests cover concurrent projector loads and two models sharing one GPU.
> - `test/acceptance/acceptance.test.ts` (`npm run test:acceptance`, configured by `LLAMA_CPP_WRAPPER_ACCEPTANCE`) checks real models' tool calls, reasoning, named effort levels, MTP (with a bundled MTP head, and with a separate draft file; drafts accepted, output unchanged, close while drafting), multimodal input, and prefix reuse on SWA and hybrid models, after a follow-up turn and after an edited last message (a rollback only a checkpoint allows). It passes on Linux and on Metal with Qwen3.5 2B (bundled MTP head; also the hybrid model) and Gemma 4 E2B (separate MTP file; also the SWA model); on Metal, MTP sped up generation 1.5× and 2.2×. With `--ctx-checkpoints 0` the prefix-reuse test fails on both, as it should. Named effort levels need a model whose template uses them (e.g. gpt-oss).
> - TODO: run the suites on real NVIDIA and AMD or Intel GPUs; report engines' native memory to V8 (`napi_adjust_external_memory`), so dropped engines are collected sooner.

### Phase 6 — Prebuilt binaries and distribution

- CI matrix on native runners: darwin-arm64 (Metal), linux-x64 (Vulkan), linux-arm64 (Vulkan), each uploading its `prebuilds/<platform>/` directory. A CI job also builds with `--cuda` on Linux x64 to keep the from-source CUDA path working, without publishing it.
- A release job assembles every platform into one package, runs `check-prebuilds.mjs` and the packaging smoke tests, then publishes. A from-source build on FreeBSD is tested in CI if a runner is available, but nothing is published for it.

> **Status: implemented (clean after seven review rounds); not yet run on GitHub.**
>
> - `ci.yml` builds and tests on macOS arm64 and Linux x64/arm64 (Linux in a GPU-less runner: build, unit tests, and the no-GPU failure), checks that release builds compile against the pinned Vulkan headers, and builds the CUDA backend from source on pushes to main.
> - `release.yml` runs on `v*` tags: it checks the tag against `package.json`, builds each platform (Linux in `manylinux_2_28` against pinned Vulkan-Headers), checks `NoGpuError` without a Vulkan loader, assembles the package, checks `THIRD_PARTY_LICENSES` is current, runs `check-prebuilds.mjs` (completeness, self-containment, glibc/libstdc++/macOS version floors) and `smoke-test.mjs`, and publishes (pre-releases under `next`).
> - `test/scripts/workflows.test.ts` parses each workflow strictly and snapshots it, since this repository's files have been corrupted by a faulty mount before.
> - No FreeBSD runner was available, so there's no FreeBSD build.

### Phase 7 — Upstream tracking

- `scripts/bump-llama-cpp.mjs`: move the submodule to a new release tag, rebuild, run the unit, integration, and parity tests.
- A scheduled CI job builds against llama.cpp `master` nightly and opens an issue when the bridge breaks, and another opens a bump PR for each new llama.cpp release tag. Target: a release within days of an upstream tag that adds something needed.
- `README.md` documents the "Adding a feature" order and the internal seams the bridge depends on.

> **Status: implemented (clean after seven review rounds); the workflows haven't run on GitHub yet.**
>
> - `scripts/bump-llama-cpp.mjs <tag>` moves the submodule, works out each patch's state with `scripts/patches.mjs` (upstream, broken, applied, pending), regenerates `THIRD_PARTY_LICENSES`, rebuilds, and runs the tests.
> - `upstream.yml` builds llama.cpp `master` nightly (skipping patches master already has) and keeps an `upstream-break` issue; and keeps one bump pull request for the latest release tag, which isn't replaced while it holds someone else's unmerged commits (a `bump-blocked` issue says so when no pull request shows it), with `bump-failed` issues for failed bumps.
> - The bump pull requests need the repository setting "Allow GitHub Actions to create and approve pull requests".

## Open questions

1. **Sharing weights between engines.** Resolved: (c), as `EngineOptions.weightsFrom` (patch 0015; see `llama-cpp-wrapper-checkpoints-and-shared-weights-plan.md`). `server_context::load_model` loads its own model, so a small utility workload can't borrow an already-loaded large model through a second engine. Options: (a) one engine with `-np` slots (plus `--kv-unified`/`--kv-unified-per-slot`) serving both workloads, (b) loading the same file twice with mmap, which shares memory on Apple-silicon Metal (host-mapped buffers) but duplicates VRAM on discrete GPUs, (c) an upstream change letting `server_context` adopt an existing `llama_model`. Phase 0 measures (b) on Metal and decides.
2. **A JS log sink.** llama.cpp logs to stderr (configurable by flags). If callers need logs routed into their own logger, that needs `llama_log_set` plus a `common_log` callback (likely an upstream patch). Deferred until there's a concrete need.
3. **Caller-chosen checkpoints.** Resolved: (a), as the `checkpoints` chat request field (patch 0014; see `llama-cpp-wrapper-checkpoints-and-shared-weights-plan.md`). Agents commonly compact their history by rewinding to a known position (e.g. the end of the system prompt and tool definitions, or the end of an earlier summary) and continuing from there with a new tail. On full-attention models any prefix is reusable, but hybrid and SWA models can only roll back to a context checkpoint, and those are placed automatically: at the start of the last user message, at earlier user messages at least `--checkpoint-min-step` apart, and 4 and 4 + `n_ubatch` tokens before the prompt's end. At most `--ctx-checkpoints` are kept per slot, with the oldest evicted first. So the position an agent wants to rewind to may never get a checkpoint, or loses it after enough turns, and the rewind re-evaluates the whole prompt. Options: (a) a request field naming the positions to checkpoint (by message index or token count) and keeping them from eviction, which needs an upstream change to the slot scheduler; (b) exposing llama-server's slot save/restore, which writes a slot's whole cache to a configured directory: it doesn't create a checkpoint at a chosen position, and it means file I/O; (c) a caller-side workaround: a request whose prompt ends at the wanted position gets a checkpoint 4 tokens before it, which is imprecise and still subject to eviction. (`--swa-full` makes SWA models fully rewindable at the cost of a full-size KV cache; recurrent state has no such option.)
