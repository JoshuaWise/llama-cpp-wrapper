# llama-cpp-wrapper

A Node.js native addon that runs [llama.cpp](https://github.com/ggml-org/llama.cpp)'s own server engine in-process, without HTTP. Requests and responses are exactly `llama-server`'s OpenAI-compatible JSON, so every model architecture, chat template, tool-call format, reasoning format, sampler, and multimodal input that llama.cpp supports works here with no code in this package.

- **Prebuilt, nothing compiled at install.** One package with binaries for macOS arm64 (Metal), Linux x64 and Linux arm64 (Vulkan). No install scripts, no downloads.
- **GPU-only.** Models, their KV caches, and multimodal projectors always run fully on a GPU. Loading fails with `NoGpuError` if that's impossible; there's no CPU fallback. (llama.cpp still runs host-side work such as sampling on the CPU.)
- **Node.js ≥ 24.**

## Usage

```js
const { loadEngine } = require('llama-cpp-wrapper');

const engine = await loadEngine({ model: 'Qwen3-8B-Q4_K_M.gguf', contextSize: 16384 });
try {
	const result = await engine.chat({
		messages: [{ role: 'user', content: 'What is the weather in Paris?' }],
		tools: [
			{
				type: 'function',
				function: {
					name: 'get_weather',
					parameters: {
						type: 'object',
						properties: { city: { type: 'string' } },
					},
				},
			},
		],
		temperature: 0.6,
		max_tokens: 1024,
	});
	console.log(result.parts); // [{ type: 'reasoning', text: '…' }, { type: 'content', text: '…' }]
	console.log(result.toolCalls, result.finishReason, result.usage);
} finally {
	await engine.close();
}
```

`loadEngine(options, signal?)` takes llama-server's command-line arguments (`args`) plus optional typed shorthands for common ones (`model`, `weightsFrom`, `contextSize`, `cacheTypeK`/`cacheTypeV`, `loadMode`, `mmproj`, `parallel`, `kvUnified`, `embedding`, `pooling`, `speculative`, `ropeScaling`, `overrideKv`, `contextCheckpoints`, `checkpointMinStep`, `namedCheckpoints`, `reasoningBudget`, `reasoningBudgetMessage`, `chatTemplateKwargs`). Any llama-server flag works in `args`; they come last, so they win. A few are rejected: anything that would place model work on the CPU (`-ngl` counts, `--cpu-moe`, `-ot …=CPU`, `--no-kv-offload`, …, rejected with `NoGpuError`), model downloads (`-hf`, `-mu`, …), `--context-shift` (a full context stops generation instead), and `--sleep-idle-seconds` (close the engine to free its memory). One default differs from llama-server's: special tokens written in message text (e.g. `<|im_start|>`) are read as text, so a message can't open a turn of its own. Prompts without such text tokenize exactly as in llama-server; a message with it is tokenized apart from the text around it, which can change a token or two at its edges (e.g. a SentencePiece space prefix). `--chat-input-special` (or `LLAMA_ARG_CHAT_INPUT_SPECIAL=1` in the environment) restores llama-server's behavior, and is required with `--no-jinja`, whose template engine can't tell message text apart.

MTP speculative decoding is `speculative: { type: 'draft-mtp' }` for a model whose file carries its MTP head (e.g. Qwen3.5 converted with the head), plus `speculative.draftModel` when the head is a separate file (e.g. Gemma 4's `mtp-*.gguf`); llama-server finds a separate head by itself only for `-hf` downloads, which this package rejects.

Hybrid (recurrent) models can only reuse a cached prefix that ends at a context checkpoint, and sliding-window models one that ends at a checkpoint or within the window of the cached prompt's end; the automatic checkpoints are evicted as a conversation grows (`contextCheckpoints` of them per slot). A chat request can name checkpoints that stay until a prompt diverges before them: `checkpoints: [{ after_message: 0, name: 'system' }]` keeps the state at the end of message 0, so a later request that keeps that message and continues with a new user message (e.g. an agent compacting its history) reuses it, even after the conversation moved to the prompt cache (`--cache-ram`). A checkpoint goes at the end of its message as it renders whatever follows it: where the prompt stops matching the same messages followed by any other user or assistant message (or one of the role of the request's next message), so the next turn, a compaction and a continuation of the same turn all reuse it. A name used again moves to its new position once its checkpoint is created there; until then (a request cancelled before reaching it, or a position already cached without a checkpoint, which can't get one) it stays where it was. A slot holds at most `namedCheckpoints` names (8 by default), and a request that would exceed that fails with a 400, so reuse a fixed set of names (e.g. `system`, `turn`) rather than new ones per turn. `request('slots')` lists each slot's checkpoints with their names. Models with full attention need no checkpoints: the field is validated, and otherwise has no effect.

`weightsFrom: engine` creates an engine on a loaded engine's model instead of loading one, with no second copy of the weights: it has its own context size, slots, KV cache types, checkpoints and request defaults (e.g. a two-slot utility engine next to a large-context main one), and is created without reading or copying any weights. It needs a context size (a nonzero `contextSize`, or `--kv-unified-per-slot` without `contextSize: 0`): the model isn't fitted to the memory left for it, as a model loaded with `--fit` is, so fit settings have no effect on it. It has no multimodal input or speculative decoding, even when the engine it shares has them, and its own prompt cache (`--cache-ram`, 8 GiB at most by default); a one-shot utility engine may want `--cache-ram 0`, and `--no-warmup` to skip the warm-up decode that takes most of its creation time. Settings of the model itself are rejected on it with a 400 naming the flag, unless they come from the environment (`LLAMA_ARG_*`) or llama.cpp's config files, which the shared engine got too (`-m`, `--mmproj`, `--lora`, `--control-vector`, `--override-kv`, `-ot`, `--load-mode`, speculative decoding, placement, …), and so is RoPE scaling (`ropeScaling`, `--rope-scale`, …), which with YaRN changes the model's recorded training context, as is sharing an engine loaded with `--lora`, `--control-vector` or any RoPE scaling setting, which apply per context. It inherits none of the shared engine's other settings (chat template, sampling defaults, alias, …). Either engine can close first: `close()` frees that engine's own memory, and the weights go with the last engine on them, so close every engine to unload a model. An engine on shared weights can share them in turn; a closed engine's can't be shared (`unavailable_error`).

An `Engine` has:

| Method                                       | Route                                        |                                                                                                                                                                                                                                                                   |
| -------------------------------------------- | -------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `chat(body, { signal, onChunk })`            | `/v1/chat/completions`                       | Streams internally; returns reasoning and content parts in order, tool calls, finish reason, usage, timings. Aborting rejects with an `AbortError` whose `partial` holds the output so far.                                                                       |
| `complete(body, { signal })`                 | `/completion`                                | Raw prompt; with `json_schema` or `grammar` for constrained output.                                                                                                                                                                                               |
| `countChatTokens(body)`                      | `/v1/chat/completions/input_tokens`          | The exact prompt size of a chat request.                                                                                                                                                                                                                          |
| `applyTemplate(body)`                        | `/apply-template`                            | The rendered chat prompt (continue it with `complete()` on the same `id_slot` to reuse the cached prefix).                                                                                                                                                        |
| `tokenize(text, opts)`, `detokenize(tokens)` | `/tokenize`, `/detokenize`                   |                                                                                                                                                                                                                                                                   |
| `embed(inputs)`                              | `/v1/embeddings`                             | Normalized vectors (load with `embedding: true`).                                                                                                                                                                                                                 |
| `endReasoning(id)`                           | `/control`                                   | Ends an in-flight completion's reasoning (the request needs `reasoning_control: true`).                                                                                                                                                                           |
| `request(route, body, opts)`                 | any of the above, plus `/props` and `/slots` | The escape hatch, by route name (`'chat_completions'`, `'props'`, …): raw bodies in, parsed JSON out.                                                                                                                                                             |
| `close()`                                    |                                              | Stops in-flight work and frees the engine's context (and the model, unless another engine shares it); resolves once that memory is returned and every in-flight request has settled. Requests it stops reject with a `LlamaCppError` of type `unavailable_error`. |

`gpuDevices()` lists the GPU devices engines can run on, each as `{ name, description, free, total, unifiedMemory }` with memory in bytes, e.g. to pick models that fit: `name` is what `--device` takes, and a device with `unifiedMemory` (an integrated GPU, or Apple silicon) shares the system's RAM, so its `total` (on a Mac, the GPU's recommended working set) isn't in addition to `os.totalmem()`. It's empty without a usable GPU.

Errors are `LlamaCppError { status, type, message }` (llama-server's error types), with `ContextSizeExceededError { promptTokens, contextSize }` for prompts that don't fit and `NoGpuError` when an engine can't run entirely on a GPU.

### Entry points

`require('llama-cpp-wrapper')` picks the host platform's binary. For bundlers and single-executable builds, import the platform's own entry point (`llama-cpp-wrapper/darwin-arm64`, `/linux-x64`, `/linux-arm64`): it loads exactly one `.node` file with a literal `require`, and that file finds its shared libraries next to itself, so its directory can be extracted anywhere.

### Linux requirements

The Vulkan backend needs the system's Vulkan loader (`libvulkan.so.1`) and a GPU driver; neither is bundled. Without them, loading fails with a `NoGpuError` naming the missing library. `--device` picks a specific GPU.

## Building from source

```sh
git clone --recurse-submodules https://github.com/JoshuaWise/llama-cpp-wrapper
cd llama-cpp-wrapper
npm ci
npm run build:native -- --server  # builds for the host, stages prebuilds/<platform>/, and builds llama-server
npm run build:native -- --cuda    # also builds the CUDA backend (needs the CUDA toolkit)
```

Other options: `--debug`, `--sanitize=address|thread|undefined`, `--server` (also builds `llama-server`, which `npm test`'s parity tests need), `--unpinned` (builds whatever commit `deps/llama.cpp` is at, e.g. master or a new release while updating patches), `--dry-run` (prints the CMake configuration), and `-- -DOPTION=value` to pass CMake options through. Other Unix-like systems can build this way too; use the `llama-cpp-wrapper` entry point there.

## Testing

```sh
npm run fetch-test-models   # tiny GGUF models, verified by SHA-256
npm test                    # unit tests, native integration tests, and parity with llama-server
npm run test:stress         # load/generate/close cycles, cancellation, memory return
npm run test:acceptance     # real models listed in the JSON file named by $LLAMA_CPP_WRAPPER_ACCEPTANCE
npm run test:asan           # also test:tsan, test:ubsan: the native and stress tests on a sanitizer build
```

The acceptance config lists whichever models you have, e.g. `{"chat": {"qwen3.5": "/models/Qwen3.5-9B-Q4_K_M.gguf"}, "mtp": {"gemma4": {"model": "/models/gemma-4-E2B-it.gguf", "draftModel": "/models/mtp-gemma-4-E2B-it.gguf"}}, "args": ["-c", "16384"]}`; see `test/acceptance/acceptance.test.ts` for every key.

The native tests need a GPU. On a Linux machine without one, install Mesa's software Vulkan driver (lavapipe) and select it with llama.cpp's own `GGML_VK_VISIBLE_DEVICES=0`: the tests then run through the real Vulkan backend, slowly. There's deliberately no CPU mode.

## Adding a feature

Cheapest first:

1. **It's a llama.cpp CLI/server flag:** pass it in `args`. Optionally add a typed shorthand to `src/ts/options.ts`.
2. **It's a request field** (a sampler, a template kwarg, a reasoning option): put it in the request body. Optionally add it to `src/ts/types.ts`.
3. **It's a server route:** one line in `src/native/routes.cpp`, its name in `RouteName` (`src/ts/types.ts`), one method in `src/ts/engine.ts`.
4. **It's in llama.cpp but not behind the server** (e.g. reading GGUF metadata without loading a model): a small native function that calls the upstream function and returns JSON, plus a TypeScript wrapper. It calls upstream logic; it never re-implements it.
5. **llama.cpp can't do it:** contribute it upstream.

## How it works

The addon links llama.cpp's `server-context` library, parses an engine's arguments with llama.cpp's own argument parser, and calls `server_routes` handlers directly with request bodies, streaming their output back through thread-safe functions. Each engine has a loop thread, and each request its own thread.

The bridge depends on these llama.cpp internals (not the stable C API), confined to `src/native/engine.cpp`, `args.cpp`, `request.cpp`, `routes.cpp`, `gpu.cpp`, `backend.cpp`, and `addon.cpp`:

- `server_context::{load_model, start_loop, terminate, get_meta}`, `server_context_meta`, and `server_prepare_params()`
- `server_routes`: its constructor, `update_meta()`, and the handler members (`server_http_context::handler_t`)
- `server_http_req` / `server_http_res` (`next()`, `on_complete()`), the `error_type` enum, `format_error_response()`, `json_value()`, `safe_json_to_str()`, and `common_json_error`
- `common_params` (including the GPU placement fields `gpu.cpp` checks), `common_params_parse_no_exit()`, `common_init()`, and `llama_build_number()` / `llama_commit()`

A nightly CI job builds against llama.cpp `master` (skipping patches master already has) and opens an issue when these change.

### Upstream patches

`patches/` holds small patches applied to the submodule at build time, each meant to be upstreamed (the goal is an empty directory): a non-exiting argument parser, `server_prepare_params()` exposed from `server-context`, sub-second cancellation polling, keeping a host's already-loaded backends, a chainable load-progress callback (so loads can be cancelled), a thread-safe log scope for `--fit`, thread-safe date formatting and log settings, a race-free queue start, Vulkan device state that doesn't race between contexts, a thread-safe mtmd logger, a JSON error type that can be caught across libraries on macOS, named context checkpoints, and a server context on an already-loaded model (for engines that share weights).

### Updating llama.cpp

```sh
node scripts/bump-llama-cpp.mjs b13400   # a llama.cpp release tag
```

It moves the submodule, stops if a patch no longer applies or is upstream now (update or delete it, building with `--unpinned` meanwhile, then re-run), regenerates `THIRD_PARTY_LICENSES`, rebuilds, and runs the tests. It refuses to start if `deps/llama.cpp` has changes other than the patches. CI keeps a pull request like this open for the latest llama.cpp release (closing it skips that release). The branch isn't replaced while it has unmerged commits by anyone else; with no open pull request, an issue says so, and deleting the branch resumes bumps. CI also opens an issue when a bump fails. Enable "Allow GitHub Actions to create and approve pull requests" in the repository settings.

## License

MIT. The prebuilt binaries include llama.cpp and the third-party code it compiles in; see `THIRD_PARTY_LICENSES`.
