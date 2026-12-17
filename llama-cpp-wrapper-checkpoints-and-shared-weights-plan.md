# Plan: named context checkpoints and shared model weights

This plan adds two features to llama-cpp-wrapper, and resolves two of the main plan's open questions:

1. **Named context checkpoints** (open question 3, "Caller-chosen checkpoints"). A chat request can ask for checkpoints at the end of particular messages, under names. A named checkpoint is exempt from llama.cpp's automatic thinning and eviction, and is replaced only when the same name is used again or the prompt diverges before it.
2. **Engines that share a model's weights** (open question 1, "Sharing weights between engines"). A second engine can be created on an already-loaded engine's model. It gets its own context, slots, KV cache, and loop. It can be created and closed while the first engine keeps running, without reading or allocating the weights again.

Both features are driven by one consumer: a long-running agent harness. Its usage is described under each feature, so the design can be judged against it. The two features are independent, and can be built and reviewed in either order.

Code references are to llama.cpp `master` as of December 2026 (`f5b4584`). They name functions rather than lines, because the pinned release (`b13298`) differs in places.

## Background: how checkpoints work today

On models whose memory can't be rolled back to an arbitrary position, a slot can reuse its cached prefix only up to a context checkpoint. Hybrid models (recurrent + attention, e.g. Qwen3.5, LFM2) and sliding-window models (e.g. Gemma 4, Gemma 3) are such models, unless `--swa-full` is set. A checkpoint is a copy of the sequence's non-rollbackable state: the recurrent state, or the SWA window's KV. For a mid-size hybrid model it's on the order of 100–200 MiB, held in host memory.

`server_context` creates checkpoints automatically during prompt processing (in `update_slots()`, plus `create_checkpoint()`):

- **Where they're created.** Prompt batches are broken at three kinds of position, and a checkpoint is taken at each break:
    - the start of the last user message;
    - the start of an earlier user message, if it's at least `--checkpoint-min-step` tokens past the newest checkpoint;
    - `4 + n_ubatch` and `4` tokens before the prompt's end.

    "User message start" comes from `common_chat_msg_spans`, which finds the template's user and assistant start delimiters in the token stream (`common_chat_msg_delimiters::split`). Templates differ in whether, say, a tool result renders under a user delimiter, so these positions depend on the model.

- **How they're thinned.** Before the last `--checkpoint-min-step` tokens, only the newest checkpoint of each min-step span survives. Checkpoints of the current task, and the oldest checkpoint, are always kept.
- **How they're evicted.** When a slot already holds `--ctx-checkpoints` checkpoints, the oldest (lowest position) is erased first.
- **How they're invalidated.** When a new prompt diverges from the cached one, every checkpoint past the shared prefix is erased.
- **How they're reused.** `server_prompt::get_reuse()` restores the newest checkpoint that lies within the shared prefix, then re-evaluates from there.

## Feature 1: named context checkpoints

### What the consumer needs

The harness drives one long conversation on one slot of a 128k+ context, on hybrid and SWA models. It manages the context itself:

- **Pruning.** Old tool results are replaced with a placeholder. The prompt then diverges at the first newly pruned result.
- **Compaction.**
    - The model writes a summary of everything except the most recent stretch of the conversation, by generating on a prompt that ends at a chosen cut point.
    - After that, the conversation is rebuilt as: system message, then the summary, then the retained tail.
    - That new prompt diverges right after the system message.
- **Thinking that isn't preserved.** With some templates, a model's reasoning is dropped from history once the next turn opens. When that happens, the prompt is rewritten from that turn's start.

Each of these rewrites the prompt from a position the harness knows in advance. Each is cheap only if a checkpoint exists exactly there:

| Name (example) | Position                                              | Why it's needed                                                                                                                                                |
| -------------- | ----------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `system`       | end of the system message                             | After a compaction, everything after the system message changes. Without this checkpoint, the whole system prompt (often thousands of tokens) is re-evaluated. |
| `prune`        | end of the last pruned tool result                    | The next prune changes only results after this one.                                                                                                            |
| `turn`         | end of the history when a generation opens a new turn | Non-preserved thinking rewrites the prompt from here. This is also where a compaction may cut.                                                                 |
| `cut`          | end of the history at a planned compaction cut        | The compaction's own generation reuses the cache up to here.                                                                                                   |

The automatic scheme fails this consumer in three ways:

1. **Eviction.** The `system` checkpoint is the oldest one, so it's the first evicted once the slot holds `--ctx-checkpoints` of them. That happens after a few dozen turns, so the most expensive re-evaluation, the whole system prompt, is exactly the one that isn't protected. Raising `--ctx-checkpoints` to protect it multiplies host memory: 32 × ~150 MiB is about 5 GiB.
2. **Placement.** Pruning and compaction positions usually aren't user-message starts. Whether they coincide depends on the template.
3. **Thinning.** Even when a position gets a checkpoint, a later checkpoint within `--checkpoint-min-step` of it can make it disappear.

The harness wants few anonymous checkpoints (e.g. `--ctx-checkpoints 3`), plus a handful of named ones that it controls exactly.

### Alternatives considered

- **Slot save/restore** (`/slots?action=save|restore`, `--slot-save-path`). This writes the whole slot state to a file, at the slot's current end. It can't create a state at an earlier position, it costs a full-state write per save, and it replaces the slot's whole cache on restore. Rejected.
- **A caller-side workaround.** The caller sends an extra request whose prompt ends at the wanted position, so the automatic `-4` checkpoint lands near it. That's imprecise (4 tokens early), costs an extra request per checkpoint, and is still evicted. Rejected.
- **Raising `--ctx-checkpoints` and lowering `--checkpoint-min-step`.** This costs memory linearly and still evicts the oldest checkpoint. Rejected.
- **Token positions supplied by the caller**, instead of message indices. The caller would need the exact tokenization of the rendered prompt, and of prefixes rendered "mid-history", which only the server has. Message indices keep the template logic in llama.cpp. Raw token positions could be added later for `/completion` requests, if a need arises.

### Design

#### The request field

Chat completion requests gain an optional `checkpoints` field:

```jsonc
{
	"messages": [/* … */],
	"id_slot": 0,
	"checkpoints": [
		{ "after_message": 0, "name": "system" },
		{ "after_message": 14, "name": "prune" },
		{ "after_message": 21, "name": "turn" },
		{ "after_message": 21, "name": "cut" },
	],
}
```

- `after_message` is an index into `messages`. The checkpoint is placed at **the end of that message as it will still render once more messages follow** (defined precisely below).
- `name` is a non-empty string. A name belongs to the slot.
- Several names may share a position. They then share one checkpoint, which keeps one name set.
- The request is rejected with 400 (`invalid_request_error`) in any of these cases:
    - an index is out of range;
    - a name repeats within the request;
    - the slot would hold more distinct names than allowed (see the limit below).
- On models that don't need checkpoints (full attention, or SWA with `--swa-full`), the field is validated and otherwise ignored. Those models can already reuse any prefix.

#### Where a named checkpoint goes

For index `k`, the position is the shortest of the longest common token prefixes of the request's prompt and each of the probe renders. All use the same tools, template kwargs, reasoning settings, and media as the request.

- (a) The request's full prompt.
- (b) For each role that can follow (user; assistant, except after a system message; and the role of the request's next message if it's another one, with its `tool_call_id`/`name` kept): `messages[0..k]` followed by a probe message of that role, rendered as a request of those messages (generation prompt and `--prefill-assistant` included).

Taking the shortest makes the checkpoint hold whatever message comes next, not just the request's own next one: at the end of the conversation the assistant probe alone would reach into the generation prompt (Qwen3.5's `<|im_start|>assistant\n<think>`), which the next turn (earlier reasoning dropped) and a compaction (a user instruction) don't share; and the role that follows a message can change later, e.g. after the system message once the history is compacted. The user probe usually stops right after the turn-start token, which every following message shares, so this costs at most that token.

This is "the end of message `k`, rendered mid-history". The definition suits templates that render the last message, or the messages after the last user message, differently from earlier ones. For example, some templates keep the reasoning of the assistant turns after the last user message and strip it from earlier ones. The common prefix then stops where the two renders first differ. That's exactly where the cache will diverge once the conversation moves on, so the checkpoint never lands past a point the next prompt can't share. The position is capped at `n_prompt_tokens - 1`.

Some templates reject a probe message, for example because they require strict role alternation, or (Gemma 3) because the system message must be followed by a user message. A role the template rejects there can't follow, so its render is left out. A system message is taken to be followed by a user message: Gemma 3's template merges the system message into the next message and renders an assistant message after it rather than rejecting it, which would put the checkpoint two tokens in. When every role is rejected, render (b) uses `messages[0..k]` without a generation prompt. That's still a prefix of (a), so it's conservative and correct. If the position falls inside a media chunk, it moves down to the chunk's start.

The renders and tokenizations run on the request's handler thread, before the task is queued, so the loop thread isn't blocked. Each requested index costs two or three template renders. A text-only render is tokenized only from where its tokens can first differ from the prompt's: that's a control token before the texts differ (special tokens split the text before it's tokenized), or, when the prompt's template text and message text are tokenized apart, the start of the first part the render doesn't share whole. Renders with media are tokenized whole.

#### Creating the checkpoint

The resolved positions travel in the task's params, as a list of `{ n_tokens, names }`. During prompt processing:

- The batch loop breaks at each named position, the same way it breaks at `is_user_start` positions today. A checkpoint is created there, regardless of `--checkpoint-min-step`.
- If a named position is already inside the reused prefix, there are two cases:
    - A checkpoint already exists at exactly that position: the names attach to it. This is the steady state, e.g. `system` named again on every turn.
    - Otherwise: the name is skipped, because the state at that position is gone. It stays on the checkpoint that held it, if that's still valid. The slot's checkpoint list (below) shows the skip. Re-evaluating from an earlier checkpoint just to create one is out of scope.
- Assigning a name moves it. The name is removed from whichever checkpoint held it before. A checkpoint whose last name is removed becomes anonymous again, and then follows the normal thinning and eviction rules.
- A name moves only when its new checkpoint is actually created, not when the request is queued or starts. A request never removes a name ahead of time.
- **Cancellation.** A cancelled request (or one stopped by an error or `close()`) keeps every effect that already happened, and none that didn't:
    - Checkpoints it already created keep their names. They hold real states of the prefix the slot has evaluated, and the slot's cached tokens still match them.
    - Names whose new positions it didn't reach stay on their old checkpoints, if those are still valid.
    - Named checkpoints past the point where the prompt diverged were already erased when the request began reusing the cache, so they stay gone. That's the same rule as for anonymous checkpoints: the slot's cache now follows the new prompt.
    - A retry of the same request finds every name either at its old position or at its new one, never missing because of the cancellation alone.

#### Retention

- `create_checkpoint()`'s thinning and its eviction loop skip checkpoints that have names. Eviction removes the oldest anonymous checkpoint. `--ctx-checkpoints` counts anonymous checkpoints only.
- A new flag, `--ctx-checkpoints-named N` (default 8), caps the distinct names per slot. That bounds the extra memory.
- The existing invalidation still applies: a named checkpoint past the shared prefix of a new prompt is erased, with its names. Reuse doesn't change: `get_reuse()` already restores the newest checkpoint inside the shared prefix, named or not.
- The list stays ordered by position. Within a request, checkpoints are created in prompt order, and everything past the reused prefix was erased before creation. The newest-first search in `get_reuse()` depends on this ordering, so keep an assertion on it.
- Names travel with the checkpoint wherever the checkpoint goes. That includes `server_prompt_cache` (`--cache-ram`), which saves and restores a slot's prompt together with its checkpoints. Slot save files don't need to keep names. Loaded checkpoints may come back anonymous: document this, and don't extend the file format.

#### Visibility

`GET /slots` (already the `'slots'` route in the wrapper) lists each slot's checkpoints as `{ n_tokens, size, names }`. Tests use this. Callers can use it to confirm that a name exists, without a new response field.

#### Where the change lives

This is a server feature. It applies to `llama-server` exactly as to the wrapper, and is useful to any agent client of `llama-server`. It's developed as an upstream pull request against `tools/server/` (`server-context.cpp`, `server-task.{h,cpp}`, `server-slot-sched.{h,cpp}`, plus the chat request parsing in `server-common.cpp`) and `common/arg.cpp` (the flag). It's carried in `patches/` until merged.

`server-context.cpp` changes often upstream, so keep the patch small:

- one field on `common_prompt_checkpoint` (its names);
- one list in the task params;
- one break condition in the batch loop;
- the skip rules in `create_checkpoint()`;
- the position resolution in the chat request path;
- the `/slots` output.

On the wrapper side, the only change is that `ChatRequest` (`src/ts/types.ts`) gains the documented `checkpoints` field, and `EngineOptions` optionally gains a `namedCheckpoints` shorthand for `--ctx-checkpoints-named`. The request body passes through unchanged.

### Tests

The CI models are LFM2-350M (hybrid) and a tiny SWA model (e.g. Gemma 3 270M; add it to `fetch-test-models.mjs`, pinned by SHA-256). Each test reads a request's `timings.cache_n` (reused tokens) and the `/slots` checkpoint list.

1. **Survives eviction.**
    - Setup: `--ctx-checkpoints 2`. Name `system` at message 0, then run 20 turns that each append messages.
    - Check: a prompt of the system message plus a different tail reuses at least the system message's tokens.
    - Control: without the name, reuse is 0. That's the regression this feature exists for.
2. **Survives thinning.** A named checkpoint within `--checkpoint-min-step` of later checkpoints is still there after more turns.
3. **Exact placement, checked against the definition.** For each test template, the position equals the common prefix of the two renders, which the test computes independently with `applyTemplate()` and `tokenize()`. Include:
    - a template that strips reasoning before the last user message (Qwen3);
    - a template that renders tool results under a user delimiter, and one that doesn't;
    - a template that rejects the probe message (exercises the fallback).
4. **Moves and shares.**
    - Re-using a name moves it to the new position, and the old checkpoint becomes anonymous.
    - Two names at one position share one checkpoint.
5. **Already-cached positions.**
    - Naming the position of an existing checkpoint attaches the name.
    - Naming a cached position with no checkpoint skips the name, and `/slots` shows it absent.
6. **Invalidation.** A prompt that diverges before a named checkpoint erases it and its names.
7. **Limits and validation.** Requests are rejected with 400 when:
    - the slot would exceed `--ctx-checkpoints-named` names;
    - an index is out of range;
    - a name is duplicated in the request.
8. **Models that don't need checkpoints.** On a full-attention model the field is accepted and has no effect.
9. **Cancellation.** In each case below, a retry of the same request ends with every name in place.
    - A request that moves `cut` from position p to a later position q, cancelled before q, leaves `cut` at p.
    - The same request cancelled after q has moved `cut` to q. The checkpoint at p is anonymous again.
    - A cancelled request that diverged before a named checkpoint has erased it, just as an uncancelled one would.
    - Each of these is repeated for a stop by `close()`, and for cancels during prompt processing and during generation.
10. **Slots are independent.** With `-np 2`, names in slot 0 and slot 1 are independent.
11. **Prompt cache.** With `--cache-ram`, a slot's prompt evicted to the cache and restored still has its named checkpoints.
12. **Parity.** `llama-server`, built with the same patch, gives the same `cache_n` sequence for the eviction test (extend `parity.test.ts`).
13. **Acceptance and stress.**
    - The acceptance suite repeats tests 1 and 3 on Qwen3.5 (hybrid) and Gemma 4 (SWA): a compaction-shaped rewrite reuses the system prompt, and a prune-shaped rewrite reuses everything before the last pruned result.
    - The stress suite checks that named checkpoints are freed on `close()`.

## Feature 2: engines that share a model's weights

### What the consumer needs

The harness runs a large chat model in one engine: one slot, a 128k+ context, Q8_0 KV cache. Occasionally it also needs a small "utility" workload:

- one-shot prompts, such as summarizing a fetched web page;
- at temperature 0, with reasoning off;
- up to 2 at a time, each with up to 32k tokens of context.

It can use a separate small model for this, which already works: a second `loadEngine()`. Or it can borrow the large model's weights. Borrowing has three requirements:

- **The utility context exists only while it's in use.** It's created on first use, and closed after 5 minutes idle, or immediately when the large model is about to be unloaded. Its KV cache (2 × 32k at Q8_0) shouldn't sit in GPU memory the rest of the time.
- **It never disturbs the main engine.** Utility requests must not evict, invalidate, or rewrite the main slot's cache or checkpoints. They must not change the main engine's context size, or make its slot's context limit depend on utility traffic.
- **It runs concurrently with the main engine,** with independent cancellation and close.

### Why the current options don't fit

- **(a) One engine with more slots** (`-np 3`, optionally `--kv-unified`, which is the main plan's current answer):
    - Every slot gets the same context limit (`--kv-unified-per-slot` is one number). The main slot needs 128k, and the utility slots 32k.
    - With a unified KV pool, a slot's room depends on what the others are using.
    - The utility KV is allocated for the engine's whole life.
    - The caller must pin every request to a slot with `id_slot`. A request without it is placed by prompt similarity, and can evict the main slot's cache.
- **(b) Loading the same file again** works on Apple-silicon Metal, where mmap'd weights are shared, but duplicates the weights in VRAM on discrete Vulkan GPUs. For a large model that's the whole point lost.

So the decision recorded in Phase 0 changes: **(c), a second `server_context` that uses an existing `llama_model`, is now needed.** The rest of this section designs it.

llama.cpp supports several `llama_context`s on one `llama_model` from different threads; `tests/test-thread-safety.cpp` exercises exactly that. The wrapper has also already fixed and tested two models decoding on one GPU at once (patches 10 and 12).

### Design

#### API

`EngineOptions` gains `weightsFrom: Engine`:

```ts
const main = await loadEngine({
	model: 'big.gguf',
	contextSize: 131072,
	cacheTypeK: 'q8_0',
	cacheTypeV: 'q8_0',
});

// later, on first use (fast: no weights are read)
const utility = await loadEngine(
	{
		weightsFrom: main,
		contextSize: 65536,
		parallel: 2,
		cacheTypeK: 'q8_0',
		cacheTypeV: 'q8_0',
	},
	signal
);
// …
await utility.close(); // frees only the utility's context; `main` is unaffected
```

`loadEngine()` already owns loading, so it stays the single entry point. A sibling is an ordinary `Engine` in every other respect: the same methods, `meta`, errors, and `close()`.

#### Arguments

A sibling takes the context-level arguments: everything that ends up in `llama_context_params`, the server's slot settings, and request defaults. That covers:

- `-c`, `-np`, `-b`, `-ub`, `-ctk`/`-ctv`, `--kv-unified`, `-fa`;
- `--ctx-checkpoints` and related flags, and `--cache-ram`;
- sampling and reasoning defaults, `--chat-template`/`--chat-template-kwargs`/`--jinja`, and the RoPE context parameters other than scaling;
- the existing GPU-only rules, which apply unchanged.

Arguments that would load or change model-level state are rejected with a clear error, because the model is already loaded with the owner's settings:

- `-m` and every other model source;
- `--override-kv`, `--load-mode`, `-ot` and other tensor overrides, `--lora`, `--control-vector`;
- `--mmproj`;
- speculative decoding and MTP;
- RoPE scaling (`--rope-scaling`, `--rope-scale`/`--rope-freq-scale`, `--yarn-orig-ctx`): a context with YaRN scaling of another factor than the model's writes its training context size into the model.

`--fit` and its settings have no effect on a sibling, whose model isn't fitted, so it needs `-c` (a nonzero context size) instead.

There's no consumer yet for multimodal input, speculation, or adapters on a sibling, so they stay rejected until one exists.

#### Lifetime

- The model is reference-counted. The owner engine and each sibling hold a reference. The weights are freed when the last holder closes. Either can close first, so closing the main engine while a utility request runs doesn't break that request.
- Each engine's `close()` still means what it means today: it stops that engine's work, and resolves once that engine's own memory (context, KV, checkpoints, compute buffers) has been returned. The owner's `close()` returns the weights too only if no sibling is alive. Document this, so a caller unloading everything knows to close siblings first.
- Creating a sibling from a closed or closing engine is rejected (`unavailable_error`). Creating one from a sibling is allowed: it shares the same model.
- The existing safety nets cover siblings as well:
    - the finalizer for engines that are garbage-collected without `close()`;
    - the `process.exit` / `reallyExit` / `atexit` hooks;
    - worker teardown.

    Exit closes every engine before the shared model is freed.

#### Native implementation

`server_context::load_model()` today calls `common_init_from_params()`, which loads the model and creates the context, and owns both.

1. **An upstream-style patch** gives `load_model()` a way to use an existing model, for example an overload `load_model(common_params &, llama_model * model)`. With a model given, it creates the context with `llama_init_from_model()` and skips:
    - loading the model and the mmproj;
    - the draft model and MTP;
    - LoRA loading and `--fit`.

    `common_init_result` gains a "borrowed model" mode, so destroying the server context never frees the model. Keep the patch to this seam. Everything after model loading (slots, the chat template, `server_prepare_params()`, metadata) runs unchanged.

2. **The wrapper owns the model.** The owner engine releases the `llama_model *` from its `common_init_result` into a `std::shared_ptr<llama_model>` with `llama_model_free` as its deleter. Each sibling's native engine copies that `shared_ptr`. `engine.cpp`'s close path drops the reference only after its loop thread and request threads have joined, which the existing join order already guarantees.
3. **Concurrency.** Each engine keeps its own loop thread. Several contexts decode on one model at once, and the backends serialize device access as they do for two separate models today. The TSan run must cover this case.

How much upstream would want this is uncertain: `llama-server` loads one model per process, and router mode uses separate processes. The patch should therefore be minimal and self-contained, so carrying it across bumps is cheap. `bump-llama-cpp.mjs` and the nightly `master` build already report a patch that no longer applies.

### Tests

The CI model is the smallest chat model already fetched; the acceptance runs also use Qwen3.5.

1. **No second copy of the weights.** Device memory is read from `ggml_backend_dev_memory`, before and after creating a sibling. The difference is the sibling's KV cache and compute buffers only, well under the model's size. Run this on Metal and on Vulkan (lavapipe in CI; real GPUs in acceptance).
2. **Independent context sizes.** Owner: one slot, a large `-c`. Sibling: `-np 2`, a small `-c`. Each engine's `meta.contextSize` is its own, and an oversized prompt on the sibling fails with `ContextSizeExceededError` against the sibling's limit.
3. **No interference.**
    - With the owner mid-conversation, run 20 sibling requests, including some during an owner generation.
    - Then the owner's next turn has the same `cache_n`, and the same named checkpoints, as without them.
    - Outputs are identical to running each workload alone (greedy decoding).
4. **Lifetimes.**
    - Close the sibling while the owner generates, and the owner while the sibling generates. In each case the survivor finishes and keeps working.
    - The weights are freed only after the last close; check with device memory.
    - Creating a sibling from a closed engine is rejected.
5. **Cancellation.** A sibling load can be cancelled (it's short, but the signal still works). Cancelling sibling requests behaves as on any engine.
6. **Rejected arguments.** Each model-level argument listed above is rejected on a sibling, with a message naming it.
7. **Repeated create/close.** Stress: 200 cycles of create sibling → request → close, while the owner stays loaded and serves turns between cycles. RSS and device memory stay flat, and the owner's cache is untouched.
8. **Exit, GC, workers.**
    - Process exit with a sibling mid-request.
    - A dropped (never closed) sibling.
    - An owner and sibling created in a worker that's terminated.
9. **Sanitizers.** The ASan and TSan suites include concurrent owner/sibling decoding and close-while-decoding.
10. **Acceptance.** A large-context owner with Q8_0 KV, and a two-slot sibling at temperature 0 with reasoning off, both run on Qwen3.5 and on Gemma 4. Measured: sibling creation time, and its memory cost.

## Phases

Each phase is a reviewable chunk, and follows the repository's usual review loop and status blockquotes. Phases B and C are independent.

### Phase A: spike and measurements

Run these with a throwaway harness or scratch tests:

- Reproduce the failure Feature 1 fixes: on Qwen3.5 and Gemma 4, with `--ctx-checkpoints 3`, show the system-prompt checkpoint being evicted. Record the re-evaluation cost after a compaction-shaped rewrite.
- Record the checkpoint sizes of Qwen3.5 2B/9B and Gemma 4 E2B, to choose the default for `--ctx-checkpoints-named`.
- Check the position definition (two renders, common token prefix) on Qwen3, Qwen3.5, Gemma 4, LFM2, and gpt-oss templates. Find a template that rejects the probe message.
- Measure the cost of resolving positions on a 128k-token prompt.
- Decode on two contexts sharing one model, on Metal and Vulkan. Measure the memory of a sibling context versus a second load of the same file.

Exit: a written note of the results in the main plan, and any change to this design that they call for.

> **Status: done** (the main plan's resolution of open questions 1 and 3 carries the results).
>
> Results (linux-arm64, Vulkan on lavapipe, so timings are CPU-bound; Metal numbers come from the macOS acceptance run):
>
> - **The failure, reproduced** with `--ctx-checkpoints 3`. Qwen3.5 2B (hybrid): the checkpoint at the end of the system message (1185 tokens) was evicted after the first turn; a compaction-shaped rewrite (system message plus a summary, 1706 tokens) reused 0 tokens and took 130 s to evaluate (13 tokens/s). Gemma 4 E2B (SWA, 512-token window): once the conversation's tail outgrew the window cache (1024 cells), the same rewrite (1703 tokens) reused 0 tokens, 80 s. With the patch, LFM2's named `system` checkpoint (255 tokens) survived 6 turns with `--ctx-checkpoints 2`, and the rewrite reused all 255.
> - **Checkpoint sizes:** Qwen3.5 2B (Q4_K_S) 19.3 MiB, Gemma 4 E2B (IQ2_M) 6.0 MiB (the 9B wasn't available here; the macOS acceptance run logs its checkpoint size). Eight names cost at most about 150 MiB on the 2B, so the default stays 8.
> - **The position definition.** A probe user message after `messages[0..k]` isn't the right continuation for every position. Qwen3 renders tool results under a user turn header, so after an assistant tool call the user probe matches the next message's header, while the next prompt continues with a tool result. Gemma 3 merges the system message into the next message, so an assistant probe after it differs right after `<start_of_turn>`. The design now probes with a message of the same role as the request's own next message (an assistant message after the last one), with `content` replaced and its `tool_call_id`/`name` kept, rendered exactly as a request of those messages would be (so a trailing assistant message is continued when `--prefill-assistant` applies). That's the continuation the use cases need: compaction keeps the system message and continues with a new user message, pruning keeps a tool result's header and changes its content, and the next turn continues with the same user message. If the template rejects the probe, the position comes from `messages[0..k]` alone without a generation prompt. Checked against an independent computation on LFM2's, Qwen3's, Qwen3.5's, Gemma 4's and gpt-oss's templates (tool calls, tool results, reasoning) and on a strict-alternation template that can't continue an assistant message (Feature 1 test 3).
> - **Resolution cost** on a 110k-token prompt (Qwen3.5's tokenizer): rendering takes 15–21 ms and tokenizing the whole render 50 ms, about 65–75 ms per named message. Since a chat prompt is tokenized as one text with special tokens parsed, the render is compared with the prompt's text instead, and only the part from the last special token before they differ is tokenized; the measurement (with two probes per message, since reduced to one) was about 30 ms per named message, 95 ms for four names at three messages (the request itself took 68 ms to render and tokenize). Media prompts tokenize the whole render.
> - **Two contexts on one model:** see Phase C.

### Phase B: named checkpoints

- The upstream-style patch: position resolution, the batch break, the retention rules, `--ctx-checkpoints-named`, and `/slots` output.
- Wrapper types (`ChatRequest.checkpoints`, and optionally `namedCheckpoints`).
- Tests 1–12 of Feature 1.
- Open the upstream pull request.

> **Status: done** (three review rounds). `patches/0014-server-named-context-checkpoints.patch`; tests in `test/native/checkpoints.test.ts` (1–11, plus images on LFM2-VL-450M, a hybrid model with a projector, now among the test models) and `test/native/parity.test.ts` (12). The upstream pull request isn't opened: that needs the maintainer's GitHub account, and the patch is ready to be proposed as is.
>
> Changes to the design above:
>
> - **The position definition** takes the shortest common prefix over probes of the user and assistant roles and the role of the request's next message, leaving out the roles the template rejects (see "Where a named checkpoint goes"). Phase A's single probe of the next message's role put a checkpoint at the end of the conversation inside the generation prompt on Qwen3.5, where neither the next turn nor a compaction reuses it; tests now check reuse by those later prompts, not only the definition.
> - **Names live in the slot's prompt** (`server_prompt::names`, a map from name to checkpoint), not on `common_prompt_checkpoint`: checkpoints are immutable and shared with the prompt cache, so a name can't be written on one. Every path that erases a checkpoint erases its names (`server_prompt::erase_checkpoint()`), and the prompt cache copies the map with the checkpoints.
> - **Ordering** is kept by inserting each checkpoint at its position rather than asserting it: a checkpoint that survives invalidation can lie past a named position the request creates.
> - **The limit** counts the names the slot keeps after the request (those within its common prefix with the slot's prompt) plus the request's own; a request naming more than the limit is rejected before its probes are rendered.
> - **A name moves only once its new checkpoint exists** (see "Cancellation" above): a name whose new position is already cached without a checkpoint, or has nothing to save yet, or isn't reached before the request stops, stays on its old checkpoint, if that's still valid. A checkpoint that already exists at the new position (it survived invalidation) takes the name when the request starts. Under `close()`, the whole context goes, so its tests retry on a new engine.
> - **`--ctx-checkpoints`** counts the unnamed checkpoints, including one a name has just left (checked after every name move, not only when a checkpoint is created).
> - **Special tokens in message text.** The wrapper defaults to `--no-chat-input-special`: special-token text in a message stays text, so a message (a web page, a mail) can't open a turn of its own. llama.cpp implements that by tokenizing template text and message text apart, which changes the tokenization of every prompt at the junctions (on SentencePiece vocabularies with a space prefix, a space at each). So the patch tokenizes the prompt as one text and sets apart only the messages that hold the text of a control token (found with an index of the vocab's control texts built at load): other prompts tokenize exactly as with special tokens parsed, and text before such a message keeps its tokens but for the last one, so the cache and named checkpoints before it survive it. `--no-jinja` is rejected unless `--chat-input-special` is given (the legacy template engine doesn't mark message text), as llama-server does.
> - **Known limitation:** templates that move the system prompt into the last user message (Mistral v0.1–v0.3) put a name on message 0 a few tokens in, which is correct by the definition but of little use.
> - **Models that need no checkpoints** (full attention) only validate the field: no probes are rendered.
> - **The prompt cache** keeps its rule against replacing a slot's prompt with a much longer cached one that shares little of it (`f_keep < 0.25`), except when a named checkpoint lies within the shared part: that's the compaction case. Such an entry is copied into the slot rather than moved, so a new conversation that shares only the system prompt doesn't take a long conversation out of the cache. Restoring that entry costs a copy of its whole state to reuse a short prefix; that's still much cheaper than evaluating the prefix again (a copy of a 128k-token hybrid state against a forward pass over the system prompt), so there's no size cap. Known gaps:
>     - The cache doesn't save a prompt that another entry already contains, so names given since then aren't saved either (as with automatic checkpoints today).
>     - A checkpoint shared by two entries is counted in both entries' size, as before.
>     - The per-slot limit is checked against the common prefix, which can differ slightly from the reused prefix (fewer tokens with SWA fallbacks, more with `--cache-reuse`); a request near the limit can be rejected, or the slot can hold a name or two more, in those cases.
> - **`/slots`** lists `{ n_tokens, names }` per checkpoint (no size: nothing reads it).
> - **Resolution cost.** Text-only prompts compare each probe's text with the prompt's, and tokenize it only from where its tokens can first differ: a control token whole within the common text, or, for a prompt with a message set apart (above), the start of the first part it doesn't share whole. Measured on the same 110k-token prompt (Qwen3.5 2B, two or three probes per message): 33–39 ms more for a name on the last message and 82–87 ms more for four names at three messages, against 69–74 ms for the request alone; 32–34 and 77–86 ms with `--chat-input-special` (unchanged once messages holding control-token text are looked for: 30–36 and 71–81 ms). The worst case for that lookup, Gemma 3 270M's 6249 control tokens and HTML-like messages full of `<`, costs nothing measurable either: the request takes 1.3 s in both modes, spent in llama.cpp's own special-token splitting, and a name 150–280 ms more. Prompts with media tokenize each probe in full, with the media files decoded once for all of them.

### Phase C: shared weights

- The `load_model` patch (borrowed model).
- The wrapper's shared model ownership.
- `weightsFrom`, sibling argument validation, and lifetimes.
- Tests 1–9 of Feature 2.

Status: done (patch 0015).

- Model settings are compared with a parse of the environment and llama.cpp's config files alone, which the owner got too: only those the sibling sets otherwise are rejected.
- Tests check when weights are freed with a count of loaded models, not device memory, which on a real GPU moves with other processes' use.
- A sibling needs a nonzero `-c` (or `--kv-unified-per-slot`): unfitted, the model's training context could take far more memory than is left.
- Projector and speculative settings from the environment or config files are cleared on a sibling, so that it never loads models of its own.
- The environment and config files are parsed first, so that the sibling's own args set the process-wide state parsing sets (the log level).
- Failed and aborted loads let go of the weights at once; the model's shared owner is allocated before the context gives it up, so an allocation failure can't free a model in use.
- An engine loaded with RoPE scaling can't be shared either: its context with YaRN scaling wrote a training context size into the model, from which a sibling's scaling can't be derived again.
- An engine loaded with `--lora` or `--control-vector` can't be shared: both apply to a context, so a sibling would silently run without them.
- On lavapipe, device memory is the process's own host memory, and its free memory counts what the allocator keeps after a free as used; the tests measure device memory in use plus RSS around each close.
- On lavapipe with Qwen3.5 2B (Q8_0 KV), the owner loads in 2.0 s and takes 2027 MiB; a two-slot 4096-token sibling takes 560–570 ms, mostly llama.cpp's warm-up decode, and 84 MiB; a second full load of the cached file takes 1.2 s.
- Test 7 runs in the stress suite: after a warm-up, RSS grows by −0.4 and 0.5 MiB over two windows of 100 cycles, and the owner's turns between cycles reuse their whole cache.

### Phase D: verification and docs

- Acceptance and stress additions (Feature 1 test 13, Feature 2 test 10), plus sanitizer runs on Linux and macOS.
- Update `README.md`:
    - the `checkpoints` request field;
    - `weightsFrom` and its lifetime rules;
    - the new patches in "Upstream patches".
- Update the main plan: Phase 0's weight-sharing decision becomes (c), and resolve open questions 1 and 3. Add requirement rows for named checkpoints and shared weights to "Requirement → llama.cpp mechanism", and two acceptance-test entries to "Requirements":
    - "Checkpoints at caller-chosen message boundaries, kept until replaced or invalidated."
    - "A second engine on an already-loaded model's weights, with its own context, created and closed independently."

Status: docs and plan updates done. The stress suite checks that named checkpoints are freed on `close()` and that they exist before it (on Gemma 3 270M, whose checkpoints are about 4 MiB each; under Lavapipe, RSS grows by 0.9 and 0.2 MiB over two windows of 10 cycles). On macOS (Metal), the native and stress suites pass (the stress suite before its named-checkpoint test gained the existence check), and so do the ThreadSanitizer and AddressSanitizer runs (144 tests each, no reports). The acceptance suite passes on Qwen3.5 2B and Gemma 4 E2B. Named checkpoints survive eviction, and a prune and a compaction each reuse the cache exactly up to the named checkpoint: for Gemma 4, one token before it, as a sliding-window restore stops there. The tool results the prune drops are longer than the window, so the reuse can come only from the checkpoint. A two-slot utility engine (16384 tokens, Q8_0) on a 65536-token owner's weights is created in 73 ms on Qwen3.5 2B (device +231 MiB, resident +171 MiB) and in 97 ms on Gemma 4 E2B (device +242 MiB, resident +80 MiB). On unified memory a buffer can count in both.
