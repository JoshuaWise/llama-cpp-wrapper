// The names of llama.cpp server routes that Engine.request() accepts.
export type RouteName =
	| 'chat_completions'
	| 'completions'
	| 'chat_completions_count_tokens'
	| 'apply_template'
	| 'tokenize'
	| 'detokenize'
	| 'embeddings'
	| 'control'
	| 'props'
	| 'slots';

// A JSON schema, passed through to llama.cpp unchanged.
export type JsonSchema = { readonly [key: string]: unknown };

// One part of a message's content. Media parts are base64 (data URLs or raw), as llama-server takes.
export type ContentPart =
	| { readonly type: 'text'; readonly text: string }
	| { readonly type: 'image_url'; readonly image_url: { readonly url: string } }
	| {
			readonly type: 'input_audio';
			readonly input_audio: { readonly data: string; readonly format: string };
	  }
	| { readonly type: 'input_video'; readonly input_video: { readonly url: string } }
	| { readonly type: string; readonly [key: string]: unknown };

// A tool call, as the model made it: arguments are a JSON string in the model's own formatting.
export interface ToolCall {
	readonly id: string;
	readonly type: 'function';
	readonly function: { readonly name: string; readonly arguments: string };
}

// A chat message (OpenAI-compatible, as llama-server accepts it).
export interface ChatMessage {
	readonly role: 'system' | 'developer' | 'user' | 'assistant' | 'tool';
	readonly content?: string | ReadonlyArray<ContentPart> | null;
	// an assistant turn's reasoning, kept in history only if the chat template uses it
	readonly reasoning_content?: string;
	readonly tool_calls?: ReadonlyArray<ToolCall>;
	readonly tool_call_id?: string;
	readonly name?: string;
	readonly [key: string]: unknown;
}

// A tool the model may call.
export interface Tool {
	readonly type: 'function';
	readonly function: {
		readonly name: string;
		readonly description?: string;
		readonly parameters?: JsonSchema;
	};
}

// Sampling and generation fields shared by chat and completion requests.
export interface GenerationParams {
	readonly max_tokens?: number;
	readonly temperature?: number;
	readonly top_k?: number;
	readonly top_p?: number;
	readonly min_p?: number;
	readonly repeat_penalty?: number;
	readonly repeat_last_n?: number;
	readonly frequency_penalty?: number;
	readonly presence_penalty?: number;
	readonly dry_multiplier?: number;
	readonly dry_base?: number;
	readonly dry_allowed_length?: number;
	readonly dry_penalty_last_n?: number;
	readonly dry_sequence_breakers?: ReadonlyArray<string>;
	readonly seed?: number;
	// constrains the output from the first generated token
	readonly json_schema?: JsonSchema;
	readonly grammar?: string;
	// the slot (sequence) to run on, so its cached prefix is reused
	readonly id_slot?: number;
	readonly cache_prompt?: boolean;
	readonly [key: string]: unknown;
}

// A named context checkpoint at the end of message `after_message`, as that message renders whatever message follows
// it (a user or assistant message, or one of the role of the request's next message; a user message after a system
// message). On models that can only roll back to a checkpoint (hybrid and sliding-window), a named checkpoint is never
// thinned or evicted: it stays until its name moves to a checkpoint at another position (one that exists, or once a
// request creates it), or a prompt diverges before it. Several names can share one checkpoint. A name belongs to the
// slot, which holds at most `namedCheckpoints` names (8 by default), so names are meant to be reused. A position that's
// already cached without a checkpoint can't get one: its names stay where they were, as they do when a request stops
// before reaching their new position.
export interface ChatCheckpoint {
	readonly after_message: number;
	readonly name: string;
}

// A chat completion request: llama-server's /v1/chat/completions body.
export interface ChatRequest extends GenerationParams {
	readonly messages: ReadonlyArray<ChatMessage>;
	readonly tools?: ReadonlyArray<Tool>;
	readonly tool_choice?:
		'auto' | 'none' | 'required' | { readonly [key: string]: unknown };
	readonly parallel_tool_calls?: boolean;
	readonly chat_template_kwargs?: { readonly [key: string]: unknown };
	readonly reasoning_effort?: string;
	readonly reasoning_format?: string;
	readonly reasoning_budget_tokens?: number;
	readonly reasoning_budget_message?: string;
	// lets Engine.endReasoning() end this completion's reasoning while it runs
	readonly reasoning_control?: boolean;
	readonly response_format?: { readonly [key: string]: unknown };
	readonly checkpoints?: ReadonlyArray<ChatCheckpoint>;
}

// A raw completion request: llama-server's /completion body (the prompt is used as is, with no chat template).
export interface CompletionRequest extends GenerationParams {
	readonly prompt: string | ReadonlyArray<number>;
	readonly n_predict?: number;
}

// Token counts of a finished request.
export interface Usage {
	readonly prompt_tokens: number;
	readonly completion_tokens: number;
	readonly total_tokens: number;
	readonly [key: string]: unknown;
}

// llama.cpp's timing and cache statistics of a finished request (prompt_n is the number of prompt tokens evaluated,
// cache_n the number reused from the cache).
export interface Timings {
	readonly prompt_n: number;
	readonly prompt_ms: number;
	readonly predicted_n: number;
	readonly predicted_ms: number;
	readonly cache_n?: number;
	readonly [key: string]: unknown;
}

// One streamed chunk of a chat completion, as llama-server sends it.
export interface ChatCompletionChunk {
	readonly id: string;
	readonly choices: ReadonlyArray<{
		readonly index: number;
		readonly delta: {
			readonly role?: string;
			readonly content?: string | null;
			readonly reasoning_content?: string | null;
			readonly tool_calls?: ReadonlyArray<{
				readonly index: number;
				readonly id?: string;
				readonly type?: string;
				readonly function?: {
					readonly name?: string;
					readonly arguments?: string;
				};
			}>;
		};
		readonly finish_reason: string | null;
	}>;
	readonly usage?: Usage;
	readonly timings?: Timings;
	readonly [key: string]: unknown;
}

// A run of reasoning or visible text, in the order the model produced it.
export interface ResponsePart {
	readonly type: 'reasoning' | 'content';
	readonly text: string;
}

// Why generation ended: 'stop' (natural end or a stop string), 'length' (token cap or full context), or
// 'tool_calls'. llama.cpp may add others.
export type FinishReason = 'stop' | 'length' | 'tool_calls' | (string & {});

// The accumulated result of a chat completion.
export interface ChatResult {
	readonly id: string;
	readonly parts: ReadonlyArray<ResponsePart>;
	readonly toolCalls: ReadonlyArray<ToolCall>;
	readonly finishReason: FinishReason | null;
	readonly usage: Usage | null;
	readonly timings: Timings | null;
}

// The result of a raw completion: llama-server's /completion response.
export interface CompletionResult {
	readonly content: string;
	readonly stop_type?: string;
	readonly tokens_evaluated?: number;
	readonly tokens_predicted?: number;
	readonly truncated?: boolean;
	// the sampling settings the completion was generated with
	readonly generation_settings?: { readonly [key: string]: unknown };
	readonly timings?: Timings;
	readonly [key: string]: unknown;
}

// What an engine reports about itself after loading.
export interface EngineMeta {
	// the context size of each slot, in tokens
	readonly contextSize: number;
	readonly slots: number;
	readonly trainContextSize: number;
	readonly modalities: {
		readonly image: boolean;
		readonly audio: boolean;
		readonly video: boolean;
	};
	// the chat template's capabilities, as llama.cpp detects them (e.g. supports_tools)
	readonly chatTemplateCaps: { readonly [key: string]: unknown };
}
