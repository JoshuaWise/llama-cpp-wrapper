import { ChatAccumulator } from './chat-stream';
import { AbortError, errorFromBody, errorFromJson, LlamaCppError } from './errors';
import { EngineOptions, engineArgs } from './options';
import { SseParser } from './sse';
import type {
	ChatCompletionChunk,
	ChatRequest,
	ChatResult,
	CompletionRequest,
	CompletionResult,
	EngineMeta,
	RouteName,
} from './types';

// The native addon's engine object (see src/native/engine.cpp).
export interface NativeEngine {
	load(args: string[], weightsFrom?: NativeEngine): Promise<string>;
	cancelLoad(): void;
	request(
		route: string,
		body: string,
		onChunk?: (chunk: string) => void
	): { readonly promise: Promise<{ status: number; body: string }>; cancel(): void };
	close(): Promise<void>;
}

// Options of a single request.
export interface RequestOptions {
	// aborts the request; chat() then rejects with an AbortError holding the partial result
	readonly signal?: AbortSignal;
	// receives each streamed chunk, exactly as llama-server streams it
	readonly onChunk?: (chunk: ChatCompletionChunk) => void;
}

// Options of a raw request(), whose streamed chunks have the route's own shape.
export interface RawRequestOptions {
	readonly signal?: AbortSignal;
	readonly onChunk?: (chunk: unknown) => void;
}

// The native engine of each Engine, for engines created on its weights.
const nativeEngines = new WeakMap<Engine, NativeEngine>();

interface RouteResponse {
	readonly status: number;
	readonly body: string;
	readonly aborted: boolean;
}

// Converts a rejection of the native layer (an Error carrying `status` and `type`) into this package's errors.
function fromNativeError(err: unknown): unknown {
	if (typeof err !== 'object' || err === null) return err;
	const status = Reflect.get(err, 'status');
	const type = Reflect.get(err, 'type');
	if (typeof status !== 'number' || typeof type !== 'string') return err;
	if (type === 'abort') return new AbortError(undefined);
	return errorFromJson(
		{ message: Reflect.get(err, 'message'), code: status, type },
		status
	);
}

/*
 * A loaded model, served by llama.cpp's server engine in this process. Request and response bodies are llama-server's
 * own (OpenAI-compatible) JSON; see types.ts for the fields this package's requirements use. Every engine must be
 * closed to free its memory; one that's garbage-collected without close() is closed in the background.
 */
export class Engine {
	readonly meta: EngineMeta;
	private readonly native: NativeEngine;
	private closing: Promise<void> | null = null;
	// requests that haven't settled yet, which close() waits for
	private readonly inFlight = new Set<Promise<unknown>>();

	constructor(native: NativeEngine, meta: EngineMeta) {
		this.native = native;
		this.meta = meta;
		nativeEngines.set(this, native);
	}

	// A chat completion, rendered with the model's chat template. Always streamed internally; deltas are accumulated
	// into ordered reasoning/content parts and tool calls.
	async chat(body: ChatRequest, options: RequestOptions = {}): Promise<ChatResult> {
		const accumulator = new ChatAccumulator();
		const parser = new SseParser();
		let streamError: LlamaCppError | null = null;
		const streamOptions =
			typeof body.stream_options === 'object' ? body.stream_options : null;
		const request = {
			...body,
			stream: true,
			stream_options: { ...streamOptions, include_usage: true },
		};
		const response = await this.run(
			'chat_completions',
			request,
			options.signal,
			(text) => {
				for (const data of parser.push(text)) {
					if (data === '[DONE]') continue;
					const chunk: ChatCompletionChunk & { error?: unknown } =
						JSON.parse(data);
					if (chunk.error !== undefined) {
						streamError = errorFromJson(chunk, 500);
						continue;
					}
					accumulator.add(chunk);
					// chunks already on their way when the signal fired still count toward `partial`
					if (!options.signal?.aborted) options.onChunk?.(chunk);
				}
			}
		);
		if (response.aborted) throw new AbortError(accumulator.result());
		if (response.status !== 200) throw errorFromBody(response.status, response.body);
		if (streamError) throw streamError;
		return accumulator.result();
	}

	// A raw completion of `prompt`, with no chat template (e.g. continuing applyTemplate()'s output under a JSON
	// schema, which reuses the chat request's cached prefix on the same slot).
	async complete(
		body: CompletionRequest,
		options: Pick<RequestOptions, 'signal'> = {}
	): Promise<CompletionResult> {
		const response = await this.run(
			'completions',
			{ ...body, stream: false },
			options.signal
		);
		if (response.aborted) throw new AbortError(undefined);
		return this.parse(response);
	}

	// The exact number of tokens the chat request's prompt evaluates to.
	async countChatTokens(body: ChatRequest): Promise<number> {
		const result: { input_tokens: number } = this.parse(
			await this.run('chat_completions_count_tokens', body, undefined)
		);
		return result.input_tokens;
	}

	// The prompt text the chat request renders to.
	async applyTemplate(body: ChatRequest): Promise<string> {
		const result: { prompt: string } = this.parse(
			await this.run('apply_template', body, undefined)
		);
		return result.prompt;
	}

	// The model's tokens for `text`; addSpecial adds BOS/EOS as the model wants, parseSpecial reads special tokens.
	async tokenize(
		text: string,
		options: { readonly addSpecial: boolean; readonly parseSpecial: boolean }
	): Promise<number[]> {
		const body = {
			content: text,
			add_special: options.addSpecial,
			parse_special: options.parseSpecial,
		};
		const result: { tokens: number[] } = this.parse(
			await this.run('tokenize', body, undefined)
		);
		return result.tokens;
	}

	// The text of `tokens`.
	async detokenize(tokens: ReadonlyArray<number>): Promise<string> {
		const result: { content: string } = this.parse(
			await this.run('detokenize', { tokens }, undefined)
		);
		return result.content;
	}

	// Embeds each input (a text or token array) with the model's pooling; vectors are normalized (Euclidean).
	async embed(
		inputs: ReadonlyArray<string | ReadonlyArray<number>>
	): Promise<Float32Array[]> {
		const result: { data: { index: number; embedding: number[] }[] } = this.parse(
			await this.run('embeddings', { input: inputs }, undefined)
		);
		return [...result.data]
			.sort((a, b) => a.index - b.index)
			.map((d) => Float32Array.from(d.embedding));
	}

	// Ends the reasoning of an in-flight chat completion now. Its id is in the streamed chunks, and the request must have
	// set `reasoning_control: true`.
	async endReasoning(completionId: string): Promise<void> {
		const body = { id: completionId, action: 'reasoning_end' };
		const result: { success?: boolean; message?: string } = this.parse(
			await this.run('control', body, undefined)
		);
		if (result.success === false) {
			throw new LlamaCppError(
				result.message ?? 'reasoning_end failed',
				400,
				'invalid_request_error'
			);
		}
	}

	// Calls any supported llama-server route with a raw body; resolves with the parsed response (null for a streamed
	// one, whose chunks go to onChunk).
	async request(
		route: RouteName,
		body: unknown,
		options: RawRequestOptions = {}
	): Promise<unknown> {
		const parser = new SseParser();
		let streamError: LlamaCppError | null = null;
		const response = await this.run(route, body, options.signal, (text) => {
			for (const data of parser.push(text)) {
				if (data === '[DONE]') continue;
				const chunk: unknown = JSON.parse(data);
				if (typeof chunk === 'object' && chunk !== null && 'error' in chunk) {
					streamError = errorFromJson(chunk, 500);
					continue;
				}
				if (!options.signal?.aborted) options.onChunk?.(chunk);
			}
		});
		if (response.aborted) throw new AbortError(undefined);
		if (streamError) throw streamError;
		return response.body ? this.parse(response) : null;
	}

	// Stops in-flight work and frees the engine's context; resolves once its memory is returned and every in-flight
	// request has settled. The model's weights are freed with the last engine that uses them (see
	// EngineOptions.weightsFrom). Idempotent.
	close(): Promise<void> {
		this.closing ??= this.native.close().then(async () => {
			await Promise.allSettled([...this.inFlight]);
		});
		return this.closing;
	}

	// Runs one route. A chunk handler that throws cancels the request, which then rejects with what it threw.
	private async run(
		route: RouteName,
		body: unknown,
		signal: AbortSignal | undefined,
		onChunk?: (chunk: string) => void
	): Promise<RouteResponse> {
		if (signal?.aborted) return { status: 0, body: '', aborted: true };
		const handler: { failed: boolean; error: unknown } = {
			failed: false,
			error: undefined,
		};
		const request = this.native.request(
			route,
			JSON.stringify(body ?? {}),
			onChunk
				&& ((chunk) => {
					if (handler.failed) return;
					try {
						onChunk(chunk);
					} catch (error) {
						handler.failed = true;
						handler.error = error;
						request.cancel();
					}
				})
		);
		let aborted = false;
		const abort = () => {
			aborted = true;
			request.cancel();
		};
		signal?.addEventListener('abort', abort);
		const settled = request.promise.then(
			() => undefined,
			() => undefined
		);
		this.inFlight.add(settled);
		void settled.then(() => this.inFlight.delete(settled));
		let response: { status: number; body: string };
		try {
			response = await request.promise;
		} catch (err) {
			throw fromNativeError(err);
		} finally {
			signal?.removeEventListener('abort', abort);
		}
		if (handler.failed) throw handler.error;
		// a request that finished before the signal fired keeps its result
		return { ...response, aborted: aborted && response.status === 499 };
	}

	// Parses a non-streamed response, throwing llama.cpp's error for a non-200 status.
	private parse<T>(response: RouteResponse): T {
		if (response.status !== 200) throw errorFromBody(response.status, response.body);
		return JSON.parse(response.body);
	}
}

// Loads an engine from its options. The signal aborts the load (inside llama.cpp, between tensors; on shared weights,
// once the context is created).
export async function loadEngine(
	createNative: () => NativeEngine,
	options: EngineOptions,
	signal?: AbortSignal
): Promise<Engine> {
	const owner = options.weightsFrom && nativeEngines.get(options.weightsFrom);
	if (options.weightsFrom && !owner)
		throw new TypeError('weightsFrom must be an Engine');
	if (signal?.aborted) throw new AbortError(undefined);
	const native = createNative();
	const abort = () => native.cancelLoad();
	signal?.addEventListener('abort', abort);
	try {
		const meta = JSON.parse(await native.load(engineArgs(options), owner));
		// a load that finished as the signal fired isn't wanted any more
		if (signal?.aborted) throw new AbortError(undefined);
		return new Engine(native, {
			contextSize: meta.context_size,
			slots: meta.slots,
			trainContextSize: meta.train_context_size,
			modalities: meta.modalities,
			chatTemplateCaps: meta.chat_template_caps,
		});
	} catch (err) {
		await native.close();
		throw fromNativeError(err);
	} finally {
		signal?.removeEventListener('abort', abort);
	}
}
