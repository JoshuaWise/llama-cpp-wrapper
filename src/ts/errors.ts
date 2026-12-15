// An error reported by llama.cpp (or by this package's native layer), with llama-server's HTTP status and error type
// (e.g. "invalid_request_error", "server_error").
export class LlamaCppError extends Error {
	readonly status: number;
	readonly type: string;

	constructor(message: string, status: number, type: string) {
		super(message);
		this.name = 'LlamaCppError';
		this.status = status;
		this.type = type;
	}
}

// A prompt doesn't fit in the context (llama.cpp's "exceed_context_size_error").
export class ContextSizeExceededError extends LlamaCppError {
	readonly promptTokens: number;
	readonly contextSize: number;

	constructor(message: string, promptTokens: number, contextSize: number) {
		super(message, 400, 'exceed_context_size_error');
		this.name = 'ContextSizeExceededError';
		this.promptTokens = promptTokens;
		this.contextSize = contextSize;
	}
}

// An engine can't run entirely on a GPU: there's no usable GPU, or its arguments would place work on the CPU.
export class NoGpuError extends LlamaCppError {
	constructor(message: string, status: number) {
		super(message, status, 'no_gpu_error');
		this.name = 'NoGpuError';
	}
}

// An operation was aborted through its AbortSignal. `partial` holds what was produced before the abort, if anything.
export class AbortError<T = undefined> extends Error {
	readonly partial: T;

	constructor(partial: T, cause?: unknown) {
		super('the operation was aborted', cause === undefined ? undefined : { cause });
		this.name = 'AbortError';
		this.partial = partial;
	}
}

// Builds the error for llama-server's error JSON ({"error": {...}}, or just its inner object).
export function errorFromJson(json: unknown, fallbackStatus: number): LlamaCppError {
	const body = isObject(json) && isObject(json.error) ? json.error : json;
	if (!isObject(body)) {
		return new LlamaCppError(String(body), fallbackStatus, 'server_error');
	}
	const message =
		typeof body.message === 'string' ? body.message : JSON.stringify(body);
	const status = typeof body.code === 'number' ? body.code : fallbackStatus;
	const type = typeof body.type === 'string' ? body.type : 'server_error';
	if (type === 'exceed_context_size_error') {
		return new ContextSizeExceededError(
			message,
			numberOr(body.n_prompt_tokens, -1),
			numberOr(body.n_ctx, -1)
		);
	}
	if (type === 'no_gpu_error') {
		return new NoGpuError(message, status);
	}
	return new LlamaCppError(message, status, type);
}

// Parses a response body as llama-server's error JSON; bodies that aren't JSON become the message.
export function errorFromBody(status: number, body: string): LlamaCppError {
	try {
		return errorFromJson(JSON.parse(body), status);
	} catch (err) {
		if (!(err instanceof SyntaxError)) throw err;
		return new LlamaCppError(
			body || `request failed with status ${status}`,
			status,
			'server_error'
		);
	}
}

function isObject(value: unknown): value is { readonly [key: string]: unknown } {
	return typeof value === 'object' && value !== null;
}

function numberOr(value: unknown, fallback: number): number {
	return typeof value === 'number' ? value : fallback;
}
