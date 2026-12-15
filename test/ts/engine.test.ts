import { Engine, loadEngine, NativeEngine } from '../../src/ts/engine';
import {
	AbortError,
	ContextSizeExceededError,
	LlamaCppError,
	NoGpuError,
} from '../../src/ts/errors';

interface Call {
	readonly route: string;
	readonly body: unknown;
}

// A scripted stand-in for the native engine: each request streams `chunks` (if a handler is given) and then
// resolves with `response`, unless cancelled first.
class FakeNative implements NativeEngine {
	readonly calls: Call[] = [];
	closes = 0;
	cancelled = 0;
	loadResult: Promise<string> = Promise.resolve(
		JSON.stringify({
			context_size: 512,
			slots: 1,
			train_context_size: 4096,
			modalities: { image: false, audio: false, video: false },
			chat_template_caps: { supports_tools: true },
		})
	);
	loadCancelled = false;
	script: { chunks: string[]; response: { status: number; body: string } } = {
		chunks: [],
		response: { status: 200, body: '{}' },
	};

	load(): Promise<string> {
		return this.loadResult;
	}
	cancelLoad(): void {
		this.loadCancelled = true;
	}
	request(route: string, body: string, onChunk?: (chunk: string) => void) {
		this.calls.push({ route, body: JSON.parse(body) });
		let cancelled = false;
		const { chunks, response } = this.script;
		const promise = (async () => {
			// like the addon: a cancel counts only if it cuts the stream short
			let stoppedEarly = false;
			for (const chunk of chunks) {
				await Promise.resolve();
				if (cancelled) {
					stoppedEarly = true;
					break;
				}
				onChunk?.(chunk);
			}
			await Promise.resolve();
			return stoppedEarly || (cancelled && chunks.length === 0)
				? {
						status: 499,
						body: '{"error":{"code":499,"message":"the request was cancelled","type":"abort"}}',
					}
				: response;
		})();
		return {
			promise,
			cancel: () => {
				cancelled = true;
				this.cancelled++;
			},
		};
	}
	close(): Promise<void> {
		this.closes++;
		return Promise.resolve();
	}
}

const sse = (payload: unknown) => `data: ${JSON.stringify(payload)}\n\n`;
const delta = (d: object, finish_reason: string | null = null) =>
	sse({ id: 'c1', choices: [{ index: 0, delta: d, finish_reason }] });

async function engineWith(native: FakeNative): Promise<Engine> {
	return loadEngine(() => native, { model: 'm.gguf' });
}

describe('loadEngine', () => {
	it('exposes the metadata', async () => {
		const engine = await engineWith(new FakeNative());
		expect(engine.meta).toEqual({
			contextSize: 512,
			slots: 1,
			trainContextSize: 4096,
			modalities: { image: false, audio: false, video: false },
			chatTemplateCaps: { supports_tools: true },
		});
	});

	it('maps native load errors and closes the native engine', async () => {
		const native = new FakeNative();
		native.loadResult = Promise.reject(
			Object.assign(new Error('no GPU here'), { status: 500, type: 'no_gpu_error' })
		);
		await expect(engineWith(native)).rejects.toBeInstanceOf(NoGpuError);
		expect(native.closes).toBe(1);
	});

	it('cancels the load when the signal aborts', async () => {
		const native = new FakeNative();
		let reject: (err: unknown) => void = () => {};
		native.loadResult = new Promise((_, r) => (reject = r));
		const controller = new AbortController();
		const loading = loadEngine(() => native, {}, controller.signal);
		controller.abort();
		expect(native.loadCancelled).toBe(true);
		reject(Object.assign(new Error('aborted'), { status: 499, type: 'abort' }));
		await expect(loading).rejects.toBeInstanceOf(AbortError);
	});

	it('closes the native engine when the load is aborted', async () => {
		const native = new FakeNative();
		native.loadResult = Promise.reject(
			Object.assign(new Error('aborted'), { status: 499, type: 'abort' })
		);
		await expect(
			loadEngine(() => native, {}, AbortSignal.abort('later'))
		).rejects.toBeInstanceOf(AbortError);
		const controller = new AbortController();
		const loading = loadEngine(() => native, {}, controller.signal);
		controller.abort();
		await expect(loading).rejects.toBeInstanceOf(AbortError);
		expect(native.closes).toBe(1);
	});

	it('closes an engine whose load finished as the signal fired', async () => {
		const native = new FakeNative();
		const controller = new AbortController();
		const loading = loadEngine(() => native, {}, controller.signal);
		controller.abort();
		await expect(loading).rejects.toBeInstanceOf(AbortError);
		expect(native.closes).toBe(1);
	});

	it('rejects at once for an already-aborted signal', async () => {
		let created = false;
		const signal = AbortSignal.abort();
		await expect(
			loadEngine(
				() => {
					created = true;
					return new FakeNative();
				},
				{},
				signal
			)
		).rejects.toBeInstanceOf(AbortError);
		expect(created).toBe(false);
	});
});

describe('Engine.chat', () => {
	it('streams internally and accumulates the result', async () => {
		const native = new FakeNative();
		native.script = {
			chunks: [
				delta({ reasoning_content: 'hmm' }),
				delta({ content: 'Hi' }),
				delta({}, 'stop'),
				sse({
					id: 'c1',
					choices: [],
					usage: { prompt_tokens: 1, completion_tokens: 2, total_tokens: 3 },
				}),
				'data: [DONE]\n\n',
			],
			response: { status: 200, body: '' },
		};
		const engine = await engineWith(native);
		const seen: unknown[] = [];
		const result = await engine.chat(
			{ messages: [{ role: 'user', content: 'x' }] },
			{ onChunk: (c) => seen.push(c) }
		);
		expect(native.calls[0].body).toMatchObject({
			stream: true,
			stream_options: { include_usage: true },
		});
		expect(result.parts).toEqual([
			{ type: 'reasoning', text: 'hmm' },
			{ type: 'content', text: 'Hi' },
		]);
		expect(result.finishReason).toBe('stop');
		expect(result.usage?.total_tokens).toBe(3);
		expect(seen).toHaveLength(4);
	});

	it('rejects with the partial result when aborted', async () => {
		const native = new FakeNative();
		native.script = {
			chunks: [
				delta({ content: 'a' }),
				delta({ content: 'b' }),
				delta({ content: 'c' }),
			],
			response: { status: 200, body: '' },
		};
		const engine = await engineWith(native);
		const controller = new AbortController();
		const chat = engine.chat(
			{ messages: [] },
			{ signal: controller.signal, onChunk: () => controller.abort() }
		);
		const err = await chat.catch((e) => e);
		expect(err).toBeInstanceOf(AbortError);
		expect(err.partial.parts).toEqual([{ type: 'content', text: 'a' }]);
		expect(native.cancelled).toBe(1);
	});

	it('maps an error response to its error type', async () => {
		const native = new FakeNative();
		native.script = {
			chunks: [],
			response: {
				status: 400,
				body: JSON.stringify({
					error: {
						code: 400,
						message: 'too long',
						type: 'exceed_context_size_error',
						n_prompt_tokens: 9,
						n_ctx: 4,
					},
				}),
			},
		};
		const engine = await engineWith(native);
		await expect(engine.chat({ messages: [] })).rejects.toBeInstanceOf(
			ContextSizeExceededError
		);
	});

	it('never starts a request whose signal already aborted', async () => {
		const native = new FakeNative();
		const engine = await engineWith(native);
		await expect(
			engine.chat({ messages: [] }, { signal: AbortSignal.abort() })
		).rejects.toBeInstanceOf(AbortError);
		expect(native.calls).toHaveLength(0);
	});

	it('stops calling onChunk once the signal fires', async () => {
		const native = new FakeNative();
		native.request = (_route, _body, onChunk) => {
			const delivered = Promise.resolve().then(() => {
				onChunk?.(delta({ content: 'a' }));
				onChunk?.(delta({ content: 'b' }));
			});
			return {
				promise: delivered.then(() => ({
					status: 499,
					body: '{"error":{"code":499,"message":"x","type":"abort"}}',
				})),
				cancel: () => {},
			};
		};
		const engine = await engineWith(native);
		const controller = new AbortController();
		const seen: unknown[] = [];
		const chatting = engine.chat(
			{ messages: [] },
			{
				signal: controller.signal,
				onChunk: (c) => {
					seen.push(c);
					controller.abort();
				},
			}
		);
		await expect(chatting).rejects.toMatchObject({
			partial: { parts: [{ type: 'content', text: 'ab' }] },
		});
		expect(seen).toHaveLength(1);
	});

	it('keeps a result that finished before the signal fired', async () => {
		const native = new FakeNative();
		native.script = {
			chunks: [delta({ content: 'done' }, 'stop')],
			response: { status: 200, body: '' },
		};
		const engine = await engineWith(native);
		const controller = new AbortController();
		const result = await engine.chat(
			{ messages: [] },
			{ signal: controller.signal, onChunk: () => controller.abort() }
		);
		expect(result.parts).toEqual([{ type: 'content', text: 'done' }]);
	});

	it("keeps the caller's other stream options", async () => {
		const native = new FakeNative();
		const engine = await engineWith(native);
		await engine.chat({
			messages: [],
			stream_options: { continuous_usage_stats: true },
		});
		expect(native.calls[0].body).toMatchObject({
			stream: true,
			stream_options: { continuous_usage_stats: true, include_usage: true },
		});
	});

	it('rejects requests stopped by close()', async () => {
		const native = new FakeNative();
		const engine = await engineWith(native);
		let finish: (r: { status: number; body: string }) => void = () => {};
		native.request = (_route, _body, onChunk) => {
			onChunk?.(delta({ content: 'partial' }));
			return { promise: new Promise((r) => (finish = r)), cancel: () => {} };
		};
		const chatting = engine.chat({ messages: [] });
		const closing = engine.close();
		finish({
			status: 503,
			body: '{"error":{"code":503,"message":"the engine was closed","type":"unavailable_error"}}',
		});
		await expect(chatting).rejects.toMatchObject({
			status: 503,
			type: 'unavailable_error',
		});
		await closing;
	});

	it('reports an error sent mid-stream', async () => {
		const native = new FakeNative();
		native.script = {
			chunks: [
				delta({ content: 'a' }),
				sse({ error: { code: 500, message: 'boom', type: 'server_error' } }),
			],
			response: { status: 200, body: '' },
		};
		const engine = await engineWith(native);
		await expect(engine.chat({ messages: [] })).rejects.toMatchObject({
			message: 'boom',
			type: 'server_error',
		});
	});

	it('cancels the request and rejects with what onChunk threw', async () => {
		const native = new FakeNative();
		native.script = {
			chunks: [delta({ content: 'a' }), delta({ content: 'b' })],
			response: { status: 200, body: '' },
		};
		const engine = await engineWith(native);
		const thrown = Object.assign(new Error('mine'), {
			status: 1,
			type: 'not-native',
		});
		await expect(
			engine.chat(
				{ messages: [] },
				{
					onChunk: () => {
						throw thrown;
					},
				}
			)
		).rejects.toBe(thrown);
		expect(native.cancelled).toBe(1);
	});
});

describe('Engine helpers', () => {
	it('call their routes and unwrap the responses', async () => {
		const native = new FakeNative();
		const engine = await engineWith(native);
		const respond = (body: unknown) =>
			(native.script = {
				chunks: [],
				response: { status: 200, body: JSON.stringify(body) },
			});

		respond({ input_tokens: 42 });
		expect(await engine.countChatTokens({ messages: [] })).toBe(42);
		respond({ prompt: '<p>' });
		expect(await engine.applyTemplate({ messages: [] })).toBe('<p>');
		respond({ tokens: [1, 2] });
		expect(
			await engine.tokenize('hi', { addSpecial: true, parseSpecial: false })
		).toEqual([1, 2]);
		expect(native.calls[2].body).toEqual({
			content: 'hi',
			add_special: true,
			parse_special: false,
		});
		respond({ content: 'hi' });
		expect(await engine.detokenize([1, 2])).toBe('hi');
		respond({
			data: [
				{ index: 1, embedding: [0, 1] },
				{ index: 0, embedding: [1, 0] },
			],
		});
		expect(await engine.embed(['a', [1, 2]])).toEqual([
			Float32Array.from([1, 0]),
			Float32Array.from([0, 1]),
		]);
		expect(native.calls[4].body).toEqual({ input: ['a', [1, 2]] });
		respond({ success: true });
		await engine.endReasoning('c1');
		expect(native.calls[5]).toEqual({
			route: 'control',
			body: { id: 'c1', action: 'reasoning_end' },
		});
		respond({ content: 'out' });
		expect(await engine.complete({ prompt: 'p' })).toMatchObject({ content: 'out' });
		expect(native.calls[6].body).toEqual({ prompt: 'p', stream: false });
	});

	it('report a failed endReasoning', async () => {
		const native = new FakeNative();
		const engine = await engineWith(native);
		native.script = {
			chunks: [],
			response: {
				status: 200,
				body: '{"success":false,"message":"reasoning control not enabled"}',
			},
		};
		await expect(engine.endReasoning('c1')).rejects.toMatchObject({
			message: 'reasoning control not enabled',
		});
	});

	it('map native rejections to LlamaCppError', async () => {
		const native = new FakeNative();
		const engine = await engineWith(native);
		native.request = () => ({
			promise: Promise.reject(
				Object.assign(new Error('the engine is closed'), {
					status: 503,
					type: 'unavailable_error',
				})
			),
			cancel: () => {},
		});
		await expect(
			engine.tokenize('x', { addSpecial: false, parseSpecial: false })
		).rejects.toBeInstanceOf(LlamaCppError);
	});

	it('stream raw chunks from request(), and reject on an error sent mid-stream', async () => {
		const native = new FakeNative();
		const engine = await engineWith(native);
		native.script = {
			chunks: [delta({ content: 'a' }), 'data: [DONE]\n\n'],
			response: { status: 200, body: '' },
		};
		const chunks: unknown[] = [];
		await expect(
			engine.request(
				'chat_completions',
				{ stream: true },
				{ onChunk: (c) => chunks.push(c) }
			)
		).resolves.toBeNull();
		expect(chunks).toHaveLength(1);

		native.script = {
			chunks: [
				delta({ content: 'a' }),
				sse({
					error: { code: 500, message: 'parse failed', type: 'server_error' },
				}),
			],
			response: { status: 200, body: '' },
		};
		chunks.length = 0;
		await expect(
			engine.request(
				'chat_completions',
				{ stream: true },
				{ onChunk: (c) => chunks.push(c) }
			)
		).rejects.toMatchObject({ message: 'parse failed', type: 'server_error' });
		expect(chunks).toHaveLength(1);
	});

	it('send an empty object for a request() without a body', async () => {
		const native = new FakeNative();
		const engine = await engineWith(native);
		await engine.request('props', undefined);
		expect(native.calls[0]).toEqual({ route: 'props', body: {} });
	});

	it('settle in-flight requests before close() resolves', async () => {
		const native = new FakeNative();
		const engine = await engineWith(native);
		let finish: (r: { status: number; body: string }) => void = () => {};
		native.request = () => ({
			promise: new Promise((r) => (finish = r)),
			cancel: () => {},
		});
		const events: string[] = [];
		const pending = engine
			.tokenize('x', { addSpecial: false, parseSpecial: false })
			.then(
				() => events.push('request'),
				() => events.push('request')
			);
		const closing = engine.close().then(() => events.push('close'));
		await new Promise((r) => setTimeout(r, 10));
		finish({
			status: 503,
			body: '{"error":{"code":503,"message":"closed","type":"unavailable_error"}}',
		});
		await Promise.all([pending, closing]);
		expect(events).toEqual(['request', 'close']);
	});

	it('close the native engine once', async () => {
		const native = new FakeNative();
		const engine = await engineWith(native);
		await Promise.all([engine.close(), engine.close()]);
		await engine.close();
		expect(native.closes).toBe(1);
	});
});
