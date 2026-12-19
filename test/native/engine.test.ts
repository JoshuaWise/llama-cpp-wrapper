import { spawnSync } from 'node:child_process';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import {
	addonPath,
	gpuBackend,
	models,
	native,
	quiet,
	RawEngine,
	ssePayloads,
} from './native';

jest.setTimeout(120_000);

const storiesArgs = ['-m', models.stories, '-c', '256', '-np', '1', ...quiet];
const chatBody = (content: string, maxTokens: number, stream: boolean) =>
	JSON.stringify({
		messages: [{ role: 'user', content }],
		max_tokens: maxTokens,
		temperature: 0,
		stream,
	});

interface LoadError {
	readonly message: string;
	readonly status: number;
	readonly type: string;
}

// Loads an engine and returns its rejection, expecting the load to fail.
async function loadError(args: string[]): Promise<LoadError> {
	const engine = new (native().Engine)();
	try {
		await engine.load(args);
	} catch (err) {
		// the addon's errors come from Node's own realm, not Jest's, so instanceof Error doesn't apply
		if (typeof err !== 'object' || err === null) throw err;
		return {
			message: Reflect.get(err, 'message'),
			status: Reflect.get(err, 'status'),
			type: Reflect.get(err, 'type'),
		};
	} finally {
		await engine.close();
	}
	throw new Error('the load unexpectedly succeeded');
}

// Runs a script in a fresh Node process with the addon loaded as `addon`; returns its last stdout line, parsed.
function inChild(
	script: string,
	options: {
		env?: NodeJS.ProcessEnv;
		cwd?: string;
		nodeArgs?: string[];
		before?: string;
	} = {}
) {
	const source = `
		${options.before ?? ''}
		const m = { exports: {} };
		process.dlopen(m, ${JSON.stringify(addonPath)});
		const addon = m.exports;
		(async () => { ${script} })().catch((err) => { console.log(JSON.stringify({ thrown: String(err) })); process.exitCode = 3; });
	`;
	const result = spawnSync(
		process.execPath,
		[...(options.nodeArgs ?? []), '-e', source],
		{
			encoding: 'utf8',
			env: options.env ?? process.env,
			cwd: options.cwd,
			timeout: 120_000,
		}
	);
	const lines = result.stdout.trim().split('\n');
	return {
		status: result.status,
		signal: result.signal,
		stderr: result.stderr,
		last: lines[lines.length - 1],
	};
}

describe('engine lifecycle', () => {
	let engine: RawEngine;

	beforeAll(async () => {
		engine = new (native().Engine)();
		const meta = JSON.parse(await engine.load(storiesArgs));
		expect(meta.context_size).toBeGreaterThan(0);
		expect(meta.slots).toBe(1);
		expect(meta.modalities).toEqual({ image: false, audio: false, video: false });
	});

	afterAll(() => engine.close());

	it('answers non-streamed requests', async () => {
		const tokenized = await engine.request(
			'tokenize',
			JSON.stringify({ content: 'Hello world' })
		).promise;
		expect(tokenized.status).toBe(200);
		const { tokens } = JSON.parse(tokenized.body);
		expect(tokens.length).toBeGreaterThan(0);
		const detokenized = await engine.request('detokenize', JSON.stringify({ tokens }))
			.promise;
		expect(JSON.parse(detokenized.body).content.trim()).toBe('Hello world');

		const chat = await engine.request(
			'chat_completions',
			chatBody('Once upon a time', 8, false)
		).promise;
		expect(chat.status).toBe(200);
		const result = JSON.parse(chat.body);
		expect(result.usage.completion_tokens).toBe(8);
		expect(result.choices[0].finish_reason).toBe('length');
	});

	it('streams chat chunks in order', async () => {
		const chunks: string[] = [];
		const res = await engine.request(
			'chat_completions',
			chatBody('Once upon a time', 12, true),
			(c) => chunks.push(c)
		).promise;
		expect(res.status).toBe(200);
		expect(chunks[chunks.length - 1]).toBe('data: [DONE]\n\n');
		const payloads = ssePayloads(chunks);
		const text = payloads.map((p) => p.choices[0]?.delta.content ?? '').join('');
		expect(text.length).toBeGreaterThan(0);
		expect(payloads[payloads.length - 1].choices[0].finish_reason).toBe('length');

		// the same request, not streamed, at temperature 0 produces the same text
		const whole = await engine.request(
			'chat_completions',
			chatBody('Once upon a time', 12, false)
		).promise;
		expect(JSON.parse(whole.body).choices[0].message.content).toBe(text);
	});

	it('reports a cancelled request as aborted', async () => {
		const streamed = engine.request(
			'chat_completions',
			chatBody('Once upon a time', 200, true),
			() => {}
		);
		setTimeout(() => streamed.cancel(), 50);
		const plain = engine.request(
			'chat_completions',
			chatBody('Once upon a time', 200, false)
		);
		setTimeout(() => plain.cancel(), 50);
		for (const response of await Promise.all([streamed.promise, plain.promise])) {
			expect(response.status).toBe(499);
			expect(JSON.parse(response.body).error.type).toBe('abort');
		}
	});

	it('stops generating when cancelled and keeps the partial output', async () => {
		const chunks: string[] = [];
		const req = engine.request(
			'chat_completions',
			chatBody('Once upon a time', 200, true),
			(c) => {
				chunks.push(c);
				if (chunks.length === 3) req.cancel();
			}
		);
		await req.promise;
		const payloads = ssePayloads(chunks);
		expect(payloads.length).toBeGreaterThanOrEqual(3);
		expect(payloads.length).toBeLessThan(20);

		// the slot is free again
		const after = await engine.request('chat_completions', chatBody('Hi', 2, false))
			.promise;
		expect(after.status).toBe(200);
	});

	it('stops prompt processing within a micro-batch when cancelled', async () => {
		// a hybrid model with small micro-batches, so the prompt takes many of them
		const lfm2 = new (native().Engine)();
		await lfm2.load([
			'-m',
			models.lfm2,
			'-c',
			'4096',
			'-np',
			'1',
			'-b',
			'32',
			'-ub',
			'32',
			...quiet,
		]);
		try {
			const prompt = 'The quick brown fox jumps over the lazy dog. '.repeat(60);
			const started = Date.now();
			await lfm2.request('chat_completions', chatBody(prompt, 1, true), () => {})
				.promise;
			const fullPrompt = Date.now() - started;

			const req = lfm2.request(
				'chat_completions',
				chatBody(`Again: ${prompt}`, 1, true),
				() => {}
			);
			await new Promise((r) => setTimeout(r, fullPrompt / 6));
			const cancelled = Date.now();
			req.cancel();
			await req.promise;
			expect(Date.now() - cancelled).toBeLessThan(500);

			// the slot is released after the micro-batch in progress, not after the whole prompt
			const next = Date.now();
			await lfm2.request('chat_completions', chatBody('Hi', 1, false)).promise;
			expect(Date.now() - next).toBeLessThan(fullPrompt / 2);
		} finally {
			await lfm2.close();
		}
	});

	it('rejects with what a chunk callback throws, and stops the request', async () => {
		const thrown = new Error('callback failed');
		const req = engine.request(
			'chat_completions',
			chatBody('Once upon a time', 200, true),
			() => {
				throw thrown;
			}
		);
		await expect(req.promise).rejects.toBe(thrown);
	});

	it('rejects with undefined when a chunk callback throws undefined', async () => {
		const req = engine.request(
			'chat_completions',
			chatBody('Once upon a time', 200, true),
			() => {
				throw undefined;
			}
		);
		await expect(req.promise).rejects.toBeUndefined();
	});

	it('reports llama.cpp errors as responses', async () => {
		const bad = await engine.request('chat_completions', '{not json').promise;
		expect(bad.status).toBe(400);
		expect(JSON.parse(bad.body).error.type).toBe('invalid_request_error');

		// a parameter of the wrong type falls back to its default (llama.cpp catches its JSON error for it)
		const wrongType = await engine.request(
			'chat_completions',
			JSON.stringify({
				...JSON.parse(chatBody('Hi', 1, false)),
				parallel_tool_calls: 'x',
			})
		).promise;
		expect(wrongType.status).toBe(200);

		const tooLong = await engine.request(
			'chat_completions',
			chatBody('word '.repeat(2000), 4, false)
		).promise;
		expect(tooLong.status).toBe(400);
		const error = JSON.parse(tooLong.body).error;
		expect(error.type).toBe('exceed_context_size_error');
		expect(error.n_prompt_tokens).toBeGreaterThan(error.n_ctx);
	});

	it('rejects unknown routes', async () => {
		await expect(engine.request('no_such_route', '{}').promise).rejects.toMatchObject(
			{
				status: 404,
				type: 'not_found_error',
			}
		);
	});
});

describe('engine load', () => {
	it('fails on invalid arguments without exiting the process', async () => {
		for (const args of [
			['--version'],
			['--list-devices'],
			['-m', models.stories, '-c', 'abc'],
		]) {
			expect(await loadError([...args, ...quiet])).toMatchObject({
				type: 'invalid_request_error',
				status: 400,
			});
		}
	});

	it('fails for a missing model', async () => {
		const error = await loadError([
			'-m',
			path.join(os.tmpdir(), 'no-such-model.gguf'),
			...quiet,
		]);
		expect(error.type).toBe('server_error');
		expect(error.message).toContain('no-such-model.gguf');
	});

	it('rejects context shift', async () => {
		expect(await loadError([...storiesArgs, '--context-shift'])).toMatchObject({
			type: 'invalid_request_error',
		});
	});

	it('rejects the legacy template engine, unless special tokens in messages may be read as such', async () => {
		expect(await loadError([...storiesArgs, '--no-jinja'])).toMatchObject({
			type: 'invalid_request_error',
			message: expect.stringContaining('--chat-input-special'),
		});
		const engine = new (native().Engine)();
		await engine.load([...storiesArgs, '--no-jinja', '--chat-input-special']);
		await engine.close();
	});

	it('rejects idle sleep, which an engine can hang closing from', async () => {
		expect(
			await loadError([...storiesArgs, '--sleep-idle-seconds', '1'])
		).toMatchObject({
			type: 'invalid_request_error',
		});
	});

	it('rejects downloads', async () => {
		expect(await loadError(['-hf', 'ggml-org/models', ...quiet])).toMatchObject({
			type: 'invalid_request_error',
		});
	});

	it('rejects every setting that would place work on the CPU', async () => {
		const cpuPlacements = [
			['-ngl', '10'],
			['-ngl', '0'],
			['--cpu-moe'],
			['--n-cpu-moe', '2'],
			['-ot', 'blk\\.0\\..*=CPU'],
			['--device', 'none'],
			['--no-kv-offload'],
			['--no-mmproj-offload'],
			['--no-op-offload'],
			['-ngld', '3'],
			['--moe-cache-cpu-share', '0.5'],
			['--moe-cache-fit'],
		];
		for (const placement of cpuPlacements) {
			const error = await loadError([...storiesArgs, ...placement]);
			expect({ placement, type: error.type }).toEqual({
				placement,
				type: 'no_gpu_error',
			});
		}
	});

	it('accepts -ngl all and auto', async () => {
		for (const ngl of ['all', 'auto']) {
			const engine = new (native().Engine)();
			await engine.load([...storiesArgs, '-ngl', ngl]);
			await engine.close();
		}
	});

	it('can be cancelled', async () => {
		const engine = new (native().Engine)();
		const load = engine.load(storiesArgs);
		engine.cancelLoad();
		await expect(load).rejects.toMatchObject({ type: 'abort' });
		await engine.close();
	});

	it('only loads once', async () => {
		const engine = new (native().Engine)();
		await engine.load(storiesArgs);
		await expect(engine.load(storiesArgs)).rejects.toMatchObject({
			type: 'server_error',
		});
		await engine.close();
	});
});

describe('engine close', () => {
	it('is idempotent and fails later requests', async () => {
		const engine = new (native().Engine)();
		await engine.load(storiesArgs);
		await Promise.all([engine.close(), engine.close()]);
		await engine.close();
		await expect(engine.request('props', '').promise).rejects.toMatchObject({
			type: 'unavailable_error',
		});
	});

	it('stops in-flight requests', async () => {
		const engine = new (native().Engine)();
		await engine.load(storiesArgs);
		const chunks: string[] = [];
		const req = engine.request(
			'chat_completions',
			chatBody('Once upon a time', 10_000, true),
			(c) => chunks.push(c)
		);
		while (chunks.length < 2) await new Promise((r) => setTimeout(r, 10));
		const started = Date.now();
		await engine.close();
		expect(Date.now() - started).toBeLessThan(10_000);
		await req.promise; // settles, with whatever was produced
	});

	it('fails requests it stops as closed, not cancelled', async () => {
		const engine = new (native().Engine)();
		await engine.load(storiesArgs);
		const chunks: string[] = [];
		const req = engine.request(
			'chat_completions',
			chatBody('Once upon a time', 10_000, true),
			(c) => chunks.push(c)
		);
		while (chunks.length < 2) await new Promise((r) => setTimeout(r, 10));
		await engine.close();
		const response = await req.promise;
		expect(response.status).toBe(503);
		expect(JSON.parse(response.body).error.type).toBe('unavailable_error');
	});

	it('refuses to load once closing has started', async () => {
		const engine = new (native().Engine)();
		const closing = engine.close();
		await expect(engine.load(storiesArgs)).rejects.toMatchObject({
			type: 'unavailable_error',
		});
		await closing;
	});

	it('ignores cancelLoad() before load()', async () => {
		const engine = new (native().Engine)();
		engine.cancelLoad();
		await expect(engine.load(storiesArgs)).resolves.toBeDefined();
		await engine.close();
	});

	it('reports a request cancelled just before close() as cancelled', async () => {
		const engine = new (native().Engine)();
		await engine.load(storiesArgs);
		const req = engine.request(
			'chat_completions',
			chatBody('Once upon a time', 10_000, true),
			() => {}
		);
		req.cancel();
		await engine.close();
		expect((await req.promise).status).toBe(499);
	});

	it('works while a load is in progress', async () => {
		const engine = new (native().Engine)();
		const load = engine.load(storiesArgs);
		await engine.close();
		await load.then(
			() => undefined,
			(err) => expect(err.type).toBe('unavailable_error')
		);
	});
});

describe('engine concurrency', () => {
	it('runs two engines at once', async () => {
		const [a, b] = [new (native().Engine)(), new (native().Engine)()];
		await Promise.all([a.load(storiesArgs), b.load(storiesArgs)]);
		const [ra, rb] = await Promise.all([
			a.request('chat_completions', chatBody('Once upon a time', 8, false)).promise,
			b.request('chat_completions', chatBody('Once upon a time', 8, false)).promise,
		]);
		expect(JSON.parse(ra.body).choices[0].message.content).toBe(
			JSON.parse(rb.body).choices[0].message.content
		);
		await Promise.all([a.close(), b.close()]);
	});

	it('serves concurrent requests on two slots', async () => {
		const engine = new (native().Engine)();
		const meta = JSON.parse(
			await engine.load(['-m', models.stories, '-c', '512', '-np', '2', ...quiet])
		);
		expect(meta.slots).toBe(2);
		const results = await Promise.all(
			['Once upon a time', 'The dog'].map(
				(prompt) =>
					engine.request('chat_completions', chatBody(prompt, 8, false)).promise
			)
		);
		for (const r of results)
			expect(JSON.parse(r.body).usage.completion_tokens).toBe(8);
		await engine.close();
	});
});

describe('process integration', () => {
	const load = `
		const engine = new addon.Engine();
		try { await engine.load(${JSON.stringify(storiesArgs)}); }
		catch (err) { console.log(JSON.stringify({ type: err.type, message: err.message })); await engine.close(); return; }
	`;

	// hiding the GPU needs the Vulkan loader; Metal can't be hidden
	const vulkanIt = process.platform === 'darwin' ? it.skip : it;
	vulkanIt('fails loudly without a GPU', () => {
		const env = { ...process.env };
		delete env.GGML_VK_VISIBLE_DEVICES; // the software Vulkan device is then ignored
		env.VK_ICD_FILENAMES = '/nonexistent.json';
		const child = inChild(
			`${load} console.log(JSON.stringify({ loaded: true })); await engine.close();`,
			{ env }
		);
		expect(child.status).toBe(0);
		const result = JSON.parse(child.last);
		expect(result.type).toBe('no_gpu_error');
		expect(result.message).toMatch(/loaded backends: .*CPU/);
	});

	it('applies the GPU rules to environment variables too', () => {
		const env = { ...process.env, LLAMA_ARG_N_GPU_LAYERS: '3' };
		const child = inChild(
			`${load} console.log(JSON.stringify({ loaded: true })); await engine.close();`,
			{ env }
		);
		expect(JSON.parse(child.last).type).toBe('no_gpu_error');
	});

	it('reports a config.ini option that would exit as an error', () => {
		const xdg = fs.mkdtempSync(path.join(os.tmpdir(), 'llama-cpp-wrapper-xdg-'));
		try {
			fs.mkdirSync(path.join(xdg, 'llama.cpp'));
			fs.writeFileSync(
				path.join(xdg, 'llama.cpp', 'config.ini'),
				'[*]\nlist-devices = false\n'
			);
			const env = { ...process.env, XDG_CONFIG_HOME: xdg };
			const child = inChild(
				`${load} console.log(JSON.stringify({ loaded: true })); await engine.close();`,
				{
					env,
				}
			);
			expect(child.status).toBe(0);
			expect(JSON.parse(child.last).type).toBe('invalid_request_error');
		} finally {
			fs.rmSync(xdg, { recursive: true, force: true });
		}
	});

	it("loads backends only from the addon's own directory", () => {
		// a working directory full of other libggml-* files: --device makes llama.cpp look for backends again
		const cwd = fs.mkdtempSync(path.join(os.tmpdir(), 'llama-cpp-wrapper-cwd-'));
		try {
			fs.cpSync(path.dirname(addonPath), cwd, { recursive: true });
			const script = `
				const engine = new addon.Engine();
				await engine.load([...${JSON.stringify(storiesArgs)}, '--device', ${JSON.stringify(`${gpuBackend}0`)}]);
				const libs = process.report.getReport().sharedObjects.filter((p) => /libggml/.test(p));
				await engine.close();
				console.log(JSON.stringify({ libs }));
			`;
			const child = inChild(script, { cwd });
			const { libs } = JSON.parse(child.last);
			expect(libs.length).toBeGreaterThan(0);
			for (const lib of libs) {
				expect(fs.realpathSync(path.dirname(lib))).toBe(
					fs.realpathSync(path.dirname(addonPath))
				);
			}
		} finally {
			fs.rmSync(cwd, { recursive: true, force: true });
		}
	});

	it('closes an engine that is garbage-collected without close()', () => {
		const script = `
			(() => { const e = new addon.Engine(); globalThis.loading = e.load(${JSON.stringify(storiesArgs)}); })();
			await globalThis.loading;
			globalThis.loading = null;
			for (let i = 0; i < 10; i++) { globalThis.gc(); await new Promise((r) => setTimeout(r, 50)); }
			console.log(JSON.stringify({ ok: true }));
		`;
		const child = inChild(script, { nodeArgs: ['--expose-gc'] });
		expect(child.signal).toBeNull();
		expect(child.status).toBe(0);
		expect(JSON.parse(child.last)).toEqual({ ok: true });
	});

	it('survives a load requested right after close(), then garbage collection', () => {
		const script = `
			for (let i = 0; i < 10; i++) {
				const engine = new addon.Engine();
				const closing = engine.close();
				await engine.load(${JSON.stringify(storiesArgs)}).catch(() => undefined);
				await closing;
			}
			for (let i = 0; i < 5; i++) { globalThis.gc(); await new Promise((r) => setTimeout(r, 20)); }
			console.log(JSON.stringify({ ok: true }));
		`;
		const child = inChild(script, { nodeArgs: ['--expose-gc'] });
		expect({ signal: child.signal, status: child.status }).toEqual({
			signal: null,
			status: 0,
		});
		expect(JSON.parse(child.last)).toEqual({ ok: true });
	});

	it('exits cleanly while a first request is still compiling GPU pipelines', () => {
		// right after the first request starts, the backend is compiling shaders into function-local caches, which
		// exit() would destroy before C++ exit handlers ran
		for (const delay of [1, 5, 20, 50, 80]) {
			const script = `
				const engine = new addon.Engine();
				await engine.load(${JSON.stringify(storiesArgs)});
				engine.request('chat_completions', ${JSON.stringify(chatBody('Once upon a time', 10_000, true))}, () => {});
				setTimeout(() => { console.log(JSON.stringify({ exiting: true })); process.exit(0); }, ${delay});
			`;
			const child = inChild(script);
			expect({ delay, signal: child.signal, status: child.status }).toEqual({
				delay,
				signal: null,
				status: 0,
			});
		}
	});

	it('exits cleanly while a model is loading', () => {
		for (const delay of [0, 5, 20]) {
			const script = `
				const engine = new addon.Engine();
				engine.load(${JSON.stringify(storiesArgs)}).catch(() => {});
				setTimeout(() => { console.log(JSON.stringify({ exiting: true })); process.exit(0); }, ${delay});
			`;
			const child = inChild(script);
			expect({ delay, signal: child.signal, status: child.status }).toEqual({
				delay,
				signal: null,
				status: 0,
			});
		}
	});

	it('exits with an uncaught exception during generation', () => {
		const script = `
			const engine = new addon.Engine();
			await engine.load(${JSON.stringify(storiesArgs)});
			engine.request('chat_completions', ${JSON.stringify(chatBody('Once upon a time', 10_000, true))}, () => {});
			setTimeout(() => { throw new Error('uncaught'); }, 20);
		`;
		const child = inChild(script);
		expect({ signal: child.signal, status: child.status }).toEqual({
			signal: null,
			status: 1,
		});
	});

	it('closes engines before exiting even when another exit listener throws or exits', () => {
		// listeners registered before the addon loaded run first; one that throws or exits skips the rest
		for (const listener of [
			'() => { throw new Error("listener"); }',
			'(code) => process.exit(code)',
		]) {
			const script = `
				const engine = new addon.Engine();
				await engine.load(${JSON.stringify(storiesArgs)});
				engine.request('chat_completions', ${JSON.stringify(chatBody('Once upon a time', 10_000, true))}, () => {});
				setTimeout(() => process.exit(0), 5);
			`;
			const child = inChild(script, { before: `process.on('exit', ${listener});` });
			// a sanitizer report would exit with another status
			expect({ listener, signal: child.signal, status: child.status }).toEqual({
				listener,
				signal: null,
				status: 0,
			});
		}
	});

	it('closes engines on a direct process.reallyExit()', () => {
		const script = `
			const engine = new addon.Engine();
			await engine.load(${JSON.stringify(storiesArgs)});
			engine.request('chat_completions', ${JSON.stringify(chatBody('Once upon a time', 10_000, true))}, () => {});
			setTimeout(() => process.reallyExit(0), 5);
		`;
		const child = inChild(script);
		expect({ signal: child.signal, status: child.status }).toEqual({
			signal: null,
			status: 0,
		});
	});

	it('runs engines in worker threads, which can be terminated mid-generation', () => {
		const worker = `
			const m = { exports: {} };
			process.dlopen(m, ${JSON.stringify(addonPath)});
			const engine = new m.exports.Engine();
			engine.load(${JSON.stringify(storiesArgs)}).then(() => {
				engine.request('chat_completions', ${JSON.stringify(chatBody('Once upon a time', 10_000, true))}, () => {});
				require('node:worker_threads').parentPort.postMessage('generating');
			});
		`;
		const script = `
			const { Worker } = require('node:worker_threads');
			const start = () => new Promise((resolve) => {
				const w = new Worker(${JSON.stringify(worker)}, { eval: true });
				w.on('message', () => resolve(w));
			});
			const first = await start();
			await new Promise((r) => setTimeout(r, 20));
			await first.terminate();
			await start(); // the process exits while this one generates
			console.log(JSON.stringify({ ok: true }));
			process.exit(0);
		`;
		const child = inChild(script);
		expect({ signal: child.signal, status: child.status }).toEqual({
			signal: null,
			status: 0,
		});
		expect(JSON.parse(child.last)).toEqual({ ok: true });
	});

	it('survives a worker that exits or throws with a load, request, or close in flight', () => {
		const inFlight = {
			load: `engine.load(${JSON.stringify(storiesArgs)}).catch(() => {});`,
			request: `await engine.load(${JSON.stringify(storiesArgs)});
				engine.request('chat_completions', ${JSON.stringify(chatBody('Once upon a time', 10_000, true))}, () => {});`,
			close: `await engine.load(${JSON.stringify(storiesArgs)});
				engine.request('chat_completions', ${JSON.stringify(chatBody('Once upon a time', 10_000, true))}, () => {});
				engine.close();`,
		};
		for (const [work, start] of Object.entries(inFlight)) {
			for (const end of ['process.exit(0)', 'throw new Error("worker")']) {
				const worker = `
					const m = { exports: {} };
					process.dlopen(m, ${JSON.stringify(addonPath)});
					const engine = new m.exports.Engine();
					(async () => {
						${start}
						setTimeout(() => { ${end}; }, 10);
					})();
				`;
				const script = `
					const { Worker } = require('node:worker_threads');
					const w = new Worker(${JSON.stringify(worker)}, { eval: true });
					w.on('error', () => {});
					await new Promise((resolve) => w.on('exit', resolve));
					console.log(JSON.stringify({ ok: true }));
				`;
				const child = inChild(script);
				expect({ work, end, signal: child.signal, status: child.status }).toEqual(
					{
						work,
						end,
						signal: null,
						status: 0,
					}
				);
			}
		}
	});

	it('survives a worker that exits while it is being terminated', () => {
		const worker = `
			const m = { exports: {} };
			process.dlopen(m, ${JSON.stringify(addonPath)});
			require('node:worker_threads').parentPort.postMessage('ready');
			setTimeout(() => process.exit(0), 1);
		`;
		const script = `
			const { Worker } = require('node:worker_threads');
			for (let i = 0; i < 60; i++) {
				const w = new Worker(${JSON.stringify(worker)}, { eval: true });
				await new Promise((resolve) => w.once('message', resolve));
				await new Promise((resolve) => setTimeout(resolve, i % 4));
				await w.terminate();
			}
			console.log(JSON.stringify({ ok: true }));
		`;
		const child = inChild(script);
		expect({ signal: child.signal, status: child.status }).toEqual({
			signal: null,
			status: 0,
		});
	});

	it('keys its exit hooks by build, so another build of the addon never shares them', () => {
		const script = `
			const keys = Object.getOwnPropertySymbols(process).map((s) => s.description);
			console.log(JSON.stringify({ keys: keys.filter((k) => k.startsWith('llama-cpp-wrapper.exit')) }));
		`;
		const child = inChild(script);
		const { keys } = JSON.parse(child.last);
		expect(keys).toHaveLength(1);
		expect(keys[0]).toContain(native().llamaCppBuild);
	});

	it('installs one set of exit hooks however often the addon is loaded', () => {
		const script = `
			for (let i = 0; i < 12; i++) {
				const m = { exports: {} };
				process.dlopen(m, ${JSON.stringify(addonPath)});
			}
			const engine = new addon.Engine();
			await engine.load(${JSON.stringify(storiesArgs)});
			engine.request('chat_completions', ${JSON.stringify(chatBody('Once upon a time', 10_000, true))}, () => {});
			console.log(JSON.stringify({ listeners: process.listenerCount('exit') }));
			setTimeout(() => process.exit(0), 5);
		`;
		const child = inChild(script);
		expect({ signal: child.signal, status: child.status }).toEqual({
			signal: null,
			status: 0,
		});
		expect(JSON.parse(child.last)).toEqual({ listeners: 1 });
	});

	it('exits cleanly with engines still loaded and requests in flight', () => {
		const script = `
			const engine = new addon.Engine();
			await engine.load(${JSON.stringify(storiesArgs)});
			engine.request('chat_completions', ${JSON.stringify(chatBody('Once upon a time', 10_000, true))}, () => {});
			setTimeout(() => { console.log(JSON.stringify({ exiting: true })); process.exit(0); }, 200);
		`;
		// the race this guards against (the GPU driver's exit handlers tearing down a device in use) is intermittent
		for (let i = 0; i < 10; i++) {
			const child = inChild(script);
			expect(child.signal).toBeNull();
			expect(child.status).toBe(0);
			expect(JSON.parse(child.last)).toEqual({ exiting: true });
		}
	});
});
