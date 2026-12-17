import { spawnSync } from 'node:child_process';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import {
	AbortError,
	ChatMessage,
	ChatRequest,
	ContextSizeExceededError,
	Engine,
	EngineOptions,
	loadEngine,
	LlamaCppError,
} from '../../dist/index';
import { addonPath, gpuBackend, models, native, quiet } from './native';

jest.setTimeout(600_000);

// The memory the process uses, in bytes: device memory in use, plus resident memory (a software GPU's device memory is
// the process's own, and its free memory counts what the allocator keeps after a free as used).
function memoryInUse(): number {
	const device = native()
		.deviceMemory()
		.reduce((sum, d) => sum + d.total - d.free, 0);
	return device + process.memoryUsage().rss;
}

const lfm2Size = fs.statSync(models.lfm2).size;

const owner: EngineOptions = {
	model: models.lfm2,
	contextSize: 4096,
	parallel: 1,
	args: quiet,
};
const sibling = (weightsFrom: Engine, options: EngineOptions = {}): EngineOptions => ({
	weightsFrom,
	contextSize: 1024,
	parallel: 2,
	...options,
	args: [...quiet, ...(options.args ?? [])],
});

const greedy = { temperature: 0, max_tokens: 8 };
const ask = (content: string, extra: Partial<ChatRequest> = {}): ChatRequest => ({
	...greedy,
	messages: [{ role: 'user', content }],
	...extra,
});
const text = (result: { parts: ReadonlyArray<{ text: string }> }) =>
	result.parts.map((p) => p.text).join('');

describe('an engine on another engine’s weights', () => {
	it('allocates no second copy of the weights', async () => {
		const models = native().liveModels();
		const before = memoryInUse();
		const main = await loadEngine(owner);
		try {
			const afterOwner = memoryInUse();
			const utility = await loadEngine(sibling(main));
			const siblingCost = memoryInUse() - afterOwner;
			expect(native().liveModels()).toBe(models + 1);
			await utility.close();
			const beforeSecond = memoryInUse();
			const second = await loadEngine({ ...owner, contextSize: 1024, parallel: 2 });
			const secondCost = memoryInUse() - beforeSecond;
			expect(native().liveModels()).toBe(models + 2);
			await second.close();
			const ownerCost = afterOwner - before;
			// the device reports its memory use
			expect(ownerCost).toBeGreaterThan(lfm2Size * 0.8);
			// a second load of the file costs the weights again; a sibling costs its context only
			expect(secondCost - siblingCost).toBeGreaterThan(lfm2Size * 0.8);
			expect(siblingCost).toBeLessThan(lfm2Size * 0.5);
		} finally {
			await main.close();
		}
	});

	it('has its own context size and slots', async () => {
		const main = await loadEngine(owner);
		const utility = await loadEngine(sibling(main));
		try {
			expect(main.meta).toMatchObject({ contextSize: 4096, slots: 1 });
			expect(utility.meta).toMatchObject({ contextSize: 512, slots: 2 });
			const long = ask('word '.repeat(700));
			const error = await utility.chat(long).catch((e: unknown) => e);
			expect(error).toBeInstanceOf(ContextSizeExceededError);
			expect(error).toMatchObject({ contextSize: 512 });
			expect((await main.chat(long)).usage?.prompt_tokens).toBeGreaterThan(700);
		} finally {
			await utility.close();
			await main.close();
		}
	});

	it('leaves the owner’s cache and checkpoints alone, and answers as if alone', async () => {
		const system: ChatMessage = {
			role: 'system',
			content: `You are terse. ${'Answer in a few words. '.repeat(20)}`,
		};
		const questions = ['What is 1+1?', 'Name a color.', 'Name a fruit.'];
		const utilityQuestions = Array.from(
			{ length: 20 },
			(_, i) => `Count to ${i + 2}.`
		);

		// the owner's conversation, with utility traffic between (and during) its turns if `utility` is set
		const conversation = async (main: Engine, utility: Engine | null) => {
			const messages: ChatMessage[] = [system];
			const turns: { text: string; cached: number | undefined }[] = [];
			const utilityAnswers: string[] = [];
			const pending = [...utilityQuestions];
			let overlapped = 0;
			for (const question of questions) {
				messages.push({ role: 'user', content: question });
				// long enough for the utility's requests to run while it generates
				const turn = main.chat({
					...greedy,
					max_tokens: 128,
					ignore_eos: true,
					id_slot: 0,
					messages,
					checkpoints: [{ after_message: 0, name: 'system' }],
				});
				let generating = true;
				void turn.finally(() => (generating = false));
				// one at a time: concurrent requests on the utility's two slots batch differently from run to run, which
				// changes their logits slightly
				const batch = pending.splice(0, 7);
				if (utility)
					for (const q of batch) {
						utilityAnswers.push(text(await utility.chat(ask(q))));
						if (generating) overlapped++;
					}
				const result = await turn;
				turns.push({ text: text(result), cached: result.timings?.cache_n });
				messages.push({ role: 'assistant', content: text(result) || 'ok' });
			}
			const slots = await main.request('slots', undefined);
			return { turns, utilityAnswers, overlapped, slots: JSON.stringify(slots) };
		};

		const alone = await (async () => {
			const main = await loadEngine(owner);
			try {
				return await conversation(main, null);
			} finally {
				await main.close();
			}
		})();
		const utilityAlone = await (async () => {
			const main = await loadEngine(owner);
			const utility = await loadEngine(sibling(main));
			try {
				const answers: string[] = [];
				for (let i = 0; i < 20; i++)
					answers.push(text(await utility.chat(ask(`Count to ${i + 2}.`))));
				return answers;
			} finally {
				await utility.close();
				await main.close();
			}
		})();

		const main = await loadEngine(owner);
		const utility = await loadEngine(sibling(main));
		try {
			const together = await conversation(main, utility);
			expect(together.overlapped).toBeGreaterThan(0);
			expect(together.turns).toEqual(alone.turns);
			expect(together.utilityAnswers).toEqual(utilityAlone);
			const withoutTimes = (slots: string) =>
				slots.replace(/"t_[a-z_]+":[0-9.e+-]+/g, '');
			expect(withoutTimes(together.slots)).toEqual(withoutTimes(alone.slots));
		} finally {
			await utility.close();
			await main.close();
		}
	});

	it('is created and used while its owner generates', async () => {
		const short = ask('Say hi.', { cache_prompt: false });
		const main = await loadEngine(owner);
		try {
			const idle = await loadEngine(sibling(main));
			const expected = text(await idle.chat(short));
			await idle.close();
			// a generation without end, stopped once the sibling has answered
			const stop = new AbortController();
			let started: () => void = () => {};
			const firstToken = new Promise<void>((resolve) => (started = resolve));
			const generation = main.chat(
				ask('Tell me a very long story about a dragon.', {
					max_tokens: 100_000,
					ignore_eos: true,
				}),
				{ signal: stop.signal, onChunk: () => started() }
			);
			await firstToken;
			const utility = await loadEngine(sibling(main));
			const answer = text(await utility.chat(short));
			stop.abort();
			await expect(generation).rejects.toBeInstanceOf(AbortError);
			await utility.close();
			expect(answer).toBe(expected);
		} finally {
			await main.close();
		}
	});

	it('outlives its owner, and the other way around', async () => {
		const long = ask('Tell me a very long story about a dragon.', {
			max_tokens: 300,
			ignore_eos: true,
		});
		// compared across engines and slots: without the cache, every answer is computed alike
		const short = ask('Say hi.', { cache_prompt: false });

		const models = native().liveModels();

		// the sibling closes while the owner generates
		let main = await loadEngine(owner);
		let utility = await loadEngine(sibling(main));
		let chunks = 0;
		let generation = main.chat(long, { onChunk: () => chunks++ });
		await utility.close();
		const whenClosed = chunks;
		expect((await generation).usage?.completion_tokens).toBe(300);
		expect(whenClosed).toBeLessThan(chunks);
		expect(text(await main.chat(short)).length).toBeGreaterThan(0);

		// the owner closes while the sibling generates; the weights stay until the sibling closes
		utility = await loadEngine(sibling(main));
		const hi = text(await utility.chat(short));
		generation = utility.chat(long);
		await main.close();
		expect(native().liveModels()).toBe(models + 1);
		expect((await generation).usage?.completion_tokens).toBe(300);
		expect(text(await utility.chat(short))).toBe(hi);

		// a sibling of a sibling shares the same weights
		const third = await loadEngine(sibling(utility));
		await utility.close();
		expect(text(await third.chat(short))).toBe(hi);
		await third.close();
		expect(native().liveModels()).toBe(models);

		// no sibling of a closed engine
		main = await loadEngine(owner);
		await main.close();
		const error = await loadEngine(sibling(main)).catch((e: unknown) => e);
		expect(error).toBeInstanceOf(LlamaCppError);
		expect(error).toMatchObject({ status: 503, type: 'unavailable_error' });
		expect(String(error)).toMatch(/weights to share is closed/);
	});

	it('can be cancelled like any engine', async () => {
		const main = await loadEngine(owner);
		try {
			const aborted = new AbortController();
			aborted.abort();
			await expect(
				loadEngine(sibling(main), aborted.signal)
			).rejects.toBeInstanceOf(AbortError);
			const abort = new AbortController();
			const loading = loadEngine(sibling(main), abort.signal);
			abort.abort();
			await expect(loading).rejects.toBeInstanceOf(AbortError);

			const utility = await loadEngine(sibling(main));
			const request = new AbortController();
			const generation = utility.chat(
				ask('Tell me a long story.', { max_tokens: 500 }),
				{
					signal: request.signal,
					onChunk: () => request.abort(),
				}
			);
			await expect(generation).rejects.toBeInstanceOf(AbortError);
			expect(text(await utility.chat(ask('Say hi.'))).length).toBeGreaterThan(0);
			await utility.close();
		} finally {
			await main.close();
		}
	});

	it('rejects settings of the model', async () => {
		const main = await loadEngine(owner);
		try {
			const rejected: [string, string[]][] = [
				['-m', ['-m', models.lfm2]],
				[
					'--override-kv',
					['--override-kv', 'tokenizer.ggml.add_bos_token=bool:false'],
				],
				['--override-tensor', ['-ot', `blk\\.0\\..*=${gpuBackend}0`]],
				['--load-mode', ['--load-mode', 'none']],
				['--lora', ['--lora', models.lfm2]],
				['--control-vector', ['--control-vector', models.lfm2]],
				['--mmproj', ['--mmproj', models.smolvlmMmproj]],
				['speculative decoding', ['--spec-type', 'draft-mtp']],
				['speculative decoding', ['--model-draft', models.lfm2]],
				['--split-mode', ['--split-mode', 'none']],
				['--device', ['--device', `${gpuBackend}0`]],
				['--main-gpu', ['--main-gpu', '1']],
				['--tensor-split', ['--tensor-split', '1']],
				['--check-tensors', ['--check-tensors']],
				['--no-host', ['--no-host']],
				['--repack', ['--no-repack']],
				['--lazy-mode', ['--lazy-mode', 'on']],
				['--cpu-moe', ['--cpu-moe']],
				['RoPE scaling', ['--rope-scaling', 'yarn', '--rope-scale', '4']],
				['RoPE scaling', ['--yarn-orig-ctx', '1024']],
			];
			// unfitted, the model's training context could take far more memory than is left
			for (const contextSize of [undefined, 0]) {
				const error = await loadEngine({ ...sibling(main), contextSize }).catch(
					(e: unknown) => e
				);
				expect([contextSize, error]).toMatchObject([
					contextSize,
					{ status: 400, type: 'invalid_request_error' },
				]);
				expect(String(error)).toMatch(/needs a context size \(a nonzero -c/);
			}
			// a control vectors' layer range does nothing without them
			await (
				await loadEngine(
					sibling(main, { args: ['--control-vector-layer-range', '1', '2'] })
				)
			).close();
			// args win over the shorthand, -c 0's other effect included
			const overridden = await loadEngine(
				sibling(main, { contextSize: 0, args: ['-c', '1024'] })
			);
			// per slot, of two
			expect(overridden.meta.contextSize).toBe(512);
			await overridden.close();
			for (const [flag, args] of rejected) {
				const error = await loadEngine(sibling(main, { args })).catch(
					(e: unknown) => e
				);
				expect([flag, error]).toEqual([flag, expect.any(LlamaCppError)]);
				expect([flag, error]).toMatchObject([
					flag,
					{ status: 400, type: 'invalid_request_error' },
				]);
				expect([flag, String(error)]).toEqual([
					flag,
					expect.stringContaining(`${flag}`),
				]);
			}
			await expect(
				loadEngine({ ...sibling(main), weightsFrom: Object.create(main) })
			).rejects.toThrow(TypeError);
		} finally {
			await main.close();
		}
	});
});

// Writes a control vector (a GGUF file of F32 `direction.<layer>` tensors) of zeros for layer 1.
function writeControlVector(file: string, nEmbd: number) {
	const name = Buffer.from('direction.1');
	const u32 = (n: number) => {
		const b = Buffer.alloc(4);
		b.writeUInt32LE(n);
		return b;
	};
	const u64 = (n: number) => {
		const b = Buffer.alloc(8);
		b.writeBigUInt64LE(BigInt(n));
		return b;
	};
	// magic, version 3, one tensor, no metadata; the tensor's name, one dimension, type F32, data offset 0
	const header = Buffer.concat([
		Buffer.from('GGUF'),
		u32(3),
		u64(1),
		u64(0),
		u64(name.length),
		name,
		u32(1),
		u64(nEmbd),
		u32(0),
		u64(0),
	]);
	const padding = Buffer.alloc((32 - (header.length % 32)) % 32);
	fs.writeFileSync(file, Buffer.concat([header, padding, Buffer.alloc(nEmbd * 4)]));
}

describe('an engine whose adapters apply per context', () => {
	it('keeps its weights to itself', async () => {
		const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'llama-cpp-wrapper-'));
		const file = path.join(dir, 'zeros.gguf');
		writeControlVector(file, 1024);
		const main = await loadEngine({
			...owner,
			args: [...quiet, '--control-vector', file],
		});
		try {
			const error = await loadEngine(sibling(main)).catch((e: unknown) => e);
			expect(error).toBeInstanceOf(LlamaCppError);
			expect(error).toMatchObject({ status: 400, type: 'invalid_request_error' });
			expect(String(error)).toMatch(
				/--lora or --control-vector can't share its weights/
			);
			expect(text(await main.chat(ask('Say hi.'))).length).toBeGreaterThan(0);
		} finally {
			await main.close();
			fs.rmSync(dir, { recursive: true });
		}
	});
});

describe('an engine loaded with RoPE scaling', () => {
	it('keeps its weights to itself', async () => {
		const main = await loadEngine({
			...owner,
			ropeScaling: { type: 'yarn', factor: 2 },
		});
		try {
			const error = await loadEngine(sibling(main)).catch((e: unknown) => e);
			expect(error).toMatchObject({ status: 400, type: 'invalid_request_error' });
			expect(String(error)).toMatch(/RoPE scaling can't share its weights/);
		} finally {
			await main.close();
		}
	});
});

describe('process integration of shared weights', () => {
	const ownerArgs = ['-m', models.lfm2, '-c', '1024', '-np', '1', ...quiet];
	const siblingArgs = ['-c', '512', '-np', '1', ...quiet];
	const body = JSON.stringify({
		messages: [{ role: 'user', content: 'Tell me a long story.' }],
		max_tokens: 10_000,
		temperature: 0,
		stream: true,
	});

	// Runs a script in a fresh Node process with the addon loaded as `addon`; returns how it ended and its last line.
	function inChild(
		script: string,
		nodeArgs: string[] = [],
		env: NodeJS.ProcessEnv = {}
	) {
		const source = `
			const m = { exports: {} };
			process.dlopen(m, ${JSON.stringify(addonPath)});
			const addon = m.exports;
			const load = async (args, weightsFrom) => { const e = new addon.Engine(); await e.load(args, weightsFrom); return e; };
			(async () => { ${script} })().catch((err) => { console.log(JSON.stringify({ thrown: String(err) })); process.exitCode = 3; });
		`;
		const result = spawnSync(process.execPath, [...nodeArgs, '-e', source], {
			encoding: 'utf8',
			env: { ...process.env, ...env },
			timeout: 300_000,
		});
		const lines = result.stdout.trim().split('\n');
		return {
			signal: result.signal,
			status: result.status,
			last: lines[lines.length - 1],
			stderr: result.stderr,
		};
	}

	it('exits cleanly while a sibling generates', () => {
		for (const delay of [5, 50]) {
			const child = inChild(`
				const owner = await load(${JSON.stringify(ownerArgs)});
				const sibling = await load(${JSON.stringify(siblingArgs)}, owner);
				sibling.request('chat_completions', ${JSON.stringify(body)}, () => {});
				owner.request('chat_completions', ${JSON.stringify(body)}, () => {});
				setTimeout(() => { console.log(JSON.stringify({ exiting: true })); process.exit(0); }, ${delay});
			`);
			expect({ delay, signal: child.signal, status: child.status }).toEqual({
				delay,
				signal: null,
				status: 0,
			});
		}
	});

	it('closes dropped engines and frees the weights once both are collected', () => {
		const child = inChild(
			`
			await (async () => {
				const owner = await load(${JSON.stringify(ownerArgs)});
				const sibling = await load(${JSON.stringify(siblingArgs)}, owner);
				globalThis.generating = new Promise((resolve) =>
					sibling.request('chat_completions', ${JSON.stringify(body.replace('10000', '20'))}, () => {}).promise.then(resolve));
			})();
			await globalThis.generating;
			const loaded = addon.liveModels();
			for (let i = 0; i < 100 && addon.liveModels() > 0; i++) {
				globalThis.gc();
				await new Promise((r) => setTimeout(r, 50));
			}
			console.log(JSON.stringify({ ok: true, loaded, freed: addon.liveModels() === 0 }));
		`,
			['--expose-gc']
		);
		expect({ signal: child.signal, status: child.status }).toEqual({
			signal: null,
			status: 0,
		});
		// before exit, whose hooks would free them anyway
		expect(JSON.parse(child.last)).toEqual({ ok: true, loaded: 1, freed: true });
	});

	it('runs an owner and a sibling in a worker that is terminated mid-generation', () => {
		const worker = `
			const m = { exports: {} };
			process.dlopen(m, ${JSON.stringify(addonPath)});
			(async () => {
				const owner = new m.exports.Engine();
				await owner.load(${JSON.stringify(ownerArgs)});
				const sibling = new m.exports.Engine();
				await sibling.load(${JSON.stringify(siblingArgs)}, owner);
				sibling.request('chat_completions', ${JSON.stringify(body)}, () => {});
				owner.request('chat_completions', ${JSON.stringify(body)}, () => {});
				require('node:worker_threads').parentPort.postMessage('generating');
			})();
		`;
		const child = inChild(`
			const { Worker } = require('node:worker_threads');
			const w = new Worker(${JSON.stringify(worker)}, { eval: true });
			await new Promise((resolve) => w.on('message', resolve));
			await new Promise((r) => setTimeout(r, 20));
			await w.terminate();
			console.log(JSON.stringify({ ok: true }));
		`);
		expect({ signal: child.signal, status: child.status }).toEqual({
			signal: null,
			status: 0,
		});
		expect(JSON.parse(child.last)).toEqual({ ok: true });
	});

	it('accepts model settings from the environment, which the shared engine got too', () => {
		// Jest gives tests a copy of process.env, which the addon doesn't see
		const child = inChild(
			`
			const owner = await load(${JSON.stringify(ownerArgs)});
			const loaded = await load(${JSON.stringify(siblingArgs)}, owner).then(
				async (sibling) => { await sibling.close(); return null; },
				(e) => e.message);
			const error = await load([...${JSON.stringify(siblingArgs)}, '--override-kv', 'tokenizer.ggml.add_bos_token=bool:false'], owner)
				.then(() => null, (e) => e.message);
			await owner.close();
			console.log(JSON.stringify({ loaded, error }));
		`,
			[],
			{ LLAMA_ARG_MODEL: models.lfm2, LLAMA_ARG_SPLIT_MODE: 'none' }
		);
		const result = JSON.parse(child.last);
		expect(result.loaded).toBeNull();
		expect(result.error).toMatch(/--override-kv/);
	});

	it('loads no projector of its own from the environment', () => {
		const child = inChild(
			`
			const owner = new addon.Engine();
			const ownerMeta = JSON.parse(await owner.load(['-m', ${JSON.stringify(models.smolvlm)}, '-c', '1024', '-np', '1', ...${JSON.stringify(quiet)}]));
			const sibling = new addon.Engine();
			const siblingMeta = JSON.parse(await sibling.load(${JSON.stringify(siblingArgs)}, owner));
			await sibling.close();
			await owner.close();
			console.log(JSON.stringify({ owner: ownerMeta.modalities.image, sibling: siblingMeta.modalities.image }));
		`,
			[],
			{ LLAMA_ARG_MMPROJ: models.smolvlmMmproj }
		);
		expect(JSON.parse(child.last)).toEqual({ owner: true, sibling: false });
	});

	it("keeps the log level of an engine's args", () => {
		// the environment and config files are parsed for the comparison too, which sets the log level
		const child = inChild(`
			const owner = await load(${JSON.stringify(ownerArgs)});
			const sibling = await load(${JSON.stringify(siblingArgs)}, owner);
			process.stderr.write('LOADED\\n');
			await owner.request('chat_completions', ${JSON.stringify(body.replace('10000', '4'))}, () => {}).promise;
			await sibling.close();
			await owner.close();
			console.log(JSON.stringify({ ok: true }));
		`);
		expect(JSON.parse(child.last)).toEqual({ ok: true });
		const afterLoad = child.stderr.slice(child.stderr.indexOf('LOADED'));
		expect(afterLoad).toMatch(/^LOADED/);
		expect(afterLoad).not.toMatch(/launch_slot|print_timing/);
	});

	it('cancels the load of an engine on shared weights', async () => {
		const owner = new (native().Engine)();
		await owner.load(ownerArgs);
		try {
			const engine = new (native().Engine)();
			const loading = engine.load(siblingArgs, owner);
			engine.cancelLoad();
			await expect(loading).rejects.toMatchObject({ type: 'abort' });
			await engine.close();
		} finally {
			await owner.close();
		}
	});

	it('rejects a weightsFrom that is not an engine', async () => {
		const engine = new (native().Engine)();
		// the addon's TypeError, of another realm than Jest's
		expect(() => engine.load(siblingArgs, {})).toThrow(
			'weightsFrom must be an Engine'
		);
		const owner = new (native().Engine)();
		expect(() => engine.load(siblingArgs, Object.create(owner))).toThrow(
			'weightsFrom must be an Engine'
		);
		await owner.close();
		await engine.close();
	});
});
