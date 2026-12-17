import fs from 'node:fs';
import { ChatRequest, loadEngine } from '../../dist/index';
import { models, native, quiet } from '../native/native';
import { namedPositions } from '../native/slot-checkpoints';

// Cycles per scenario; raise it for a longer soak (e.g. under a sanitizer build).
const cycles = Number(process.env.LLAMA_CPP_WRAPPER_STRESS_CYCLES || 100);

// generous for a sanitizer build on a software GPU, and scaled for longer soaks
jest.setTimeout(3_600_000 + cycles * 60_000);

const options = { model: models.stories, contextSize: 256, parallel: 1, args: quiet };
const story = (maxTokens: number): ChatRequest => ({
	messages: [{ role: 'user', content: 'Once upon a time' }],
	max_tokens: maxTokens,
	temperature: 0,
});

// Resident memory after letting the garbage collector run, in MiB.
async function settledRss(): Promise<number> {
	const { gc } = globalThis;
	if (!gc)
		throw new Error('run Jest with node --expose-gc (as npm run test:stress does)');
	for (let i = 0; i < 3; i++) {
		gc();
		await new Promise((r) => setTimeout(r, 20));
	}
	return process.memoryUsage().rss / 1024 ** 2;
}

describe('engine lifecycle stress', () => {
	it(`loads, generates, and closes without leaking (after a warm-up, two windows of ${cycles} cycles)`, async () => {
		const run = async () => {
			const engine = await loadEngine(options);
			await engine.chat(story(8));
			await engine.close();
		};
		// warm-up: allocator pools and caches, which on macOS keep filling for 50–100 cycles, in steps, then plateau
		for (let i = 0; i < 150; i++) await run();
		// a leak grows RSS in both of two equal windows; a late step of the warm-up's growth, in at most one
		const growth: number[] = [];
		for (let window = 0; window < 2; window++) {
			const before = await settledRss();
			for (let i = 0; i < cycles; i++) await run();
			growth.push((await settledRss()) - before);
		}
		console.log(
			`RSS growth over two windows of ${cycles} cycles: ${growth.map((g) => g.toFixed(1)).join(', ')} MiB`
		);
		expect(Math.min(...growth)).toBeLessThan(Math.max(32, cycles * 0.25));
	});

	it(`creates and closes engines on a loaded engine's weights (after a warm-up, two windows of ${cycles} cycles)`, async () => {
		const owner = await loadEngine(options);
		try {
			const turn = async () => {
				const result = await owner.chat(story(4));
				return {
					prompt: result.usage?.prompt_tokens ?? 0,
					cached: result.timings?.cache_n ?? 0,
				};
			};
			await turn();
			const run = async () => {
				const sibling = await loadEngine({
					...options,
					model: undefined,
					weightsFrom: owner,
				});
				await sibling.chat(story(8));
				await sibling.close();
			};
			const freeDevice = () =>
				native()
					.deviceMemory()
					.reduce((sum, device) => sum + device.free, 0)
				/ 1024 ** 2;
			for (let i = 0; i < 150; i++) await run();
			// a real GPU's free memory moves with other processes' use too, in at most one window
			const growth: number[] = [];
			const deviceGrowth: number[] = [];
			for (let window = 0; window < 2; window++) {
				const deviceBefore = freeDevice();
				const before = await settledRss();
				for (let i = 0; i < cycles; i++) {
					await run();
					// the owner serves turns between siblings, from its own cache
					if (i % 10 === 0) {
						const { prompt, cached } = await turn();
						expect(cached).toBe(prompt - 1);
					}
				}
				growth.push((await settledRss()) - before);
				deviceGrowth.push(deviceBefore - freeDevice());
			}
			console.log(
				`RSS growth over two windows of ${cycles} sibling cycles: ${growth.map((g) => g.toFixed(1)).join(', ')} MiB`
			);
			expect(Math.min(...growth)).toBeLessThan(Math.max(32, cycles * 0.25));
			expect(Math.min(...deviceGrowth)).toBeLessThan(Math.max(32, cycles * 0.25));
		} finally {
			await owner.close();
		}
	});

	it('frees named checkpoints on close()', async () => {
		// a sliding-window model, whose checkpoints hold its window's KV cache (about 4 MiB each here, so that a cycle
		// makes about 14 MiB of them)
		const run = async () => {
			const engine = await loadEngine({
				model: models.gemma3,
				contextSize: 2048,
				parallel: 1,
				args: quiet,
			});
			const messages: ChatRequest['messages'] = [
				{ role: 'system', content: 'You are terse. '.repeat(60) },
				{ role: 'user', content: 'Say hi.' },
			];
			try {
				await engine.chat({
					messages,
					max_tokens: 4,
					temperature: 0,
					checkpoints: [
						{ after_message: 0, name: 'system' },
						{ after_message: 1, name: 'turn' },
					],
				});
				expect(Object.keys(await namedPositions(engine)).sort()).toEqual([
					'system',
					'turn',
				]);
			} finally {
				await engine.close();
			}
		};
		const windowCycles = Math.max(10, Math.round(cycles / 10));
		for (let i = 0; i < windowCycles; i++) await run();
		const growth: number[] = [];
		for (let window = 0; window < 2; window++) {
			const before = await settledRss();
			for (let i = 0; i < windowCycles; i++) await run();
			growth.push((await settledRss()) - before);
		}
		console.log(
			`RSS growth over two windows of ${windowCycles} cycles with named checkpoints: ${growth.map((g) => g.toFixed(1)).join(', ')} MiB`
		);
		expect(Math.min(...growth)).toBeLessThan(Math.max(32, cycles * 0.25));
	});

	it('closes during prompt processing and during generation', async () => {
		// a prompt in small batches (the model's context is 128 tokens) takes several decodes to process
		const longPrompt: ChatRequest = {
			messages: [{ role: 'user', content: 'Once upon a time '.repeat(12) }],
			max_tokens: 10_000,
			temperature: 0,
		};
		for (let i = 0; i < cycles; i++) {
			const engine = await loadEngine({
				...options,
				args: [...quiet, '-b', '8', '-ub', '8'],
			});
			let closing: Promise<void> | undefined;
			let progress = 0;
			// alternate between closing after the first prompt batch (the server reports progress after each, starting
			// at 0%) and at the first generated token
			const generating = engine.request(
				'chat_completions',
				{ ...longPrompt, stream: true, return_progress: true },
				{
					onChunk: (chunk) => {
						const prompt =
							typeof chunk === 'object'
							&& chunk !== null
							&& 'prompt_progress' in chunk;
						if (i % 2 === 0 ? prompt && ++progress === 2 : !prompt)
							closing ??= engine.close();
					},
				}
			);
			await expect(generating).rejects.toMatchObject({ type: 'unavailable_error' });
			expect(closing).toBeDefined();
			await closing;
		}
	});

	it('cancels loads at random points', async () => {
		const start = performance.now();
		await (await loadEngine(options)).close();
		const loadTime = performance.now() - start;
		let loaded = 0;
		for (let i = 0; i < cycles; i++) {
			const controller = new AbortController();
			const loading = loadEngine(options, controller.signal);
			// from at once to past a load's end
			setTimeout(() => controller.abort(), ((i % 10) / 6) * loadTime);
			const engine = await loading.catch((err: unknown) => {
				// only the abort may fail a load
				expect(err).toMatchObject({ name: 'AbortError' });
				return null;
			});
			if (engine) loaded++;
			await engine?.close();
		}
		console.log(`${loaded} of ${cycles} loads finished before their abort`);
		if (cycles >= 10) {
			expect(loaded).toBeGreaterThan(0);
			expect(loaded).toBeLessThan(cycles);
		}
	});

	it('closes engines dropped without close()', async () => {
		const count = Math.min(cycles, 50);
		let finalized = 0;
		const registry = new FinalizationRegistry(() => finalized++);
		// in its own function, so no frame of this one keeps the last engine alive
		const drop = async () => {
			const engine = await loadEngine(options);
			await engine.chat(story(4));
			registry.register(engine, null);
		};
		// every loaded engine runs threads of its own until it's closed (memory isn't a usable signal: the allocator
		// keeps freed memory). Linux exposes the count; elsewhere only finalization is checked.
		const threads = () =>
			fs.existsSync('/proc/self/task')
				? fs.readdirSync('/proc/self/task').length
				: 0;
		// warm-up: the GPU driver's own threads. The baseline is taken once this engine is gone too.
		await drop();
		for (let i = 0; i < 100 && finalized < 1; i++) await settledRss();
		let baseline = threads();
		for (let i = 0; i < 100; i++) {
			await settledRss();
			if (threads() === baseline) break;
			baseline = threads();
		}
		expect(finalized).toBe(1);
		for (let i = 0; i < count; i++) await drop();
		for (let i = 0; i < 100 && (finalized < count + 1 || threads() > baseline); i++)
			await settledRss();
		expect(finalized).toBe(count + 1);
		expect(threads()).toBeLessThanOrEqual(baseline);
	});
});
