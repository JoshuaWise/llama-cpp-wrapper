import fs from 'node:fs';
import { ChatRequest, loadEngine } from '../../dist/index';
import { models, quiet } from '../native/native';

// Cycles per scenario; raise it for a longer soak (e.g. under a sanitizer build).
const cycles = Number(process.env.LLAMA_CPP_WRAPPER_STRESS_CYCLES || 100);

jest.setTimeout(3_600_000);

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
	it(`loads, generates, and closes ${cycles} times without leaking`, async () => {
		const run = async () => {
			const engine = await loadEngine(options);
			await engine.chat(story(8));
			await engine.close();
		};
		for (let i = 0; i < 5; i++) await run(); // warm-up: allocator pools, shader caches
		const baseline = await settledRss();
		for (let i = 0; i < cycles; i++) await run();
		const growth = (await settledRss()) - baseline;
		console.log(`RSS growth after ${cycles} cycles: ${growth.toFixed(1)} MiB`);
		expect(growth).toBeLessThan(Math.max(32, cycles * 0.25));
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
			// alternate between closing right away (prompt) and at the first token (generation)
			const generating = engine.chat(longPrompt, {
				onChunk: () => {
					closing ??= engine.close();
				},
			});
			if (i % 2 === 0) closing = engine.close();
			await expect(generating).rejects.toMatchObject({ type: 'unavailable_error' });
			await closing;
		}
	});

	it('cancels loads at random points', async () => {
		for (let i = 0; i < cycles; i++) {
			const controller = new AbortController();
			const loading = loadEngine(options, controller.signal);
			setTimeout(() => controller.abort(), i % 10);
			const engine = await loading.catch(() => null);
			await engine?.close();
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
		await drop(); // warm-up: the GPU driver's own threads
		await settledRss();
		const baseline = threads();
		for (let i = 0; i < count; i++) await drop();
		for (let i = 0; i < 100 && (finalized < count + 1 || threads() > baseline); i++)
			await settledRss();
		expect(finalized).toBe(count + 1);
		expect(threads()).toBeLessThanOrEqual(baseline);
	});
});
