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
	for (let i = 0; i < 3; i++) {
		globalThis.gc?.();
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
		for (let i = 0; i < cycles; i++) {
			const engine = await loadEngine(options);
			const generating = engine.chat(story(10_000)).catch(() => undefined);
			// alternate between closing right away (prompt) and after some tokens (generation)
			if (i % 2) await new Promise((r) => setTimeout(r, 20));
			await engine.close();
			await generating;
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

	it('survives engines dropped without close()', async () => {
		for (let i = 0; i < Math.min(cycles, 50); i++) {
			const engine = await loadEngine(options);
			await engine.chat(story(4));
		}
		await settledRss();
	});
});
