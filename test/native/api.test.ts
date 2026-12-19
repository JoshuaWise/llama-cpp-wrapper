import {
	AbortError,
	ChatRequest,
	ContextSizeExceededError,
	Engine,
	gpuDevices,
	loadEngine,
	NoGpuError,
} from '../../dist/index';
import { gpuBackend, models, quiet } from './native';

jest.setTimeout(120_000);

describe('public API', () => {
	let engine: Engine;

	beforeAll(async () => {
		engine = await loadEngine({
			model: models.stories,
			contextSize: 256,
			parallel: 1,
			args: quiet,
		});
	});

	afterAll(() => engine?.close());

	it('loads an engine with its metadata', () => {
		expect(engine.meta.slots).toBe(1);
		expect(engine.meta.contextSize).toBeGreaterThan(0);
	});

	it('lists the GPU devices, by the names --device takes', async () => {
		const devices = gpuDevices();
		expect(devices.length).toBeGreaterThan(0);
		for (const device of devices) {
			expect(device.name).toMatch(new RegExp(`^${gpuBackend}\\d+$`));
			expect(device.description).not.toBe('');
			expect(device.total).toBeGreaterThan(0);
			expect(device.free).toBeGreaterThanOrEqual(0);
			expect(device.free).toBeLessThanOrEqual(device.total);
			// Apple silicon's GPU shares the RAM; under Vulkan it depends on the GPU
			if (process.platform === 'darwin') expect(device.unifiedMemory).toBe(true);
			else expect(typeof device.unifiedMemory).toBe('boolean');
		}
		const pinned = await loadEngine({
			model: models.stories,
			contextSize: 256,
			parallel: 1,
			args: [...quiet, '--device', devices[0].name],
		});
		await pinned.close();
	});

	it('chats, counting the prompt exactly', async () => {
		const request: ChatRequest = {
			messages: [{ role: 'user', content: 'Once upon a time' }],
			max_tokens: 6,
			temperature: 0,
		};
		const result = await engine.chat(request);
		expect(result.finishReason).toBe('length');
		expect(result.parts.map((p) => p.type)).toEqual(['content']);
		expect(result.usage?.completion_tokens).toBe(6);
		expect(await engine.countChatTokens(request)).toBe(result.usage?.prompt_tokens);
	});

	it('keeps the partial output of an aborted chat', async () => {
		const controller = new AbortController();
		let chunks = 0;
		const err = await engine
			.chat(
				{
					messages: [{ role: 'user', content: 'Once upon a time' }],
					max_tokens: 500,
				},
				{
					signal: controller.signal,
					onChunk: () => ++chunks === 4 && controller.abort(),
				}
			)
			.catch((e) => e);
		expect(err).toBeInstanceOf(AbortError);
		expect(err.partial.parts[0].text.length).toBeGreaterThan(0);
	});

	it('round-trips tokens', async () => {
		const tokens = await engine.tokenize('Hello world', {
			addSpecial: false,
			parseSpecial: true,
		});
		// SentencePiece (Llama) tokenizers add a leading space
		expect((await engine.detokenize(tokens)).trim()).toBe('Hello world');
	});

	it('throws ContextSizeExceededError for an oversized prompt', async () => {
		await expect(
			engine.chat({
				messages: [{ role: 'user', content: 'word '.repeat(2000) }],
				max_tokens: 1,
			})
		).rejects.toBeInstanceOf(ContextSizeExceededError);
	});

	it('throws NoGpuError for CPU placement', async () => {
		await expect(
			loadEngine({
				model: models.stories,
				contextSize: 256,
				args: [...quiet, '-ngl', '3'],
			})
		).rejects.toBeInstanceOf(NoGpuError);
	});
});
