import { spawnSync } from 'node:child_process';
import {
	ChatMessage,
	ChatRequest,
	Engine,
	LlamaCppError,
	loadEngine,
	Tool,
} from '../../dist/index';
import { models, quiet } from './native';
import { solidPng } from './png';

jest.setTimeout(600_000);

const noThinking = { chat_template_kwargs: { enable_thinking: false } };
const text = (parts: ReadonlyArray<{ type: string; text: string }>, type: string) =>
	parts
		.filter((p) => p.type === type)
		.map((p) => p.text)
		.join('');

describe('chat with Qwen3', () => {
	let engine: Engine;
	const weatherTool: Tool = {
		type: 'function',
		function: {
			name: 'get_weather',
			description: 'Get the current weather for a city',
			parameters: {
				type: 'object',
				properties: {
					city: { type: 'string' },
					unit: { type: 'string', enum: ['celsius', 'fahrenheit'] },
				},
				required: ['city'],
			},
		},
	};

	beforeAll(async () => {
		engine = await loadEngine({
			model: models.qwen3,
			contextSize: 4096,
			parallel: 1,
			args: quiet,
		});
	});

	afterAll(() => engine.close());

	it('makes tool calls in the model’s native format, parsed into structured calls', async () => {
		const messages: ChatMessage[] = [
			{ role: 'user', content: 'What is the weather in Paris right now?' },
		];
		const first = await engine.chat({
			messages,
			tools: [weatherTool],
			max_tokens: 400,
			temperature: 0,
		});
		expect(first.finishReason).toBe('tool_calls');
		expect(first.toolCalls).toHaveLength(1);
		const call = first.toolCalls[0];
		expect(call.function.name).toBe('get_weather');
		expect(JSON.parse(call.function.arguments).city).toMatch(/paris/i);

		// the tool result goes back into the history, and the model answers from it
		const second = await engine.chat({
			messages: [
				...messages,
				{ role: 'assistant', content: '', tool_calls: [call] },
				{
					role: 'tool',
					tool_call_id: call.id,
					content: JSON.stringify({ temperature: 21, unit: 'celsius' }),
				},
			],
			tools: [weatherTool],
			max_tokens: 60,
			temperature: 0,
			...noThinking,
		});
		expect(second.finishReason).toBe('stop');
		expect(text(second.parts, 'content')).toMatch(/21/);
	});

	it('separates reasoning from content, and can turn reasoning off', async () => {
		const request: ChatRequest = {
			messages: [{ role: 'user', content: 'What is 2+3? Answer briefly.' }],
			max_tokens: 300,
			temperature: 0,
		};
		const thinking = await engine.chat(request);
		expect(thinking.parts[0].type).toBe('reasoning');
		expect(text(thinking.parts, 'content')).toMatch(/5/);

		const direct = await engine.chat({ ...request, ...noThinking });
		expect(direct.parts.map((p) => p.type)).toEqual(['content']);
		expect(text(direct.parts, 'content')).toMatch(/5/);
	});

	it('injects the budget message when the reasoning budget runs out', async () => {
		const result = await engine.chat({
			messages: [
				{ role: 'user', content: 'Explain in detail why the sky is blue.' },
			],
			max_tokens: 120,
			temperature: 0,
			reasoning_budget_tokens: 16,
			reasoning_budget_message: 'I am out of thinking time.',
		});
		const reasoning = text(result.parts, 'reasoning');
		expect(reasoning).toContain('I am out of thinking time.');
		expect(text(result.parts, 'content').length).toBeGreaterThan(0);
	});

	it('ends reasoning on request', async () => {
		let ended = false;
		const result = await engine.chat(
			{
				messages: [
					{
						role: 'user',
						content: 'Think carefully about prime numbers, then name one.',
					},
				],
				max_tokens: 200,
				temperature: 0,
				reasoning_control: true,
			},
			{
				onChunk: (chunk) => {
					if (!ended && chunk.choices[0]?.delta.reasoning_content) {
						ended = true;
						void engine.endReasoning(chunk.id);
					}
				},
			}
		);
		expect(ended).toBe(true);
		expect(result.parts.some((p) => p.type === 'content')).toBe(true);
		expect(result.usage?.completion_tokens).toBeLessThan(200);
	});

	it('counts the exact prompt tokens, tools included', async () => {
		const request: ChatRequest = {
			messages: [
				{ role: 'system', content: 'You are terse.' },
				{ role: 'user', content: 'Hi!' },
			],
			tools: [weatherTool],
			max_tokens: 1,
			...noThinking,
		};
		const result = await engine.chat(request);
		expect(await engine.countChatTokens(request)).toBe(result.usage?.prompt_tokens);
	});

	it('accepts per-request sampling settings, DRY included', async () => {
		const result = await engine.chat({
			messages: [{ role: 'user', content: 'Count from one to five.' }],
			max_tokens: 20,
			temperature: 0.7,
			top_k: 20,
			top_p: 0.9,
			min_p: 0.05,
			repeat_penalty: 1.1,
			frequency_penalty: 0.1,
			presence_penalty: 0.1,
			dry_multiplier: 0.8,
			dry_base: 1.75,
			dry_allowed_length: 2,
			dry_penalty_last_n: 64,
			dry_sequence_breakers: ['\n', ':'],
			seed: 42,
			...noThinking,
		});
		expect(result.usage?.completion_tokens).toBeGreaterThan(0);
	});

	it('constrains a completion of the chat prompt by a JSON schema, reusing the cached prefix', async () => {
		const chat: ChatRequest = {
			messages: [{ role: 'user', content: 'List three primary colors as JSON.' }],
			max_tokens: 1,
			id_slot: 0,
			...noThinking,
		};
		await engine.chat(chat);
		const prompt = await engine.applyTemplate(chat);
		const promptTokens = await engine.countChatTokens(chat);
		const schema = {
			type: 'object',
			properties: {
				colors: {
					type: 'array',
					items: { type: 'string' },
					minItems: 3,
					maxItems: 3,
				},
			},
			required: ['colors'],
		};
		const result = await engine.complete({
			prompt,
			json_schema: schema,
			n_predict: 60,
			temperature: 0,
			id_slot: 0,
			cache_prompt: true,
		});
		expect(JSON.parse(result.content).colors).toHaveLength(3);
		expect(result.timings?.cache_n).toBeGreaterThanOrEqual(promptTokens - 1);

		const yesNo = await engine.complete({
			prompt,
			grammar: 'root ::= "yes" | "no"',
			n_predict: 4,
			id_slot: 0,
		});
		expect(['yes', 'no']).toContain(yesNo.content);
	});
});

describe('prefix reuse on a hybrid model (LFM2)', () => {
	it('rolls back to a context checkpoint at a message boundary', async () => {
		const engine = await loadEngine({
			model: models.lfm2,
			contextSize: 4096,
			parallel: 1,
			args: quiet,
		});
		try {
			const messages: ChatMessage[] = [
				{ role: 'system', content: 'You are a helpful assistant.' },
			];
			for (let turn = 0; turn < 3; turn++) {
				messages.push({
					role: 'user',
					content: `Tell me one short fact about the number ${turn * 7}.`,
				});
				const result = await engine.chat({
					messages,
					max_tokens: 24,
					temperature: 0,
					id_slot: 0,
				});
				messages.push({
					role: 'assistant',
					content: text(result.parts, 'content'),
				});
			}
			// edit the last answer: only a checkpoint at or before that message can be reused
			messages[messages.length - 1] = {
				role: 'assistant',
				content: 'An edited answer.',
			};
			messages.push({ role: 'user', content: 'One more fact, please.' });
			const result = await engine.chat({
				messages,
				max_tokens: 4,
				temperature: 0,
				id_slot: 0,
			});
			const promptTokens = result.usage?.prompt_tokens ?? 0;
			expect(result.timings?.cache_n).toBeGreaterThan(promptTokens / 2);
			expect(result.timings?.prompt_n).toBeLessThan(promptTokens / 2);
		} finally {
			await engine.close();
		}
	});
});

describe('embeddings (bge-small)', () => {
	it('embeds texts and token arrays into normalized vectors', async () => {
		const engine = await loadEngine({
			model: models.bge,
			embedding: true,
			contextSize: 512,
			args: quiet,
		});
		try {
			const [cat, cat2, physics] = await engine.embed([
				'The cat sat on the mat.',
				'A cat is sitting on a mat.',
				'Quantum chromodynamics describes the strong interaction.',
			]);
			const dot = (a: Float32Array, b: Float32Array) =>
				a.reduce((sum, x, i) => sum + x * b[i], 0);
			for (const v of [cat, cat2, physics])
				expect(Math.sqrt(dot(v, v))).toBeCloseTo(1, 3);
			expect(dot(cat, cat2)).toBeGreaterThan(dot(cat, physics));

			// a caller truncates inputs with the model's own tokenizer
			const tokens = await engine.tokenize('The cat sat on the mat.', {
				addSpecial: true,
				parseSpecial: false,
			});
			const [fromTokens, truncated] = await engine.embed([
				tokens,
				tokens.slice(0, 4),
			]);
			expect(dot(fromTokens, cat)).toBeCloseTo(1, 3);
			expect(truncated.length).toBe(cat.length);
		} finally {
			await engine.close();
		}
	});
});

describe('multimodal (SmolVLM)', () => {
	it('understands an image in a user message', async () => {
		const engine = await loadEngine({
			model: models.smolvlm,
			mmproj: models.smolvlmMmproj,
			contextSize: 4096,
			parallel: 1,
			args: quiet,
		});
		try {
			expect(engine.meta.modalities.image).toBe(true);
			const ask = async (rgb: [number, number, number]) => {
				const image = `data:image/png;base64,${solidPng(64, 64, rgb).toString('base64')}`;
				const result = await engine.chat({
					messages: [
						{
							role: 'user',
							content: [
								{ type: 'image_url', image_url: { url: image } },
								{
									type: 'text',
									text: 'What color is this image? Answer with one word.',
								},
							],
						},
					],
					max_tokens: 8,
					temperature: 0,
				});
				return text(result.parts, 'content');
			};
			expect(await ask([255, 0, 0])).toMatch(/red/i);
			expect(await ask([0, 0, 255])).toMatch(/blue/i);

			// video decoding needs a runtime ffmpeg (the acceptance suite covers video itself); without one, a video
			// input fails that request only
			if (spawnSync('ffmpeg', ['-version']).error) {
				const video = engine.chat({
					messages: [
						{
							role: 'user',
							content: [
								{
									type: 'input_video',
									input_video: { url: 'data:video/mp4;base64,AAAA' },
								},
								{ type: 'text', text: 'What color is this video?' },
							],
						},
					],
					max_tokens: 4,
				});
				await expect(video).rejects.toBeInstanceOf(LlamaCppError);
				expect(await ask([255, 0, 0])).toMatch(/red/i);
			}
		} finally {
			await engine.close();
		}
	});
});

describe('slots', () => {
	it('serves concurrent one-shot prompts with a per-slot context budget', async () => {
		const engine = await loadEngine({
			model: models.stories,
			contextSize: 256,
			parallel: 2,
			kvUnified: false,
			args: quiet,
		});
		try {
			expect(engine.meta.slots).toBe(2);
			expect(engine.meta.contextSize).toBe(128);
			const results = await Promise.all(
				['Once upon a time', 'The little dog'].map((prompt) =>
					engine.chat({
						messages: [{ role: 'user', content: prompt }],
						max_tokens: 10,
						temperature: 0,
					})
				)
			);
			for (const result of results)
				expect(result.usage?.completion_tokens).toBe(10);
		} finally {
			await engine.close();
		}
	});
});
