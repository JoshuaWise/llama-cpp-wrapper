import { spawnSync } from 'node:child_process';
import fs from 'node:fs';
import path from 'node:path';
import {
	ChatMessage,
	ChatRequest,
	ChatResult,
	ContentPart,
	Engine,
	loadEngine,
	Tool,
} from '../../dist/index';
import { native } from '../native/native';
import { solidPng } from '../native/png';
import { expectedPosition, namedPositions } from '../native/slot-checkpoints';

// The real models the acceptance suite runs, read from the JSON file named by $LLAMA_CPP_WRAPPER_ACCEPTANCE. Every key
// is optional; a model that isn't listed is reported and skipped.
interface AcceptanceModels {
	// chat models with tool calls and reasoning, by name (e.g. "qwen3.6", "qwen4", "gemma4", "gpt-oss")
	readonly chat?: { readonly [name: string]: string };
	// a hybrid (recurrent + attention) chat model, for checkpoint-based prefix reuse
	readonly hybrid?: string;
	// a sliding-window-attention chat model (e.g. Gemma 3 or 4), for checkpoint-based prefix reuse
	readonly swa?: string;
	// a reasoning model with named effort levels (e.g. gpt-oss)
	readonly effort?: string;
	readonly embedding?: string;
	// a model with a projector that takes images and audio (and video, when ffmpeg is installed)
	readonly multimodal?: { readonly model: string; readonly mmproj: string };
	// models with MTP heads, by name: bundled in the model file, or in a separate file given as draftModel (e.g.
	// Gemma 4's mtp-*.gguf)
	readonly mtp?: {
		readonly [name: string]: { readonly model: string; readonly draftModel?: string };
	};
	// extra engine arguments for every model, e.g. ["-c", "16384"]
	readonly args?: ReadonlyArray<string>;
}

const configFile = process.env.LLAMA_CPP_WRAPPER_ACCEPTANCE;
const config: AcceptanceModels = configFile
	? JSON.parse(fs.readFileSync(configFile, 'utf8'))
	: {};
const extraArgs = [...(config.args ?? [])];

jest.setTimeout(3_600_000);

if (!configFile) {
	it('needs $LLAMA_CPP_WRAPPER_ACCEPTANCE', () => {
		throw new Error(
			'set $LLAMA_CPP_WRAPPER_ACCEPTANCE to a JSON file listing the models to test (see AcceptanceModels)'
		);
	});
}

const describeIf = (value: unknown, name: string) => {
	if (!value) console.warn(`acceptance: no "${name}" model configured; skipping`);
	return value ? describe : describe.skip;
};
const text = (parts: ReadonlyArray<{ type: string; text: string }>, type: string) =>
	parts
		.filter((p) => p.type === type)
		.map((p) => p.text)
		.join('');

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

if (!config.chat) console.warn('acceptance: no "chat" models configured; skipping');
for (const [name, model] of Object.entries(config.chat ?? {})) {
	describe(`chat model ${name}`, () => {
		let engine: Engine;

		beforeAll(async () => {
			engine = await loadEngine({
				model,
				contextSize: 8192,
				parallel: 1,
				args: extraArgs,
			});
		});

		afterAll(() => engine?.close());

		it('parses tool calls in its native format into structured calls', async () => {
			const result = await engine.chat({
				messages: [
					{
						role: 'user',
						content: 'What is the weather in Paris? Use the tool.',
					},
				],
				tools: [weatherTool],
				max_tokens: 2048,
				temperature: 0,
			});
			expect(result.finishReason).toBe('tool_calls');
			expect(result.toolCalls[0].function.name).toBe('get_weather');
			expect(JSON.parse(result.toolCalls[0].function.arguments).city).toMatch(
				/paris/i
			);
		});

		it('separates reasoning from visible content', async () => {
			const result = await engine.chat({
				messages: [
					{
						role: 'user',
						content:
							'Is 391 a prime number? Think it through, then answer yes or no.',
					},
				],
				max_tokens: 4096,
				temperature: 0,
			});
			expect(text(result.parts, 'reasoning').length).toBeGreaterThan(0);
			// 391 = 17 × 23
			const answer = text(result.parts, 'content');
			expect(answer).toMatch(/\b(no|not)\b/i);
			expect(answer).not.toMatch(/\byes\b/i);
		});

		it('injects the budget message when the reasoning budget runs out', async () => {
			const result = await engine.chat({
				messages: [
					{
						role: 'user',
						content:
							'Prove that there are infinitely many primes, in detail.',
					},
				],
				max_tokens: 512,
				temperature: 0,
				reasoning_budget_tokens: 32,
				reasoning_budget_message: 'Thinking budget exhausted; answering now.',
			});
			expect(text(result.parts, 'reasoning')).toContain(
				'Thinking budget exhausted; answering now.'
			);
			expect(text(result.parts, 'content').length).toBeGreaterThan(0);
		});
	});
}

// Hybrid and sliding-window models can extend their cache but can't roll it back, except to a context checkpoint
// (taken at the start of the last user message). A sliding-window cache keeps one batch of positions (-ub, 512 by
// default) beyond its window, and editing a long last message (about 770 tokens with the reply) rolls back further
// than that, so without checkpoints the whole history would be re-evaluated. (A larger -ub in "args" weakens the test,
// and fails the named-checkpoint one, as do -c and --ctx-checkpoints.)
const prefixReuseModels: ReadonlyArray<readonly [string, string | undefined]> = [
	['hybrid', config.hybrid],
	['swa', config.swa],
];
for (const [kind, model] of prefixReuseModels) {
	describeIf(model, kind)(`${kind} model prefix reuse`, () => {
		it("doesn't re-evaluate the history on follow-up turns or an edited last message", async () => {
			const engine = await loadEngine({
				model,
				contextSize: 4096,
				parallel: 1,
				args: extraArgs,
			});
			try {
				const facts = Array.from(
					{ length: 150 },
					(_, i) => `Fact ${i + 1}: ${i + 1} squared is ${(i + 1) ** 2}.`
				);
				const messages: ChatMessage[] = [
					{ role: 'system', content: `You are concise. ${facts.join(' ')}` },
				];
				const turn = async (content: string) => {
					messages.push({ role: 'user', content });
					const request: ChatRequest = {
						messages,
						max_tokens: 64,
						temperature: 0,
						id_slot: 0,
						chat_template_kwargs: { enable_thinking: false },
					};
					const result = await engine.chat(request);
					messages.push({
						role: 'assistant',
						content: text(result.parts, 'content'),
					});
					return result;
				};
				const reusesHistory = (result: ChatResult) => {
					expect(result.timings?.cache_n).toBeGreaterThan(1500);
					expect(result.timings?.prompt_n).toBeLessThan(
						(result.usage?.prompt_tokens ?? 0) / 2
					);
				};
				await turn('Name a planet.');
				reusesHistory(await turn('Name another one.'));

				const cubes = Array.from(
					{ length: 60 },
					(_, i) => `${i + 1} cubed is ${(i + 1) ** 3}.`
				).join(' ');
				await turn(`Here are more facts: ${cubes} Name a moon.`);
				messages.splice(-2); // the user edits their last message
				reusesHistory(await turn(`Ignore these facts: ${cubes} Name a star.`));
			} finally {
				await engine.close();
			}
		});
	});
}

// An agent's conversation: each turn a question, a tool call, its result, and the model's answer, requested with a
// name at the system message and one before the latest result. A result is longer than a sliding-window cache keeps,
// so dropping it needs a checkpoint on every kind of model.
for (const [kind, model] of prefixReuseModels) {
	describeIf(model, kind)(`${kind} model named checkpoints`, () => {
		it('keeps them past eviction, where the definition puts them, for a prune and a compaction', async () => {
			const engine = await loadEngine({
				model,
				contextSize: 16384,
				parallel: 1,
				contextCheckpoints: 2,
				args: extraArgs,
			});
			try {
				const system: ChatMessage = {
					role: 'system',
					content: `You are a concise weather assistant. ${'Answer in one short sentence. '.repeat(40)}`,
				};
				const messages: ChatMessage[] = [system];
				const cities = [
					'Paris',
					'Oslo',
					'Lima',
					'Cairo',
					'Hanoi',
					'Quito',
					'Perth',
					'Dakar',
				];
				let request: ChatRequest = { messages };
				let resultIndex = 0;
				for (const [i, city] of cities.entries()) {
					const id = `call_${i}`;
					messages.push(
						{ role: 'user', content: `What's the weather in ${city}?` },
						{
							role: 'assistant',
							content: '',
							tool_calls: [
								{
									id,
									type: 'function',
									function: {
										name: 'get_weather',
										arguments: JSON.stringify({ city }),
									},
								},
							],
						},
						{
							role: 'tool',
							tool_call_id: id,
							content: `${city}: ${'sunny, 21 C, light wind; '.repeat(150)}`,
						}
					);
					resultIndex = messages.length - 1;
					request = {
						messages: [...messages],
						tools: [weatherTool],
						max_tokens: 16,
						temperature: 0,
						id_slot: 0,
						chat_template_kwargs: { enable_thinking: false },
						checkpoints: [
							{ after_message: 0, name: 'system' },
							{ after_message: resultIndex - 1, name: 'result' },
						],
					};
					const answer = await engine.chat(request);
					messages.push({
						role: 'assistant',
						content: text(answer.parts, 'content') || 'ok',
					});
				}
				const positions = await namedPositions(engine);
				// a sliding-window checkpoint is restored to the position before its last token
				const restored = (position: number) =>
					kind === 'swa' ? position - 1 : position;
				expect(positions.system).toBe(await expectedPosition(engine, request, 0));
				expect(positions.result).toBe(
					await expectedPosition(engine, request, resultIndex - 1)
				);

				// prune: the latest result is dropped from the history. Both reuses stop at the checkpoint, though the
				// common prefix runs on through the next message's header.
				const pruned = messages.map((m, i) =>
					i === resultIndex ? { ...m, content: '(result pruned)' } : m
				);
				const afterPrune = await engine.chat({
					...request,
					messages: [...pruned, { role: 'user', content: 'And tomorrow?' }],
					checkpoints: [{ after_message: 0, name: 'system' }],
				});
				expect(afterPrune.timings?.cache_n).toBe(restored(positions.result));

				// compaction: a summary replaces the history
				const compacted = await engine.chat({
					...request,
					messages: [
						system,
						{
							role: 'user',
							content: `Earlier you reported the weather in ${cities.join(', ')}. Which was warmest?`,
						},
					],
					checkpoints: [],
				});
				expect(compacted.timings?.cache_n).toBe(restored(positions.system));
			} finally {
				await engine.close();
			}
		});

		it("runs a two-slot utility engine on the main engine's weights", async () => {
			const main = await loadEngine({
				model,
				contextSize: 65536,
				parallel: 1,
				cacheTypeK: 'q8_0',
				cacheTypeV: 'q8_0',
				args: extraArgs,
			});
			try {
				// device and resident memory apart: on unified memory a buffer can count in both
				const memory = () => ({
					device: native()
						.deviceMemory()
						.reduce((sum, d) => sum + d.total - d.free, 0),
					resident: process.memoryUsage().rss,
				});
				const MiB = (bytes: number) => (bytes / 1024 ** 2).toFixed(0);
				const ask = (content: string): ChatRequest => ({
					messages: [{ role: 'user', content }],
					max_tokens: 32,
					temperature: 0,
					chat_template_kwargs: { enable_thinking: false },
				});
				const before = memory();
				const start = performance.now();
				const utility = await loadEngine({
					weightsFrom: main,
					contextSize: 16384,
					parallel: 2,
					cacheTypeK: 'q8_0',
					cacheTypeV: 'q8_0',
					args: ['--cache-ram', '0', ...extraArgs],
				});
				const created = performance.now() - start;
				const after = memory();
				try {
					console.log(
						`${kind}: utility engine created in ${created.toFixed(0)} ms, device +${MiB(after.device - before.device)} MiB, resident +${MiB(after.resident - before.resident)} MiB`
					);
					const [a, b, own] = await Promise.all([
						utility.chat(ask('Name a color.')),
						utility.chat(ask('Name a fruit.')),
						main.chat(ask('Name a planet.')),
					]);
					for (const result of [a, b, own])
						expect(text(result.parts, 'content').length).toBeGreaterThan(0);
					expect(text(a.parts, 'reasoning')).toBe('');
				} finally {
					await utility.close();
				}
				expect(
					text((await main.chat(ask('Name a moon.'))).parts, 'content').length
				).toBeGreaterThan(0);
			} finally {
				await main.close();
			}
		});
	});
}

describeIf(config.effort, 'effort')('named reasoning effort levels', () => {
	it('reasons less at low effort than at high effort', async () => {
		const engine = await loadEngine({
			model: config.effort,
			contextSize: 16384,
			parallel: 1,
			args: extraArgs,
		});
		try {
			const reasoning = async (effort: 'low' | 'high') =>
				text(
					(
						await engine.chat({
							messages: [
								{
									role: 'user',
									content:
										'How many positive divisors does 7560 have? Answer with the number.',
								},
							],
							max_tokens: 8192,
							temperature: 0,
							reasoning_effort: effort,
						})
					).parts,
					'reasoning'
				).length;
			const [low, high] = [await reasoning('low'), await reasoning('high')];
			console.log(`reasoning: ${low} characters at low effort, ${high} at high`);
			expect(low).toBeGreaterThan(0);
			expect(low).toBeLessThan(high);
		} finally {
			await engine.close();
		}
	});
});

describeIf(config.embedding, 'embedding')('embedding model', () => {
	it('returns normalized vectors that rank related texts closer', async () => {
		const engine = await loadEngine({
			model: config.embedding,
			embedding: true,
			args: extraArgs,
		});
		try {
			const [a, b, c] = await engine.embed([
				'A cat sleeps on the sofa.',
				'The kitten naps on the couch.',
				'Tax law changed in 2024.',
			]);
			const dot = (x: Float32Array, y: Float32Array) =>
				x.reduce((sum, v, i) => sum + v * y[i], 0);
			expect(Math.sqrt(dot(a, a))).toBeCloseTo(1, 3);
			expect(dot(a, b)).toBeGreaterThan(dot(a, c));
		} finally {
			await engine.close();
		}
	});
});

// A mono 16-bit PCM WAV of a sine tone.
function sineWav(seconds: number, hz: number, rate = 16000): Buffer {
	const samples = Math.floor(seconds * rate);
	const data = Buffer.alloc(samples * 2);
	for (let i = 0; i < samples; i++)
		data.writeInt16LE(
			Math.round(Math.sin((2 * Math.PI * hz * i) / rate) * 12000),
			i * 2
		);
	const header = Buffer.alloc(44);
	header.write('RIFF', 0);
	header.writeUInt32LE(36 + data.length, 4);
	header.write('WAVEfmt ', 8);
	header.writeUInt32LE(16, 16);
	header.writeUInt16LE(1, 20);
	header.writeUInt16LE(1, 22);
	header.writeUInt32LE(rate, 24);
	header.writeUInt32LE(rate * 2, 28);
	header.writeUInt16LE(2, 32);
	header.writeUInt16LE(16, 34);
	header.write('data', 36);
	header.writeUInt32LE(data.length, 40);
	return Buffer.concat([header, data]);
}

describeIf(config.multimodal, 'multimodal')('multimodal model', () => {
	let engine: Engine;
	const ask = (content: ContentPart[]) =>
		engine.chat({
			messages: [{ role: 'user', content }],
			max_tokens: 256,
			temperature: 0,
			chat_template_kwargs: { enable_thinking: false },
		});

	beforeAll(async () => {
		const { model, mmproj } = config.multimodal ?? { model: '', mmproj: '' };
		engine = await loadEngine({
			model,
			mmproj,
			contextSize: 8192,
			parallel: 1,
			args: extraArgs,
		});
	});

	afterAll(() => engine?.close());

	it('understands an image', async () => {
		const url = `data:image/png;base64,${solidPng(128, 128, [0, 0, 255]).toString('base64')}`;
		const result = await ask([
			{ type: 'image_url', image_url: { url } },
			{ type: 'text', text: 'What color is this image? One word.' },
		]);
		expect(text(result.parts, 'content')).toMatch(/blue/i);
	});

	it('takes audio input', async () => {
		expect(engine.meta.modalities.audio).toBe(true);
		const result = await ask([
			{
				type: 'input_audio',
				input_audio: { data: sineWav(2, 440).toString('base64'), format: 'wav' },
			},
			{ type: 'text', text: 'Describe this audio in one sentence.' },
		]);
		expect(text(result.parts, 'content').length).toBeGreaterThan(0);
		expect(result.usage?.prompt_tokens).toBeGreaterThan(20);
	});

	it('takes video input when ffmpeg is installed, and fails cleanly otherwise', async () => {
		// video is decoded by a runtime ffmpeg (and ffprobe)
		const hasFfmpeg = ['ffmpeg', 'ffprobe'].every(
			(tool) => !spawnSync(tool, ['-version']).error
		);
		const video = hasFfmpeg
			? fs.readFileSync(path.resolve('test/fixtures/red.mp4'))
			: Buffer.from('not a video');
		if (hasFfmpeg) expect(engine.meta.modalities.video).toBe(true);
		const request = ask([
			{
				type: 'input_video',
				input_video: { url: `data:video/mp4;base64,${video.toString('base64')}` },
			},
			{ type: 'text', text: 'What color is this video? Answer with one word.' },
		]);
		if (hasFfmpeg) {
			expect(text((await request).parts, 'content')).toMatch(/red/i);
		} else {
			// a failed decode, not e.g. a model without video input
			await expect(request).rejects.toMatchObject({
				name: 'LlamaCppError',
				status: 400,
			});
			// and the engine keeps working
			expect(
				(await ask([{ type: 'text', text: 'Say hi.' }])).parts.length
			).toBeGreaterThan(0);
		}
	});
});

describeIf(config.mtp, 'mtp')('MTP speculative decoding', () => {
	const request: ChatRequest = {
		messages: [{ role: 'user', content: 'Count from 1 to 60, separated by commas.' }],
		max_tokens: 256,
		temperature: 0,
		chat_template_kwargs: { enable_thinking: false },
	};

	for (const [name, { model, draftModel }] of Object.entries(config.mtp ?? {})) {
		const load = (speculative: boolean) =>
			loadEngine({
				model,
				contextSize: 4096,
				parallel: 1,
				speculative: speculative ? { type: 'draft-mtp', draftModel } : undefined,
				args: extraArgs,
			});

		it(`${name} (${draftModel ? 'separate' : 'bundled'} head) accepts drafts without changing greedy output`, async () => {
			const run = async (speculative: boolean) => {
				const engine = await load(speculative);
				try {
					return await engine.chat(request);
				} finally {
					await engine.close();
				}
			};
			const plain = await run(false);
			const mtp = await run(true);
			expect(text(mtp.parts, 'content')).toBe(text(plain.parts, 'content'));
			const accepted = Number(mtp.timings?.draft_n_accepted ?? 0);
			expect(accepted).toBeGreaterThan(0);
			const speedup =
				Number(mtp.timings?.predicted_per_second)
				/ Number(plain.timings?.predicted_per_second);
			console.log(
				`MTP ${name}: ${accepted}/${mtp.timings?.draft_n} drafts accepted, ${speedup.toFixed(2)}x generation speed`
			);
		});

		it(`${name} closes cleanly while drafting`, async () => {
			const engine = await load(true);
			try {
				// per-token timings report the drafts so far; it closes once some were made
				let closed = false;
				const pending = engine.chat(
					{ ...request, timings_per_token: true },
					{
						onChunk: (chunk) => {
							if (!closed && Number(chunk.timings?.draft_n ?? 0) > 0) {
								closed = true;
								void engine.close();
							}
						},
					}
				);
				await expect(pending).rejects.toMatchObject({
					type: 'unavailable_error',
				});
				expect(closed).toBe(true);
			} finally {
				await engine.close();
			}
		});
	}
});
