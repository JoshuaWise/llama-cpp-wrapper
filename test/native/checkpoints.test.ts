import path from 'node:path';
import {
	AbortError,
	ChatCheckpoint,
	ChatMessage,
	ChatRequest,
	Engine,
	EngineOptions,
	loadEngine,
	LlamaCppError,
	Tool,
	ToolCall,
} from '../../dist/index';
import { models, quiet } from './native';
import { solidPng } from './png';

jest.setTimeout(900_000);

// A checkpoint as GET /slots lists it.
interface SlotCheckpoint {
	readonly n_tokens: number;
	readonly names: ReadonlyArray<string>;
}

function isSlotCheckpoint(value: unknown): value is SlotCheckpoint {
	const names: unknown = Reflect.get(Object(value), 'names');
	return (
		typeof Reflect.get(Object(value), 'n_tokens') === 'number'
		&& Array.isArray(names)
		&& names.every((name: unknown) => typeof name === 'string')
	);
}

// The checkpoints a slot holds, in prompt order.
async function slotCheckpoints(engine: Engine, slot = 0): Promise<SlotCheckpoint[]> {
	const slots: unknown = await engine.request('slots', undefined);
	if (!Array.isArray(slots))
		throw new Error(`unexpected /slots response: ${JSON.stringify(slots)}`);
	const found: unknown = slots.find(
		(s: unknown) => Reflect.get(Object(s), 'id') === slot
	);
	const checkpoints: unknown = Reflect.get(Object(found), 'checkpoints');
	if (!Array.isArray(checkpoints) || !checkpoints.every(isSlotCheckpoint))
		throw new Error(`unexpected /slots response: ${JSON.stringify(slots)}`);
	return checkpoints;
}

// The position of each checkpoint name a slot holds.
async function namedPositions(engine: Engine, slot = 0): Promise<Record<string, number>> {
	const positions: Record<string, number> = {};
	for (const checkpoint of await slotCheckpoints(engine, slot)) {
		for (const name of checkpoint.names) positions[name] = checkpoint.n_tokens;
	}
	return positions;
}

async function withEngine<T>(
	options: EngineOptions,
	run: (engine: Engine) => Promise<T>
): Promise<T> {
	const engine = await loadEngine({
		contextSize: 8192,
		parallel: 1,
		...options,
		args: [...quiet, ...(options.args ?? [])],
	});
	try {
		return await run(engine);
	} finally {
		await engine.close();
	}
}

const greedy = { max_tokens: 4, temperature: 0, id_slot: 0 };

// A system message of a few hundred tokens, like an agent's instructions.
const system: ChatMessage = {
	role: 'system',
	content: `You are a terse assistant. ${'Always answer precisely and briefly, in plain words. '.repeat(30)}`,
};

// A user turn, padded so that a conversation of a few turns outgrows a sliding window.
const userTurn = (turn: number, padding = 0): ChatMessage => ({
	role: 'user',
	content: `Turn ${turn}: ${'Some background about numbers. '.repeat(padding)}What is ${turn} plus ${turn}?`,
});

// Runs `turns` turns of a conversation, each request naming `checkpoints(turn)`; returns the messages and each turn's
// cache_n.
async function converse(
	engine: Engine,
	turns: number,
	options: {
		readonly padding?: number;
		readonly checkpoints?: (
			turn: number
		) => ReadonlyArray<ChatCheckpoint> | undefined;
		readonly slot?: number;
		readonly first?: ChatMessage;
	} = {}
): Promise<{ messages: ChatMessage[]; cached: number[] }> {
	const messages: ChatMessage[] = [options.first ?? system];
	const cached: number[] = [];
	for (let turn = 0; turn < turns; turn++) {
		messages.push(userTurn(turn, options.padding));
		const result = await engine.chat({
			...greedy,
			id_slot: options.slot ?? 0,
			messages,
			checkpoints: options.checkpoints?.(turn),
		});
		cached.push(result.timings?.cache_n ?? -1);
		messages.push({
			role: 'assistant',
			content: result.parts.map((p) => p.text).join('') || 'ok',
		});
	}
	return { messages, cached };
}

// A compaction-shaped rewrite: the system message, then a summary in place of the history.
const compacted: ChatRequest = {
	...greedy,
	messages: [
		system,
		{ role: 'user', content: 'Summary of the earlier turns: sums. Next?' },
	],
};

describe.each([
	['a hybrid model (LFM2)', models.lfm2, 0],
	['a sliding-window model (Gemma 3)', models.gemma3, 40],
])('named checkpoints on %s', (_, model, padding) => {
	it('survive eviction, so a compaction reuses the system message', async () => {
		const run = (named: boolean) =>
			withEngine({ model, contextCheckpoints: 2 }, async (engine) => {
				await converse(engine, 20, {
					padding,
					checkpoints: () =>
						named ? [{ after_message: 0, name: 'system' }] : undefined,
				});
				const position = (await namedPositions(engine)).system;
				const result = await engine.chat(compacted);
				return { position, cached: result.timings?.cache_n };
			});
		const named = await run(true);
		expect(named.position).toBeGreaterThan(100);
		// a sliding-window checkpoint is restored to the position before its last token
		expect(named.cached).toBeGreaterThanOrEqual(named.position - 1);
		expect(named.cached).toBeLessThanOrEqual(named.position);

		// the automatic checkpoint at the end of the system message was evicted long ago
		const anonymous = await run(false);
		expect(anonymous.position).toBeUndefined();
		expect(anonymous.cached).toBe(0);
	});
});

describe('named checkpoints on a hybrid model (LFM2)', () => {
	const lfm2 = { model: models.lfm2, contextCheckpoints: 16 };

	it('survive thinning', async () => {
		// before the last minimum step of tokens, an unnamed checkpoint less than a step before a newer one is thinned
		await withEngine({ ...lfm2, checkpointMinStep: 64 }, async (engine) => {
			const { messages } = await converse(engine, 5, {
				checkpoints: (turn) =>
					turn === 4 ? [{ after_message: 9, name: 'middle' }] : undefined,
			});
			const before = await slotCheckpoints(engine);
			const middle = (await namedPositions(engine)).middle;
			// the unnamed checkpoints of earlier turns, the oldest one aside (it's always kept)
			const earlier = before.slice(1).filter((c) => c.n_tokens < middle);
			expect(earlier.length).toBeGreaterThan(0);
			for (let turn = 5; turn < 12; turn++) {
				messages.push(userTurn(turn));
				await engine.chat({ ...greedy, messages });
				messages.push({ role: 'assistant', content: 'ok' });
			}
			const after = await slotCheckpoints(engine);
			expect(after.find((c) => c.n_tokens === middle)?.names).toEqual(['middle']);
			expect(after.filter((c) => c.n_tokens < middle)).toEqual([before[0]]);
		});
	});

	it('move when a name is used again, and share a checkpoint', async () => {
		await withEngine(lfm2, async (engine) => {
			const { messages } = await converse(engine, 2, {
				checkpoints: (turn) =>
					turn === 0 ? [{ after_message: 1, name: 'a' }] : undefined,
			});
			const before = (await namedPositions(engine)).a;
			messages.push(userTurn(2));
			await engine.chat({
				...greedy,
				messages,
				checkpoints: [
					{ after_message: 5, name: 'a' },
					{ after_message: 5, name: 'b' },
				],
			});
			const checkpoints = await slotCheckpoints(engine);
			const shared = checkpoints.find((c) => c.names.includes('a'));
			expect(shared?.names).toEqual(['a', 'b']);
			expect(shared?.n_tokens).toBeGreaterThan(before);
			// the old checkpoint is kept, unnamed
			expect(checkpoints.find((c) => c.n_tokens === before)?.names).toEqual([]);
		});
	});

	it('attach a name to a cached position only if it has a checkpoint', async () => {
		await withEngine(lfm2, async (engine) => {
			const { messages } = await converse(engine, 1, {
				checkpoints: () => [
					{ after_message: 0, name: 'x' },
					{ after_message: 0, name: 'w' },
				],
			});
			messages.push(userTurn(1));
			await engine.chat({
				...greedy,
				messages,
				checkpoints: [
					{ after_message: 0, name: 'y' },
					{ after_message: 1, name: 'z' },
					{ after_message: 1, name: 'w' },
				],
			});
			const positions = await namedPositions(engine);
			// the end of message 0 has a checkpoint: y joins x there
			expect(positions.y).toBe(positions.x);
			// the end of message 1 was cached without one: z is skipped, and w is dropped rather than left behind
			expect(positions.z).toBeUndefined();
			expect(positions.w).toBeUndefined();
		});
	});

	it('are erased with their names by a prompt that diverges before them', async () => {
		await withEngine(lfm2, async (engine) => {
			const { messages } = await converse(engine, 2, {
				checkpoints: (turn) =>
					turn === 1
						? [
								{ after_message: 0, name: 'kept' },
								{ after_message: 3, name: 'erased' },
							]
						: undefined,
			});
			const before = await namedPositions(engine);
			messages[3] = { role: 'user', content: 'An edited question.' };
			await engine.chat({ ...greedy, messages: messages.slice(0, 4) });
			const after = await namedPositions(engine);
			expect(after).toEqual({ kept: before.kept });
			expect(
				(await slotCheckpoints(engine)).some((c) => c.n_tokens === before.erased)
			).toBe(false);
		});
	});

	it('are limited per slot, and validated', async () => {
		await withEngine({ ...lfm2, namedCheckpoints: 2 }, async (engine) => {
			const messages = [system, userTurn(0)];
			// a raw request, so that malformed fields can be sent
			const rejects = async (checkpoints: unknown, message: RegExp) => {
				const error = await engine
					.request('chat_completions', { ...greedy, messages, checkpoints })
					.then(
						() => null,
						(e: unknown) => e
					);
				expect(error).toBeInstanceOf(LlamaCppError);
				expect(error).toMatchObject({
					status: 400,
					type: 'invalid_request_error',
				});
				expect(String(error)).toMatch(message);
			};
			await rejects(
				[
					{ after_message: 0, name: 'a' },
					{ after_message: 1, name: 'b' },
					{ after_message: 1, name: 'c' },
				],
				/names 3 checkpoints, more than the limit of 2/
			);
			await rejects([{ after_message: 2, name: 'a' }], /out of range/);
			await rejects([{ after_message: -1, name: 'a' }], /out of range/);
			await rejects(
				[
					{ after_message: 0, name: 'a' },
					{ after_message: 1, name: 'a' },
				],
				/'a' is used more than once/
			);
			await rejects([{ after_message: 0, name: '' }], /must not be empty/);
			await rejects([{ after_message: 0 }], /'after_message' and a string 'name'/);
			await rejects({ after_message: 0, name: 'a' }, /must be an array/);

			// the names the slot holds count too
			await engine.chat({
				...greedy,
				messages,
				checkpoints: [
					{ after_message: 0, name: 'a' },
					{ after_message: 1, name: 'b' },
				],
			});
			await rejects([{ after_message: 1, name: 'c' }], /3 checkpoint names/);
			await engine.chat({
				...greedy,
				messages,
				checkpoints: [{ after_message: 1, name: 'a' }],
			});
			expect(Object.keys(await namedPositions(engine)).sort()).toEqual(['a', 'b']);

			// but not those the request invalidates
			await engine.chat({
				...greedy,
				messages: [{ role: 'user', content: 'Another conversation.' }],
				checkpoints: [{ after_message: 0, name: 'c' }],
			});
			expect(Object.keys(await namedPositions(engine))).toEqual(['c']);
		});
	});

	it('are not created by a request cancelled before reaching them', async () => {
		await withEngine({ ...lfm2, args: ['-b', '32', '-ub', '32'] }, async (engine) => {
			const messages = [system, userTurn(0, 150)];
			const abort = new AbortController();
			let firstProgress = -1;
			const request = engine.request(
				'chat_completions',
				{
					...greedy,
					messages,
					stream: true,
					return_progress: true,
					checkpoints: [
						{ after_message: 0, name: 'reached' },
						{ after_message: 1, name: 'not-reached' },
					],
				},
				{
					signal: abort.signal,
					onChunk: (chunk) => {
						const progress = Reflect.get(Object(chunk), 'prompt_progress');
						const processed = Reflect.get(Object(progress), 'processed');
						// a batch past the end of the system message, far from the prompt's end
						if (
							typeof processed === 'number'
							&& processed > 400
							&& firstProgress < 0
						) {
							firstProgress = processed;
							abort.abort();
						}
					},
				}
			);
			await expect(request).rejects.toBeInstanceOf(AbortError);
			const positions = await namedPositions(engine);
			expect(positions.reached).toBeGreaterThan(100);
			expect(positions.reached).toBeLessThan(firstProgress);
			expect(positions['not-reached']).toBeUndefined();
		});
	});

	it('belong to their slot', async () => {
		await withEngine({ ...lfm2, parallel: 2 }, async (engine) => {
			await converse(engine, 1, {
				slot: 0,
				checkpoints: () => [{ after_message: 0, name: 'n' }],
			});
			const { messages } = await converse(engine, 2, {
				slot: 1,
				first: { role: 'system', content: 'You answer in French.' },
				checkpoints: (turn) =>
					turn === 1 ? [{ after_message: 2, name: 'n' }] : undefined,
			});
			const slot0 = await namedPositions(engine, 0);
			const slot1 = await namedPositions(engine, 1);
			expect(slot0.n).toBeGreaterThan(100);
			expect(slot1.n).toBeGreaterThan(0);
			expect(slot1.n).not.toBe(slot0.n);
			// erasing slot 1's name leaves slot 0's
			await engine.chat({
				...greedy,
				id_slot: 1,
				messages: [messages[0], userTurn(9)],
			});
			expect(await namedPositions(engine, 1)).toEqual({});
			expect(await namedPositions(engine, 0)).toEqual(slot0);
		});
	});

	it('travel through the prompt cache with their slot’s prompt', async () => {
		const run = (named: boolean) =>
			withEngine(
				{ ...lfm2, contextCheckpoints: 2, args: ['--cache-ram', '1024'] },
				async (engine) => {
					// long enough that the system message is a small part of it
					const { messages } = await converse(engine, 12, {
						padding: 15,
						checkpoints: () =>
							named ? [{ after_message: 0, name: 'system' }] : undefined,
					});
					const position = (await namedPositions(engine)).system;
					const length = await engine.countChatTokens({ messages });
					// another conversation takes the slot, the first one goes to the prompt cache
					await converse(engine, 1, {
						first: {
							role: 'system',
							content: 'You are a poet. Answer in rhymes, always.',
						},
					});
					const elsewhere = await namedPositions(engine);
					const result = await engine.chat(compacted);
					// the conversation itself is still cached whole
					const continued = await engine.chat({
						...greedy,
						messages: [...messages, userTurn(99)],
					});
					return {
						position,
						length,
						elsewhere,
						cached: result.timings?.cache_n,
						continued: continued.timings?.cache_n,
					};
				}
			);
		const named = await run(true);
		expect(named.position * 4).toBeLessThan(named.length);
		expect(named.elsewhere).toEqual({});
		expect(named.cached).toBe(named.position);
		expect(named.continued).toBeGreaterThan(named.length * 0.8);
		const anonymous = await run(false);
		expect(anonymous.cached).toBe(0);
	});
});

describe('named checkpoint positions', () => {
	// The position the definition gives: the longest common token prefix of the request's prompt and the prompt of a
	// request of the messages up to the named one, followed by a message of the role of the request's next one (an
	// assistant message after the last; or else no message, and no generation prompt), at most the prompt's length
	// minus one.
	async function expectedPosition(
		engine: Engine,
		request: ChatRequest,
		index: number
	): Promise<number> {
		const tokenize = async (body: ChatRequest) =>
			engine.tokenize(await engine.applyTemplate(body), {
				addSpecial: true,
				parseSpecial: true,
			});
		const prompt = await tokenize(request);
		const head = request.messages.slice(0, index + 1);
		const next = request.messages[index + 1];
		const probe: ChatMessage = next
			? {
					role: next.role,
					content: '\x01',
					tool_call_id: next.tool_call_id,
					name: next.name,
				}
			: { role: 'assistant', content: '\x01' };
		const render = await tokenize({ ...request, messages: [...head, probe] }).catch(
			(e: unknown) => {
				if (!(e instanceof LlamaCppError)) throw e;
				return tokenize({
					...request,
					messages: head,
					add_generation_prompt: false,
				});
			}
		);
		let n = 0;
		while (n < prompt.length - 1 && n < render.length && prompt[n] === render[n]) n++;
		return n;
	}

	const toolCall = (id: string, city: string): ToolCall => ({
		id,
		type: 'function',
		function: { name: 'get_weather', arguments: JSON.stringify({ city }) },
	});
	const tools: Tool[] = [
		{
			type: 'function',
			function: {
				name: 'get_weather',
				parameters: {
					type: 'object',
					properties: { city: { type: 'string' } },
					required: ['city'],
				},
			},
		},
	];
	// an agent-shaped conversation: reasoning, parallel tool calls and their results, then more turns
	const agentConversation: ChatRequest = {
		...greedy,
		tools,
		messages: [
			system,
			{ role: 'user', content: 'What is the weather in Oslo and Bergen?' },
			{
				role: 'assistant',
				reasoning_content: 'I should look both up.',
				content: '',
				tool_calls: [toolCall('call_1', 'Oslo'), toolCall('call_2', 'Bergen')],
			},
			{ role: 'tool', tool_call_id: 'call_1', content: 'Oslo: 3 degrees, snow.' },
			{ role: 'tool', tool_call_id: 'call_2', content: 'Bergen: 7 degrees, rain.' },
			{
				role: 'assistant',
				reasoning_content: 'Both answered.',
				content: 'Oslo has snow, Bergen has rain.',
			},
			{ role: 'user', content: 'And tomorrow?' },
		],
	};
	const alternating: ChatRequest = {
		...greedy,
		messages: [
			{ role: 'user', content: 'Hello there.' },
			{ role: 'assistant', content: 'Hi! How can I help?' },
			{ role: 'user', content: 'Tell me a joke.' },
		],
	};
	const template = (file: string): EngineOptions => ({
		model: models.lfm2,
		args: ['--chat-template-file', file],
	});
	const templates = path.resolve('deps/llama.cpp/models/templates');

	it.each([
		[
			'its own template (LFM2: tool results in a tool turn)',
			{ model: models.lfm2 },
			agentConversation,
		],
		[
			'a template that drops earlier reasoning and puts tool results in a user turn (Qwen3)',
			template(path.join(templates, 'Qwen-Qwen3-0.6B.jinja')),
			agentConversation,
		],
		[
			'a template that keeps the reasoning after the last user message (Qwen3.5)',
			template(path.join(templates, 'Qwen3.5-4B.jinja')),
			agentConversation,
		],
		[
			'a template with its own tool-response turns (Gemma 4)',
			template(path.join(templates, 'google-gemma-4-31B-it.jinja')),
			agentConversation,
		],
		[
			'a template with channels (gpt-oss)',
			template(path.join(templates, 'openai-gpt-oss-120b.jinja')),
			agentConversation,
		],
		[
			'a template that rejects the probe message (the fallback)',
			template(path.resolve('test/fixtures/strict-alternation.jinja')),
			alternating,
		],
		[
			'user input tokenized as text (no fast path)',
			{ model: models.lfm2, args: ['--no-chat-input-special'] },
			agentConversation,
		],
		[
			'a multimodal projector loaded (text only)',
			{ model: models.lfm2vl, mmproj: models.lfm2vlMmproj },
			alternating,
		],
	])('follow the definition with %s', async (_, options: EngineOptions, request) => {
		// no prompt cache, so that another prompt replaces the slot's
		await withEngine(
			{ ...options, args: [...(options.args ?? []), '--cache-ram', '0'] },
			async (engine) => {
				for (let index = 0; index < request.messages.length; index++) {
					// LFM2 doesn't answer in gpt-oss's format, but the prompt is evaluated all the same
					const evaluate = (body: ChatRequest) =>
						engine.chat(body).catch((e: unknown) => {
							if (
								!(e instanceof LlamaCppError)
								|| !/expected .* format/.test(e.message)
							)
								throw e;
						});
					// another prompt first, so that the whole prompt is evaluated again
					await evaluate({
						...greedy,
						messages: [{ role: 'user', content: 'Reset.' }],
					});
					await evaluate({
						...request,
						checkpoints: [{ after_message: index, name: 'here' }],
					});
					expect([index, (await namedPositions(engine)).here]).toEqual([
						index,
						await expectedPosition(engine, request, index),
					]);
				}
			}
		);
	});

	it('are accepted and have no effect on a model that needs no checkpoints', async () => {
		await withEngine({ model: models.qwen3 }, async (engine) => {
			const result = await engine.chat({
				...alternating,
				checkpoints: [{ after_message: 0, name: 'a' }],
			});
			expect(result.usage?.prompt_tokens).toBeGreaterThan(0);
			expect(await slotCheckpoints(engine)).toEqual([]);
			await expect(
				engine.chat({
					...alternating,
					checkpoints: [{ after_message: 3, name: 'a' }],
				})
			).rejects.toMatchObject({ status: 400 });
		});
	});
});

describe('named checkpoints with images (LFM2-VL)', () => {
	const image = (rgb: [number, number, number]) =>
		`data:image/png;base64,${solidPng(64, 64, rgb).toString('base64')}`;

	it('are placed around images, and reused through them', async () => {
		const run = (named: boolean) =>
			withEngine(
				{
					model: models.lfm2vl,
					mmproj: models.lfm2vlMmproj,
					contextCheckpoints: 2,
				},
				async (engine) => {
					const messages: ChatMessage[] = [
						system,
						{
							role: 'user',
							content: [
								{
									type: 'image_url',
									image_url: { url: image([200, 30, 30]) },
								},
								{ type: 'text', text: 'What color is this?' },
							],
						},
					];
					for (let turn = 0; turn < 8; turn++) {
						const result = await engine.chat({
							...greedy,
							messages,
							checkpoints: named
								? [
										{ after_message: 0, name: 'system' },
										...(turn > 0
											? [{ after_message: 2, name: 'image' }]
											: []),
									]
								: undefined,
						});
						messages.push(
							{
								role: 'assistant',
								content: result.parts.map((p) => p.text).join('') || 'ok',
							},
							userTurn(turn)
						);
					}
					const positions = await namedPositions(engine);
					// a rewrite that keeps the image's turn
					const kept = await engine.chat({
						...greedy,
						messages: [...messages.slice(0, 3), userTurn(99)],
					});
					// a compaction
					const compaction = await engine.chat(compacted);
					return {
						positions,
						kept: kept.timings?.cache_n,
						compacted: compaction.timings?.cache_n,
					};
				}
			);
		const named = await run(true);
		expect(named.positions.system).toBeGreaterThan(100);
		expect(named.positions.image).toBeGreaterThan(named.positions.system + 30);
		expect(named.kept).toBe(named.positions.image);
		expect(named.compacted).toBe(named.positions.system);
		const anonymous = await run(false);
		expect(anonymous).toMatchObject({ kept: 0, compacted: 0 });
	});
});
