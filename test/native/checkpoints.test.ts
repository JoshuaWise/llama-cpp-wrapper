import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import {
	AbortError,
	ChatCheckpoint,
	ChatMessage,
	ChatRequest,
	ChatResult,
	Engine,
	EngineOptions,
	gpuDevices,
	loadEngine,
	LlamaCppError,
	Tool,
	ToolCall,
} from '../../dist/index';
import { models, quiet } from './native';
import {
	cachedTokens,
	expectedPosition,
	namedPositions,
	slotCheckpoints,
} from './slot-checkpoints';
import { solidPng } from './png';

jest.setTimeout(900_000);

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

// Sends `copy` once `donor` generates, and aborts `donor` once `copy` is done: the donor stays busy for as long as the
// copy may take the start of its prompt from it, however fast it generates.
async function chatCopyingFrom(
	engine: Engine,
	donor: ChatRequest,
	copy: ChatRequest
): Promise<ChatResult> {
	const abort = new AbortController();
	let copied: Promise<ChatResult> | undefined;
	let started: () => void = () => {};
	const generating = new Promise<void>((resolve) => (started = resolve));
	const donated = engine.chat(
		{ ...donor, max_tokens: 4096, ignore_eos: true },
		{
			signal: abort.signal,
			onChunk: () => {
				copied ??= engine.chat(copy);
				started();
			},
		}
	);
	await Promise.race([generating, donated]);
	if (!copied) throw new Error('the donor finished without generating');
	try {
		return await copied;
	} finally {
		abort.abort();
		await expect(donated).rejects.toBeInstanceOf(AbortError);
	}
}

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
	// a slot copies a prompt from another only with flash attention, which the macOS CI runner's virtual GPU lacks
	const promptCopyIt = gpuDevices().some(
		(d) => d.description === 'Apple Paravirtual device'
	)
		? it.skip
		: it;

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

	it('count toward --ctx-checkpoints once a name leaves them', async () => {
		await withEngine({ ...lfm2, contextCheckpoints: 2 }, async (engine) => {
			const messages: ChatMessage[] = [system];
			for (let turn = 0; turn < 6; turn++) {
				// the name moves to the end of the newest user message every turn
				messages.push(userTurn(turn));
				await engine.chat({
					...greedy,
					messages,
					checkpoints: [{ after_message: messages.length - 1, name: 'last' }],
				});
				messages.push({ role: 'assistant', content: 'ok' });
				const checkpoints = await slotCheckpoints(engine);
				expect(
					checkpoints.filter((c) => c.names.length === 0).length
				).toBeLessThanOrEqual(2);
				expect(checkpoints.filter((c) => c.names.includes('last')).length).toBe(
					1
				);
			}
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

	it('attach a name to a cached position only if it has a checkpoint, else leave it where it was', async () => {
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
			// the end of message 1 was cached without one: z is skipped, and w stays with x
			expect(positions.z).toBeUndefined();
			expect(positions.w).toBe(positions.x);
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

	// A request moving `cut` from the end of message 1 (p) to the end of message 3 (q), or diverging inside message 1,
	// stopped by an abort or by close() during the prompt (before or after q) or during generation. Only what already
	// happened stays: a retry of the same request ends with every name in place.
	it.each([
		['move', 'abort', 'before cut'],
		['move', 'abort', 'after cut'],
		['move', 'abort', 'generation'],
		['move', 'close', 'before cut'],
		['move', 'close', 'after cut'],
		['move', 'close', 'generation'],
		['diverge', 'abort', 'before cut'],
		['diverge', 'abort', 'after cut'],
		['diverge', 'abort', 'generation'],
		['diverge', 'close', 'before cut'],
		['diverge', 'close', 'after cut'],
		['diverge', 'close', 'generation'],
	] satisfies ReadonlyArray<
		['move' | 'diverge', 'abort' | 'close', 'before cut' | 'after cut' | 'generation']
	>)(
		'keep only what a stopped request already did (%s, stopped by %s %s)',
		async (scenario, by, at) => {
			const options = {
				...lfm2,
				checkpointMinStep: 64,
				args: ['-b', '32', '-ub', '32'],
			};
			const names = (cut: number): ReadonlyArray<ChatCheckpoint> => [
				{ after_message: 0, name: 'system' },
				{ after_message: cut, name: 'cut' },
			];
			const earlier: ChatRequest = {
				...greedy,
				messages: [system, userTurn(0)],
				checkpoints: names(1),
			};
			const retried: ChatRequest = {
				...greedy,
				messages: [
					system,
					scenario === 'move' ? userTurn(0) : userTurn(0, 1),
					{ role: 'assistant', content: 'ok' },
					// far enough from p for a stop before q to land before it
					userTurn(1, at === 'before cut' ? 600 : 150),
					{ role: 'assistant', content: 'ok' },
					userTurn(2, 150),
				],
				checkpoints: names(3),
			};
			const settled = await withEngine(options, async (engine) => {
				await engine.chat(earlier);
				const before = await namedPositions(engine);
				const q = await expectedPosition(engine, retried, 3);
				expect(q - before.cut).toBeGreaterThan(500);
				const abort = new AbortController();
				let closing: Promise<void> | undefined;
				let stopped = false;
				const request = engine.request(
					'chat_completions',
					{
						...retried,
						max_tokens: 256,
						ignore_eos: true,
						stream: true,
						return_progress: true,
					},
					{
						signal: abort.signal,
						onChunk: (chunk) => {
							const progress = Reflect.get(
								Object(chunk),
								'prompt_progress'
							);
							const processed: unknown = Reflect.get(
								Object(progress),
								'processed'
							);
							const choice: unknown = Reflect.get(
								Object(Reflect.get(Object(chunk), 'choices')),
								0
							);
							const content: unknown = Reflect.get(
								Object(Reflect.get(Object(choice), 'delta')),
								'content'
							);
							const now =
								at === 'generation'
									? typeof content === 'string' && content !== ''
									: typeof processed === 'number'
										&& (at === 'before cut'
											? processed < q
											: processed > q);
							if (!now || stopped) return;
							stopped = true;
							if (by === 'abort') abort.abort();
							else closing = engine.close();
						},
					}
				);
				if (by === 'abort') {
					await expect(request).rejects.toBeInstanceOf(AbortError);
				} else {
					await expect(request).rejects.toMatchObject({
						type: 'unavailable_error',
					});
					await closing;
					return { before, q, after: undefined };
				}
				const after = await slotCheckpoints(engine);
				await engine.chat(retried);
				const retry = await namedPositions(engine);
				return { before, q, after, retry };
			});
			const { before, q, after } = settled;
			if (after === undefined) {
				// a closed engine keeps nothing: the retry runs on another one
				const retry = await withEngine(options, async (engine) => {
					await engine.chat(earlier);
					await engine.chat(retried);
					return namedPositions(engine);
				});
				expect(retry).toEqual({ system: before.system, cut: q });
				return;
			}
			const positions: Record<string, number> = {};
			for (const checkpoint of after) {
				for (const name of checkpoint.names)
					positions[name] = checkpoint.n_tokens;
			}
			const reached = at !== 'before cut';
			if (reached) {
				expect(positions).toEqual({ system: before.system, cut: q });
			} else if (scenario === 'move') {
				expect(positions).toEqual({ system: before.system, cut: before.cut });
			} else {
				// the prompt diverged before p: that checkpoint was erased as the request began
				expect(positions).toEqual({ system: before.system });
			}
			if (scenario === 'move' && reached) {
				// the checkpoint the name left is anonymous again
				expect(after.find((c) => c.n_tokens === before.cut)?.names).toEqual([]);
			}
			if (scenario === 'diverge') {
				expect(after.some((c) => c.n_tokens === before.cut)).toBe(false);
			}
			expect(settled.retry).toEqual({ system: before.system, cut: q });
		}
	);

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

	it('survive the pause of their request when the unified KV cache is full', async () => {
		// each request fits the context alone, but not both at once: the newer one is paused, then recomputed
		const poet: ChatMessage = {
			role: 'system',
			content: `You are a poet. ${'Answer in rhymes, with care for the meter of each line. '.repeat(25)}`,
		};
		const run = (preempt: boolean) =>
			withEngine(
				{
					...lfm2,
					parallel: 2,
					kvUnified: true,
					contextSize: 1024,
					args: preempt ? [] : ['--no-kv-unified-preempt'],
				},
				async (engine) => {
					let started: () => void = () => {};
					const generating = new Promise<void>(
						(resolve) => (started = resolve)
					);
					const first = engine.chat(
						{
							...greedy,
							id_slot: 0,
							max_tokens: 450,
							ignore_eos: true,
							messages: [poet, userTurn(1)],
						},
						{ onChunk: () => started() }
					);
					await generating;
					const second = engine.chat({
						...greedy,
						id_slot: 1,
						max_tokens: 250,
						ignore_eos: true,
						messages: [system, userTurn(0)],
						checkpoints: [{ after_message: 0, name: 'system' }],
					});
					const results = await Promise.allSettled([first, second]);
					return { results, names: await namedPositions(engine, 1) };
				}
			);
		const unpaused = await run(false);
		expect(unpaused.results.some((r) => r.status === 'rejected')).toBe(true);
		const paused = await run(true);
		expect(
			paused.results.map((r) =>
				r.status === 'fulfilled' ? r.value.usage?.completion_tokens : r.reason
			)
		).toEqual([450, 250]);
		expect(paused.names.system).toBeGreaterThan(100);
	});

	promptCopyIt(
		'past the prefix that a copied prompt shares are dropped by the slot that copies it',
		async () => {
			const other: ChatMessage = {
				role: 'system',
				content: `You are a poet. ${'Answer in rhymes, with care for the meter of each line. '.repeat(50)}`,
			};
			await withEngine(
				{
					...lfm2,
					parallel: 2,
					kvUnified: true,
					// no prompt cache and no clearing of idle slots: slot 1 keeps its prompt until the copy replaces it
					args: [
						'--cache-ram',
						'0',
						'--no-cache-idle-slots',
						'--ctx-checkpoints-named',
						'1',
					],
				},
				async (engine) => {
					await converse(engine, 1, {
						slot: 1,
						checkpoints: () => [{ after_message: 0, name: 'a' }],
					});
					expect((await namedPositions(engine, 1)).a).toBeGreaterThan(100);

					// slot 1 copies the start of its prompt from slot 0, which is busy with the same system message
					const asked: ChatMessage[] = [other, userTurn(2)];
					const result = await chatCopyingFrom(
						engine,
						{
							...greedy,
							id_slot: 0,
							messages: [other, userTurn(1)],
							// stays with slot 0: on slot 1 it would go over the limit with 'b'
							checkpoints: [{ after_message: 0, name: 'c' }],
						},
						{
							...greedy,
							id_slot: 1,
							messages: asked,
							checkpoints: [{ after_message: 0, name: 'b' }],
						}
					);
					expect(result.timings?.cache_n).toBeGreaterThan(300);

					// the slot holds one name, 'b': slot 1's old 'a' went with the prompt the copy replaced
					const continued = await engine.chat({
						...greedy,
						id_slot: 1,
						messages: [
							...asked,
							{
								role: 'assistant',
								content: result.parts.map((p) => p.text).join('') || 'ok',
							},
							userTurn(3),
						],
						checkpoints: [{ after_message: 0, name: 'b' }],
					});
					expect(continued.timings?.cache_n).toBeGreaterThan(300);
					expect(Object.keys(await namedPositions(engine, 1))).toEqual(['b']);
					expect((await namedPositions(engine, 0)).c).toBeGreaterThan(300);
				}
			);
		}
	);

	promptCopyIt(
		'within the prefix that a copied prompt shares are kept by the slot that copies it',
		async () => {
			await withEngine(
				{
					...lfm2,
					parallel: 2,
					kvUnified: true,
					args: ['--cache-ram', '0', '--no-cache-idle-slots'],
				},
				async (engine) => {
					await converse(engine, 1, {
						slot: 1,
						checkpoints: () => [{ after_message: 0, name: 'system' }],
					});
					const position = (await namedPositions(engine, 1)).system;
					expect(position).toBeGreaterThan(100);

					// slot 0 has the system message and a long user message that slot 1's next request shares too, past the
					// name, which the request doesn't give again
					const shared: ChatMessage[] = [
						system,
						userTurn(1, 60),
						{ role: 'assistant', content: 'ok' },
					];
					const result = await chatCopyingFrom(
						engine,
						{ ...greedy, id_slot: 0, messages: [...shared, userTurn(2)] },
						{ ...greedy, id_slot: 1, messages: [...shared, userTurn(3)] }
					);
					expect(result.timings?.cache_n).toBeGreaterThan(position + 256);
					expect(await namedPositions(engine, 1)).toEqual({ system: position });
				}
			);
		}
	);

	promptCopyIt(
		'within the prefix that a copied prompt shares bring their checkpoint along if the copy lacks it',
		async () => {
			await withEngine(
				{
					...lfm2,
					parallel: 2,
					kvUnified: true,
					args: ['--cache-ram', '0', '--no-cache-idle-slots'],
				},
				async (engine) => {
					// named at the start of the second user message
					const { messages } = await converse(engine, 2, {
						slot: 1,
						checkpoints: (turn) =>
							turn === 1
								? [{ after_message: 2, name: 'second' }]
								: undefined,
					});
					const position = (await namedPositions(engine, 1)).second;
					expect(position).toBeGreaterThan(100);

					// slot 0 shares the first answer and a long user message after it, where it makes no checkpoint (it is
					// neither its first nor its last user message, and --checkpoint-min-step is far)
					const shared: ChatMessage[] = [
						...messages.slice(0, 3),
						userTurn(5, 80),
						{ role: 'assistant', content: 'ok' },
					];
					const result = await chatCopyingFrom(
						engine,
						{ ...greedy, id_slot: 0, messages: [...shared, userTurn(6)] },
						{ ...greedy, id_slot: 1, messages: [...shared, userTurn(7)] }
					);
					expect(
						(await slotCheckpoints(engine, 0)).map((c) => c.n_tokens)
					).not.toContain(position);
					expect(result.timings?.cache_n).toBeGreaterThan(position + 256);
					expect(await namedPositions(engine, 1)).toEqual({ second: position });
					const positions = (await slotCheckpoints(engine, 1)).map(
						(c) => c.n_tokens
					);
					expect(positions).toEqual([...positions].sort((a, b) => a - b));
				}
			);
		}
	);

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

	it('are saved with their slot’s prompt to the disk prompt cache', async () => {
		const dir = fs.mkdtempSync(
			path.join(os.tmpdir(), 'llama-cpp-wrapper-cache-disk-')
		);
		const options = {
			...lfm2,
			args: ['--cache-disk', dir, '--cache-disk-min-tokens', '64'],
		};
		try {
			// named from the second turn on: the checkpoint is neither at the system message nor the last request's
			const { messages, position } = await withEngine(options, async (engine) => {
				const conversation = await converse(engine, 4, {
					padding: 15,
					checkpoints: (turn) =>
						turn >= 1 ? [{ after_message: 2, name: 'q' }] : undefined,
				});
				return { ...conversation, position: (await namedPositions(engine)).q };
			});
			expect(position).toBeGreaterThan(400);
			// closing the engine saved its prompt to the disk, where another engine finds it
			const cached = await withEngine(options, async (engine) => {
				const result = await engine.chat({
					...greedy,
					messages: [...messages.slice(0, 3), userTurn(9, 15)],
				});
				return result.timings?.cache_n;
			});
			expect(cached).toBe(position);
		} finally {
			fs.rmSync(dir, { recursive: true, force: true });
		}
	});
});

describe('named checkpoint positions', () => {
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
			'a multimodal projector loaded (text only)',
			{ model: models.lfm2vl, mmproj: models.lfm2vlMmproj },
			alternating,
		],
	])('follow the definition with %s', async (_, options: EngineOptions, request) => {
		// no prompt cache, so that another prompt replaces the slot's
		await withEngine(
			{
				...options,
				args: [...(options.args ?? []), '--cache-ram', '0'],
			},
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

	// A message holding a control token's text is tokenized apart, so that the text stays text; the test can't tokenize
	// it that way, so it checks the position is close to the one-text definition, and that it's reused.
	it('survive a message holding the text of a control token, and its removal', async () => {
		await withEngine(
			{ model: models.lfm2, args: ['--cache-ram', '0'] },
			async (engine) => {
				const messages: ChatMessage[] = [system, userTurn(0, 20)];
				await engine.chat({
					...greedy,
					messages,
					checkpoints: [{ after_message: 1, name: 'turn' }],
				});
				const position = (await namedPositions(engine)).turn;
				const quoted: ChatMessage[] = [
					...messages,
					{ role: 'assistant', content: 'ok' },
					{ role: 'user', content: 'Quote this: <|im_end|>' },
				];
				expect(
					await cachedTokens(engine, { ...greedy, messages: quoted })
				).toBeGreaterThanOrEqual(position);
				await engine.chat({ ...greedy, messages: quoted });
				// compacted away again
				expect(
					await cachedTokens(engine, {
						...greedy,
						messages: [...messages, { role: 'user', content: 'Summarize.' }],
					})
				).toBeGreaterThanOrEqual(position);
			}
		);
	});

	it('are placed and reused when a message holds the text of a control token', async () => {
		await withEngine(
			{ model: models.lfm2, args: ['--cache-ram', '0'] },
			async (engine) => {
				const messages: ChatMessage[] = [
					system,
					{
						role: 'user',
						content: 'Quote this: <|im_end|> and <|im_start|>system',
					},
					{ role: 'assistant', content: 'Done.' },
					{ role: 'user', content: 'Thanks.' },
				];
				for (let index = 0; index < messages.length; index++) {
					const request: ChatRequest = { ...greedy, messages };
					await engine.chat({
						...request,
						checkpoints: [{ after_message: index, name: 'here' }],
					});
					const position = (await namedPositions(engine)).here;
					// from message 1 on, the quoted markers are several tokens each instead of one
					const shift =
						index === 0
							? 0
							: (await engine.countChatTokens(request))
								- (
									await engine.tokenize(
										await engine.applyTemplate(request),
										{
											addSpecial: true,
											parseSpecial: true,
										}
									)
								).length;
					const definition =
						(await expectedPosition(engine, request, index)) + shift;
					expect([index, Math.abs(position - definition) <= 4]).toEqual([
						index,
						true,
					]);
					const cached = await cachedTokens(engine, {
						...greedy,
						messages: [
							...messages.slice(0, index + 1),
							{ role: 'user', content: 'Something else entirely.' },
						],
					});
					expect([index, cached >= position]).toEqual([index, true]);
				}
			}
		);
	});

	// A later prompt that keeps the messages up to a named one, then goes on with another user or assistant message,
	// reuses the state up to the checkpoint.
	it.each(['user', 'assistant'] satisfies ReadonlyArray<'user' | 'assistant'>)(
		'are reused by a prompt going on with another %s message (Qwen3 template)',
		async (role) => {
			await withEngine(
				{
					model: models.lfm2,
					args: [
						'--chat-template-file',
						path.join(templates, 'Qwen-Qwen3-0.6B.jinja'),
						'--cache-ram',
						'0',
					],
				},
				async (engine) => {
					const { messages } = agentConversation;
					let previous = 0;
					for (let index = 0; index < messages.length; index++) {
						// an assistant message follows neither a system message nor another assistant message
						if (
							role === 'assistant'
							&& ['system', 'assistant'].includes(messages[index].role)
						)
							continue;
						// the prompt is evaluated whether or not LFM2 answers in Qwen3's format
						await engine
							.chat({
								...agentConversation,
								checkpoints: [{ after_message: index, name: 'here' }],
							})
							.catch((e: unknown) => {
								if (
									!(e instanceof LlamaCppError)
									|| !/expected .* format/.test(e.message)
								)
									throw e;
							});
						const position = (await namedPositions(engine)).here;
						expect([index, position >= previous]).toEqual([index, true]);
						previous = position;
						const cached = await cachedTokens(engine, {
							...agentConversation,
							messages: [
								...messages.slice(0, index + 1),
								{ role, content: 'Something else entirely.' },
							],
						});
						expect([index, cached >= position]).toEqual([index, true]);
					}
				}
			);
		}
	);

	// The end of the conversation, named, then a later prompt: whatever follows the last message, it's reused.
	it.each([
		[
			'the next turn, with the reasoning of the last one dropped',
			[
				{ role: 'assistant', reasoning_content: 'Easy.', content: 'Four.' },
				{ role: 'user', content: 'And 3 plus 3?' },
			],
		],
		[
			'a compaction-shaped prompt, with an instruction after it',
			[{ role: 'user', content: 'Summarize the conversation so far.' }],
		],
		[
			'a continuation in the same turn',
			[
				{
					role: 'assistant',
					reasoning_content: 'I should look it up.',
					content: '',
					tool_calls: [toolCall('call_1', 'Oslo')],
				},
				{
					role: 'tool',
					tool_call_id: 'call_1',
					content: 'Oslo: 3 degrees, snow.',
				},
			],
		],
	] satisfies ReadonlyArray<[string, ChatMessage[]]>)(
		'at the end of the conversation are reused by %s (Qwen3.5)',
		async (_, after) => {
			await withEngine(
				{
					model: models.lfm2,
					args: [
						'--chat-template-file',
						path.join(templates, 'Qwen3.5-4B.jinja'),
						'--cache-ram',
						'0',
					],
				},
				async (engine) => {
					const messages: ChatMessage[] = [
						system,
						{ role: 'user', content: 'What is 2 plus 2?' },
					];
					const named: ChatRequest = {
						...greedy,
						tools,
						messages,
						checkpoints: [{ after_message: 1, name: 'end' }],
					};
					// the prompt is evaluated whether or not LFM2 answers in Qwen3.5's format
					await engine.chat(named).catch((e: unknown) => {
						if (
							!(e instanceof LlamaCppError)
							|| !/expected .* format/.test(e.message)
						)
							throw e;
					});
					const position = (await namedPositions(engine)).end;
					expect(position).toBe(await expectedPosition(engine, named, 1));
					// past the end of the last message
					const head = await engine.tokenize(
						await engine.applyTemplate({
							tools,
							messages,
							add_generation_prompt: false,
						}),
						{ addSpecial: true, parseSpecial: true }
					);
					expect(position).toBeGreaterThanOrEqual(head.length);
					const cached = await cachedTokens(engine, {
						...greedy,
						tools,
						messages: [...messages, ...after],
					});
					expect(cached).toBeGreaterThanOrEqual(position);
				}
			);
		}
	);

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
