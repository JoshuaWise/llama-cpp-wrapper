import {
	AbortError,
	ChatMessage,
	ChatRequest,
	Engine,
	LlamaCppError,
} from '../../dist/index';

// A checkpoint as GET /slots lists it.
export interface SlotCheckpoint {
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
export async function slotCheckpoints(
	engine: Engine,
	slot = 0
): Promise<SlotCheckpoint[]> {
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
export async function namedPositions(
	engine: Engine,
	slot = 0
): Promise<Record<string, number>> {
	const positions: Record<string, number> = {};
	for (const checkpoint of await slotCheckpoints(engine, slot)) {
		for (const name of checkpoint.names) positions[name] = checkpoint.n_tokens;
	}
	return positions;
}

// The position the definition gives: the shortest of the longest common token prefixes of the request's prompt and
// the prompts of requests of the messages up to the named one, each followed by a message of a role that can come next
// (user, assistant unless after a system message, and the role of the request's next message), at most the prompt's
// length minus one. A role the template rejects there is left out; when it rejects them all, the messages alone render,
// without a generation prompt. The prompt is tokenized as one text, as the server does when no message holds the text
// of a control token.
export async function expectedPosition(
	engine: Engine,
	request: ChatRequest,
	index: number
): Promise<number> {
	const tokenize = (text: string) =>
		engine.tokenize(text, { addSpecial: true, parseSpecial: true });
	const prompt = await tokenize(await engine.applyTemplate(request));
	const head = request.messages.slice(0, index + 1);
	const next = request.messages[index + 1];
	const probes: ChatMessage[] = [{ role: 'user', content: '\x01' }];
	if (head[index].role !== 'system')
		probes.push({ role: 'assistant', content: '\x01' });
	if (next && next.role !== 'user' && next.role !== 'assistant') {
		probes.push({
			role: next.role,
			content: '\x01',
			tool_call_id: next.tool_call_id,
			name: next.name,
		});
	}
	const renders: string[] = [];
	for (const probe of probes) {
		try {
			renders.push(
				await engine.applyTemplate({ ...request, messages: [...head, probe] })
			);
		} catch (e) {
			// the template rejects the message there
			if (
				!(e instanceof LlamaCppError)
				|| !(e.status === 400 || /Jinja Exception/.test(e.message))
			)
				throw e;
		}
	}
	if (renders.length === 0) {
		renders.push(
			await engine.applyTemplate({
				...request,
				messages: head,
				add_generation_prompt: false,
			})
		);
	}
	let position = prompt.length - 1;
	for (const text of renders) {
		const render = await tokenize(text);
		let n = 0;
		while (n < position && n < render.length && prompt[n] === render[n]) n++;
		position = n;
	}
	return position;
}

// The tokens a request reuses from the slot's cache, from its first progress report (the request is then cancelled, so
// its answer doesn't need to parse).
export async function cachedTokens(engine: Engine, body: ChatRequest): Promise<number> {
	const abort = new AbortController();
	let cached = -1;
	await engine
		.request(
			'chat_completions',
			{ ...body, stream: true, return_progress: true },
			{
				signal: abort.signal,
				onChunk: (chunk) => {
					const progress = Reflect.get(Object(chunk), 'prompt_progress');
					const cache: unknown = Reflect.get(Object(progress), 'cache');
					if (typeof cache === 'number' && cached < 0) {
						cached = cache;
						abort.abort();
					}
				},
			}
		)
		.catch((e: unknown) => {
			if (!(e instanceof AbortError)) throw e;
		});
	return cached;
}
