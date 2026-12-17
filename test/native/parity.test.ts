import { ChildProcess, spawn } from 'node:child_process';
import fs from 'node:fs';
import net from 'node:net';
import path from 'node:path';
import {
	ChatMessage,
	ChatRequest,
	Engine,
	loadEngine,
	ToolCall,
	Usage,
} from '../../dist/index';
import { models, platform, quiet } from './native';

jest.setTimeout(900_000);

// llama-server, built from the same (patched) submodule by `npm run build:native -- --server`.
const serverPath = path.resolve('build', platform, 'bin', 'llama-server');

function freePort(): Promise<number> {
	return new Promise((resolve, reject) => {
		const server = net.createServer();
		server.listen(0, '127.0.0.1', () => {
			const address = server.address();
			server.close(() =>
				typeof address === 'object' && address
					? resolve(address.port)
					: reject(new Error('no port'))
			);
		});
	});
}

async function startServer(
	args: string[]
): Promise<{ url: string; process: ChildProcess }> {
	const port = await freePort();
	const child = spawn(
		serverPath,
		// the wrapper's default, which args can override
		[
			'--no-chat-input-special',
			...args,
			'--host',
			'127.0.0.1',
			'--port',
			String(port),
		],
		{
			stdio: ['ignore', 'ignore', 'pipe'],
		}
	);
	let stderr = '';
	child.stderr?.on('data', (d) => (stderr += d));
	const url = `http://127.0.0.1:${port}`;
	for (let i = 0; i < 600; i++) {
		if (child.exitCode !== null || child.signalCode !== null)
			throw new Error(`llama-server exited: ${stderr}`);
		const ok = await fetch(`${url}/health`).then(
			(r) => r.ok,
			() => false
		);
		if (ok) return { url, process: child };
		await new Promise((r) => setTimeout(r, 200));
	}
	child.kill();
	throw new Error(`llama-server didn't become ready: ${stderr}`);
}

// The parts of llama-server's chat completion response that the tests compare.
interface ChatResponse {
	readonly choices: ReadonlyArray<{
		readonly message: {
			readonly content: string | null;
			readonly reasoning_content?: string;
			readonly tool_calls?: ReadonlyArray<ToolCall>;
		};
		readonly finish_reason: string;
	}>;
	readonly usage: Usage;
}

async function post<T>(url: string, route: string, body: unknown): Promise<T> {
	const response = await fetch(`${url}${route}`, {
		method: 'POST',
		headers: { 'content-type': 'application/json' },
		body: JSON.stringify(body),
	});
	const json: T = JSON.parse(await response.text());
	return json;
}

describe('parity with llama-server', () => {
	// the same arguments for both; -ngl all is what the addon forces
	const args = ['-m', models.qwen3, '-c', '2048', '-np', '1', '-ngl', 'all', ...quiet];
	let server: { url: string; process: ChildProcess };
	let engine: Engine;

	beforeAll(async () => {
		if (!fs.existsSync(serverPath)) {
			throw new Error(
				`${serverPath} is missing; build it with: npm run build:native -- --server`
			);
		}
		server = await startServer(args);
		engine = await loadEngine({ args });
	});

	afterAll(async () => {
		if (
			server
			&& server.process.exitCode === null
			&& server.process.signalCode === null
		) {
			const exited = new Promise((resolve) => server.process.once('exit', resolve));
			server.process.kill();
			await exited;
		}
		await engine?.close();
	});

	const requests: [string, ChatRequest][] = [
		[
			'greedy chat',
			{
				messages: [
					{ role: 'user', content: 'Write one sentence about the sea.' },
				],
				max_tokens: 24,
				temperature: 0,
				chat_template_kwargs: { enable_thinking: false },
			},
		],
		[
			'seeded sampling with DRY',
			{
				messages: [{ role: 'user', content: 'Name three animals.' }],
				max_tokens: 24,
				temperature: 0.9,
				top_k: 40,
				top_p: 0.95,
				dry_multiplier: 0.8,
				seed: 1234,
				chat_template_kwargs: { enable_thinking: false },
			},
		],
		[
			'tool call',
			{
				messages: [{ role: 'user', content: 'What is the weather in Oslo?' }],
				tools: [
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
				],
				max_tokens: 300,
				temperature: 0,
			},
		],
	];

	for (const [name, request] of requests) {
		it(`produces the same ${name}`, async () => {
			const expected = await post<ChatResponse>(
				server.url,
				'/v1/chat/completions',
				{ ...request, stream: false }
			);
			// a request with tools compares tool calls, so it must make one
			if (request.tools)
				expect(expected.choices[0].finish_reason).toBe('tool_calls');
			const actual = await engine.chat(request);
			const message = expected.choices[0].message;
			expect(
				actual.parts
					.filter((p) => p.type === 'content')
					.map((p) => p.text)
					.join('')
			).toBe(message.content ?? '');
			expect(
				actual.parts
					.filter((p) => p.type === 'reasoning')
					.map((p) => p.text)
					.join('')
			).toBe(message.reasoning_content ?? '');
			expect(actual.toolCalls.map((c) => c.function)).toEqual(
				(message.tool_calls ?? []).map((c) => c.function)
			);
			expect(actual.finishReason).toBe(expected.choices[0].finish_reason);
			expect(actual.usage?.prompt_tokens).toBe(expected.usage.prompt_tokens);
			expect(actual.usage?.completion_tokens).toBe(
				expected.usage.completion_tokens
			);
		});
	}

	it('produces the same schema-constrained completion and token counts', async () => {
		const chat = requests[0][1];
		const prompt = await engine.applyTemplate(chat);
		expect(
			(await post<{ prompt: string }>(server.url, '/apply-template', chat)).prompt
		).toBe(prompt);
		const body = {
			prompt,
			n_predict: 40,
			temperature: 0,
			json_schema: {
				type: 'object',
				properties: { answer: { type: 'string' } },
				required: ['answer'],
			},
		};
		const expected = await post<{ content: string }>(server.url, '/completion', body);
		// the schema was applied
		expect(expected.content).toMatch(/^\s*\{/);
		expect((await engine.complete(body)).content).toBe(expected.content);
		expect(await engine.countChatTokens(chat)).toBe(
			(
				await post<{ input_tokens: number }>(
					server.url,
					'/v1/chat/completions/input_tokens',
					chat
				)
			).input_tokens
		);
	});
});

describe('parity with llama-server: named checkpoints', () => {
	// a hybrid model with few automatic checkpoints, so that only the named one keeps the system message's state
	const args = [
		'-m',
		models.lfm2,
		'-c',
		'8192',
		'-np',
		'1',
		'-ngl',
		'all',
		'-ctxcp',
		'2',
		...quiet,
	];
	let server: { url: string; process: ChildProcess };
	let engine: Engine;

	beforeAll(async () => {
		server = await startServer(args);
		engine = await loadEngine({ args });
	});

	afterAll(async () => {
		if (
			server
			&& server.process.exitCode === null
			&& server.process.signalCode === null
		) {
			const exited = new Promise((resolve) => server.process.once('exit', resolve));
			server.process.kill();
			await exited;
		}
		await engine?.close();
	});

	it('reuses the same prefixes', async () => {
		const system: ChatMessage = {
			role: 'system',
			content: `You are terse. ${'Answer in one word. '.repeat(40)}`,
		};
		const requests: ChatRequest[] = [];
		const messages: ChatMessage[] = [system];
		for (let turn = 0; turn < 10; turn++) {
			messages.push({ role: 'user', content: `What is ${turn} plus ${turn}?` });
			requests.push({
				messages: [...messages],
				max_tokens: 4,
				temperature: 0,
				id_slot: 0,
				checkpoints: [{ after_message: 0, name: 'system' }],
			});
			messages.push({ role: 'assistant', content: 'Even.' });
		}
		requests.push({
			messages: [system, { role: 'user', content: 'Summary: sums. Next?' }],
			max_tokens: 4,
			temperature: 0,
			id_slot: 0,
		});
		const expected: (number | undefined)[] = [];
		const actual: (number | undefined)[] = [];
		for (const request of requests) {
			const response = await post<{ timings?: { cache_n?: number } }>(
				server.url,
				'/v1/chat/completions',
				{ ...request, stream: false }
			);
			expected.push(response.timings?.cache_n);
			actual.push((await engine.chat(request)).timings?.cache_n);
		}
		// the compaction reuses the system message
		expect(expected[expected.length - 1]).toBeGreaterThan(100);
		expect(actual).toEqual(expected);
	});
});
