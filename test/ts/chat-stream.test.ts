import { ChatAccumulator } from '../../src/ts/chat-stream';
import type { ChatCompletionChunk } from '../../src/ts/types';

type Delta = ChatCompletionChunk['choices'][number]['delta'];
const chunk = (
	delta: Delta,
	finish_reason: string | null = null
): ChatCompletionChunk => ({
	id: 'chatcmpl-1',
	choices: [{ index: 0, delta, finish_reason }],
});

describe('ChatAccumulator', () => {
	it('keeps interleaved reasoning and content in order, merging adjacent runs', () => {
		const acc = new ChatAccumulator();
		acc.add(chunk({ role: 'assistant', content: null }));
		acc.add(chunk({ reasoning_content: 'Let me ' }));
		acc.add(chunk({ reasoning_content: 'think.' }));
		acc.add(chunk({ content: 'Hello' }));
		acc.add(chunk({ reasoning_content: 'More.' }));
		acc.add(chunk({ content: '!' }, 'stop'));
		const result = acc.result();
		expect(result.parts).toEqual([
			{ type: 'reasoning', text: 'Let me think.' },
			{ type: 'content', text: 'Hello' },
			{ type: 'reasoning', text: 'More.' },
			{ type: 'content', text: '!' },
		]);
		expect(result.finishReason).toBe('stop');
		expect(result.id).toBe('chatcmpl-1');
	});

	it('joins tool-call fragments by index', () => {
		const acc = new ChatAccumulator();
		acc.add(
			chunk({
				tool_calls: [
					{
						index: 1,
						id: 'b',
						type: 'function',
						function: { name: 'two', arguments: '' },
					},
				],
			})
		);
		acc.add(
			chunk({
				tool_calls: [
					{
						index: 0,
						id: 'a',
						type: 'function',
						function: { name: 'one', arguments: '{"x"' },
					},
				],
			})
		);
		acc.add(chunk({ tool_calls: [{ index: 0, function: { arguments: ':1}' } }] }));
		acc.add(
			chunk(
				{ tool_calls: [{ index: 1, function: { arguments: '{}' } }] },
				'tool_calls'
			)
		);
		const result = acc.result();
		expect(result.toolCalls).toEqual([
			{
				id: 'a',
				type: 'function',
				function: { name: 'one', arguments: '{"x":1}' },
			},
			{ id: 'b', type: 'function', function: { name: 'two', arguments: '{}' } },
		]);
		expect(result.finishReason).toBe('tool_calls');
	});

	it('takes usage and timings from the final chunk', () => {
		const acc = new ChatAccumulator();
		acc.add(chunk({ content: 'x' }, 'length'));
		acc.add({
			id: 'chatcmpl-1',
			choices: [],
			usage: { prompt_tokens: 3, completion_tokens: 1, total_tokens: 4 },
			timings: { prompt_n: 3, prompt_ms: 1, predicted_n: 1, predicted_ms: 1 },
		});
		const result = acc.result();
		expect(result.usage?.total_tokens).toBe(4);
		expect(result.timings?.prompt_n).toBe(3);
	});

	it('returns snapshots that later chunks do not change', () => {
		const acc = new ChatAccumulator();
		acc.add(chunk({ content: 'a' }));
		const first = acc.result();
		acc.add(chunk({ content: 'b' }));
		expect(first.parts).toEqual([{ type: 'content', text: 'a' }]);
	});

	it('takes a resent tool name whole, since llama.cpp resends it as it grows', () => {
		const acc = new ChatAccumulator();
		acc.add(
			chunk({
				tool_calls: [
					{ index: 0, id: 'a', function: { name: 'get', arguments: '' } },
				],
			})
		);
		acc.add(
			chunk({
				tool_calls: [
					{ index: 0, function: { name: 'get_weather', arguments: '{}' } },
				],
			})
		);
		expect(acc.result().toolCalls[0].function.name).toBe('get_weather');
	});
});
