import { SseParser } from '../../src/ts/sse';

describe('SseParser', () => {
	it('splits events and returns their data', () => {
		const parser = new SseParser();
		expect(parser.push('data: {"a":1}\n\ndata: {"b":2}\n\n')).toEqual([
			'{"a":1}',
			'{"b":2}',
		]);
	});

	it('handles events split across chunks', () => {
		const parser = new SseParser();
		expect(parser.push('data: {"a"')).toEqual([]);
		expect(parser.push(':1}\n')).toEqual([]);
		expect(parser.push('\ndata: [DONE]\n\n')).toEqual(['{"a":1}', '[DONE]']);
	});

	it('skips comments (keep-alive pings) and joins multi-line data', () => {
		const parser = new SseParser();
		expect(parser.push(':\n\n')).toEqual([]);
		expect(parser.push('event: x\ndata: line1\ndata:line2\n\n')).toEqual([
			'line1\nline2',
		]);
	});
});
