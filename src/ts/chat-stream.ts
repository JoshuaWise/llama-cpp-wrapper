import type {
	ChatCompletionChunk,
	ChatResult,
	FinishReason,
	ResponsePart,
	Timings,
	ToolCall,
	Usage,
} from './types';

// Accumulates a chat completion's streamed deltas into a result that keeps reasoning and visible text in the order the
// model produced them (llama-server's own final message would collapse that order), and joins tool-call fragments.
export class ChatAccumulator {
	private id = '';
	private readonly parts: ResponsePart[] = [];
	private readonly toolCalls = new Map<
		number,
		{ id: string; name: string; arguments: string }
	>();
	private finishReason: FinishReason | null = null;
	private usage: Usage | null = null;
	private timings: Timings | null = null;

	add(chunk: ChatCompletionChunk): void {
		if (chunk.id) this.id = chunk.id;
		if (chunk.usage) this.usage = chunk.usage;
		if (chunk.timings) this.timings = chunk.timings;
		for (const choice of chunk.choices) {
			if (choice.index !== 0) continue;
			const { reasoning_content, content, tool_calls } = choice.delta;
			if (reasoning_content) this.append('reasoning', reasoning_content);
			if (content) this.append('content', content);
			for (const fragment of tool_calls ?? []) {
				const call = this.toolCalls.get(fragment.index) ?? {
					id: '',
					name: '',
					arguments: '',
				};
				if (fragment.id) call.id = fragment.id;
				// llama.cpp resends the whole name whenever it grows
				if (fragment.function?.name) call.name = fragment.function.name;
				if (fragment.function?.arguments)
					call.arguments += fragment.function.arguments;
				this.toolCalls.set(fragment.index, call);
			}
			if (choice.finish_reason) this.finishReason = choice.finish_reason;
		}
	}

	result(): ChatResult {
		const toolCalls: ToolCall[] = [...this.toolCalls.entries()]
			.sort(([a], [b]) => a - b)
			.map(([, call]) => ({
				id: call.id,
				type: 'function',
				function: { name: call.name, arguments: call.arguments },
			}));
		return {
			id: this.id,
			parts: this.parts.map((part) => ({ ...part })),
			toolCalls,
			finishReason: this.finishReason,
			usage: this.usage,
			timings: this.timings,
		};
	}

	private append(type: ResponsePart['type'], text: string): void {
		const last = this.parts[this.parts.length - 1];
		if (last?.type === type) {
			this.parts[this.parts.length - 1] = { type, text: last.text + text };
		} else {
			this.parts.push({ type, text });
		}
	}
}
