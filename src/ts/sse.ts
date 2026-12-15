// Splits a stream of server-sent events, fed in arbitrary chunks, into the data payloads of its events. Comment lines
// (llama-server's keep-alive pings) and events without data are skipped.
export class SseParser {
	private buffer = '';

	// Feeds a chunk; returns the data payloads of the events it completed, in order.
	push(chunk: string): string[] {
		this.buffer += chunk;
		const payloads: string[] = [];
		let end: number;
		while ((end = this.buffer.indexOf('\n\n')) !== -1) {
			const event = this.buffer.slice(0, end);
			this.buffer = this.buffer.slice(end + 2);
			const data = event
				.split('\n')
				.filter((line) => line.startsWith('data:'))
				.map((line) => line.slice(line.startsWith('data: ') ? 6 : 5));
			if (data.length) payloads.push(data.join('\n'));
		}
		return payloads;
	}
}
