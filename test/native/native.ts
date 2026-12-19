import path from 'node:path';

// The raw native binding's shape, as the integration tests use it.
export interface RawRequest {
	readonly promise: Promise<{ status: number; body: string }>;
	cancel(): void;
}
export interface RawEngine {
	load(args: string[], weightsFrom?: object): Promise<string>;
	cancelLoad(): void;
	request(route: string, body: string, onChunk?: (chunk: string) => void): RawRequest;
	close(): Promise<void>;
}
export interface RawBinding {
	readonly llamaCppBuild: string;
	ping(): string[];
	gpuDevices(): { name: string; free: number; total: number; unifiedMemory: boolean }[];
	liveModels(): number;
	Engine: new () => RawEngine;
}

export const platform = `${process.platform}-${process.arch}`;
// The name llama.cpp gives the GPU backend (its devices are named <backend>0, <backend>1, ...).
export const gpuBackend = process.platform === 'darwin' ? 'MTL' : 'Vulkan';
export const addonPath = path.resolve('prebuilds', platform, 'llama-cpp-wrapper.node');

// The directory holding the test models (see scripts/fetch-test-models.mjs).
export const modelsDir = path.resolve(
	process.env.LLAMA_CPP_WRAPPER_TEST_MODELS || path.join('test', 'models')
);
export const models = {
	stories: path.join(modelsDir, 'stories15M-q4_0.gguf'),
	qwen3: path.join(modelsDir, 'Qwen3-0.6B-Q4_0.gguf'),
	lfm2: path.join(modelsDir, 'LFM2-350M-Q4_0.gguf'),
	gemma3: path.join(modelsDir, 'gemma-3-270m-it-Q8_0.gguf'),
	lfm2vl: path.join(modelsDir, 'LFM2-VL-450M-Q4_0.gguf'),
	lfm2vlMmproj: path.join(modelsDir, 'mmproj-LFM2-VL-450M-Q8_0.gguf'),
	bge: path.join(modelsDir, 'bge-small-en-v1.5-q8_0.gguf'),
	smolvlm: path.join(modelsDir, 'SmolVLM-256M-Instruct-Q8_0.gguf'),
	smolvlmMmproj: path.join(modelsDir, 'mmproj-SmolVLM-256M-Instruct-Q8_0.gguf'),
};

function isRawBinding(value: unknown): value is RawBinding {
	return (
		typeof value === 'object'
		&& value !== null
		&& 'Engine' in value
		&& 'ping' in value
	);
}

let binding: RawBinding | null = null;

// Loads the prebuilt addon for the host, once per process.
export function native(): RawBinding {
	if (binding === null) {
		const m = { exports: {} };
		process.dlopen(m, addonPath);
		if (!isRawBinding(m.exports))
			throw new Error(`${addonPath} isn't the llama-cpp-wrapper addon`);
		binding = m.exports;
	}
	return binding;
}

// Arguments that keep the integration tests quiet and small.
export const quiet = ['--log-verbosity', '1', '--no-warmup'];

// The parts of llama-server's streamed chat chunks that the tests look at.
export interface ChatChunk {
	readonly choices: ReadonlyArray<{
		readonly delta: {
			readonly content?: string;
			readonly reasoning_content?: string;
		};
		readonly finish_reason: string | null;
	}>;
	readonly error?: { readonly type: string; readonly message: string };
}

// Splits a server-sent-events stream into its JSON payloads (ignoring "[DONE]").
export function ssePayloads(chunks: string[]): ChatChunk[] {
	const payloads: ChatChunk[] = [];
	for (const event of chunks.join('').split('\n\n')) {
		for (const line of event.split('\n')) {
			if (line.startsWith('data: ') && line !== 'data: [DONE]') {
				payloads.push(JSON.parse(line.slice('data: '.length)));
			}
		}
	}
	return payloads;
}
