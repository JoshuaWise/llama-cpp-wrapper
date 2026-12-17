import type { Engine } from './engine';

// How an engine is configured: llama-server's command-line arguments, plus optional typed shorthands for common ones.
// Each shorthand maps to exactly one llama.cpp flag and is passed through unvalidated (llama.cpp validates it); `args`
// come last, so they win over the shorthands.
export interface EngineOptions {
	readonly args?: ReadonlyArray<string>;
	// -m: the GGUF model file
	readonly model?: string;
	// A loaded engine whose model to use, instead of loading one: the new engine gets its own context and slots on the
	// same weights, with no second copy of them. It inherits none of that engine's other settings (template, sampling
	// defaults, alias, projector, speculative decoding, ...). Settings of the model itself (-m, --mmproj, --lora,
	// speculative decoding, placement, RoPE scaling, ...) are rejected unless the environment or llama.cpp's config
	// files set them, as for that engine. Either engine can be closed first; the weights are freed with the last
	// engine that uses them. A utility engine may want `--cache-ram 0` (no prompt cache of its own) and `--no-warmup`
	// (created faster).
	readonly weightsFrom?: Engine;
	// -c: context size in tokens, shared by all slots (0: the model's training context, except with weightsFrom, which
	// needs a context size: this, nonzero, or --kv-unified-per-slot without -c 0)
	readonly contextSize?: number;
	// -ctk / -ctv: KV cache data types, e.g. "q8_0"
	readonly cacheTypeK?: string;
	readonly cacheTypeV?: string;
	// --load-mode: how the weights are read (memory-mapped, locked in RAM, ...)
	readonly loadMode?: 'auto' | 'none' | 'mmap' | 'mlock' | 'mmap+mlock' | 'dio';
	// --mmproj: the multimodal projector file
	readonly mmproj?: string;
	// -np: number of slots (concurrent sequences)
	readonly parallel?: number;
	// --kv-unified / --no-kv-unified: one KV buffer shared by all slots
	readonly kvUnified?: boolean;
	// --embedding, --pooling: serve embeddings
	readonly embedding?: boolean;
	readonly pooling?: 'none' | 'mean' | 'cls' | 'last' | 'rank';
	// --spec-type and --model-draft: speculative decoding, e.g. { type: 'draft-mtp' }
	readonly speculative?: { readonly type: string; readonly draftModel?: string };
	// --rope-scaling, --rope-scale, --yarn-orig-ctx
	readonly ropeScaling?: {
		readonly type: 'none' | 'linear' | 'yarn';
		readonly factor?: number;
		readonly originalContextSize?: number;
	};
	// --override-kv: GGUF metadata overrides, each "KEY=TYPE:VALUE"
	readonly overrideKv?: ReadonlyArray<string>;
	// --ctx-checkpoints, --checkpoint-min-step: context checkpoints for prefix reuse on hybrid and SWA models
	readonly contextCheckpoints?: number;
	readonly checkpointMinStep?: number;
	// --ctx-checkpoints-named: how many checkpoint names a slot holds (see ChatRequest.checkpoints)
	readonly namedCheckpoints?: number;
	// --reasoning-budget, --reasoning-budget-message: default thinking budget in tokens, and the message injected
	// before the end-of-thinking tag when it runs out
	readonly reasoningBudget?: number;
	readonly reasoningBudgetMessage?: string;
	// --chat-template-kwargs: default extra variables for the chat template (turn thinking on/off with --reasoning in
	// `args`, or per request)
	readonly chatTemplateKwargs?: { readonly [key: string]: unknown };
}

// The llama-server arguments for an engine's options.
export function engineArgs(options: EngineOptions): string[] {
	const args: string[] = [];
	const flag = (name: string, value: string | number | undefined) => {
		if (value !== undefined) args.push(name, String(value));
	};
	flag('-m', options.model);
	flag('-c', options.contextSize);
	flag('-ctk', options.cacheTypeK);
	flag('-ctv', options.cacheTypeV);
	flag('--load-mode', options.loadMode);
	flag('--mmproj', options.mmproj);
	flag('-np', options.parallel);
	if (options.kvUnified !== undefined)
		args.push(options.kvUnified ? '--kv-unified' : '--no-kv-unified');
	if (options.embedding) args.push('--embedding');
	flag('--pooling', options.pooling);
	if (options.speculative) {
		flag('--spec-type', options.speculative.type);
		flag('--model-draft', options.speculative.draftModel);
	}
	if (options.ropeScaling) {
		flag('--rope-scaling', options.ropeScaling.type);
		flag('--rope-scale', options.ropeScaling.factor);
		flag('--yarn-orig-ctx', options.ropeScaling.originalContextSize);
	}
	if (options.overrideKv?.length)
		flag('--override-kv', options.overrideKv.map(csvField).join(','));
	flag('--ctx-checkpoints', options.contextCheckpoints);
	flag('--checkpoint-min-step', options.checkpointMinStep);
	flag('--ctx-checkpoints-named', options.namedCheckpoints);
	flag('--reasoning-budget', options.reasoningBudget);
	flag('--reasoning-budget-message', options.reasoningBudgetMessage);
	if (options.chatTemplateKwargs)
		flag('--chat-template-kwargs', JSON.stringify(options.chatTemplateKwargs));
	args.push(...(options.args ?? []));
	return args;
}

// Quotes one item of a comma-separated flag value, so a comma inside it survives llama.cpp's CSV parsing.
function csvField(value: string): string {
	return `"${value.replaceAll('"', '""')}"`;
}
