import { engineArgs } from '../../src/ts/options';

describe('engineArgs', () => {
	it('maps each option to its llama.cpp flag, with args last', () => {
		expect(
			engineArgs({
				model: 'm.gguf',
				contextSize: 8192,
				cacheTypeK: 'q8_0',
				cacheTypeV: 'q8_0',
				loadMode: 'mmap+mlock',
				mmproj: 'p.gguf',
				parallel: 2,
				kvUnified: false,
				embedding: true,
				pooling: 'mean',
				speculative: { type: 'draft-mtp', draftModel: 'd.gguf' },
				ropeScaling: { type: 'yarn', factor: 4, originalContextSize: 32768 },
				overrideKv: ['a=int:1', 'b=str:x,"y"'],
				contextCheckpoints: 8,
				checkpointMinStep: 256,
				namedCheckpoints: 4,
				reasoningBudget: 1024,
				reasoningBudgetMessage: 'Time is up.',
				chatTemplateKwargs: { enable_thinking: false },
				args: ['-c', '4096'],
			})
		).toEqual([
			'-m',
			'm.gguf',
			'-c',
			'8192',
			'-ctk',
			'q8_0',
			'-ctv',
			'q8_0',
			'--load-mode',
			'mmap+mlock',
			'--mmproj',
			'p.gguf',
			'-np',
			'2',
			'--no-kv-unified',
			'--embedding',
			'--pooling',
			'mean',
			'--spec-type',
			'draft-mtp',
			'--model-draft',
			'd.gguf',
			'--rope-scaling',
			'yarn',
			'--rope-scale',
			'4',
			'--yarn-orig-ctx',
			'32768',
			'--override-kv',
			'"a=int:1","b=str:x,""y"""',
			'--ctx-checkpoints',
			'8',
			'--checkpoint-min-step',
			'256',
			'--ctx-checkpoints-named',
			'4',
			'--reasoning-budget',
			'1024',
			'--reasoning-budget-message',
			'Time is up.',
			'--chat-template-kwargs',
			'{"enable_thinking":false}',
			'-c',
			'4096',
		]);
	});

	it('emits nothing for unset options', () => {
		expect(engineArgs({})).toEqual([]);
		expect(engineArgs({ args: ['-m', 'x'] })).toEqual(['-m', 'x']);
		expect(engineArgs({ kvUnified: true, embedding: false })).toEqual([
			'--kv-unified',
		]);
	});
});
