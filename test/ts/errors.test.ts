import {
	ContextSizeExceededError,
	errorFromBody,
	errorFromJson,
	LlamaCppError,
	NoGpuError,
} from '../../src/ts/errors';

describe('error mapping', () => {
	it('maps llama-server error JSON to LlamaCppError', () => {
		const err = errorFromBody(
			400,
			'{"error":{"code":400,"message":"bad","type":"invalid_request_error"}}'
		);
		expect(err).toBeInstanceOf(LlamaCppError);
		expect(err).toMatchObject({
			status: 400,
			type: 'invalid_request_error',
			message: 'bad',
		});
	});

	it('maps context overflow to ContextSizeExceededError', () => {
		const err = errorFromJson(
			{
				error: {
					code: 400,
					message: 'too long',
					type: 'exceed_context_size_error',
					n_prompt_tokens: 2028,
					n_ctx: 128,
				},
			},
			500
		);
		expect(err).toBeInstanceOf(ContextSizeExceededError);
		expect(err).toMatchObject({ promptTokens: 2028, contextSize: 128, status: 400 });
	});

	it('maps no_gpu_error to NoGpuError', () => {
		const err = errorFromJson(
			{ message: 'no GPU', code: 500, type: 'no_gpu_error' },
			500
		);
		expect(err).toBeInstanceOf(NoGpuError);
		expect(err).toBeInstanceOf(LlamaCppError);
	});

	it('keeps non-JSON bodies as the message', () => {
		const err = errorFromBody(500, 'Internal Server Error');
		expect(err).toMatchObject({
			status: 500,
			type: 'server_error',
			message: 'Internal Server Error',
		});
	});
});
