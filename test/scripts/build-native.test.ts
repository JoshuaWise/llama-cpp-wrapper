import { spawnSync } from 'node:child_process';
import fs from 'node:fs';

// Runs build-native.mjs with arguments it must reject before building anything.
function rejected(args: string[]) {
	const result = spawnSync(process.execPath, ['scripts/build-native.mjs', ...args], {
		encoding: 'utf8',
	});
	return { status: result.status, stderr: result.stderr };
}

describe('build-native.mjs', () => {
	it('rejects unknown options', () => {
		const result = rejected(['--bogus']);
		expect(result.status).not.toBe(0);
		expect(result.stderr).toContain('usage:');
	});

	it('rejects CMake options that the build sets itself', () => {
		for (const option of [
			'GGML_CUDA',
			'LLAMA_BUILD_NUMBER',
			'GGML_BACKEND_DL',
			'LLAMA_SANITIZE_ADDRESS',
		]) {
			const result = rejected(['--', `-D${option}=ON`]);
			expect(result.status).not.toBe(0);
			expect(result.stderr).toContain(`${option} is set by the build itself`);
		}
	});

	it('rejects malformed or empty pass-through definitions', () => {
		for (const arg of ['-DGGML_NATIVE=', 'GGML_NATIVE=ON', '-D GGML_NATIVE=ON']) {
			expect(rejected(['--', arg]).status).not.toBe(0);
		}
	});

	it('builds in Node-API mode, which needs no Node headers download', () => {
		const pkg = JSON.parse(fs.readFileSync('package.json', 'utf8'));
		expect(pkg.binary.napi_versions).toContain(10);
	});
});
