import { spawnSync } from 'node:child_process';
import fs from 'node:fs';
import path from 'node:path';

// Runs build-native.mjs with arguments it must reject. --dry-run comes first, so that even if the validation broke,
// nothing would be built or changed.
function rejected(args: string[], env: NodeJS.ProcessEnv = process.env) {
	const result = spawnSync(
		process.execPath,
		['scripts/build-native.mjs', '--dry-run', ...args],
		{
			encoding: 'utf8',
			env,
			timeout: 60_000,
		}
	);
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
			const result = rejected(['--', arg]);
			expect(result.status).not.toBe(0);
			expect(result.stderr).toContain(
				'extra CMake arguments must be -DOPTION=value'
			);
		}
	});

	it('rejects more than one sanitizer', () => {
		const result = rejected(['--sanitize=address', '--sanitize=thread']);
		expect(result.status).not.toBe(0);
		expect(result.stderr).toContain('only one --sanitize');
	});

	it('rejects npm configuration that would override its options', () => {
		for (const [key, value] of [
			['npm_cmake_GGML_CUDA', 'ON'],
			['npm_cmake_CMAKE_BUILD_TYPE', 'Debug'],
			// a published-build default, and an option the build doesn't set at all
			['npm_cmake_GGML_OPENMP', 'ON'],
			['npm_cmake_SOME_OPTION', '1'],
		]) {
			const result = rejected([], { ...process.env, [key]: value });
			expect(result.status).not.toBe(0);
			expect(result.stderr).toContain(
				`sets ${key.slice('npm_cmake_'.length)}=${value}`
			);
		}
	});

	it('accepts a valid configuration in a dry run', () => {
		const result = spawnSync(
			process.execPath,
			['scripts/build-native.mjs', '--dry-run', '--', '-DGGML_NATIVE=ON'],
			{
				encoding: 'utf8',
			}
		);
		expect(result.status).toBe(0);
		expect(result.stdout).toMatch(/would build build\/[\w-]+-[0-9a-f]{8} /);
	});

	it('built in Node-API mode, without downloading Node headers', () => {
		const cache = fs.readFileSync(
			path.join('build', `${process.platform}-${process.arch}`, 'CMakeCache.txt'),
			'utf8'
		);
		const include = /^CMAKE_JS_INC:[A-Z]+=(.*)$/m.exec(cache)?.[1] ?? '';
		expect(include).toContain('node-api-headers');
		expect(include).not.toContain('.cmake-js');
	});
});
