import { spawnSync } from 'node:child_process';
import fs from 'node:fs';
import path from 'node:path';

// Runs build-native.mjs with arguments it must reject. --dry-run comes first, so that even if the validation broke,
// nothing would be built or changed. Dry runs here pass --unpinned: they don't need the pin, and the nightly job runs
// them with llama.cpp at master.
function rejected(args: string[], env: NodeJS.ProcessEnv = process.env) {
	const result = spawnSync(
		process.execPath,
		['scripts/build-native.mjs', '--dry-run', '--unpinned', ...args],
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
		for (const arg of ['-DGGML_NATIVE=', '-D', '-D GGML_NATIVE=ON']) {
			const result = rejected([arg]);
			expect(result.status).not.toBe(0);
			expect(result.stderr).toContain(
				'extra CMake arguments must be -DOPTION=value'
			);
		}
		expect(rejected(['GGML_NATIVE=ON']).stderr).toContain('usage:');
	});

	it('takes pass-through definitions with or without a separator, values verbatim', () => {
		for (const args of [
			['-DCMAKE_C_FLAGS=-DX=a\\b'],
			['--', '-DCMAKE_C_FLAGS=-DX=a\\b'],
		]) {
			const result = spawnSync(
				process.execPath,
				['scripts/build-native.mjs', '--dry-run', '--unpinned', ...args],
				{
					encoding: 'utf8',
				}
			);
			expect(result.status).toBe(0);
			expect(result.stdout).toContain('"CMAKE_C_FLAGS":"-DX=a\\\\b"');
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
			[
				'scripts/build-native.mjs',
				'--dry-run',
				'--unpinned',
				'--',
				'-DGGML_NATIVE=ON',
			],
			{
				encoding: 'utf8',
			}
		);
		expect(result.status).toBe(0);
		expect(result.stdout).toMatch(/would build build\/[\w-]+-[0-9a-f]{8} /);
	});

	const linuxIt = process.platform === 'linux' ? it : it.skip;
	linuxIt("makes TSan builds instrument and use each library's own std::string", () => {
		for (const debug of [false, true]) {
			const config = debug ? 'DEBUG' : 'RELEASE';
			const result = spawnSync(
				process.execPath,
				[
					'scripts/build-native.mjs',
					'--dry-run',
					'--unpinned',
					'--sanitize=thread',
					...(debug ? ['--debug'] : []),
					// added to, not replaced
					`-DCMAKE_SHARED_LINKER_FLAGS_${config}=-Wl,--as-needed`,
				],
				{ encoding: 'utf8' }
			);
			expect(result.status).toBe(0);
			const defines = JSON.parse(result.stdout.slice(result.stdout.indexOf('{')));
			expect(defines[`CMAKE_CXX_FLAGS_${config}`]).toContain(
				'-D_GLIBCXX_ASSERTIONS'
			);
			expect(defines[`CMAKE_SHARED_LINKER_FLAGS_${config}`]).toBe(
				'-Wl,--as-needed -Wl,-Bsymbolic-functions'
			);
			expect(defines[`CMAKE_MODULE_LINKER_FLAGS_${config}`]).toBe(
				'-Wl,-Bsymbolic-functions'
			);
		}
	});

	it('built in Node-API mode, without downloading Node headers', () => {
		// the build directory the staged prebuild came from: the one with the newest addon
		const platform = `${process.platform}-${process.arch}`;
		const builds = fs
			.readdirSync('build')
			.filter(
				(d) =>
					d.startsWith(platform)
					&& fs.existsSync(
						path.join('build', d, 'bin', 'llama-cpp-wrapper.node')
					)
			)
			.map((d) => path.join('build', d));
		if (!builds.length)
			throw new Error(`no build of ${platform}; run npm run build:native first`);
		const newest = (d: string) =>
			fs.statSync(path.join(d, 'bin', 'llama-cpp-wrapper.node')).mtimeMs;
		const latest = builds.sort((a, b) => newest(b) - newest(a))[0];
		const cache = fs.readFileSync(path.join(latest, 'CMakeCache.txt'), 'utf8');
		const include = /^CMAKE_JS_INC:[A-Z]+=(.*)$/m.exec(cache)?.[1] ?? '';
		expect(include).toContain('node-api-headers');
		expect(include).not.toContain('.cmake-js');
	});
});
