import { spawnSync } from 'node:child_process';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { llamaCppBuild } from '../../dist/index';

const platform = `${process.platform}-${process.arch}`;
const prebuildDir = path.resolve('prebuilds', platform);
const gpuBackend = process.platform === 'darwin' ? 'MTL' : 'Vulkan';

// Loads the addon at `file` in a fresh Node process and reports what it saw, so each run starts with no backends loaded.
function probe(file: string, env: NodeJS.ProcessEnv = process.env) {
	const script = `
		const m = { exports: {} };
		process.dlopen(m, ${JSON.stringify(file)});
		const backends = m.exports.ping();
		const libs = process.report.getReport().sharedObjects.filter((p) => /libggml|libllama|libmtmd/.test(p));
		console.log(JSON.stringify({ build: m.exports.llamaCppBuild, backends, libs }));
	`;
	const result = spawnSync(process.execPath, ['-e', script], { encoding: 'utf8', env });
	if (result.status !== 0)
		throw new Error(
			`probe failed (${result.signal ?? result.status}): ${result.stderr}`
		);
	const lines = result.stdout.trim().split('\n');
	const report: { build: string; backends: string[]; libs: string[] } = JSON.parse(
		lines[lines.length - 1]
	);
	return report;
}

// Runs a binary-inspection tool (readelf, otool), failing the test if it can't.
function inspect(tool: string, args: string[]): string {
	const result = spawnSync(tool, args, { encoding: 'utf8' });
	if (result.status !== 0)
		throw new Error(
			`${tool} ${args.join(' ')} failed: ${result.error ?? result.stderr}`
		);
	return result.stdout;
}

describe('native addon', () => {
	it('exports the llama.cpp build it was compiled from', () => {
		const git = (...args: string[]) =>
			spawnSync('git', ['-C', 'deps/llama.cpp', ...args], {
				encoding: 'utf8',
			}).stdout.trim();
		const head = git('rev-parse', 'HEAD');
		// the pinned tag at its commit, another release tag naming the commit, or b0 for any other commit
		const pinned: unknown = JSON.parse(
			fs.readFileSync('package.json', 'utf8')
		).llamaCppTag;
		const tag =
			typeof pinned === 'string'
			&& git('rev-parse', '-q', '--verify', `${pinned}^{commit}`) === head
				? pinned
				: git('describe', '--tags', '--exact-match', '--match', 'b[0-9]*', 'HEAD')
					|| 'b0';
		expect(head).not.toBe('');
		expect(llamaCppBuild).toBe(`${tag} (${head.slice(0, 7)})`);
	});

	it('loads the CPU and GPU backends from its own directory', () => {
		const report = probe(path.join(prebuildDir, 'llama-cpp-wrapper.node'));
		expect(report.build).toBe(llamaCppBuild);
		expect(report.backends).toEqual(expect.arrayContaining(['CPU', gpuBackend]));
	});

	it('keeps working when its directory is copied somewhere else', () => {
		const copy = fs.mkdtempSync(path.join(os.tmpdir(), 'llama-cpp-wrapper-copy-'));
		try {
			fs.cpSync(prebuildDir, copy, { recursive: true });
			const report = probe(path.join(copy, 'llama-cpp-wrapper.node'));
			expect(report.backends).toEqual(expect.arrayContaining(['CPU', gpuBackend]));
			expect(report.libs.length).toBeGreaterThan(0);
			for (const lib of report.libs)
				expect(fs.realpathSync(path.dirname(lib))).toBe(fs.realpathSync(copy));
		} finally {
			fs.rmSync(copy, { recursive: true, force: true });
		}
	});

	// DT_RPATH precedence over LD_LIBRARY_PATH is a Linux guarantee; on macOS, DYLD_LIBRARY_PATH always wins
	const linuxOnly = process.platform === 'linux' ? it : it.skip;

	linuxOnly('ignores other llama.cpp libraries on LD_LIBRARY_PATH', () => {
		// a directory of mismatched libraries under the names the addon loads; picking one up would kill the process
		const decoys = fs.mkdtempSync(
			path.join(os.tmpdir(), 'llama-cpp-wrapper-decoys-')
		);
		try {
			const base = fs
				.readdirSync(prebuildDir)
				.find((n) => n.startsWith('libggml-base.'));
			if (!base) throw new Error('no libggml-base in the prebuild');
			for (const name of fs.readdirSync(prebuildDir)) {
				if (/^lib(ggml|llama|mtmd)/.test(name) && name !== base) {
					fs.copyFileSync(
						path.join(prebuildDir, base),
						path.join(decoys, name)
					);
				}
			}
			const report = probe(path.join(prebuildDir, 'llama-cpp-wrapper.node'), {
				...process.env,
				LD_LIBRARY_PATH: decoys,
			});
			for (const lib of report.libs)
				expect(fs.realpathSync(path.dirname(lib))).toBe(
					fs.realpathSync(prebuildDir)
				);
		} finally {
			fs.rmSync(decoys, { recursive: true, force: true });
		}
	});

	it('stages each library under the name it is loaded by', () => {
		for (const name of fs
			.readdirSync(prebuildDir)
			.filter((n) => n.startsWith('lib'))) {
			const file = path.join(prebuildDir, name);
			const soname =
				process.platform === 'darwin'
					? inspect('otool', ['-D', file]).trim().split('\n')[1]
					: /Library soname: \[([^\]]+)\]/.exec(
							inspect('readelf', ['-d', file])
						)?.[1];
			// backend modules have no SONAME and are found by file name
			if (soname) expect(path.basename(soname)).toBe(name);
		}
	});

	it('finds its libraries only relative to itself', () => {
		for (const name of fs.readdirSync(prebuildDir)) {
			const file = path.join(prebuildDir, name);
			if (process.platform === 'darwin') {
				const rpaths = [
					...inspect('otool', ['-l', file]).matchAll(
						/cmd LC_RPATH\n.*\n\s*path (\S+)/g
					),
				];
				// a library linked with a sanitizer's runtime also gets the rpaths clang adds to find it: the executable's
				// directory and the toolchain's runtime directory
				const runtime = /@rpath\/(libclang_rt\.\w+_osx_dynamic\.dylib)/.exec(
					inspect('otool', ['-L', file])
				)?.[1];
				const isSanitizerRpath = (p: string) =>
					runtime !== undefined
					&& (p === '@executable_path' || fs.existsSync(path.join(p, runtime)));
				expect(
					rpaths.map((m) => m[1]).filter((p) => !isSanitizerRpath(p))
				).toEqual(['@loader_path']);
			} else {
				const dynamic = inspect('readelf', ['-d', file]);
				expect(
					/\((RPATH|RUNPATH)\)\s+Library \w+: \[([^\]]*)\]/g
						.exec(dynamic)
						?.slice(1)
				).toEqual(['RPATH', '$ORIGIN']);
			}
		}
	});

	it('loads its backends correctly while other threads load the addon', () => {
		// worker threads initializing the module while the main thread loads the backends; repeated, since the race
		// this guards against is intermittent
		const file = path.join(prebuildDir, 'llama-cpp-wrapper.node');
		const script = `
			const { Worker } = require('node:worker_threads');
			const load = ${JSON.stringify(`const m = { exports: {} }; process.dlopen(m, ${JSON.stringify(file)});`)};
			const workers = Array.from({ length: 4 }, () => new Worker(load, { eval: true }));
			const m = { exports: {} };
			process.dlopen(m, ${JSON.stringify(file)});
			const backends = m.exports.ping();
			Promise.all(workers.map((w) => new Promise((r) => w.on('exit', r)))).then(() => {
				const libs = process.report.getReport().sharedObjects.filter((p) => /libggml/.test(p));
				console.log(JSON.stringify({ backends, libs }));
			});
		`;
		for (let i = 0; i < 5; i++) {
			const result = spawnSync(process.execPath, ['-e', script], {
				encoding: 'utf8',
			});
			if (result.status !== 0) {
				throw new Error(
					`run ${i} failed (${result.signal ?? result.status}): ${result.stderr}`
				);
			}
			const lines = result.stdout.trim().split('\n');
			const report: { backends: string[]; libs: string[] } = JSON.parse(
				lines[lines.length - 1]
			);
			expect(report.backends).toEqual(expect.arrayContaining(['CPU', gpuBackend]));
			for (const lib of report.libs) {
				expect(fs.realpathSync(path.dirname(lib))).toBe(
					fs.realpathSync(prebuildDir)
				);
			}
		}
	});

	it('fails to load backends rather than searching the working directory', () => {
		// the addon and its core libraries without any backend, run from a directory full of backends
		const lonely = fs.mkdtempSync(
			path.join(os.tmpdir(), 'llama-cpp-wrapper-nobackends-')
		);
		try {
			for (const name of fs.readdirSync(prebuildDir)) {
				if (!name.startsWith('libggml-') || name.startsWith('libggml-base')) {
					fs.copyFileSync(
						path.join(prebuildDir, name),
						path.join(lonely, name)
					);
				}
			}
			const script = `
				const m = { exports: {} };
				process.dlopen(m, ${JSON.stringify(path.join(lonely, 'llama-cpp-wrapper.node'))});
				const errors = [];
				for (let i = 0; i < 2; i++) {
					try { m.exports.ping(); errors.push(null); } catch (err) { errors.push(err.message); }
				}
				const backends = process.report.getReport().sharedObjects.filter((p) => /libggml-(cpu|vulkan|metal)/.test(p));
				console.log(JSON.stringify({ errors, backends }));
			`;
			const result = spawnSync(process.execPath, ['-e', script], {
				encoding: 'utf8',
				cwd: prebuildDir,
			});
			const lines = result.stdout.trim().split('\n');
			const report: { errors: (string | null)[]; backends: string[] } = JSON.parse(
				lines[lines.length - 1]
			);
			expect(report.errors).toHaveLength(2);
			for (const error of report.errors)
				expect(error).toContain('no ggml backend could be loaded');
			expect(report.backends).toEqual([]);
		} finally {
			fs.rmSync(lonely, { recursive: true, force: true });
		}
	});

	it('is readable by every user', () => {
		expect(fs.statSync(prebuildDir).mode & 0o005).toBe(0o005);
		for (const name of fs.readdirSync(prebuildDir)) {
			expect(fs.statSync(path.join(prebuildDir, name)).mode & 0o004).toBe(0o004);
		}
	});

	it('loads through each entry point of the package', () => {
		// the package resolves itself through its exports map, as a dependent (or a bundler) would
		for (const entry of ['llama-cpp-wrapper', `llama-cpp-wrapper/${platform}`]) {
			const result = spawnSync(
				process.execPath,
				['-e', `console.log(require(${JSON.stringify(entry)}).llamaCppBuild)`],
				{ encoding: 'utf8' }
			);
			expect({ entry, output: result.stdout.trim() }).toEqual({
				entry,
				output: llamaCppBuild,
			});
		}
	});

	it('stages only the addon and shared libraries', () => {
		for (const name of fs.readdirSync(prebuildDir)) {
			// built by --server for the parity tests, but never part of a prebuild
			expect(name).not.toMatch(/^libllama-server/);
			expect(
				name === 'llama-cpp-wrapper.node'
					|| /^lib.*\.(so(\.\d+)*|dylib)$/.test(name)
			).toBe(true);
		}
	});
});
