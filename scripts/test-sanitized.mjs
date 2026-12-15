import { spawnSync } from 'node:child_process';
import path from 'node:path';

const usage =
	'usage: test-sanitized.mjs <address|thread|undefined> [jest arguments]\n'
	+ 'Builds the addon with the sanitizer (staging it into prebuilds/), runs the native and stress tests (or the given\n'
	+ 'Jest arguments) with the sanitizer runtime loaded into Node, then restores the release build.';

// The runtime library each sanitizer needs loaded before Node starts (Node itself isn't instrumented), and its
// options. UBSan's runtime is linked into the instrumented libraries themselves.
const SANITIZERS = {
	address: {
		library:
			process.platform === 'darwin'
				? 'libclang_rt.asan_osx_dynamic.dylib'
				: 'libasan.so',
		// Node doesn't free everything at exit
		env: { ASAN_OPTIONS: 'detect_leaks=0:abort_on_error=1' },
	},
	thread: {
		library:
			process.platform === 'darwin'
				? 'libclang_rt.tsan_osx_dynamic.dylib'
				: 'libtsan.so',
		env: {
			TSAN_OPTIONS: `suppressions=${path.resolve('test/tsan.supp')}:halt_on_error=1:report_signal_unsafe=0`,
		},
	},
	undefined: {
		library: null,
		env: { UBSAN_OPTIONS: 'print_stacktrace=1:halt_on_error=1' },
	},
};

const [sanitizer, ...jestArgs] = process.argv.slice(2);
if (!Object.hasOwn(SANITIZERS, sanitizer)) {
	console.error(usage);
	process.exit(2);
}
const { library, env } = SANITIZERS[sanitizer];

// Runs a command with inherited output; returns its exit status (1 if it was killed by a signal).
function run(command, args, extraEnv = {}) {
	const result = spawnSync(command, args, {
		stdio: 'inherit',
		env: { ...process.env, ...extraEnv },
	});
	if (result.error) throw result.error;
	return result.status ?? 1;
}

// The path of the sanitizer runtime that the C compiler links against.
function runtimePath(name) {
	const result = spawnSync(process.env.CC || 'cc', [`-print-file-name=${name}`], {
		encoding: 'utf8',
	});
	const file = result.stdout?.trim();
	if (result.status !== 0 || !file || !path.isAbsolute(file)) {
		throw new Error(
			`can't find the sanitizer runtime ${name} (set CC to the compiler the build uses)`
		);
	}
	return file;
}

const buildScript = path.resolve('scripts/build-native.mjs');
let status = run(process.execPath, [buildScript, `--sanitize=${sanitizer}`]);
if (status === 0) {
	try {
		const preload = library ? runtimePath(library) : null;
		const preloadEnv = preload
			? {
					[process.platform === 'darwin'
						? 'DYLD_INSERT_LIBRARIES'
						: 'LD_PRELOAD']: preload,
				}
			: {};
		const args = jestArgs.length
			? jestArgs
			: [
					'--testPathIgnorePatterns',
					'/node_modules/',
					'--',
					'test/native',
					'test/stress',
				];
		// Jest's own entry point, not a shell wrapper, so that only Node runs with the runtime preloaded
		status = run(
			process.execPath,
			[path.resolve('node_modules/jest/bin/jest.js'), '--runInBand', ...args],
			{
				...env,
				...preloadEnv,
			}
		);
	} finally {
		console.log('test-sanitized: restoring the release build');
		const restored = run(process.execPath, [buildScript]);
		if (restored !== 0) status = restored;
	}
}
process.exit(status);
