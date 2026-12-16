import { spawn, spawnSync } from 'node:child_process';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';

const root = path.resolve(import.meta.dirname, '..');

const usage =
	'usage: test-sanitized.mjs <address|thread|undefined> [jest arguments]\n'
	+ 'Builds the addon with the sanitizer (staging it into prebuilds/), runs the native and stress tests (or the given\n'
	+ 'Jest arguments) with the sanitizer runtime loaded into Node, then restores the default release build (with\n'
	+ 'llama-server if it was built; other build options are not restored).';

// On macOS the runtime removes itself from DYLD_INSERT_LIBRARIES at startup unless told not to, and the tests' child
// processes (and the ffmpeg that video input spawns) would then start without it.
const keepPreload = process.platform === 'darwin' ? ':strip_env=0' : '';

// The runtime library each sanitizer needs loaded before Node starts (Node itself isn't instrumented), and its
// options. UBSan's runtime is linked into the instrumented libraries themselves.
const SANITIZERS = {
	address: {
		library:
			process.platform === 'darwin'
				? 'libclang_rt.asan_osx_dynamic.dylib'
				: 'libasan.so',
		// Node doesn't free everything at exit. The quarantine of freed memory is kept small: model buffers are hundreds
		// of megabytes (with a software Vulkan driver, the GPU buffers too), and the default quarantine would hold the
		// previous engine's on top of the next one's.
		env: {
			ASAN_OPTIONS: `detect_leaks=0:abort_on_error=1:quarantine_size_mb=32:malloc_context_size=10${keepPreload}`,
		},
	},
	thread: {
		library:
			process.platform === 'darwin'
				? 'libclang_rt.tsan_osx_dynamic.dylib'
				: 'libtsan.so',
		env: {
			TSAN_OPTIONS: `suppressions=${path.join(root, 'test', 'tsan.supp')}:halt_on_error=1:report_signal_unsafe=0:ignore_noninstrumented_modules=1${keepPreload}`,
		},
	},
	undefined: {
		library: null,
		env: {
			UBSAN_OPTIONS: `suppressions=${path.join(root, 'test', 'ubsan.supp')}:print_stacktrace=1:halt_on_error=1`,
		},
	},
};

const [sanitizer, ...jestArgs] = process.argv.slice(2);
// a missing argument would otherwise name the `undefined` sanitizer
if (typeof sanitizer !== 'string' || !Object.hasOwn(SANITIZERS, sanitizer)) {
	console.error(usage);
	process.exit(2);
}
// Jest runs in a process group of its own, which can't read the terminal
if (jestArgs.some((arg) => /^--watch(All)?(=|$)/.test(arg))) {
	console.error('test-sanitized: watch mode is not supported');
	process.exit(2);
}
const { library, env } = SANITIZERS[sanitizer];

const RESTORE_HINT =
	'test-sanitized: the release build was not restored; run: npm run build:native';

// Signals a command's whole process group (a build's compilers too), if it's still running.
function signalGroup(child, signal) {
	try {
		process.kill(-child.pid, signal);
	} catch (err) {
		if (err?.code !== 'ESRCH') throw err;
	}
}

// The command running now, in a process group of its own, which a SIGINT, SIGTERM or SIGHUP is forwarded to.
let current = null;
let interrupted = null;
let interruptedAt = 0;
let restoring = false;
for (const signal of ['SIGINT', 'SIGTERM', 'SIGHUP']) {
	process.on(signal, () => {
		// The first signal stops the build or tests, which skips to the restore; a second one stops the restore too. A
		// repeat within a second is the same one twice: npm forwards the terminal's Ctrl-C to a script that also got it.
		if (interrupted && performance.now() - interruptedAt < 1000) return;
		if (interrupted) {
			if (current) signalGroup(current, 'SIGKILL');
			console.error(RESTORE_HINT);
			process.exit(128 + os.constants.signals[signal]);
		}
		interrupted = signal;
		interruptedAt = performance.now();
		// a hung-up terminal fails writes; the restore must go on regardless
		if (signal === 'SIGHUP')
			for (const stream of [process.stdout, process.stderr])
				stream.on('error', () => {});
		if (restoring)
			console.error(
				'test-sanitized: restoring the release build; signal again to stop it'
			);
		else if (current) signalGroup(current, signal);
	});
}

// Runs a command with inherited output; resolves to its exit status (1 if it was killed by a signal).
function run(command, args, extraEnv = {}) {
	return new Promise((resolve, reject) => {
		const child = spawn(command, args, {
			cwd: root,
			stdio: 'inherit',
			env: { ...process.env, ...extraEnv },
			detached: true,
		});
		current = child;
		child.on('error', (err) => {
			current = null;
			reject(err);
		});
		child.on('exit', (code, signal) => {
			current = null;
			if (signal)
				console.error(`test-sanitized: ${command} was killed by ${signal}`);
			resolve(code ?? 1);
		});
	});
}

// The path of the sanitizer runtime that the C compiler links against. Apple's clang keeps its runtimes in its
// resource directory, where -print-file-name doesn't look.
function runtimePath(name) {
	const compiler = process.env.CC || 'cc';
	const ask = (arg) =>
		spawnSync(compiler, [arg], { encoding: 'utf8' }).stdout?.trim() ?? '';
	const file =
		process.platform === 'darwin'
			? path.join(ask('-print-resource-dir'), 'lib', 'darwin', name)
			: ask(`-print-file-name=${name}`);
	if (!path.isAbsolute(file) || !fs.existsSync(file)) {
		throw new Error(
			`can't find the sanitizer runtime ${name} (set CC to the compiler the build uses)`
		);
	}
	return file;
}

// The libraries staged for this platform, addon included.
function stagedLibraries() {
	const dir = path.join(root, 'prebuilds', `${process.platform}-${process.arch}`);
	return fs
		.readdirSync(dir)
		.filter((name) => /\.(so(\.\d+)*|node)$/.test(name))
		.map((name) => path.join(dir, name));
}

const buildScript = path.join(root, 'scripts', 'build-native.mjs');
// the release build is restored the way it was: with llama-server for the parity tests, if it had it
const hadServer = fs.existsSync(
	path.join(root, 'build', `${process.platform}-${process.arch}`, 'bin', 'llama-server')
);
const runtime = library ? runtimePath(library) : null;

let status;
try {
	// One CPU backend instead of every CPU variant: inference runs on the GPU, and GCC crashes compiling some variants
	// with UBSan
	status = await run(process.execPath, [
		buildScript,
		`--sanitize=${sanitizer}`,
		'-DGGML_CPU_ALL_VARIANTS=OFF',
	]);
	if (status === 0 && !interrupted) {
		// GCC's runtimes symbolize with libbacktrace, which only sees the libraries loaded before its first use (Node's
		// own startup triggers that), so Jest's process loads the staged libraries up front. Its child processes get
		// the runtime alone: preloaded libraries would stand in for the ones a test loads from elsewhere.
		const preloadEnv = !runtime
			? {}
			: process.platform === 'darwin'
				? { DYLD_INSERT_LIBRARIES: runtime }
				: { LD_PRELOAD: [runtime, ...stagedLibraries()].join(':') };
		const childPreload =
			runtime && process.platform !== 'darwin'
				? [
						'--import',
						`data:text/javascript,process.env.LD_PRELOAD=${encodeURIComponent(JSON.stringify(runtime))}`,
					]
				: [];
		const args = jestArgs.length
			? jestArgs
			: [
					'--testPathIgnorePatterns',
					'/node_modules/',
					// compares with an uninstrumented llama-server, and a second model doesn't fit beside a sanitizer's
					// memory overhead on small machines
					'/test/native/parity',
					'--',
					'test/native',
					'test/stress',
				];
		// Jest's own entry point, not a shell wrapper, so that only Node runs with the runtime preloaded
		status = await run(
			process.execPath,
			[
				'--expose-gc',
				...childPreload,
				path.join(root, 'node_modules', 'jest', 'bin', 'jest.js'),
				'--runInBand',
				...args,
			],
			{ ...env, ...preloadEnv }
		);
	}
} finally {
	console.log('test-sanitized: restoring the release build');
	restoring = true;
	const restored = await run(process.execPath, [
		buildScript,
		...(hadServer ? ['--server'] : []),
	]).catch((err) => {
		console.error(`test-sanitized: ${err.message}`);
		return 1;
	});
	if (restored !== 0) {
		console.error(RESTORE_HINT);
		status = restored;
	}
}
process.exit(interrupted ? 128 + os.constants.signals[interrupted] : status);
