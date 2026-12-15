import { execFileSync, spawnSync } from 'node:child_process';
import crypto from 'node:crypto';
import cmakeJs from 'cmake-js';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';

const root = path.resolve(import.meta.dirname, '..');
const llamaDir = path.join(root, 'deps', 'llama.cpp');
const patchesDir = path.join(root, 'patches');
const platform = `${process.platform}-${process.arch}`;
const stageDir = path.join(root, 'prebuilds', platform);

const USAGE =
	'usage: build-native.mjs [--cuda] [--debug] [--sanitize=address|thread|undefined] [--server] [--unpinned]\n'
	+ '                        [--dry-run] [-DOPTION=value ...]';
const SANITIZERS = ['address', 'thread', 'undefined'];

// CMake options this script or CMakeLists.txt controls; passing them through would be silently overridden.
const RESERVED_OPTIONS = new Set([
	'CMAKE_BUILD_TYPE',
	'LLAMA_BUILD_NUMBER',
	'LLAMA_BUILD_COMMIT',
	'GGML_CUDA',
	...SANITIZERS.flatMap((s) => [
		`LLAMA_SANITIZE_${s.toUpperCase()}`,
		`GGML_SANITIZE_${s.toUpperCase()}`,
	]),
	'CMAKE_INSTALL_RPATH',
	'CMAKE_BUILD_WITH_INSTALL_RPATH',
	'CMAKE_INSTALL_NAME_DIR',
	'CMAKE_LIBRARY_OUTPUT_DIRECTORY',
	'CMAKE_RUNTIME_OUTPUT_DIRECTORY',
	'CMAKE_OSX_ARCHITECTURES',
	// cmake-js sets these itself, after any pass-through definition
	'CMAKE_CXX_FLAGS',
	'CMAKE_SHARED_LINKER_FLAGS',
	'CMAKE_CXX_STANDARD',
	'CMAKE_CXX_STANDARD_REQUIRED',
	'CMAKE_POSITION_INDEPENDENT_CODE',
	'BUILD_SHARED_LIBS',
	'GGML_BACKEND_DL',
	'LLAMA_BUILD_COMMON',
	'LLAMA_BUILD_TOOLS',
	'LLAMA_BUILD_SERVER',
	'LLAMA_BUILD_TESTS',
	'LLAMA_BUILD_EXAMPLES',
	'LLAMA_BUILD_APP',
	'LLAMA_BUILD_UI',
	'LLAMA_USE_PREBUILT_UI',
	'LLAMA_CONNECT',
	'LLAMA_OPENSSL',
	'LLAMA_TOOLS_INSTALL',
]);

// The llama.cpp options of the published builds. Passed on every configure, so that a value from an earlier
// configure (or from npm configuration) can't linger in a build directory's cache; pass-through -D options override them.
const PUBLISHED_DEFAULTS = {
	GGML_NATIVE: 'OFF',
	GGML_OPENMP: 'OFF',
	MTMD_VIDEO: 'ON',
	...(process.platform === 'darwin' || process.platform === 'linux'
		? { GGML_CPU_ALL_VARIANTS: 'ON' }
		: {}),
	...(process.platform === 'darwin'
		? { GGML_METAL: 'ON', GGML_METAL_EMBED_LIBRARY: 'ON', GGML_BLAS: 'OFF' }
		: { GGML_VULKAN: 'ON' }),
};

// Definitions cmake-js adds itself; each may appear once.
const CMAKE_JS_DEFINES = new Set([
	'CMAKE_JS_INC',
	'CMAKE_JS_LIB',
	'CMAKE_JS_SRC',
	'CMAKE_JS_VERSION',
	'CMAKE_LIBRARY_OUTPUT_DIRECTORY',
	'CMAKE_MSVC_RUNTIME_LIBRARY',
	'CMAKE_CXX_FLAGS',
	'CMAKE_SHARED_LINKER_FLAGS',
	'CMAKE_OSX_ARCHITECTURES',
	'NODE_ARCH',
	'NODE_RUNTIME',
	'NODE_RUNTIMEVERSION',
]);

for (const key of CMAKE_JS_DEFINES) RESERVED_OPTIONS.add(key);

function fail(message) {
	console.error(message);
	process.exit(1);
}

function parseArgs(argv) {
	// -D options may follow a `--` or not (`npm run build:native -- -DX=1` passes them without one)
	const rest = argv.filter((a) => a !== '--');
	const flags = rest.filter((a) => !a.startsWith('-D'));
	if (flags.filter((f) => f.startsWith('--sanitize=')).length > 1)
		fail('only one --sanitize option can be given');
	const unknown = flags.filter(
		(f) =>
			!/^--(cuda|debug|server|unpinned|dry-run|sanitize=(address|thread|undefined))$/.test(
				f
			)
	);
	if (unknown.length) fail(`unknown option(s): ${unknown.join(' ')}\n${USAGE}`);
	const defines = {};
	for (const arg of rest.filter((a) => a.startsWith('-D'))) {
		const match = /^-D([A-Za-z_][A-Za-z0-9_]*)(?::[A-Z]+)?=(.+)$/.exec(arg);
		if (!match)
			fail(
				`extra CMake arguments must be -DOPTION=value with a non-empty value, got: ${arg}`
			);
		if (RESERVED_OPTIONS.has(match[1]))
			fail(`${match[1]} is set by the build itself and can't be overridden`);
		defines[match[1]] = match[2];
	}
	return {
		cuda: flags.includes('--cuda'),
		server: flags.includes('--server'),
		unpinned: flags.includes('--unpinned'),
		dryRun: flags.includes('--dry-run'),
		debug: flags.includes('--debug'),
		sanitize: flags
			.find((f) => f.startsWith('--sanitize='))
			?.slice('--sanitize='.length),
		defines,
	};
}

function git(...args) {
	return execFileSync('git', ['-C', llamaDir, ...args], { encoding: 'utf8' }).trim();
}

function run(cmd, args, env = process.env) {
	const result = spawnSync(cmd, args, { cwd: root, stdio: 'inherit', env });
	if (result.error) fail(`${cmd} could not be started: ${result.error.message}`);
	if (result.signal) fail(`${cmd} was killed by ${result.signal} (out of memory?)`);
	if (result.status !== 0) fail(`${cmd} failed with exit code ${result.status}`);
}

// Applies the patches in patches/ to the submodule (in filename order) that aren't applied yet. What's applied is found
// by comparing whole trees with the tree after each prefix of the series, because a later patch may change the context
// an earlier one would need to reverse cleanly.
function applyPatches() {
	const patches = fs.existsSync(patchesDir)
		? fs
				.readdirSync(patchesDir)
				.filter((f) => f.endsWith('.patch'))
				.sort()
				.map((name) => ({ name, file: path.join(patchesDir, name) }))
		: [];
	// trees are built in a scratch index, leaving the submodule's own index alone
	const indexDir = fs.mkdtempSync(path.join(os.tmpdir(), 'llama-cpp-wrapper-index-'));
	const env = { ...process.env, GIT_INDEX_FILE: path.join(indexDir, 'index') };
	const scratch = (...args) =>
		execFileSync('git', ['-C', llamaDir, ...args], {
			encoding: 'utf8',
			env,
			stdio: ['ignore', 'pipe', 'pipe'],
		}).trim();
	// prefixes[k] is the tree with the first k patches applied
	const prefixes = [];
	let current;
	let broken = null;
	try {
		scratch('read-tree', 'HEAD');
		prefixes.push(scratch('write-tree'));
		for (const { name, file } of patches) {
			try {
				scratch('apply', '--cached', file);
			} catch (err) {
				if (err?.status === undefined) throw err;
				broken = name;
				break;
			}
			prefixes.push(scratch('write-tree'));
		}
		if (!broken) {
			// starting from the submodule's own index reuses its file stats, so only changed files are hashed
			fs.copyFileSync(
				git('rev-parse', '--path-format=absolute', '--git-path', 'index'),
				env.GIT_INDEX_FILE
			);
			scratch('add', '-A');
			current = scratch('write-tree');
		}
	} finally {
		fs.rmSync(indexDir, { recursive: true, force: true });
	}
	if (broken)
		fail(`patch ${broken} doesn't apply to deps/llama.cpp's commit; update it`);
	const applied = prefixes.lastIndexOf(current);
	if (applied < 0) {
		fail(
			'deps/llama.cpp has changes other than the patches (e.g. from an older version of them); reset it with: '
				+ 'git -C deps/llama.cpp checkout -- . && git -C deps/llama.cpp clean -fd'
		);
	}
	for (const { name, file } of patches.slice(applied)) {
		git('apply', file);
		console.log(`applied ${name}`);
	}
}

// The llama.cpp release the submodule must be at: package.json's llamaCppTag, checked against the submodule's HEAD
// (unless --unpinned).
// A shallow checkout has no history, so llama.cpp's own git-based build number would be wrong; it's passed explicitly.
function llamaBuild(unpinned) {
	if (unpinned) {
		// any commit (e.g. upstream master): there's no release number to report
		return { number: '0', commit: git('rev-parse', '--short=7', 'HEAD') };
	}
	const tag = JSON.parse(
		fs.readFileSync(path.join(root, 'package.json'), 'utf8')
	).llamaCppTag;
	if (!/^b\d+$/.test(tag ?? ''))
		fail('package.json must name the pinned llama.cpp release as "llamaCppTag"');
	if (!fs.existsSync(path.join(llamaDir, '.git'))) {
		fail('deps/llama.cpp is missing; run: git submodule update --init');
	}
	const tagCommit = () =>
		spawnSync(
			'git',
			[
				'-C',
				llamaDir,
				'rev-parse',
				'--verify',
				'--quiet',
				`refs/tags/${tag}^{commit}`,
			],
			{
				encoding: 'utf8',
			}
		).stdout.trim();
	if (!tagCommit()) {
		// a shallow submodule checkout fetches the pinned commit without its tag
		run('git', ['-C', llamaDir, 'fetch', '--depth=1', 'origin', 'tag', tag]);
	}
	const head = git('rev-parse', 'HEAD');
	if (tagCommit() !== head) {
		fail(
			`deps/llama.cpp is at ${head}, but package.json pins ${tag}; run: git submodule update`
		);
	}
	return { number: tag.slice(1), commit: head.slice(0, 7) };
}

// Compiling llama.cpp needs roughly 1.5 GB of memory per job; more jobs than that get killed by the OOM killer.
function jobCount() {
	const memory = Math.min(os.totalmem(), process.constrainedMemory() || Infinity);
	const byMemory = Math.max(1, Math.floor(memory / (1.5 * 1024 ** 3)));
	return Math.min(os.availableParallelism(), byMemory);
}

// The CMake definitions of a build. Pass-through options come last.
function cmakeDefines(options, build) {
	const defines = {
		CMAKE_BUILD_TYPE: options.debug ? 'Debug' : 'Release',
		LLAMA_BUILD_NUMBER: build.number,
		LLAMA_BUILD_COMMIT: build.commit,
		GGML_CUDA: options.cuda ? 'ON' : 'OFF',
		...Object.fromEntries(
			SANITIZERS.flatMap((s) => {
				const on = options.sanitize === s ? 'ON' : 'OFF';
				return [
					[`LLAMA_SANITIZE_${s.toUpperCase()}`, on],
					[`GGML_SANITIZE_${s.toUpperCase()}`, on],
				];
			})
		),
		...PUBLISHED_DEFAULTS,
		...options.defines,
	};
	// line tables let GCC's sanitizer runtimes name frames (needed for suppressions); Debug builds have them already
	if (options.sanitize && !options.debug) {
		defines.CMAKE_C_FLAGS_RELEASE ??= '-O3 -DNDEBUG -g1';
		defines.CMAKE_CXX_FLAGS_RELEASE ??= '-O3 -DNDEBUG -g1';
	}
	if (process.platform === 'darwin') defines.CMAKE_OSX_DEPLOYMENT_TARGET ??= '13.3';
	return defines;
}

function cmakeJsArgs(command, buildDir, options, defines) {
	const args = [
		path.join(root, 'node_modules', 'cmake-js', 'bin', 'cmake-js'),
		command,
		'--out',
		buildDir,
	];
	if (options.debug) args.push('--debug');
	for (const [key, value] of Object.entries(defines)) args.push(`--CD${key}=${value}`);
	return args;
}

// cmake-js also adds CMake definitions from npm configuration (npm_cmake_* variables, cmake_* keys in .npmrc files),
// after this script's own. Fails if any of them would override a definition this script sets.
async function checkNoOverrides(buildDir, options, defines) {
	const buildSystem = new cmakeJs.BuildSystem({
		directory: root,
		out: buildDir,
		debug: options.debug,
		cMakeOptions: defines,
		silent: true,
	});
	const values = new Map();
	for (const arg of await buildSystem.getConfigureCommand()) {
		const match = /^-D([A-Za-z_][A-Za-z0-9_]*)(?::[A-Z]+)?=(.*)$/s.exec(arg);
		if (match) values.set(match[1], [...(values.get(match[1]) ?? []), match[2]]);
	}
	for (const [key, found] of values) {
		const overridden =
			key in defines
				? found.some((v) => v !== defines[key])
				: !CMAKE_JS_DEFINES.has(key) || found.length > 1;
		if (overridden) {
			fail(
				`npm configuration (an npm_cmake_* variable or a cmake_* key in an .npmrc) sets ${key}=${found[found.length - 1]}; `
					+ 'remove it, or pass the option as -D on the command line'
			);
		}
	}
}

// Configures (always, so every option takes effect) and builds into a directory specific to the configuration.
function configureAndBuild(buildDir, options, defines) {
	// the build directory's bin/ is recreated, so that only this build's outputs get staged
	fs.rmSync(path.join(buildDir, 'bin'), { recursive: true, force: true });
	const jobs = jobCount();
	// The Vulkan backend builds shaderc and its shader generator as nested CMake builds, which would otherwise each
	// use every core on top of the outer build's jobs.
	const env = {
		...process.env,
		CMAKE_BUILD_PARALLEL_LEVEL: String(Math.max(1, Math.floor(jobs / 2))),
	};
	run(process.execPath, cmakeJsArgs('configure', buildDir, options, defines), env);
	const build = [
		path.join(root, 'node_modules', 'cmake-js', 'bin', 'cmake-js'),
		'build',
		'--out',
		buildDir,
	];
	if (options.debug) build.push('--debug');
	run(process.execPath, [...build, '--parallel', String(jobs)], env);
}

// Builds llama-server from the same tree, for the parity tests. It runs after staging, so it's never staged.
function buildServer(buildDir, options) {
	const build = [
		path.join(root, 'node_modules', 'cmake-js', 'bin', 'cmake-js'),
		'build',
		'--out',
		buildDir,
	];
	if (options.debug) build.push('--debug');
	const jobs = jobCount();
	const env = {
		...process.env,
		CMAKE_BUILD_PARALLEL_LEVEL: String(Math.max(1, Math.floor(jobs / 2))),
	};
	run(
		process.execPath,
		[...build, '--parallel', String(jobs), '--target', 'llama-server'],
		env
	);
}

// The install name (macOS) or SONAME (Linux) of a shared library, which is the name its dependents load it by. Backend
// modules have none; they're found by file name.
function sonameOf(file) {
	if (process.platform === 'darwin') {
		const out = execFileSync('otool', ['-D', file], { encoding: 'utf8' })
			.trim()
			.split('\n');
		return out.length > 1 ? path.basename(out[1].trim()) : null;
	}
	const out = execFileSync('readelf', ['-d', file], { encoding: 'utf8' });
	return /\(SONAME\)\s+Library soname: \[([^\]]+)\]/.exec(out)?.[1] ?? null;
}

// Copies the addon and every shared library beside it into `dir`. Symlinks are resolved, and each library is staged
// under the name its dependents load it by, because npm doesn't pack symlinks.
function stageInto(binDir, dir) {
	const staged = new Map();
	for (const name of fs.readdirSync(binDir).sort()) {
		const file = path.join(binDir, name);
		const isAddon = name === 'llama-cpp-wrapper.node';
		const isLib = name.startsWith('lib') && /\.(so(\.\d+)*|dylib)$/.test(name);
		if ((!isAddon && !isLib) || fs.lstatSync(file).isSymbolicLink()) continue;
		const target = isAddon ? name : (sonameOf(file) ?? name);
		if (staged.has(target)) {
			throw new Error(
				`both ${staged.get(target)} and ${name} would be staged as ${target}`
			);
		}
		staged.set(target, name);
		const dest = path.join(dir, target);
		fs.copyFileSync(file, dest);
		fs.chmodSync(dest, 0o755);
		if (process.platform === 'darwin') {
			execFileSync('codesign', ['--force', '--sign', '-', dest], {
				stdio: 'ignore',
			});
		}
	}
	if (!staged.has('llama-cpp-wrapper.node')) {
		throw new Error(`the build produced no llama-cpp-wrapper.node in ${binDir}`);
	}
}

// Stages the build into prebuilds/<platform>/. The files are assembled outside prebuilds/ first, so that a failure
// can't leave a partial directory there to be tested or published.
function stage(buildDir) {
	const tmpDir = fs.mkdtempSync(
		path.join(os.tmpdir(), `llama-cpp-wrapper-${platform}-`)
	);
	let error = null;
	try {
		// mkdtemp creates the directory private to its owner; the prebuild must be readable by anyone
		fs.chmodSync(tmpDir, 0o755);
		stageInto(path.join(buildDir, 'bin'), tmpDir);
		fs.mkdirSync(path.dirname(stageDir), { recursive: true });
		fs.cpSync(tmpDir, stageDir, { recursive: true });
	} catch (err) {
		error = err;
		fs.rmSync(stageDir, { recursive: true, force: true });
	} finally {
		fs.rmSync(tmpDir, { recursive: true, force: true });
	}
	if (error) fail(`staging failed: ${error.message}`);
	console.log(
		`staged ${fs.readdirSync(stageDir).length} files into ${path.relative(root, stageDir)}/`
	);
}

// Builds the addon for the host platform and stages it into prebuilds/<platform>-<arch>/ (developers and CI only).
// cmake-js reads npm configuration (.npmrc) relative to the working directory: make it the same for every run.
process.chdir(root);
const options = parseArgs(process.argv.slice(2));
// every configuration gets its own build directory, because CMake keeps cached option values across configures
const definesKey = Object.keys(options.defines).length
	? crypto
			.createHash('sha256')
			.update(JSON.stringify(Object.entries(options.defines).sort()))
			.digest('hex')
			.slice(0, 8)
	: null;
const variant = [
	options.cuda && 'cuda',
	options.debug && 'debug',
	options.sanitize,
	definesKey,
].filter(Boolean);
const buildDir = path.join(root, 'build', [platform, ...variant].join('-'));
// everything is validated before anything is changed: a submodule at the wrong commit, npm configuration overriding
// the build's options
const build = llamaBuild(options.unpinned);
const defines = cmakeDefines(options, build);
await checkNoOverrides(buildDir, options, defines);
if (options.dryRun) {
	console.log(
		`would build ${path.relative(root, buildDir)} with ${JSON.stringify(defines)}`
	);
	process.exit(0);
}
// a failed build must not leave an older prebuild in place for the tests to pick up
fs.rmSync(stageDir, { recursive: true, force: true });
applyPatches();
configureAndBuild(buildDir, options, defines);
stage(buildDir);
if (options.server) buildServer(buildDir, options);
