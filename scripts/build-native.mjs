import { execFileSync, spawnSync } from 'node:child_process';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';

const root = path.resolve(import.meta.dirname, '..');
const llamaDir = path.join(root, 'deps', 'llama.cpp');
const patchesDir = path.join(root, 'patches');
const platform = `${process.platform}-${process.arch}`;
const stageDir = path.join(root, 'prebuilds', platform);

const USAGE =
	'usage: build-native.mjs [--cuda] [--debug] [--sanitize=address|thread|undefined] [-- -DOPTION=value ...]';
const SANITIZERS = ['address', 'thread', 'undefined'];

// CMake options this script or CMakeLists.txt controls; passing them through would be silently overridden.
const RESERVED_OPTIONS = new Set([
	'CMAKE_BUILD_TYPE',
	'LLAMA_BUILD_NUMBER',
	'LLAMA_BUILD_COMMIT',
	'GGML_CUDA',
	...SANITIZERS.map((s) => `LLAMA_SANITIZE_${s.toUpperCase()}`),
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

function fail(message) {
	console.error(message);
	process.exit(1);
}

function parseArgs(argv) {
	const separator = argv.indexOf('--');
	const flags = argv.slice(0, separator === -1 ? undefined : separator);
	const unknown = flags.filter(
		(f) => !/^--(cuda|debug|sanitize=(address|thread|undefined))$/.test(f)
	);
	if (unknown.length) fail(`unknown option(s): ${unknown.join(' ')}\n${USAGE}`);
	const defines = {};
	for (const arg of separator === -1 ? [] : argv.slice(separator + 1)) {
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

// Applies each patch in patches/ to the submodule unless it's already applied. Patches apply in filename order.
function applyPatches() {
	const patches = fs.existsSync(patchesDir)
		? fs
				.readdirSync(patchesDir)
				.filter((f) => f.endsWith('.patch'))
				.sort()
		: [];
	for (const name of patches) {
		const file = path.join(patchesDir, name);
		const check = (...args) =>
			spawnSync('git', ['-C', llamaDir, 'apply', '--check', ...args, file], {
				stdio: 'ignore',
			}).status === 0;
		if (check('--reverse')) continue;
		if (!check()) {
			fail(
				`patch ${name} doesn't apply to deps/llama.cpp; if the submodule has changes from an older version of `
					+ 'the patches, reset it with: git -C deps/llama.cpp checkout -- . && git -C deps/llama.cpp clean -fd'
			);
		}
		git('apply', file);
		console.log(`applied ${name}`);
	}
}

// The llama.cpp release the submodule must be at: package.json's llamaCppTag, checked against the submodule's HEAD.
// A shallow checkout has no history, so llama.cpp's own git-based build number would be wrong; it's passed explicitly.
function llamaBuild() {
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
	const byMemory = Math.max(1, Math.floor(os.totalmem() / (1.5 * 1024 ** 3)));
	return Math.min(os.availableParallelism(), byMemory);
}

// Configures (always, so every option takes effect) and builds into a directory specific to the configuration.
function configureAndBuild(options, buildDir) {
	const build = llamaBuild();
	const defines = {
		CMAKE_BUILD_TYPE: options.debug ? 'Debug' : 'Release',
		LLAMA_BUILD_NUMBER: build.number,
		LLAMA_BUILD_COMMIT: build.commit,
		GGML_CUDA: options.cuda ? 'ON' : 'OFF',
		...Object.fromEntries(
			SANITIZERS.map((s) => [
				`LLAMA_SANITIZE_${s.toUpperCase()}`,
				options.sanitize === s ? 'ON' : 'OFF',
			])
		),
		...options.defines,
	};
	if (process.platform === 'darwin') defines.CMAKE_OSX_DEPLOYMENT_TARGET ??= '13.3';

	// the build directory's bin/ is recreated, so that only this build's outputs get staged
	fs.rmSync(path.join(buildDir, 'bin'), { recursive: true, force: true });

	const cmakeJs = path.join(root, 'node_modules', 'cmake-js', 'bin', 'cmake-js');
	const jobs = jobCount();
	const common = ['--out', buildDir];
	if (options.debug) common.push('--debug');
	const configureArgs = [cmakeJs, 'configure', ...common];
	for (const [key, value] of Object.entries(defines))
		configureArgs.push(`--CD${key}=${value}`);
	// The Vulkan backend builds shaderc and its shader generator as nested CMake builds, which would otherwise each
	// use every core on top of the outer build's jobs.
	const env = {
		...process.env,
		CMAKE_BUILD_PARALLEL_LEVEL: String(Math.max(1, Math.floor(jobs / 2))),
	};
	run(process.execPath, configureArgs, env);
	run(process.execPath, [cmakeJs, 'build', ...common, '--parallel', String(jobs)], env);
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

// Copies the addon and every shared library beside it into prebuilds/<platform>/. Symlinks are resolved, and each
// library is staged under the name its dependents load it by, because npm doesn't pack symlinks. The directory is
// assembled next to its final location and renamed into place, so it's never left half-populated.
function stage(buildDir) {
	const binDir = path.join(buildDir, 'bin');
	const tmpDir = `${stageDir}.tmp-${process.pid}`;
	fs.rmSync(tmpDir, { recursive: true, force: true });
	fs.mkdirSync(tmpDir, { recursive: true });

	const staged = new Map();
	for (const name of fs.readdirSync(binDir).sort()) {
		const file = path.join(binDir, name);
		const isAddon = name === 'llama-cpp-wrapper.node';
		const isLib = name.startsWith('lib') && /\.(so(\.\d+)*|dylib)$/.test(name);
		if ((!isAddon && !isLib) || fs.lstatSync(file).isSymbolicLink()) continue;
		const target = isAddon ? name : (sonameOf(file) ?? name);
		if (staged.has(target))
			fail(`both ${staged.get(target)} and ${name} would be staged as ${target}`);
		staged.set(target, name);
		const dest = path.join(tmpDir, target);
		fs.copyFileSync(file, dest);
		if (process.platform === 'darwin') {
			execFileSync('codesign', ['--force', '--sign', '-', dest], {
				stdio: 'ignore',
			});
		}
	}
	if (!staged.has('llama-cpp-wrapper.node'))
		fail(`the build produced no llama-cpp-wrapper.node in ${binDir}`);
	fs.rmSync(stageDir, { recursive: true, force: true });
	fs.renameSync(tmpDir, stageDir);
	console.log(`staged ${staged.size} files into ${path.relative(root, stageDir)}/`);
}

// Builds the addon for the host platform and stages it into prebuilds/<platform>-<arch>/ (developers and CI only).
const options = parseArgs(process.argv.slice(2));
const variant = [
	options.cuda && 'cuda',
	options.debug && 'debug',
	options.sanitize,
].filter(Boolean);
const buildDir = path.join(root, 'build', [platform, ...variant].join('-'));
// a failed build must not leave an older prebuild in place for the tests to pick up
fs.rmSync(stageDir, { recursive: true, force: true });
applyPatches();
configureAndBuild(options, buildDir);
stage(buildDir);
