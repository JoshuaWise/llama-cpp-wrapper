import { execFileSync, spawnSync } from 'node:child_process';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';

const root = path.resolve(import.meta.dirname, '..');
const llamaDir = path.join(root, 'deps', 'llama.cpp');
const patchesDir = path.join(root, 'patches');
const platform = `${process.platform}-${process.arch}`;
const buildDir = path.join(root, 'build', platform);
const stageDir = path.join(root, 'prebuilds', platform);

const separator = process.argv.indexOf('--');
const flags = process.argv.slice(2, separator === -1 ? undefined : separator);
const extraCmakeArgs = separator === -1 ? [] : process.argv.slice(separator + 1);
const unknown = flags.filter(
	(f) => !/^--(cuda|debug|sanitize=(address|thread|undefined))$/.test(f)
);
if (unknown.length) {
	console.error(`unknown option(s): ${unknown.join(' ')}`);
	console.error(
		'usage: build-native.mjs [--cuda] [--debug] [--sanitize=address|thread|undefined] [-- -DOPTION=value ...]'
	);
	process.exit(2);
}
const cuda = flags.includes('--cuda');
const debug = flags.includes('--debug');
const sanitize = flags
	.find((f) => f.startsWith('--sanitize='))
	?.slice('--sanitize='.length);

function git(...args) {
	return execFileSync('git', ['-C', llamaDir, ...args], { encoding: 'utf8' }).trim();
}

function run(cmd, args, env = process.env) {
	const result = spawnSync(cmd, args, { cwd: root, stdio: 'inherit', env });
	if (result.status !== 0) {
		console.error(`${cmd} failed with exit code ${result.status}`);
		process.exit(1);
	}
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
			console.error(`patch ${name} does not apply to deps/llama.cpp`);
			process.exit(1);
		}
		git('apply', file);
		console.log(`applied ${name}`);
	}
}

// The llama.cpp release tag the submodule is pinned to (e.g. b13298). A shallow checkout has no history, so llama.cpp's
// own git-based build number would be wrong; it's passed explicitly instead.
function llamaBuild() {
	const tag = git('describe', '--tags', '--exact-match', '--match', 'b[0-9]*', 'HEAD');
	return { number: tag.slice(1), commit: git('rev-parse', '--short', 'HEAD') };
}

// Compiling llama.cpp needs roughly 1.5 GB of memory per job; more jobs than that get killed by the OOM killer.
function jobCount() {
	const byMemory = Math.max(1, Math.floor(os.totalmem() / (1.5 * 1024 ** 3)));
	return Math.min(os.availableParallelism(), byMemory);
}

function configureAndBuild() {
	const build = llamaBuild();
	const defines = {
		CMAKE_BUILD_TYPE: debug ? 'Debug' : 'Release',
		LLAMA_BUILD_NUMBER: build.number,
		LLAMA_BUILD_COMMIT: build.commit,
	};
	if (cuda) defines.GGML_CUDA = 'ON';
	if (sanitize) defines[`LLAMA_SANITIZE_${sanitize.toUpperCase()}`] = 'ON';
	if (process.platform === 'darwin') defines.CMAKE_OSX_DEPLOYMENT_TARGET = '13.3';

	const cmakeJs = path.join(root, 'node_modules', 'cmake-js', 'bin', 'cmake-js');
	const jobs = jobCount();
	const args = [cmakeJs, 'build', '--out', buildDir, '--parallel', String(jobs)];
	if (debug) args.push('--debug');
	for (const [key, value] of Object.entries(defines)) args.push(`--CD${key}=${value}`);
	for (const arg of extraCmakeArgs) {
		if (!arg.startsWith('-D')) {
			console.error(`extra CMake arguments must be -D definitions, got: ${arg}`);
			process.exit(2);
		}
		args.push(`--CD${arg.slice(2)}`);
	}
	// The Vulkan backend builds shaderc and its shader generator as nested CMake builds, which would otherwise each
	// use every core on top of the outer build's jobs.
	const nestedJobs = String(Math.max(1, Math.floor(jobs / 2)));
	run(process.execPath, args, {
		...process.env,
		CMAKE_BUILD_PARALLEL_LEVEL: nestedJobs,
	});
}

// The install name (macOS) or SONAME (Linux) of a shared library, which is the name its dependents load it by.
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
// library is staged under the name its dependents load it by, because npm doesn't pack symlinks.
function stage() {
	const binDir = path.join(buildDir, 'bin');
	const libExt = process.platform === 'darwin' ? '.dylib' : '.so';
	fs.rmSync(stageDir, { recursive: true, force: true });
	fs.mkdirSync(stageDir, { recursive: true });

	const staged = new Set();
	for (const name of fs.readdirSync(binDir).sort()) {
		const file = path.join(binDir, name);
		const isAddon = name === 'llama-cpp-wrapper.node';
		const isLib =
			name.startsWith('lib')
			&& (name.endsWith(libExt) || name.includes(`${libExt}.`));
		if (!isAddon && !isLib) continue;
		if (fs.lstatSync(file).isSymbolicLink()) continue;
		const target = isAddon ? name : (sonameOf(file) ?? name);
		if (staged.has(target)) continue;
		staged.add(target);
		const dest = path.join(stageDir, target);
		fs.copyFileSync(file, dest);
		if (process.platform === 'darwin') {
			execFileSync('codesign', ['--force', '--sign', '-', dest], {
				stdio: 'ignore',
			});
		}
	}
	if (!staged.has('llama-cpp-wrapper.node')) {
		console.error(`build produced no llama-cpp-wrapper.node in ${binDir}`);
		process.exit(1);
	}
	console.log(`staged ${staged.size} files into ${path.relative(root, stageDir)}/`);
}

// Builds the addon for the host platform and stages it into prebuilds/<platform>-<arch>/ (developers and CI only).
applyPatches();
configureAndBuild();
stage();
