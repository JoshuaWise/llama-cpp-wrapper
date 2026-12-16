import { execFileSync, spawnSync } from 'node:child_process';
import fs from 'node:fs';
import path from 'node:path';
import { listPatches, patchState } from './patches.mjs';

const root = path.resolve(import.meta.dirname, '..');
const llamaDir = path.join(root, 'deps', 'llama.cpp');
const patches = listPatches(path.join(root, 'patches'));

function fail(message) {
	console.error(message);
	process.exit(1);
}

function git(...args) {
	return execFileSync('git', ['-C', llamaDir, ...args], { encoding: 'utf8' }).trim();
}

function run(cmd, args, env = process.env) {
	console.log(`$ ${cmd} ${args.join(' ')}`);
	const result = spawnSync(cmd, args, { cwd: root, stdio: 'inherit', env });
	if (result.error) fail(`${cmd}: ${result.error.message}`);
	if (result.status !== 0)
		fail(`${cmd} ${args.join(' ')} failed (${result.signal ?? result.status})`);
}

// Moves deps/llama.cpp to a llama.cpp release tag, then rebuilds and runs the unit, integration, and parity tests.
// Usage: bump-llama-cpp.mjs <tag> (e.g. b13400)
const tag = process.argv[2];
if (!/^b\d+$/.test(tag ?? ''))
	fail('usage: bump-llama-cpp.mjs <tag>   (a llama.cpp release tag, e.g. b13400)');

// the build applies patches in place, so the checkout may hold some of them, but nothing else (e.g. work on a patch)
if (patchState(llamaDir, patches).applied < 0) {
	fail(
		'deps/llama.cpp has changes other than the patches (work in progress, or an older version of them); save '
			+ 'any work into patches/, then reset it with: '
			+ 'git -C deps/llama.cpp checkout -- . && git -C deps/llama.cpp clean -fd'
	);
}
git('checkout', '--', '.');
git('clean', '-fdq');
// shallowly only into a shallow checkout: --depth would make a full one shallow
const depth = git('rev-parse', '--is-shallow-repository') === 'true' ? ['--depth=1'] : [];
run('git', ['-C', llamaDir, 'fetch', ...depth, 'origin', 'tag', tag]);
// a commit made in the submodule (e.g. a patch fix not exported yet) stays reachable by this
console.log(`deps/llama.cpp was at ${git('rev-parse', 'HEAD')}`);
git('checkout', '-q', tag);

// the build applies every patch, so each one must either apply or be deleted first
const { upstream, broken } = patchState(llamaDir, patches);
const problems = [
	...(upstream.length
		? [`these patches are upstream now; delete them: ${upstream.join(', ')}`]
		: []),
	...(broken.length
		? [`these patches no longer apply; update them: ${broken.join(', ')}`]
		: []),
];
if (problems.length) {
	fail(
		`${tag}: ${problems.join('\n')}\n`
			+ `deps/llama.cpp is checked out at ${tag}; build it with \`npm run build:native -- --unpinned\` while you `
			+ 'work, then re-run'
	);
}

const pkgPath = path.join(root, 'package.json');
const pkg = JSON.parse(fs.readFileSync(pkgPath, 'utf8'));
pkg.llamaCppTag = tag;
fs.writeFileSync(pkgPath, `${JSON.stringify(pkg, null, 4)}\n`);

run(process.execPath, [path.join(root, 'scripts', 'third-party-licenses.mjs')]);
run(process.execPath, [path.join(root, 'scripts', 'build-native.mjs'), '--server']);
run(process.execPath, [path.join(root, 'scripts', 'fetch-test-models.mjs')]);
run('npm', ['test', '--', '--runInBand']);
console.log(
	`llama.cpp is now at ${tag}; review and commit deps/llama.cpp, package.json, and THIRD_PARTY_LICENSES`
);
