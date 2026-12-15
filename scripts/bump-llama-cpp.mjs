import { execFileSync, spawnSync } from 'node:child_process';
import fs from 'node:fs';
import path from 'node:path';

const root = path.resolve(import.meta.dirname, '..');
const llamaDir = path.join(root, 'deps', 'llama.cpp');
const patchesDir = path.join(root, 'patches');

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
	if (result.status !== 0)
		fail(`${cmd} ${args.join(' ')} failed (${result.signal ?? result.status})`);
}

// How each patch relates to the new tree: still needed and applies, already upstream (applies in reverse to the
// unpatched tree), or broken (needs updating).
function patchStatus() {
	const status = { applies: [], upstream: [], broken: [] };
	const patches = fs
		.readdirSync(patchesDir)
		.filter((f) => f.endsWith('.patch'))
		.sort();
	for (const name of patches) {
		const file = path.join(patchesDir, name);
		const check = (...args) =>
			spawnSync('git', ['-C', llamaDir, 'apply', '--check', ...args, file], {
				stdio: 'ignore',
			}).status === 0;
		if (check()) {
			status.applies.push(name);
			// later patches may depend on this one
			git('apply', file);
		} else if (check('--reverse')) {
			status.upstream.push(name);
		} else {
			status.broken.push(name);
		}
	}
	git('checkout', '--', '.');
	git('clean', '-fdq');
	return status;
}

// Moves deps/llama.cpp to a llama.cpp release tag, then rebuilds and runs the unit, integration, and parity tests.
// Usage: bump-llama-cpp.mjs <tag> (e.g. b13400)
const tag = process.argv[2];
if (!/^b\d+$/.test(tag ?? ''))
	fail('usage: bump-llama-cpp.mjs <tag>   (a llama.cpp release tag, e.g. b13400)');

// start from the pristine pinned tree: the build applies patches in place
git('checkout', '--', '.');
git('clean', '-fdq');
run('git', ['-C', llamaDir, 'fetch', '--depth=1', 'origin', 'tag', tag]);
git('checkout', '-q', tag);

// the build applies every patch, so each one must either apply or be deleted first
const status = patchStatus();
const problems = [
	...(status.upstream.length
		? [`these patches are upstream now; delete them: ${status.upstream.join(', ')}`]
		: []),
	...(status.broken.length
		? [`these patches no longer apply; update them: ${status.broken.join(', ')}`]
		: []),
];
if (problems.length) fail(`${tag}: ${problems.join('\n')}\nthen re-run`);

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
