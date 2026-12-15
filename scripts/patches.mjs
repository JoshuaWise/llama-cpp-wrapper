import { execFileSync } from 'node:child_process';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';

// The patches in a directory, in the order they apply.
export function listPatches(dir) {
	return fs.existsSync(dir)
		? fs
				.readdirSync(dir)
				.filter((f) => f.endsWith('.patch'))
				.sort()
				.map((name) => ({ name, file: path.resolve(dir, name) }))
		: [];
}

// How a series of patches relates to a llama.cpp checkout, worked out in a scratch index (the checkout's files and
// index are left alone). Trees are compared whole, because a later patch may change the context an earlier one would
// need to reverse cleanly.
//   upstream: names of patches whose changes the checkout's commit already has (they apply in reverse)
//   broken: names of patches that neither apply nor are upstream
//   applied: how many of the remaining patches the working tree has (as a prefix of them), or -1 if it has other
//     changes
//   pending: the remaining patches it doesn't have yet, in order
export function patchState(llamaDir, patches) {
	// the checkout's own index, found without the scratch index's GIT_INDEX_FILE (which --git-path would return)
	const realGit = (...args) =>
		execFileSync('git', ['-C', llamaDir, ...args], { encoding: 'utf8' }).trim();
	// an uninitialized submodule directory would otherwise resolve to the enclosing repository
	if (
		fs.realpathSync(realGit('rev-parse', '--show-toplevel'))
		!== fs.realpathSync(llamaDir)
	)
		throw new Error(
			`${llamaDir} isn't checked out; run: git submodule update --init`
		);
	const realIndex = realGit(
		'rev-parse',
		'--path-format=absolute',
		'--git-path',
		'index'
	);
	const indexDir = fs.mkdtempSync(path.join(os.tmpdir(), 'llama-cpp-wrapper-index-'));
	const env = { ...process.env, GIT_INDEX_FILE: path.join(indexDir, 'index') };
	const git = (...args) =>
		execFileSync('git', ['-C', llamaDir, ...args], {
			encoding: 'utf8',
			env,
			stdio: ['ignore', 'pipe', 'pipe'],
		}).trim();
	const succeeds = (...args) => {
		try {
			git(...args);
			return true;
		} catch (err) {
			// a failed command, not one that couldn't start or was killed
			if (typeof err?.status !== 'number') throw err;
			return false;
		}
	};
	try {
		git('read-tree', 'HEAD');
		// prefixes[k] is the tree with the first k remaining patches applied
		const prefixes = [git('write-tree')];
		const remaining = [];
		const upstream = [];
		const broken = [];
		for (const patch of patches) {
			if (succeeds('apply', '--cached', patch.file)) {
				remaining.push(patch);
				prefixes.push(git('write-tree'));
			} else if (
				succeeds('apply', '--cached', '--check', '--reverse', patch.file)
			) {
				upstream.push(patch.name);
			} else {
				broken.push(patch.name);
			}
		}
		// starting from the checkout's own index reuses its file stats, so only changed files are hashed. The copy keeps
		// the index's mtime, which git compares with files' to catch changes made within the same second.
		fs.copyFileSync(realIndex, env.GIT_INDEX_FILE);
		const { atime, mtime } = fs.statSync(realIndex);
		fs.utimesSync(env.GIT_INDEX_FILE, atime, mtime);
		git('add', '-A');
		const applied = prefixes.lastIndexOf(git('write-tree'));
		return {
			upstream,
			broken,
			applied,
			pending: applied < 0 ? [] : remaining.slice(applied),
		};
	} finally {
		fs.rmSync(indexDir, { recursive: true, force: true });
	}
}
