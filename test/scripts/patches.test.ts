import { execFileSync } from 'node:child_process';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';

// What patchState() reports, minus the patch files' paths.
interface PatchState {
	readonly upstream: string[];
	readonly broken: string[];
	readonly applied: number;
	readonly pending: string[];
}

describe('patches.mjs', () => {
	let repo: string;
	let patchesDir: string;
	const git = (...args: string[]) =>
		execFileSync('git', ['-C', repo, ...args], { encoding: 'utf8' });
	const write = (name: string, lines: string[]) =>
		fs.writeFileSync(path.join(repo, name), `${lines.join('\n')}\n`);
	// writes a patch changing the given file from its committed content to `lines`
	const patch = (name: string, file: string, lines: string[]) => {
		write(file, lines);
		fs.writeFileSync(path.join(patchesDir, name), git('diff'));
		git('checkout', '--', '.');
	};
	const state = (): PatchState =>
		JSON.parse(
			execFileSync(
				process.execPath,
				[
					'--input-type=module',
					'-e',
					`import { listPatches, patchState } from ${JSON.stringify(path.resolve('scripts/patches.mjs'))};
					const state = patchState(process.argv[1], listPatches(process.argv[2]));
					console.log(JSON.stringify({ ...state, pending: state.pending.map((p) => p.name) }));`,
					repo,
					patchesDir,
				],
				{ encoding: 'utf8' }
			)
		);

	beforeEach(() => {
		const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'llama-cpp-wrapper-patches-'));
		repo = path.join(dir, 'repo');
		patchesDir = path.join(dir, 'patches');
		fs.mkdirSync(repo);
		fs.mkdirSync(patchesDir);
		git('init', '-q');
		git('config', 'user.email', 'test@example.com');
		git('config', 'user.name', 'test');
		write('a.txt', ['one', 'two', 'three', 'four', 'five', 'six', 'seven', 'eight']);
		write('b.txt', ['alpha']);
		git('add', '-A');
		git('commit', '-qm', 'base');
		patch('0001-first.patch', 'a.txt', [
			'ONE',
			'two',
			'three',
			'four',
			'five',
			'six',
			'seven',
			'eight',
		]);
		// changes the line next to 0001's, so it only applies on top of it
		write('a.txt', ['ONE', 'two', 'three', 'four', 'five', 'six', 'seven', 'eight']);
		git('commit', '-qam', 'scratch');
		patch('0002-second.patch', 'a.txt', [
			'ONE',
			'TWO',
			'three',
			'four',
			'five',
			'six',
			'seven',
			'eight',
		]);
		git('reset', '-q', '--hard', 'HEAD~1');
	});

	afterEach(() => fs.rmSync(path.dirname(repo), { recursive: true, force: true }));

	it('finds every patch pending on a pristine checkout', () => {
		expect(state()).toEqual({
			upstream: [],
			broken: [],
			applied: 0,
			pending: ['0001-first.patch', '0002-second.patch'],
		});
	});

	it('finds the patches a checkout already has, without touching it', () => {
		git('apply', path.join(patchesDir, '0001-first.patch'));
		const before = git('status', '--porcelain');
		expect(state()).toMatchObject({ applied: 1, pending: ['0002-second.patch'] });
		git('apply', path.join(patchesDir, '0002-second.patch'));
		expect(state()).toMatchObject({ applied: 2, pending: [] });
		expect(git('status', '--porcelain')).toBe(before);
	});

	it('reports changes other than the patches', () => {
		git('apply', path.join(patchesDir, '0001-first.patch'));
		write('b.txt', ['work in progress']);
		expect(state()).toMatchObject({ applied: -1, pending: [] });
	});

	it('reports a patch the commit already has as upstream, and the rest as pending', () => {
		git('apply', path.join(patchesDir, '0001-first.patch'));
		git('commit', '-qam', 'upstream merged 0001');
		expect(state()).toEqual({
			upstream: ['0001-first.patch'],
			broken: [],
			applied: 0,
			pending: ['0002-second.patch'],
		});
	});

	it("reports a patch that doesn't apply as broken", () => {
		write('a.txt', ['uno', 'two', 'three', 'four', 'five', 'six', 'seven', 'eight']);
		git('commit', '-qam', 'upstream changed the first line');
		expect(state()).toMatchObject({
			upstream: [],
			broken: ['0001-first.patch', '0002-second.patch'],
			applied: 0,
		});
	});

	it('reports an upstreamed patch and the ones a checkout has, together', () => {
		git('apply', path.join(patchesDir, '0001-first.patch'));
		git('commit', '-qam', 'upstream merged 0001');
		git('apply', path.join(patchesDir, '0002-second.patch'));
		expect(state()).toEqual({
			upstream: ['0001-first.patch'],
			broken: [],
			applied: 1,
			pending: [],
		});
	});

	it('counts untracked files as other changes', () => {
		write('scratch.txt', ['notes']);
		expect(state()).toMatchObject({ applied: -1 });
	});

	it('handles a patch that adds a file', () => {
		write('c.txt', ['new']);
		git('add', '-N', 'c.txt');
		fs.writeFileSync(path.join(patchesDir, '0003-new-file.patch'), git('diff'));
		git('rm', '-q', '--cached', 'c.txt');
		expect(state()).toMatchObject({ applied: -1 });
		fs.rmSync(path.join(repo, 'c.txt'));
		expect(state()).toMatchObject({ applied: 0 });
		git('apply', path.join(patchesDir, '0001-first.patch'));
		git('apply', path.join(patchesDir, '0002-second.patch'));
		git('apply', path.join(patchesDir, '0003-new-file.patch'));
		expect(state()).toMatchObject({ applied: 3, pending: [] });
	});

	it("starts from the checkout's own index", () => {
		// a change the checkout's index is told to ignore stays hidden only if that index is used
		git('update-index', '--assume-unchanged', 'b.txt');
		write('b.txt', ['changed']);
		expect(state()).toMatchObject({ applied: 0 });
	});

	it("refuses a directory that isn't a checkout", () => {
		const nested = path.join(repo, 'nested');
		fs.mkdirSync(nested);
		const saved = repo;
		repo = nested;
		try {
			expect(() => state()).toThrow(/isn't checked out/);
		} finally {
			repo = saved;
		}
	});
});
