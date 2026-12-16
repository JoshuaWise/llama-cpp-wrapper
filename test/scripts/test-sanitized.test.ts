import { spawn, spawnSync } from 'node:child_process';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';

// Waits for a file a child process writes, failing if it exits first.
async function waitForFile(file: string, exited: Promise<unknown>) {
	let done = false;
	void exited.then(() => (done = true));
	while (!fs.existsSync(file)) {
		if (done) throw new Error(`exited without writing ${file}`);
		await new Promise((r) => setTimeout(r, 50));
	}
}

describe('test-sanitized.mjs', () => {
	it('rejects a missing or unknown sanitizer, and watch mode, without building', () => {
		// a copy with no build script beside it, so that a regression fails fast instead of building
		const dir = fs.mkdtempSync(
			path.join(os.tmpdir(), 'llama-cpp-wrapper-sanitized-')
		);
		try {
			fs.mkdirSync(path.join(dir, 'scripts'));
			fs.copyFileSync(
				'scripts/test-sanitized.mjs',
				path.join(dir, 'scripts', 'test-sanitized.mjs')
			);
			for (const args of [
				[],
				['bogus'],
				['toString'],
				['thread', '--watchAll'],
				['thread', 'test/native', '--watch=true'],
			]) {
				const result = spawnSync(
					process.execPath,
					[path.join(dir, 'scripts', 'test-sanitized.mjs'), ...args],
					{ encoding: 'utf8', timeout: 60_000 }
				);
				expect({ args, status: result.status }).toEqual({ args, status: 2 });
				expect(result.stderr).toMatch(/usage:|watch mode/);
			}
		} finally {
			fs.rmSync(dir, { recursive: true, force: true });
		}
	});

	it.each<[NodeJS.Signals, number, number]>([
		['SIGTERM', 143, 1],
		['SIGHUP', 129, 1],
		// npm forwards a terminal's Ctrl-C to a script that got it from the terminal too
		['SIGINT', 130, 2],
	])(
		'forwards %s to the whole build, restores the release build, and exits with the signal (sent %i times)',
		async (signal, status, times) => {
			// a copy beside a stub build script that records its arguments and, for the sanitized build, waits on a child
			const dir = fs.mkdtempSync(
				path.join(os.tmpdir(), 'llama-cpp-wrapper-sanitized-')
			);
			const log = path.join(dir, 'calls');
			const pidFile = path.join(dir, 'grandchild');
			try {
				fs.mkdirSync(path.join(dir, 'scripts'));
				fs.copyFileSync(
					'scripts/test-sanitized.mjs',
					path.join(dir, 'scripts', 'test-sanitized.mjs')
				);
				fs.writeFileSync(
					path.join(dir, 'scripts', 'build-native.mjs'),
					`import fs from 'node:fs';
				import { spawn } from 'node:child_process';
				const record = () => fs.appendFileSync(${JSON.stringify(log)}, JSON.stringify(process.argv.slice(2)) + '\\n');
				// the restore takes a moment, and is recorded once it's done
				if (!process.argv.some((a) => a.startsWith('--sanitize='))) setTimeout(record, 500);
				else {
					record();
					const child = spawn(process.execPath, ['-e', 'setTimeout(() => {}, 60000)'], { stdio: 'ignore' });
					fs.writeFileSync(${JSON.stringify(pidFile)} + '.tmp', String(child.pid));
					fs.renameSync(${JSON.stringify(pidFile)} + '.tmp', ${JSON.stringify(pidFile)});
					setTimeout(() => {}, 60000);
				}`
				);
				const script = spawn(
					process.execPath,
					[path.join(dir, 'scripts', 'test-sanitized.mjs'), 'undefined'],
					{ stdio: 'ignore' }
				);
				const exited = new Promise<number | null>((resolve) =>
					script.on('exit', (code) => resolve(code))
				);
				await waitForFile(pidFile, exited);
				const grandchild = Number(fs.readFileSync(pidFile, 'utf8'));
				// spaced, as two signals pending at once merge into one
				for (let i = 0; i < times; i++) {
					if (i) await new Promise((r) => setTimeout(r, 100));
					script.kill(signal);
				}
				expect(await exited).toBe(status);
				const calls = fs
					.readFileSync(log, 'utf8')
					.trim()
					.split('\n')
					.map((line) => JSON.parse(line));
				expect(calls).toEqual([
					['--sanitize=undefined', '-DGGML_CPU_ALL_VARIANTS=OFF'],
					[],
				]);
				// the build's own child got the signal too
				const alive = () => {
					try {
						process.kill(grandchild, 0);
						return true;
					} catch (err) {
						if ((err as any)?.code === 'ESRCH') return false;
						throw err;
					}
				};
				for (let i = 0; i < 100 && alive(); i++)
					await new Promise((r) => setTimeout(r, 50));
				expect(alive()).toBe(false);
			} finally {
				fs.rmSync(dir, { recursive: true, force: true });
			}
		}
	);

	it('finishes the restore when the first signal comes during it', async () => {
		// a stub build that fails the sanitized build, and takes a moment to restore
		const dir = fs.mkdtempSync(
			path.join(os.tmpdir(), 'llama-cpp-wrapper-sanitized-')
		);
		const restoring = path.join(dir, 'restoring');
		const restored = path.join(dir, 'restored');
		try {
			fs.mkdirSync(path.join(dir, 'scripts'));
			fs.copyFileSync(
				'scripts/test-sanitized.mjs',
				path.join(dir, 'scripts', 'test-sanitized.mjs')
			);
			fs.writeFileSync(
				path.join(dir, 'scripts', 'build-native.mjs'),
				`import fs from 'node:fs';
				if (process.argv.some((a) => a.startsWith('--sanitize='))) process.exit(1);
				fs.writeFileSync(${JSON.stringify(restoring)}, '');
				setTimeout(() => fs.writeFileSync(${JSON.stringify(restored)}, ''), 1000);`
			);
			const script = spawn(
				process.execPath,
				[path.join(dir, 'scripts', 'test-sanitized.mjs'), 'undefined'],
				{ stdio: 'ignore' }
			);
			const exited = new Promise<number | null>((resolve) =>
				script.on('exit', (code) => resolve(code))
			);
			await waitForFile(restoring, exited);
			script.kill('SIGTERM');
			expect(await exited).toBe(143);
			expect(fs.existsSync(restored)).toBe(true);
		} finally {
			fs.rmSync(dir, { recursive: true, force: true });
		}
	});
});
