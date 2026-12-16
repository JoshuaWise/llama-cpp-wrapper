import { spawn, spawnSync } from 'node:child_process';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';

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

	it.each<[NodeJS.Signals, number]>([
		['SIGTERM', 143],
		['SIGHUP', 129],
	])(
		'forwards %s to the whole build, restores the release build, and exits with the signal',
		async (signal, status) => {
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
				fs.appendFileSync(${JSON.stringify(log)}, JSON.stringify(process.argv.slice(2)) + '\\n');
				if (process.argv.some((a) => a.startsWith('--sanitize='))) {
					const child = spawn(process.execPath, ['-e', 'setTimeout(() => {}, 60000)'], { stdio: 'ignore' });
					fs.writeFileSync(${JSON.stringify(pidFile)}, String(child.pid));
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
				while (!fs.existsSync(pidFile))
					await new Promise((r) => setTimeout(r, 50));
				const grandchild = Number(fs.readFileSync(pidFile, 'utf8'));
				script.kill(signal);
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
});
