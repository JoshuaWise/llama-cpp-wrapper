import { spawnSync } from 'node:child_process';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';

describe('test-sanitized.mjs', () => {
	it('rejects a missing or unknown sanitizer without building', () => {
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
			for (const args of [[], ['bogus'], ['toString']]) {
				const result = spawnSync(
					process.execPath,
					[path.join(dir, 'scripts', 'test-sanitized.mjs'), ...args],
					{ encoding: 'utf8', timeout: 60_000 }
				);
				expect({ args, status: result.status }).toEqual({ args, status: 2 });
				expect(result.stderr).toContain('usage:');
			}
		} finally {
			fs.rmSync(dir, { recursive: true, force: true });
		}
	});
});
