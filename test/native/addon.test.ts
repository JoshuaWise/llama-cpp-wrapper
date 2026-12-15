import { spawnSync } from 'node:child_process';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { llamaCppBuild } from '../../dist/index';

const platform = `${process.platform}-${process.arch}`;
const prebuildDir = path.resolve('prebuilds', platform);
const gpuBackend = process.platform === 'darwin' ? 'MTL' : 'Vulkan';

// Loads the addon at `file` in a fresh Node process and reports what it saw, so each run starts with no backends loaded.
function probe(file: string) {
	const script = `
		const fs = require('node:fs');
		const m = { exports: {} };
		process.dlopen(m, ${JSON.stringify(file)});
		const backends = m.exports.ping();
		const maps = process.platform === 'linux' ? fs.readFileSync('/proc/self/maps', 'utf8') : '';
		const libs = [...new Set(maps.split('\\n').map((l) => l.split(/\\s+/)[5]).filter((p) => p && /libggml|libllama|libmtmd/.test(p)))];
		console.log(JSON.stringify({ build: m.exports.llamaCppBuild, backends, libs }));
	`;
	const result = spawnSync(process.execPath, ['-e', script], { encoding: 'utf8' });
	if (result.status !== 0) throw new Error(`probe failed: ${result.stderr}`);
	const lines = result.stdout.trim().split('\n');
	const report: { build: string; backends: string[]; libs: string[] } = JSON.parse(
		lines[lines.length - 1]
	);
	return report;
}

describe('native addon', () => {
	it('exports the llama.cpp build it was compiled from', () => {
		expect(llamaCppBuild).toMatch(/^b\d+ \([0-9a-f]{7,}\)$/);
		expect(llamaCppBuild).not.toMatch(/^b1 /);
	});

	it('loads the CPU and GPU backends from its own directory', () => {
		const report = probe(path.join(prebuildDir, 'llama-cpp-wrapper.node'));
		expect(report.build).toBe(llamaCppBuild);
		expect(report.backends).toEqual(expect.arrayContaining(['CPU', gpuBackend]));
	});

	it('keeps working when its directory is copied somewhere else', () => {
		const copy = fs.mkdtempSync(path.join(os.tmpdir(), 'llama-cpp-wrapper-copy-'));
		try {
			fs.cpSync(prebuildDir, copy, { recursive: true });
			const report = probe(path.join(copy, 'llama-cpp-wrapper.node'));
			expect(report.backends).toEqual(expect.arrayContaining(['CPU', gpuBackend]));
			if (process.platform === 'linux') {
				expect(report.libs.length).toBeGreaterThan(0);
				for (const lib of report.libs)
					expect(lib.startsWith(copy + path.sep)).toBe(true);
			}
		} finally {
			fs.rmSync(copy, { recursive: true, force: true });
		}
	});

	it('stages only the addon and shared libraries', () => {
		for (const name of fs.readdirSync(prebuildDir)) {
			expect(
				name === 'llama-cpp-wrapper.node'
					|| /^lib.*\.(so(\.\d+)*|dylib)$/.test(name)
			).toBe(true);
		}
	});
});
