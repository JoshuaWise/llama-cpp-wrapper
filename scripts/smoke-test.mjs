import { execFileSync, spawnSync } from 'node:child_process';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';

const root = path.resolve(import.meta.dirname, '..');
const platform = `${process.platform}-${process.arch}`;

// The paths a published tarball may contain (npm adds package.json, README and LICENSE itself).
const ALLOWED = [
	/^package\/package\.json$/,
	/^package\/README\.md$/,
	/^package\/LICENSE$/,
	/^package\/THIRD_PARTY_LICENSES$/,
	/^package\/dist\//,
	/^package\/prebuilds\//,
];

function step(name) {
	console.log(`smoke test: ${name}`);
}

function run(cmd, args, options = {}) {
	const result = spawnSync(cmd, args, { encoding: 'utf8', ...options });
	if (result.status !== 0) {
		throw new Error(
			`${cmd} ${args.join(' ')} failed (${result.signal ?? result.status}):\n${result.stdout}\n${result.stderr}`
		);
	}
	return result.stdout.trim();
}

// Packs the package, installs the tarball into an empty project as a user would, and checks that it loads and runs.
// A model to load is required: smoke-test.mjs <model.gguf>.
// the engine loads it from a temporary directory, so a relative path is resolved here
const model = process.argv[2] && path.resolve(process.argv[2]);
if (!model || !fs.existsSync(model)) {
	console.error('usage: smoke-test.mjs <model.gguf>');
	process.exit(2);
}
const work = fs.mkdtempSync(path.join(os.tmpdir(), 'llama-cpp-wrapper-smoke-'));
try {
	step('npm pack');
	const [packed] = JSON.parse(
		run('npm', ['pack', '--json', '--pack-destination', work], { cwd: root })
	);
	const tarball = path.join(work, packed.filename);

	step('tarball contents');
	const entries = run('tar', ['-tzf', tarball]).split('\n');
	const stray = entries.filter((e) => !ALLOWED.some((p) => p.test(e)));
	if (stray.length)
		throw new Error(
			`the tarball contains unexpected paths:\n  ${stray.join('\n  ')}`
		);
	if (!entries.some((e) => e.startsWith(`package/prebuilds/${platform}/`))) {
		throw new Error(`the tarball has no prebuilds/${platform}/`);
	}
	const manifest = JSON.parse(
		execFileSync('tar', ['-xzOf', tarball, 'package/package.json'], {
			encoding: 'utf8',
		})
	);
	for (const hook of ['preinstall', 'install', 'postinstall']) {
		if (manifest.scripts?.[hook])
			throw new Error(`the package has an ${hook} script`);
	}

	step('offline install into an empty project');
	const project = path.join(work, 'project');
	fs.mkdirSync(project);
	fs.writeFileSync(
		path.join(project, 'package.json'),
		JSON.stringify({ name: 'smoke', private: true })
	);
	run(
		'npm',
		[
			'install',
			'--offline',
			'--ignore-scripts=false',
			'--no-audit',
			'--no-fund',
			tarball,
		],
		{ cwd: project }
	);
	const installed = path.join(project, 'node_modules', 'llama-cpp-wrapper');
	if (fs.existsSync(path.join(installed, 'build')))
		throw new Error('installing built something');

	step('loading both entry points');
	for (const entry of ['llama-cpp-wrapper', `llama-cpp-wrapper/${platform}`]) {
		const build = run(
			process.execPath,
			['-e', `console.log(require(${JSON.stringify(entry)}).llamaCppBuild)`],
			{ cwd: project }
		);
		if (!/^b\d+ \([0-9a-f]+\)$/.test(build))
			throw new Error(`${entry} reported build "${build}"`);
	}

	step('loading a model from a copy of the platform directory');
	const copy = path.join(work, `copy-${Math.random().toString(36).slice(2)}`);
	fs.cpSync(path.join(installed, 'prebuilds', platform), copy, { recursive: true });
	const script = `
		const m = { exports: {} };
		process.dlopen(m, ${JSON.stringify(path.join(copy, 'llama-cpp-wrapper.node'))});
		(async () => {
			const engine = new m.exports.Engine();
			const meta = JSON.parse(await engine.load(['-m', ${JSON.stringify(model)}, '-c', '256', '-np', '1', '--log-verbosity', '1']));
			await engine.close();
			const outside = process.report.getReport().sharedObjects
				.filter((p) => /libggml|libllama|libmtmd/.test(p))
				.filter((p) => !require('node:fs').realpathSync(p).startsWith(require('node:fs').realpathSync(${JSON.stringify(copy)})));
			if (outside.length) throw new Error('loaded libraries from outside the copy: ' + outside.join(', '));
			console.log('context', meta.context_size);
		})().catch((err) => { console.error(err); process.exit(1); });
	`;
	run(process.execPath, ['-e', script], { cwd: work });
	console.log('smoke test passed');
} finally {
	fs.rmSync(work, { recursive: true, force: true });
}
