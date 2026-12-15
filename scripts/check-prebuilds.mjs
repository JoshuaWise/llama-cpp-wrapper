import { execFileSync } from 'node:child_process';
import fs from 'node:fs';
import path from 'node:path';

const root = path.resolve(import.meta.dirname, '..');

// What each published platform directory must contain, beyond the addon.
const PLATFORMS = {
	'darwin-arm64': {
		format: 'macho',
		required: [
			/^libllama\.\d+\.dylib$/,
			/^libggml\.\d+\.dylib$/,
			/^libggml-base\.\d+\.dylib$/,
			/^libllama-common\.\d+\.dylib$/,
			/^libmtmd\.\d+\.dylib$/,
			/^libggml-cpu-.+\.so$/,
			/^libggml-metal\.so$/,
		],
		// libraries outside the directory that a binary may load
		system: [/^\/usr\/lib\//, /^\/System\/Library\//],
	},
	'linux-x64': {
		format: 'elf',
		required: [
			/^libllama\.so\.\d+$/,
			/^libggml\.so\.\d+$/,
			/^libggml-base\.so\.\d+$/,
			/^libllama-common\.so\.\d+$/,
			/^libmtmd\.so\.\d+$/,
			/^libggml-cpu-.+\.so$/,
			/^libggml-vulkan\.so$/,
		],
		system: [
			/^libc\.so\./,
			/^libm\.so\./,
			/^libstdc\+\+\.so\./,
			/^libgcc_s\.so\./,
			/^ld-linux-x86-64\.so\./,
			/^libdl\.so\./,
			/^libpthread\.so\./,
			/^libvulkan\.so\.1$/,
		],
	},
	'linux-arm64': {
		format: 'elf',
		required: [
			/^libllama\.so\.\d+$/,
			/^libggml\.so\.\d+$/,
			/^libggml-base\.so\.\d+$/,
			/^libllama-common\.so\.\d+$/,
			/^libmtmd\.so\.\d+$/,
			/^libggml-cpu-.+\.so$/,
			/^libggml-vulkan\.so$/,
		],
		system: [
			/^libc\.so\./,
			/^libm\.so\./,
			/^libstdc\+\+\.so\./,
			/^libgcc_s\.so\./,
			/^ld-linux-aarch64\.so\./,
			/^libdl\.so\./,
			/^libpthread\.so\./,
			/^libvulkan\.so\.1$/,
		],
	},
};

const problems = [];

// The rpaths and needed libraries of an ELF file (via llvm-readobj, which reads every platform's binaries).
function elfInfo(file) {
	const out = execFileSync('llvm-readobj', ['--dynamic-table', file], {
		encoding: 'utf8',
	});
	const values = (tag) =>
		[...out.matchAll(new RegExp(`\\b${tag}\\s+[^\\[\\n]*\\[([^\\]]*)\\]`, 'g'))].map(
			(m) => m[1]
		);
	return {
		rpaths: [...values('RPATH'), ...values('RUNPATH')],
		needed: values('NEEDED'),
	};
}

// The rpaths and loaded libraries of a Mach-O file.
function machoInfo(file) {
	const out = execFileSync('llvm-objdump', ['--macho', '--private-headers', file], {
		encoding: 'utf8',
	});
	const commands = out.split(/\nLoad command \d+\n/);
	const field = (cmd, key) => new RegExp(`\\n\\s*${key} (\\S+)`).exec(cmd)?.[1];
	return {
		rpaths: commands
			.filter((c) => /cmd LC_RPATH\b/.test(c))
			.map((c) => field(c, 'path')),
		needed: commands
			.filter((c) => /cmd LC_LOAD(_WEAK)?_DYLIB\b/.test(c))
			.map((c) => field(c, 'name')),
	};
}

function checkPlatform(platform, spec) {
	const dir = path.join(root, 'prebuilds', platform);
	if (!fs.existsSync(dir))
		return problems.push(`${platform}: prebuilds/${platform} is missing`);
	const names = fs.readdirSync(dir);
	if (!names.includes('llama-cpp-wrapper.node'))
		problems.push(`${platform}: no llama-cpp-wrapper.node`);
	for (const pattern of spec.required) {
		if (!names.some((n) => pattern.test(n)))
			problems.push(`${platform}: no file matching ${pattern}`);
	}
	for (const name of names) {
		const file = path.join(dir, name);
		const stat = fs.lstatSync(file);
		if (!stat.isFile()) {
			problems.push(`${platform}: ${name} isn't a regular file`);
			continue;
		}
		if (
			name !== 'llama-cpp-wrapper.node'
			&& !/^lib.*\.(so(\.\d+)*|dylib)$/.test(name)
		) {
			problems.push(`${platform}: stray file ${name}`);
			continue;
		}
		const { rpaths, needed } =
			spec.format === 'elf' ? elfInfo(file) : machoInfo(file);
		const origin = spec.format === 'elf' ? '$ORIGIN' : '@loader_path';
		if (rpaths.join(':') !== origin)
			problems.push(
				`${platform}: ${name} has rpath ${rpaths.join(':') || '(none)'}`
			);
		for (const lib of needed) {
			const local =
				spec.format === 'elf'
					? names.includes(lib)
					: lib.startsWith('@rpath/') && names.includes(lib.slice(7));
			if (!local && !spec.system.some((p) => p.test(lib)))
				problems.push(`${platform}: ${name} needs ${lib}`);
		}
	}
}

// Checks that every supported platform's prebuilt directory is present, complete, and self-contained, before publishing.
for (const [platform, spec] of Object.entries(PLATFORMS)) checkPlatform(platform, spec);
if (!fs.existsSync(path.join(root, 'THIRD_PARTY_LICENSES')))
	problems.push('THIRD_PARTY_LICENSES is missing');
if (problems.length) {
	console.error(`prebuilds aren't ready to publish:\n  ${problems.join('\n  ')}`);
	process.exit(1);
}
console.log(`prebuilds ready: ${Object.keys(PLATFORMS).join(', ')}`);
