import { execFileSync, spawnSync } from 'node:child_process';
import fs from 'node:fs';
import path from 'node:path';

const root = path.resolve(import.meta.dirname, '..');

// The newest symbol versions Linux binaries may require: those of manylinux_2_28 (glibc 2.28, GCC 8's libstdc++ and
// libgcc_s).
const LINUX_MINIMUM = {
	GLIBC: '2.28',
	GLIBCXX: '3.4.25',
	CXXABI: '1.3.11',
	GCC: '7.0.0',
};

// What each published platform directory must contain, beyond the addon, and what its binaries may require.
const PLATFORMS = {
	'darwin-arm64': {
		format: 'macho',
		machine: 'ARM64',
		// the oldest macOS the binaries may require (the build's deployment target)
		minimum: { macOS: '13.3' },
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
		machine: 'EM_X86_64',
		minimum: LINUX_MINIMUM,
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
		machine: 'EM_AARCH64',
		minimum: LINUX_MINIMUM,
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

// Compares dotted version numbers.
function compareVersions(a, b) {
	const [x, y] = [a.split('.').map(Number), b.split('.').map(Number)];
	for (let i = 0; i < Math.max(x.length, y.length); i++) {
		if ((x[i] ?? 0) !== (y[i] ?? 0)) return (x[i] ?? 0) - (y[i] ?? 0);
	}
	return 0;
}

// The machine, rpaths, needed libraries, and required symbol versions (newest of each library) of an ELF file, via
// llvm-readobj, which reads every platform's binaries.
function elfInfo(file) {
	const out = execFileSync(
		'llvm-readobj',
		['--file-headers', '--dynamic-table', '--version-info', file],
		{ encoding: 'utf8' }
	);
	const versions = {};
	for (const [, lib, version] of out.matchAll(
		/\bName: (GLIBC|GLIBCXX|CXXABI|GCC)_([\d.]+)\b/g
	)) {
		if (compareVersions(version, versions[lib] ?? '0') > 0) versions[lib] = version;
	}
	const values = (tag) =>
		[...out.matchAll(new RegExp(`\\b${tag}\\s+[^\\[\\n]*\\[([^\\]]*)\\]`, 'g'))].map(
			(m) => m[1]
		);
	return {
		machine: /\bMachine: (\S+)/.exec(out)?.[1],
		rpaths: [...values('RPATH'), ...values('RUNPATH')],
		needed: values('NEEDED'),
		versions,
	};
}

// LLVM's objdump, which reads Mach-O: llvm-objdump, or Xcode's objdump on macOS (GNU objdump, which Homebrew's binutils
// can put first on the PATH, can't read Mach-O).
const objdump =
	process.platform === 'darwin' && spawnSync('llvm-objdump', ['--version']).error
		? ['xcrun', 'objdump']
		: ['llvm-objdump'];

// The CPU type, rpaths, loaded libraries, and minimum macOS version of a Mach-O file.
function machoInfo(file) {
	const out = execFileSync(
		objdump[0],
		[...objdump.slice(1), '--macho', '--private-headers', file],
		{
			encoding: 'utf8',
		}
	);
	const commands = out.split(/\nLoad command \d+\n/);
	const field = (cmd, key) => new RegExp(`\\n\\s*${key} (\\S+)`).exec(cmd)?.[1];
	const build = commands.find((c) => /cmd LC_BUILD_VERSION\b/.test(c));
	return {
		machine: /\bMH_MAGIC_64\s+(\S+)/.exec(out)?.[1],
		rpaths: commands
			.filter((c) => /cmd LC_RPATH\b/.test(c))
			.map((c) => field(c, 'path')),
		needed: commands
			.filter((c) =>
				/cmd LC_(LOAD|LOAD_WEAK|REEXPORT|LOAD_UPWARD|LAZY_LOAD)_DYLIB\b/.test(c)
			)
			.map((c) => field(c, 'name')),
		versions: { macOS: build && field(build, 'minos') },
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
		const { machine, rpaths, needed, versions } =
			spec.format === 'elf' ? elfInfo(file) : machoInfo(file);
		if (machine !== spec.machine)
			problems.push(
				`${platform}: ${name} is for ${machine ?? 'an unknown machine'}`
			);
		for (const [what, minimum] of Object.entries(spec.minimum)) {
			const version = versions[what];
			if (spec.format === 'macho' && !version)
				problems.push(`${platform}: ${name} names no minimum macOS version`);
			else if (version && compareVersions(version, minimum) > 0)
				problems.push(
					`${platform}: ${name} requires ${what} ${version} (at most ${minimum})`
				);
		}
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

// Checks that every supported platform's prebuilt directory is present, complete, self-contained, and runs on the
// oldest supported systems, and that there's nothing else to publish, before publishing.
for (const [platform, spec] of Object.entries(PLATFORMS)) checkPlatform(platform, spec);
const prebuilds = path.join(root, 'prebuilds');
for (const entry of fs.existsSync(prebuilds) ? fs.readdirSync(prebuilds) : []) {
	if (!(entry in PLATFORMS))
		problems.push(`prebuilds/${entry} isn't a published platform`);
}
if (!fs.existsSync(path.join(root, 'THIRD_PARTY_LICENSES')))
	problems.push('THIRD_PARTY_LICENSES is missing');
if (problems.length) {
	console.error(`prebuilds aren't ready to publish:\n  ${problems.join('\n  ')}`);
	process.exit(1);
}
console.log(`prebuilds ready: ${Object.keys(PLATFORMS).join(', ')}`);
