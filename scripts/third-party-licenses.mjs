import fs from 'node:fs';
import path from 'node:path';

const root = path.resolve(import.meta.dirname, '..');
const llama = path.join(root, 'deps', 'llama.cpp');

// The third-party code compiled into the prebuilt binaries, with where its license text lives in the submodule (or,
// with `repoFile`, in this repository).
// `between` extracts the license from a source file: the text from the first marker up to and including the second,
// with `strip` removed from each line. `notice` is a copyright line for code whose source only says "MIT licensed": it's
// followed by the MIT permission text (from llama.cpp's own LICENSE).
const COMPONENTS = [
	{ name: 'llama.cpp and ggml', file: 'LICENSE' },
	{
		name: 'llamafile sgemm (ggml CPU backend)',
		file: 'ggml/src/ggml-cpu/llamafile/sgemm.cpp',
		between: ['Copyright 2024 Mozilla Foundation', 'SOFTWARE.'],
		strip: /^\/\/ ?/,
	},
	{
		name: 'YaRN RoPE scaling (ggml CPU and Metal backends)',
		notice: 'Copyright (c) 2023 Jeffrey Quesnelle and Bowen Peng',
	},
	{ name: 'nlohmann/json', file: 'licenses/LICENSE-jsonhpp' },
	{ name: 'shaderc (Vulkan backend)', file: 'licenses/LICENSE-shaderc' },
	{
		// not in the submodule: the Linux builds compile against a pinned release (VULKAN_HEADERS in release.yml)
		name: 'Vulkan-Headers, vulkan.hpp (Vulkan backend)',
		notice: 'Copyright 2015-2026 The Khronos Group Inc.\nLicensed under Apache-2.0 OR MIT; distributed here under MIT.',
	},
	{
		name: 'node-addon-api (the addon)',
		repoFile: 'node_modules/node-addon-api/LICENSE.md',
	},
	{ name: 'cpp-httplib', file: 'vendor/cpp-httplib/LICENSE' },
	{ name: 'wuffs', file: 'vendor/wuffs/LICENSE' },
	{ name: 'sha256', file: 'vendor/hash/sha256/LICENSE' },
	{ name: 'xxHash', file: 'vendor/hash/xxhash/LICENSE' },
	{ name: 'rotate-bits', file: 'vendor/hash/rotate-bits/LICENSE.md' },
	{
		name: 'miniaudio',
		file: 'vendor/miniaudio/miniaudio.h',
		between: [
			'This software is available as a choice of the following licenses.',
			'SOFTWARE.\n',
		],
		last: true,
	},
	{
		name: 'subprocess.h (sheredom)',
		file: 'vendor/sheredom/subprocess.h',
		between: ['This is free and unencumbered software', 'unlicense.org/>'],
	},
];

function licenseText({ file, repoFile, between, last, strip, notice }) {
	if (notice) {
		const mit = fs.readFileSync(path.join(llama, 'LICENSE'), 'utf8');
		return `${notice}\n\n${mit.slice(mit.indexOf('Permission is hereby granted')).trim()}`;
	}
	const text = fs.readFileSync(
		repoFile ? path.join(root, repoFile) : path.join(llama, file),
		'utf8'
	);
	if (!between) return text.trim();
	const start = last ? text.lastIndexOf(between[0]) : text.indexOf(between[0]);
	const end = text.indexOf(between[1], start);
	if (start === -1 || end === -1) throw new Error(`license text not found in ${file}`);
	return text
		.slice(start, end + between[1].length)
		.split('\n')
		.map((line) => line.replace(strip ?? /^\s{0,3}/, ''))
		.join('\n')
		.trim();
}

// Writes THIRD_PARTY_LICENSES from the pinned llama.cpp submodule (run after bumping it).
const sections = COMPONENTS.map(
	(c) => `${'='.repeat(78)}\n${c.name}\n${'='.repeat(78)}\n\n${licenseText(c)}\n`
);
const header =
	'llama-cpp-wrapper bundles prebuilt binaries of llama.cpp (https://github.com/ggml-org/llama.cpp) and the\n'
	+ 'third-party code it compiles in. Their licenses follow.\n\n';
fs.writeFileSync(path.join(root, 'THIRD_PARTY_LICENSES'), header + sections.join('\n'));
console.log(`wrote THIRD_PARTY_LICENSES (${COMPONENTS.length} components)`);
