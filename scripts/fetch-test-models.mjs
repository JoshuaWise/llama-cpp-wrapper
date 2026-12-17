import crypto from 'node:crypto';
import fs from 'node:fs';
import path from 'node:path';
import { Readable } from 'node:stream';
import { pipeline } from 'node:stream/promises';

// The tiny models the native integration tests use, pinned to a Hugging Face revision and verified by SHA-256.
const MODELS = [
	{
		repo: 'ggml-org/models',
		revision: '499bc8821c6b12b4e53c5bffcb21ec206f212d81',
		file: 'tinyllamas/stories15M-q4_0.gguf',
		sha256: '66967fbece6dbe97886593fdbb73589584927e29119ec31f08090732d1861739',
	},
	{
		repo: 'ggml-org/Qwen3-0.6B-GGUF',
		revision: 'afe8ad3577aa22500b3cd1c880f153b3b0e1cae8',
		file: 'Qwen3-0.6B-Q4_0.gguf',
		sha256: 'da2572f16c06133561ce56accaa822216f2391ef4d37fba427801cd6736417d4',
	},
	{
		repo: 'LiquidAI/LFM2-350M-GGUF',
		revision: '8fdc9d526b7ed346b19257551b05816c7912ecc2',
		file: 'LFM2-350M-Q4_0.gguf',
		sha256: '8e3ebc1c608dc8683adf8c3b3e6a40e2f4eab22aa33b908bff2ac03a1c16d796',
	},
	{
		repo: 'ggml-org/gemma-3-270m-it-GGUF',
		revision: 'e7647be17ae1108f2f605ed061ca0608b171afff',
		file: 'gemma-3-270m-it-Q8_0.gguf',
		sha256: '0ef57d2c838458a1952664260dcba38e5bdda37494f3af732f06e4add24068e3',
	},
	{
		repo: 'LiquidAI/LFM2-VL-450M-GGUF',
		revision: '7cf9679aa137039135e342aa77014f7b5f2bef73',
		file: 'LFM2-VL-450M-Q4_0.gguf',
		sha256: '1fbf4797e8669cdeabd97fa1d31ab046907cb1fc78b1c3d4bda1ba879574e5d7',
	},
	{
		repo: 'LiquidAI/LFM2-VL-450M-GGUF',
		revision: '7cf9679aa137039135e342aa77014f7b5f2bef73',
		file: 'mmproj-LFM2-VL-450M-Q8_0.gguf',
		sha256: 'a6a813fae4ba3f90852a990fdd4786a017dba0e80e599a366853ba539ee2b5ef',
	},
	{
		repo: 'CompendiumLabs/bge-small-en-v1.5-gguf',
		revision: 'd32f8c040ea3b516330eeb75b72bcc2d3a780ab7',
		file: 'bge-small-en-v1.5-q8_0.gguf',
		sha256: 'ec38e8da142596baa913124ae50550de284b6916bf59577ef2f0cb9660c2f514',
	},
	{
		repo: 'ggml-org/SmolVLM-256M-Instruct-GGUF',
		revision: 'b9e4379657e1450d04d02eec8e345667265b0a00',
		file: 'SmolVLM-256M-Instruct-Q8_0.gguf',
		sha256: '2a31195d3769c0b0fd0a4906201666108834848db768af11de1d2cef7cd35e65',
	},
	{
		repo: 'ggml-org/SmolVLM-256M-Instruct-GGUF',
		revision: 'b9e4379657e1450d04d02eec8e345667265b0a00',
		file: 'mmproj-SmolVLM-256M-Instruct-Q8_0.gguf',
		sha256: '7e943f7c53f0382a6fc41b6ee0c2def63ba4fded9ab8ed039cc9e2ab905e0edd',
	},
];

async function sha256Of(file) {
	const hash = crypto.createHash('sha256');
	await pipeline(fs.createReadStream(file), hash);
	return hash.digest('hex');
}

async function fetchModel(dir, model) {
	const dest = path.join(dir, path.basename(model.file));
	if (fs.existsSync(dest) && (await sha256Of(dest)) === model.sha256) return;
	const url = `https://huggingface.co/${model.repo}/resolve/${model.revision}/${model.file}`;
	console.log(`downloading ${url}`);
	const res = await fetch(url);
	if (!res.ok || !res.body) throw new Error(`${url}: HTTP ${res.status}`);
	const tmp = `${dest}.download`;
	await pipeline(Readable.fromWeb(res.body), fs.createWriteStream(tmp));
	const actual = await sha256Of(tmp);
	if (actual !== model.sha256) {
		fs.rmSync(tmp, { force: true });
		throw new Error(
			`${model.file}: SHA-256 mismatch (expected ${model.sha256}, got ${actual})`
		);
	}
	fs.renameSync(tmp, dest);
}

// Downloads the test models (or only those whose file names are given) into $LLAMA_CPP_WRAPPER_TEST_MODELS (default:
// test/models), skipping verified files.
const names = process.argv.slice(2);
const unknown = names.filter(
	(name) => !MODELS.some((m) => path.basename(m.file) === name)
);
if (unknown.length) {
	console.error(
		`unknown test models: ${unknown.join(', ')} (known: ${MODELS.map((m) => path.basename(m.file)).join(', ')})`
	);
	process.exit(2);
}
const dir = process.env.LLAMA_CPP_WRAPPER_TEST_MODELS
	? path.resolve(process.env.LLAMA_CPP_WRAPPER_TEST_MODELS)
	: path.join(import.meta.dirname, '..', 'test', 'models');
fs.mkdirSync(dir, { recursive: true });
for (const model of MODELS) {
	if (!names.length || names.includes(path.basename(model.file)))
		await fetchModel(dir, model);
}
console.log(`test models ready in ${dir}`);
