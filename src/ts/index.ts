import { makeApi, NativeBinding } from './api';

export * from './public';

const SUPPORTED_PLATFORMS = ['darwin-arm64', 'linux-x64', 'linux-arm64'];

// Loads the prebuilt addon for the host. Unsupported platforms work too when built from source, which stages the
// addon into prebuilds/ for the host platform.
function loadNative(): NativeBinding {
	const platform = `${process.platform}-${process.arch}`;
	try {
		return require(`../prebuilds/${platform}/llama-cpp-wrapper.node`);
	} catch (err) {
		if ((err as any)?.code !== 'MODULE_NOT_FOUND') throw err;
		if (SUPPORTED_PLATFORMS.includes(platform)) {
			throw new Error(
				`llama-cpp-wrapper: the prebuilt binary for ${platform} is missing`
			);
		}
		throw new Error(
			`llama-cpp-wrapper: unsupported platform ${platform} (supported: ${SUPPORTED_PLATFORMS.join(', ')}); `
				+ 'other platforms must build from source, in a git checkout of llama-cpp-wrapper'
		);
	}
}

// The API, backed by the host platform's prebuilt addon.
export const { gpuDevices, llamaCppBuild, loadEngine } = makeApi(loadNative());
