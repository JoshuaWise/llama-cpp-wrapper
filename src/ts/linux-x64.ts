import { makeApi } from './api';

export * from './public';

// The API, backed by the linux-x64 prebuilt addon; this entry point loads nothing else, so bundlers find one addon.
export const { gpuDevices, llamaCppBuild, loadEngine } = makeApi(
	require('../prebuilds/linux-x64/llama-cpp-wrapper.node')
);
