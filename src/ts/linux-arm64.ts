import { makeApi } from './api';

export const { llamaCppBuild } = makeApi(
	require('../prebuilds/linux-arm64/llama-cpp-wrapper.node')
);
