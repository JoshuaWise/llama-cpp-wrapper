import { makeApi } from './api';

export const { llamaCppBuild } = makeApi(
	require('../prebuilds/darwin-arm64/llama-cpp-wrapper.node')
);
