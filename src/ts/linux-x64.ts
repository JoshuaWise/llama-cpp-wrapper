import { makeApi } from './api';

export const { llamaCppBuild } = makeApi(
	require('../prebuilds/linux-x64/llama-cpp-wrapper.node')
);
