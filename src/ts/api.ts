import { Engine, loadEngine, NativeEngine } from './engine';
import type { EngineOptions } from './options';

// The exports of the native addon (prebuilds/<platform>/llama-cpp-wrapper.node).
export interface NativeBinding {
	readonly llamaCppBuild: string;
	readonly Engine: new () => NativeEngine;
}

// Builds the public API around one loaded native binding. Every entry point exports exactly what this returns.
export function makeApi(native: NativeBinding) {
	return {
		// the llama.cpp release the addon was built from, e.g. "b13298 (4b6414f)"
		llamaCppBuild: native.llamaCppBuild,
		// loads a model into a new engine; the signal aborts the load
		loadEngine: (options: EngineOptions, signal?: AbortSignal): Promise<Engine> =>
			loadEngine(() => new native.Engine(), options, signal),
	};
}
