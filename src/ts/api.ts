// The exports of the native addon (prebuilds/<platform>/llama-cpp-wrapper.node).
export interface NativeBinding {
	readonly llamaCppBuild: string;
}

// Builds the public API around one loaded native binding. Every entry point exports exactly what this returns.
export function makeApi(native: NativeBinding) {
	return {
		llamaCppBuild: native.llamaCppBuild,
	};
}
