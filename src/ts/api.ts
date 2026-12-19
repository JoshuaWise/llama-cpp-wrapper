import { Engine, loadEngine, NativeEngine } from './engine';
import type { EngineOptions } from './options';

// A GPU device engines can run on, as llama.cpp's backend reports it. Memory is in bytes: `free` is what the device
// has left (on a discrete GPU, after other processes' use, where the driver reports it), and `total` is its own memory
// or, with `unifiedMemory`, the part of the system's RAM it may use, so it isn't in addition to the RAM. On a Mac,
// that's the GPU's recommended working set, less than the RAM. A software Vulkan device (e.g. lavapipe) reports the
// system's RAM, without `unifiedMemory`.
export interface GpuDevice {
	// llama.cpp's device name, as `--device` takes it, e.g. "Vulkan0" or "MTL0"
	readonly name: string;
	// the driver's name for the device, e.g. "NVIDIA GeForce RTX 4090"
	readonly description: string;
	readonly free: number;
	readonly total: number;
	readonly unifiedMemory: boolean;
}

// The exports of the native addon (prebuilds/<platform>/llama-cpp-wrapper.node).
export interface NativeBinding {
	readonly llamaCppBuild: string;
	gpuDevices(): GpuDevice[];
	readonly Engine: new () => NativeEngine;
}

// Builds the public API around one loaded native binding. Every entry point exports exactly what this returns.
export function makeApi(native: NativeBinding) {
	return {
		// the llama.cpp release the addon was built from, e.g. "b13298 (4b6414f)"
		llamaCppBuild: native.llamaCppBuild,
		// the GPU devices engines can run on, with their memory now (none without a usable GPU); it loads llama.cpp's
		// backends while no engine is loaded
		gpuDevices: (): GpuDevice[] => native.gpuDevices(),
		// loads a model into a new engine; the signal aborts the load
		loadEngine: (options: EngineOptions, signal?: AbortSignal): Promise<Engine> =>
			loadEngine(() => new native.Engine(), options, signal),
	};
}
