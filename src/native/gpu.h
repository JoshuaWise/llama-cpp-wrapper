#pragma once

#include <optional>
#include <string>

struct common_params;

// Returns why no usable GPU is available (naming the backends that loaded and those that failed to), or nothing if
// at least one GPU device is registered. Requires backend_init().
std::optional<std::string> gpu_unavailable_reason();

// Applies the GPU-only placement rules to parsed params: an automatic layer count becomes "all layers", and any
// setting that would place model weights, KV cache, or multimodal work on the CPU is rejected with the reason.
std::optional<std::string> enforce_gpu_placement(common_params & params);
