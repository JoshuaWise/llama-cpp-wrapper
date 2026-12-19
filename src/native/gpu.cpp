#include "gpu.h"

#include "backend.h"

#include "common.h"
#include "ggml-backend.h"

#include <vector>

std::optional<std::string> gpu_unavailable_reason() {
    for (size_t i = 0; i < ggml_backend_dev_count(); i++) {
        const auto type = ggml_backend_dev_type(ggml_backend_dev_get(i));
        if (type == GGML_BACKEND_DEVICE_TYPE_GPU || type == GGML_BACKEND_DEVICE_TYPE_IGPU) {
            return std::nullopt;
        }
    }
    std::string reason = "no usable GPU was found; loaded backends: ";
    const auto names = backend_names();
    for (size_t i = 0; i < names.size(); i++) {
        reason += (i ? ", " : "") + names[i];
    }
    const auto failures = backend_load_failures();
    if (failures.empty()) {
        reason += "; no GPU backend failed to load, so the GPU driver may not expose any device";
    }
    for (const auto & failure : failures) {
        reason += "; " + failure;
    }
    return reason;
}

// Whether a device is a GPU (discrete or integrated); CPU and accelerator (e.g. BLAS) devices compute on the CPU.
static bool is_gpu(ggml_backend_dev_t dev) {
    const auto type = ggml_backend_dev_type(dev);
    return type == GGML_BACKEND_DEVICE_TYPE_GPU || type == GGML_BACKEND_DEVICE_TYPE_IGPU;
}

// Whether a tensor buffer type override places tensors in CPU memory.
static bool is_cpu_override(const llama_model_tensor_buft_override & o) {
    if (o.buft == nullptr) {
        return false;
    }
    ggml_backend_dev_t dev = ggml_backend_buft_get_device(o.buft);
    return dev == nullptr || ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_CPU;
}

// Checks one model's placement settings; `what` names the model ("the model", "the draft model") in errors.
static std::optional<std::string>
enforce_model_placement(int32_t & n_gpu_layers, const std::vector<ggml_backend_dev_t> & devices,
                        const std::vector<llama_model_tensor_buft_override> & overrides, const std::string & what,
                        const std::string & ngl_flag) {
    if (n_gpu_layers == -1) {
        n_gpu_layers = -2; // "auto" could leave layers on the CPU; always offload everything
    } else if (n_gpu_layers >= 0) {
        return "only full GPU offload is supported: " + ngl_flag + " must be 'all' for " + what + ", not " +
               std::to_string(n_gpu_layers);
    }
    // a device list is null-terminated; "--device none" is a list whose first entry is the terminator
    if (!devices.empty() && devices.front() == nullptr) {
        return "--device none would run " + what + " on the CPU";
    }
    for (ggml_backend_dev_t dev : devices) {
        if (dev != nullptr && !is_gpu(dev)) {
            return std::string("device ") + ggml_backend_dev_name(dev) + " isn't a GPU";
        }
    }
    for (const auto & o : overrides) {
        if (is_cpu_override(o)) {
            return std::string("tensor override '") + (o.pattern ? o.pattern : "") + "' would keep weights of " + what +
                   " in CPU memory (--override-tensor, --cpu-moe, --n-cpu-moe and --n-cpu-ffn aren't supported)";
        }
    }
    return std::nullopt;
}

std::optional<std::string> enforce_gpu_placement(common_params & params) {
    if (auto error = enforce_model_placement(params.n_gpu_layers, params.devices, params.tensor_buft_overrides,
                                             "the model", "--gpu-layers")) {
        return error;
    }
    if (auto error = enforce_model_placement(params.speculative.draft.n_gpu_layers, params.speculative.draft.devices,
                                             params.speculative.draft.tensor_buft_overrides, "the draft model",
                                             "--gpu-layers-draft")) {
        return error;
    }
    if (params.no_kv_offload) {
        return std::string("--no-kv-offload would keep the KV cache on the CPU");
    }
    if (params.no_op_offload) {
        return std::string("--no-op-offload would run operations on the CPU");
    }
    if (!params.mmproj_use_gpu) {
        return std::string("--no-mmproj-offload would run the multimodal projector on the CPU");
    }
    if (params.mmproj_device != nullptr && !is_gpu(params.mmproj_device)) {
        return std::string("the multimodal projector's device isn't a GPU");
    }
    if (params.moe_cache_cpu_share > 0.0f) {
        return std::string("--moe-cache-cpu-share would compute MoE experts on the CPU");
    }
    if (params.moe_cache_fit) {
        // applied at load time, after these checks
        return std::string("--moe-cache-fit can keep MoE experts in CPU memory and compute some of them on the CPU");
    }
    return std::nullopt;
}
