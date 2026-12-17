#include "args.h"

#include "gpu.h"

#include "arg.h"
#include "common.h"
#include "server-context.h"

#include <mutex>
#include <utility>

// Some option handlers change process-wide state (the logger, a static list of buffer type names, the backend
// registry), so parsing is serialized across engines.
static std::mutex parse_mutex;

// Whether a model is to be downloaded rather than read from a local file.
static bool is_remote(const common_params_model & model) {
    return !model.url.empty() || !model.hf_repo.empty() || !model.docker_repo.empty();
}

// Trims the trailing newlines and the per-option usage text that llama.cpp appends to some error messages.
static std::string first_line(const std::string & message) {
    const size_t end = message.find('\n');
    return end == std::string::npos ? message : message.substr(0, end);
}

// The settings that apply where a model is loaded, by flag, each as a comparable text.
static std::vector<std::pair<const char *, std::string>> model_settings(const common_params & params) {
    const auto source = [](const common_params_model & model) {
        std::string text = model.path + '\n' + model.url + '\n' + model.hf_repo + '\n' + model.hf_file + '\n' +
                           model.docker_repo;
        for (const auto & shard : model.shards) {
            text += '\n' + shard;
        }
        return text;
    };
    std::string kv_overrides;
    for (const auto & o : params.kv_overrides) {
        if (o.key[0] == 0) {
            continue; // the list's terminator
        }
        kv_overrides += std::string(o.key) + '=' + std::to_string(o.tag) + ':';
        switch (o.tag) {
            case LLAMA_KV_OVERRIDE_TYPE_INT:   kv_overrides += std::to_string(o.val_i64); break;
            case LLAMA_KV_OVERRIDE_TYPE_FLOAT: kv_overrides += std::to_string(o.val_f64); break;
            case LLAMA_KV_OVERRIDE_TYPE_BOOL:  kv_overrides += std::to_string(o.val_bool); break;
            case LLAMA_KV_OVERRIDE_TYPE_STR:   kv_overrides += o.val_str; break;
        }
        kv_overrides += '\n';
    }
    std::string tensor_overrides;
    for (const auto & o : params.tensor_buft_overrides) {
        if (o.pattern != nullptr) { // the list is padded with empty entries
            tensor_overrides += std::string(o.pattern) + '=' + (o.buft ? ggml_backend_buft_name(o.buft) : "") + '\n';
        }
    }
    std::string devices;
    for (ggml_backend_dev_t dev : params.devices) {
        devices += std::string(dev ? ggml_backend_dev_name(dev) : "") + '\n';
    }
    std::string tensor_split;
    for (const float f : params.tensor_split) {
        tensor_split += std::to_string(f) + ',';
    }
    std::string lora;
    for (const auto & adapter : params.lora_adapters) {
        lora += adapter.path + '*' + std::to_string(adapter.scale) + '\n';
    }
    std::string control_vectors = std::to_string(params.control_vector_layer_start) + '-' +
                                  std::to_string(params.control_vector_layer_end) + '\n';
    for (const auto & vector : params.control_vectors) {
        control_vectors += vector.fname + '*' + std::to_string(vector.strength) + '\n';
    }
    std::string speculative = source(params.speculative.draft.mparams);
    for (const auto type : params.speculative.types) {
        speculative += '\n' + std::to_string(type);
    }
    // a context with YaRN scaling of another factor than the model's writes a training context size into the model
    const std::string rope_scaling = std::to_string(params.rope_scaling_type) + ' ' +
                                     std::to_string(params.rope_freq_scale) + ' ' +
                                     std::to_string(params.yarn_orig_ctx);
    return {
        {"-m (or another model source)", source(params.model)},
        {"--override-kv", kv_overrides},
        {"--override-tensor (or --cpu-moe)", tensor_overrides},
        {"--load-mode", std::to_string(params.load_mode)},
        {"--lazy-mode", std::to_string(params.lazy_mode)},
        {"--check-tensors", std::to_string(params.check_tensors)},
        {"--repack", std::to_string(params.no_extra_bufts)},
        {"--no-host", std::to_string(params.no_host)},
        {"--device", devices},
        {"--split-mode", std::to_string(params.split_mode)},
        {"--main-gpu", std::to_string(params.main_gpu)},
        {"--tensor-split", tensor_split},
        {"--lora", lora},
        {"--control-vector", control_vectors},
        {"--mmproj", source(params.mmproj)},
        {"speculative decoding (--spec-type, --model-draft, ...)", speculative},
        {"RoPE scaling (--rope-scaling, --rope-scale, --rope-freq-scale, --yarn-orig-ctx)", rope_scaling},
    };
}

// The flag of a model setting that params set, other than as baseline does: the environment and llama.cpp's config
// files, parsed alone, set the same for the engine whose model is shared.
static std::optional<std::string> model_setting(const common_params & params, const common_params & baseline) {
    const auto set = model_settings(params);
    const auto base = model_settings(baseline);
    for (size_t i = 0; i < set.size(); i++) {
        if (set[i].second != base[i].second) {
            return set[i].first;
        }
    }
    return std::nullopt;
}

std::optional<args_error> parse_engine_args(const std::vector<std::string> & args, common_params & params,
                                            const std::string * shared_model) {
    std::vector<std::string> argv_storage = {"llama-cpp-wrapper"};
    argv_storage.insert(argv_storage.end(), args.begin(), args.end());
    std::vector<char *> argv;
    for (auto & arg : argv_storage) {
        argv.push_back(arg.data());
    }

    // special tokens written in message text stay text, so that a message can't open a turn of its own; args can turn
    // this off with --chat-input-special
    params.chat_input_special = false;

    std::lock_guard<std::mutex> lock(parse_mutex);
    std::string error;
    // parsed first, so that the engine's own args set the process-wide state that parsing sets (e.g. the log level)
    common_params baseline;
    if (shared_model != nullptr &&
        !common_params_parse_no_exit(1, argv.data(), baseline, LLAMA_EXAMPLE_SERVER, error)) {
        return args_error{first_line(error), false};
    }
    if (!common_params_parse_no_exit((int)argv.size(), argv.data(), params, LLAMA_EXAMPLE_SERVER, error)) {
        return args_error{first_line(error), false};
    }
    if (shared_model != nullptr) {
        if (auto flag = model_setting(params, baseline)) {
            return args_error{*flag + " can't be set on an engine that shares another engine's weights: the model is "
                                      "already loaded with that engine's settings",
                              false};
        }
        params.model.path = *shared_model;
        // set by the environment or a config file, these would load models or adapters of the engine's own
        const common_params defaults{};
        params.lora_adapters.clear();
        params.control_vectors.clear();
        params.mmproj = defaults.mmproj;
        params.speculative.types = defaults.speculative.types;
        params.speculative.draft.mparams = defaults.speculative.draft.mparams;
    }
    if (is_remote(params.model) || is_remote(params.mmproj) || is_remote(params.speculative.draft.mparams)) {
        return args_error{"downloading models isn't supported; pass local files (-m, --mmproj, --model-draft)", false};
    }
    if (params.model.path.empty()) {
        return args_error{"a model is required (-m)", false};
    }
    if (params.sleep_idle_seconds >= 0) {
        // an engine is unloaded by closing it; llama.cpp's idle sleep can't be closed reliably mid-wake, and aborts
        // the process if reloading the model fails
        return args_error{"--sleep-idle-seconds isn't supported; close the engine to free its memory", false};
    }
    if (!params.use_jinja && !params.chat_input_special) {
        // the legacy template engine doesn't mark which text comes from messages
        return args_error{"--no-jinja reads special tokens in message text as such; pass --chat-input-special with it", false};
    }
    if (params.ctx_shift) {
        // a full context stops generation instead (finish reason "length"), so output never silently loses its start
        return args_error{"--context-shift isn't supported; generation stops when the context is full", false};
    }
    if (auto reason = enforce_gpu_placement(params)) {
        return args_error{*reason, true};
    }
    server_prepare_params(params);
    if (shared_model != nullptr && params.n_ctx == 0) {
        // the model's training context, unfitted to the memory left, could be far larger than it
        return args_error{"an engine that shares another engine's weights needs a context size (a nonzero -c, or "
                          "--kv-unified-per-slot without -c 0)",
                          false};
    }
    return std::nullopt;
}
