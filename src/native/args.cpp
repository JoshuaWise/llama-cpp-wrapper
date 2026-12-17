#include "args.h"

#include "gpu.h"

#include "arg.h"
#include "common.h"
#include "server-context.h"

#include <algorithm>
#include <iterator>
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

// The flag of a setting that applies where a model is loaded, if one is set; checked on the parsed params, so that
// environment variables are caught too.
static std::optional<std::string> model_setting(const common_params & params) {
    const common_params defaults{};
    const auto & draft = params.speculative.draft;
    const std::vector<std::pair<bool, const char *>> settings = {
        {!params.model.path.empty() || is_remote(params.model) || !params.model.shards.empty(), "-m (or another model source)"},
        {!params.kv_overrides.empty(), "--override-kv"},
        // the list is padded with empty entries
        {std::any_of(params.tensor_buft_overrides.begin(), params.tensor_buft_overrides.end(),
                     [](const llama_model_tensor_buft_override & o) { return o.pattern != nullptr; }),
         "--override-tensor (or --cpu-moe)"},
        {params.load_mode != defaults.load_mode, "--load-mode"},
        {params.lazy_mode != defaults.lazy_mode, "--lazy-mode"},
        {params.check_tensors, "--check-tensors"},
        {params.no_extra_bufts != defaults.no_extra_bufts, "--repack"},
        {params.no_host, "--no-host"},
        {!params.devices.empty(), "--device"},
        {params.split_mode != defaults.split_mode, "--split-mode"},
        {params.main_gpu != defaults.main_gpu, "--main-gpu"},
        {std::any_of(std::begin(params.tensor_split), std::end(params.tensor_split), [](float f) { return f != 0.0f; }), "--tensor-split"},
        {!params.fit_params_target.empty() && params.fit_params_target != defaults.fit_params_target, "--fit-target"},
        // -c 0 sets it to UINT32_MAX
        {params.fit_params_min_ctx != defaults.fit_params_min_ctx && (uint32_t)params.fit_params_min_ctx != UINT32_MAX,
         "--fit-ctx"},
        {!params.lora_adapters.empty(), "--lora"},
        {!params.control_vectors.empty(), "--control-vector"},
        {!params.mmproj.path.empty() || is_remote(params.mmproj), "--mmproj"},
        {params.load_mtp, "--nextn"},
        {params.speculative.types != defaults.speculative.types || !draft.mparams.path.empty() || is_remote(draft.mparams),
         "speculative decoding (--spec-type, --model-draft, --mtp, ...)"},
    };
    for (const auto & [set, flag] : settings) {
        if (set) {
            return flag;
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
    if (!common_params_parse_no_exit((int)argv.size(), argv.data(), params, LLAMA_EXAMPLE_SERVER, error)) {
        return args_error{first_line(error), false};
    }
    if (shared_model != nullptr) {
        if (auto flag = model_setting(params)) {
            return args_error{*flag + " can't be set on an engine that shares another engine's weights (in its args, "
                                      "LLAMA_ARG_* variables or a llama.cpp config file): the model is already loaded "
                                      "with that engine's settings",
                              false};
        }
        params.model.path = *shared_model;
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
        return args_error{"an engine that shares another engine's weights needs a context size (-c)", false};
    }
    return std::nullopt;
}
