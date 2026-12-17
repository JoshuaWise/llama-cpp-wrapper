#include "args.h"

#include "gpu.h"

#include "arg.h"
#include "common.h"
#include "server-context.h"

#include <mutex>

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

std::optional<args_error> parse_engine_args(const std::vector<std::string> & args, common_params & params) {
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
    return std::nullopt;
}
