#include "backend.h"
#include "engine.h"

#include "build-info.h"

#include <napi.h>

#include <string>

// Loads the ggml backends (once per process) and returns the names of the registered backends.
static Napi::Value ping(const Napi::CallbackInfo & info) {
    backend_acquire();
    const auto names = backend_names();
    backend_release();
    Napi::Array result = Napi::Array::New(info.Env(), names.size());
    for (size_t i = 0; i < names.size(); i++) {
        result.Set(static_cast<uint32_t>(i), Napi::String::New(info.Env(), names[i]));
    }
    return result;
}

static Napi::Object init(Napi::Env env, Napi::Object exports) {
    backend_locate();
    const std::string build = "b" + std::to_string(llama_build_number()) + " (" + llama_commit() + ")";
    exports.Set("llamaCppBuild", Napi::String::New(env, build));
    exports.Set("ping", Napi::Function::New(env, ping, "ping"));
    engine_init(env, exports);
    return exports;
}

NODE_API_MODULE(llama_cpp_wrapper, init)
