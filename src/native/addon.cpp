#include "backend.h"
#include "engine.h"

#include "build-info.h"
#include "ggml-backend.h"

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

// The memory of each GPU device, in bytes: [{ name, free, total }]. Tests use it to check where weights live. With no
// engine loaded, each call loads the backends and frees them again.
static Napi::Value device_memory(const Napi::CallbackInfo & info) {
    struct backend_reference {
        backend_reference() { backend_acquire(); }
        ~backend_reference() { backend_release(); }
    } backend;
    Napi::Array result = Napi::Array::New(info.Env());
    for (size_t i = 0; i < ggml_backend_dev_count(); i++) {
        ggml_backend_dev_t dev = ggml_backend_dev_get(i);
        const auto type = ggml_backend_dev_type(dev);
        if (type != GGML_BACKEND_DEVICE_TYPE_GPU && type != GGML_BACKEND_DEVICE_TYPE_IGPU) {
            continue;
        }
        size_t free = 0;
        size_t total = 0;
        ggml_backend_dev_memory(dev, &free, &total);
        Napi::Object entry = Napi::Object::New(info.Env());
        entry.Set("name", Napi::String::New(info.Env(), ggml_backend_dev_name(dev)));
        entry.Set("free", Napi::Number::New(info.Env(), static_cast<double>(free)));
        entry.Set("total", Napi::Number::New(info.Env(), static_cast<double>(total)));
        result.Set(result.Length(), entry);
    }
    return result;
}

static Napi::Object init(Napi::Env env, Napi::Object exports) {
    backend_locate();
    const std::string build = "b" + std::to_string(llama_build_number()) + " (" + llama_commit() + ")";
    exports.Set("llamaCppBuild", Napi::String::New(env, build));
    exports.Set("ping", Napi::Function::New(env, ping, "ping"));
    exports.Set("deviceMemory", Napi::Function::New(env, device_memory, "deviceMemory"));
    engine_init(env, exports);
    return exports;
}

NODE_API_MODULE(llama_cpp_wrapper, init)
