#include "engine.h"

#include "args.h"
#include "backend.h"
#include "build-info.h"
#include "gpu.h"
#include "request.h"
#include "routes.h"

#include "common.h"
#include "log.h"
#include "server-context.h"

#include <atomic>
#include <cstdlib>
#include <memory>
#include <mutex>
#include <optional>
#include <set>
#include <stdexcept>
#include <system_error>
#include <thread>
#include <variant>
#include <vector>

namespace {

// An error reported to JS: rejected promises carry `status` and `type` (llama.cpp's error types, plus "no_gpu_error"
// and "abort") on the Error object.
struct engine_error {
    int status;
    std::string type;
    std::string message;
};

enum class engine_state { created, loading, ready, failed, closing, closed };

// Closes every engine when the process exits; see close_all_at_exit().
void register_exit_handler();

// One in-flight request, shared between the JS-facing handle and the thread running it.
struct request_state {
    std::atomic<bool> stop{false};
    // set with `stop` when the engine closes, as opposed to the caller cancelling
    std::atomic<bool> engine_closing{false};
    // set with `stop` when the caller cancels; takes priority over a close
    std::atomic<bool> cancelled{false};
    std::atomic<bool> done{false};
    std::thread thread;
};

// The number of loaded models, across environments.
std::atomic<int> live_models{0};

// A model the engines on it share: freed, with the backend reference taken for it, once the last of them closes.
struct owned_model {
    llama_model * model = nullptr;

    void own(llama_model * released) {
        model = released;
        live_models++;
    }

    ~owned_model() {
        if (model != nullptr) {
            llama_model_free(model);
            live_models--;
            backend_release();
        }
    }
};

// A loaded model that another engine shares, and the path it was loaded from.
struct shared_weights {
    std::shared_ptr<llama_model> model;
    std::string path;
};

// The response of a request that stopped early: cancelled by the caller, or stopped by the engine closing.
route_response stopped_response(const request_state & request) {
    if (request.engine_closing && !request.cancelled) {
        return {503, R"({"error":{"code":503,"message":"the engine was closed","type":"unavailable_error"}})"};
    }
    return {499, R"({"error":{"code":499,"message":"the request was cancelled","type":"abort"}})"};
}

/*
 * An engine: one model served by llama.cpp's server engine (server_context + server_routes), with a loop thread, a
 * load thread, one thread per request, and a close thread. Every thread except the close thread is joined by close();
 * the close thread, by the main thread. The object outlives all of them: it's owned by the environment's registry
 * until its close completes. The model is shared by the engine that loaded it and the engines created on its weights,
 * and freed by the last of them to close.
 */
class engine_core {
  public:
    // Loads the model, or creates a context on the shared weights if given; runs on the load thread. Returns the
    // engine's metadata as JSON.
    std::variant<std::string, engine_error> load(const std::vector<std::string> & args,
                                                 std::optional<shared_weights> weights);

    // Marks the engine closing, so that loads and requests are refused from now on, and stops a running load and the
    // in-flight requests. Returns the requests, which close() joins. Idempotent.
    std::vector<std::shared_ptr<request_state>> begin_close();

    // Stops and frees everything: cancels a running load, stops requests, terminates the loop, joins those threads,
    // and frees its context, and the model if this engine was the last on it. Runs once, on the close thread or (at environment teardown) the main
    // thread.
    void close();

    std::mutex mutex;
    engine_state state = engine_state::created;           // guarded by mutex
    std::vector<std::shared_ptr<request_state>> requests; // guarded by mutex
    std::atomic<bool> load_abort{false};

    std::thread load_thread;
    std::thread loop_thread;
    std::thread close_thread;

    // Main thread only.
    bool close_started = false;
    std::vector<Napi::Promise::Deferred> close_waiters;

    // Written by the load thread before the engine becomes ready; read by the request and close threads after, and
    // by the main thread under the mutex while the engine is ready.
    common_params params;
    std::shared_ptr<llama_model> model;
    std::unique_ptr<server_context> ctx;
    std::unique_ptr<server_routes> routes;

  private:
    bool holds_backend = false;
};

const engine_error load_aborted{499, "abort", "the load was aborted"};
const engine_error load_closed{503, "unavailable_error", "the engine was closed during the load"};

// The engine metadata the TypeScript layer exposes, from llama.cpp's server metadata.
std::string meta_json(const server_context_meta & meta, const common_params & params) {
    json modalities = json::object();
    modalities["image"] = meta.has_inp_image;
    modalities["audio"] = meta.has_inp_audio;
    modalities["video"] = meta.has_inp_video;
    json j = json::object();
    j["context_size"] = meta.slot_n_ctx;
    j["slots"] = params.n_parallel;
    j["train_context_size"] = meta.model_n_ctx_train;
    j["modalities"] = modalities;
    j["chat_template_caps"] = meta.chat_template_caps;
    return j.dump();
}

std::variant<std::string, engine_error> engine_core::load(const std::vector<std::string> & args,
                                                       std::optional<shared_weights> weights) {
    backend_acquire();
    holds_backend = true;
    register_exit_handler(); // after the GPU driver loaded, so that this exit handler runs before the driver's
    if (auto reason = gpu_unavailable_reason()) {
        return engine_error{500, "no_gpu_error", *reason};
    }
    if (auto error = parse_engine_args(args, params, weights ? &weights->path : nullptr)) {
        if (error->no_gpu) {
            return engine_error{400, "no_gpu_error", error->message};
        }
        return engine_error{400, "invalid_request_error", error->message};
    }
    if (load_abort) {
        return load_aborted;
    }

    params.load_progress_callback = [](float, void * user_data) {
        return !static_cast<engine_core *>(user_data)->load_abort.load();
    };
    params.load_progress_callback_user_data = this;
    ctx = std::make_unique<server_context>();
    routes = std::make_unique<server_routes>(params, *ctx);
    if (weights) {
        model = weights->model;
    }
    bool loaded = false;
    try {
        loaded = ctx->load_model(params, model.get());
    } catch (const std::exception &) {
        // the engine lets go of the weights at once, as on any failed load
        routes.reset();
        ctx.reset();
        model.reset();
        throw;
    }
    if (!loaded) {
        routes.reset();
        ctx.reset();
        const bool shared = model != nullptr;
        model.reset();
        if (load_abort) {
            return load_aborted;
        }
        const std::string context =
            params.n_ctx == 0 ? "the model's training context size" : "context size " + std::to_string(params.n_ctx);
        return engine_error{500, "server_error",
                            (shared ? "failed to create a context on the weights of model '"
                                    : "failed to load model '") +
                                params.model.path + "' with " + context + " (llama.cpp's log has the details)"};
    }
    if (!model) {
        // allocated before the context gives the model up, so that nothing can fail in between
        auto owned = std::make_shared<owned_model>();
        backend_acquire();
        owned->own(ctx->release_model());
        model = std::shared_ptr<llama_model>(owned, owned->model);
    }
    routes->update_meta(*ctx);
    std::string meta = meta_json(ctx->get_meta(), params);

    // a model aborted now is freed after the lock is released (in reverse order of declaration), which can take long
    std::shared_ptr<llama_model> aborted_model;
    std::unique_ptr<server_context> aborted_ctx;
    std::unique_ptr<server_routes> aborted_routes;
    std::lock_guard<std::mutex> lock(mutex);
    if (load_abort) {
        aborted_routes = std::move(routes);
        aborted_ctx = std::move(ctx);
        aborted_model = std::move(model);
        return load_aborted;
    }
    loop_thread = std::thread([this] {
        try {
            ctx->start_loop();
        } catch (const std::exception & e) {
            // waiting requests then fail instead of hanging
            LOG_ERR("llama-cpp-wrapper: the engine loop failed: %s\n", e.what());
            ctx->terminate();
        }
    });
    state = engine_state::ready;
    return meta;
}

std::vector<std::shared_ptr<request_state>> engine_core::begin_close() {
    std::lock_guard<std::mutex> lock(mutex);
    if (state != engine_state::closed) {
        state = engine_state::closing;
    }
    load_abort = true;
    for (auto & request : requests) {
        request->engine_closing = true;
        request->stop = true;
    }
    return requests;
}

void engine_core::close() {
    std::vector<std::shared_ptr<request_state>> stopping = begin_close();
    {
        std::lock_guard<std::mutex> lock(mutex);
        requests.clear();
    }
    if (load_thread.joinable()) {
        load_thread.join();
    }
    if (ctx) {
        ctx->terminate(); // ends the loop, and makes every waiting request fail promptly
    }
    for (auto & request : stopping) {
        if (request->thread.joinable()) {
            request->thread.join();
        }
    }
    if (loop_thread.joinable()) {
        loop_thread.join();
    }
    routes.reset();
    ctx.reset();
    {
        // freed after the lock is released, if this engine was the model's last
        std::shared_ptr<llama_model> released;
        std::lock_guard<std::mutex> lock(mutex);
        released = std::move(model);
    }
    if (holds_backend) {
        backend_release();
        holds_backend = false;
    }
    std::lock_guard<std::mutex> lock(mutex);
    state = engine_state::closed;
}

// Engines of one Node environment (the main thread or a worker); main thread only.
struct env_data {
    std::set<std::shared_ptr<engine_core>> engines;
};

// The instance data of one module instance: owns its env_data, which exit hooks reach through weak references.
struct env_holder {
    std::shared_ptr<env_data> data;
    Napi::FunctionReference engine_class;
};

env_data * env_engines(Napi::Env env) {
    auto * holder = env.GetInstanceData<env_holder>();
    return holder ? holder->data.get() : nullptr;
}

void close_all(env_data * data);

// Every live environment's engines, for the last-resort exit handler: process.exit() skips the environments' cleanup
// hooks, and engine_init's 'exit' listener and process.reallyExit wrapper normally close the engines first. This
// handler runs before the GPU driver's own exit handlers, but after the destructors of statics llama.cpp creates while
// running, so it can't protect an engine that's mid-decode.
std::mutex env_registry_mutex;
std::set<env_data *> env_registry;

void close_all_at_exit() {
    std::lock_guard<std::mutex> lock(env_registry_mutex);
    for (env_data * data : env_registry) {
        close_all(data);
    }
}

void register_exit_handler() {
    static std::once_flag once;
    std::call_once(once, [] { std::atexit(close_all_at_exit); });
}

void forget_env(Napi::Env, env_holder * holder) {
    {
        std::lock_guard<std::mutex> lock(env_registry_mutex);
        env_registry.erase(holder->data.get());
    }
    delete holder;
}

Napi::Value make_error(Napi::Env env, const engine_error & error) {
    Napi::Error e = Napi::Error::New(env, error.message);
    e.Set("status", Napi::Number::New(env, error.status));
    e.Set("type", Napi::String::New(env, error.type));
    return e.Value();
}

// Load completion, delivered to the main thread.

struct load_context {
    Napi::Promise::Deferred deferred;
    Napi::ObjectReference self; // keeps the JS engine object (and so the engine) alive while loading
};
using load_result = std::variant<std::string, engine_error>;

void deliver_load(Napi::Env env, Napi::Function, load_context * context, load_result * data) {
    std::unique_ptr<load_result> result(data);
    if (env == nullptr) {
        return;
    }
    try {
        if (const auto * meta = std::get_if<std::string>(result.get())) {
            context->deferred.Resolve(Napi::String::New(env, *meta));
        } else {
            context->deferred.Reject(make_error(env, std::get<engine_error>(*result)));
        }
    } catch (const Napi::Error &) {
        // the environment can no longer run JavaScript (e.g. a worker that's exiting): nothing to deliver to
    }
}
using load_tsfn = Napi::TypedThreadSafeFunction<load_context, load_result, deliver_load>;

// Request events (streamed chunks, then the final response), delivered to the main thread in order.

struct request_context {
    Napi::Promise::Deferred deferred;
    Napi::ObjectReference self; // keeps the JS engine object alive while the request runs
    Napi::FunctionReference on_chunk;
    Napi::Reference<Napi::Value> callback_error;
    std::shared_ptr<request_state> request;
};
struct request_event {
    bool done;
    std::string chunk;
    route_response response;
};

void deliver_request_event(Napi::Env env, Napi::Function, request_context * context, request_event * data) {
    std::unique_ptr<request_event> event(data);
    if (env == nullptr) {
        return;
    }
    try {
        if (!event->done) {
            if (!context->on_chunk.IsEmpty() && context->callback_error.IsEmpty()) {
                // called through the C API, so that whatever the callback throws (even undefined) is kept as is
                napi_value argv[] = {Napi::String::New(env, event->chunk)};
                napi_value result;
                if (napi_call_function(env, env.Undefined(), context->on_chunk.Value(), 1, argv, &result) ==
                    napi_pending_exception) {
                    // the caller's chunk callback threw: stop the request and reject with what it threw
                    napi_value error;
                    napi_get_and_clear_last_exception(env, &error);
                    context->callback_error = Napi::Reference<Napi::Value>::New(Napi::Value(env, error), 1);
                    context->request->stop = true;
                }
            }
            return;
        }
        if (!context->callback_error.IsEmpty()) {
            context->deferred.Reject(context->callback_error.Value());
            return;
        }
        Napi::Object response = Napi::Object::New(env);
        response.Set("status", Napi::Number::New(env, event->response.status));
        response.Set("body", Napi::String::New(env, event->response.body));
        context->deferred.Resolve(response);
    } catch (const Napi::Error &) {
        // the environment can no longer run JavaScript (e.g. a worker that's exiting): nothing to deliver to
    }
}
using request_tsfn = Napi::TypedThreadSafeFunction<request_context, request_event, deliver_request_event>;

// Queues an event for the main thread. Returns false if the environment is shutting down.
bool post_event(request_tsfn & tsfn, std::unique_ptr<request_event> event) {
    if (tsfn.BlockingCall(event.get()) != napi_ok) {
        return false;
    }
    event.release();
    return true;
}

// Close completion, delivered to the main thread.

struct close_context {
    std::shared_ptr<engine_core> core;
};

void deliver_close(Napi::Env env, Napi::Function, close_context * context, int * data) {
    delete data;
    if (env == nullptr) {
        return;
    }
    auto core = context->core;
    if (core->close_thread.joinable()) {
        core->close_thread.join();
    }
    try {
        for (auto & waiter : core->close_waiters) {
            waiter.Resolve(env.Undefined());
        }
    } catch (const Napi::Error &) {
        // the environment can no longer run JavaScript (e.g. a worker that's exiting): nothing to deliver to
    }
    core->close_waiters.clear();
    if (auto * data = env_engines(env)) {
        data->engines.erase(core);
    }
}
using close_tsfn = Napi::TypedThreadSafeFunction<close_context, int, deliver_close>;

// Starts closing an engine on its close thread, once; main thread only.
void start_close(Napi::Env env, const std::shared_ptr<engine_core> & core) {
    if (core->close_started) {
        return;
    }
    core->close_started = true;
    // refuse new loads and requests right away, not only once the close thread runs
    core->begin_close();
    auto context = std::make_unique<close_context>(close_context{core});
    close_tsfn tsfn;
    try {
        tsfn = close_tsfn::New(env, "llama-cpp-wrapper close", 0, 1, context.get(),
                               [](Napi::Env, void *, close_context * context) { delete context; });
        context.release();
    } catch (const Napi::Error &) {
        // no thread-safe function (the environment is shutting down): close synchronously instead
        core->close();
        for (auto & waiter : core->close_waiters) {
            waiter.Resolve(env.Undefined());
        }
        core->close_waiters.clear();
        return;
    }
    try {
        core->close_thread = std::thread([core = core.get(), tsfn]() mutable {
            core->close();
            auto done = std::make_unique<int>(0);
            if (tsfn.BlockingCall(done.get()) == napi_ok) {
                done.release();
            }
            tsfn.Release();
        });
    } catch (const std::system_error &) {
        // no thread to spare: close on this one, then deliver the result as the close thread would
        core->close();
        auto done = std::make_unique<int>(0);
        if (tsfn.BlockingCall(done.get()) == napi_ok) {
            done.release();
        }
        tsfn.Release();
    }
}

// Closes every engine of an environment that's shutting down, synchronously; its event loop no longer runs.
void close_all(env_data * data) {
    for (const auto & core : data->engines) {
        if (!core->close_started) {
            core->close_started = true;
            core->close();
        }
        if (core->close_thread.joinable()) {
            core->close_thread.join();
        }
    }
    data->engines.clear();
}

/*
 * The JS-facing Engine object:
 *   new Engine()
 *   load(args: string[], weightsFrom?: Engine): Promise<string>
 *                                                resolves with the metadata JSON; with weightsFrom, the engine shares
 *                                                that loaded engine's model
 *   cancelLoad(): void
 *   request(route, body, onChunk?): { promise: Promise<{ status, body }>, cancel(): void }
 *   close(): Promise<void>                       idempotent
 * An engine that's garbage-collected without close() is closed in the background.
 */
class engine_wrap : public Napi::ObjectWrap<engine_wrap> {
  public:
    static Napi::Function define(Napi::Env env) {
        return DefineClass(env, "Engine",
                           {
                               InstanceMethod<&engine_wrap::load>("load"),
                               InstanceMethod<&engine_wrap::cancel_load>("cancelLoad"),
                               InstanceMethod<&engine_wrap::request>("request"),
                               InstanceMethod<&engine_wrap::close>("close"),
                           });
    }

    engine_wrap(const Napi::CallbackInfo & info) : Napi::ObjectWrap<engine_wrap>(info) {
        core = std::make_shared<engine_core>();
        env_engines(info.Env())->engines.insert(core);
    }

    ~engine_wrap() override {
        try {
            start_close(Env(), core);
        } catch (const Napi::Error &) {
            // the environment is shutting down; its cleanup hook closes the engine
        }
    }

  private:
    Napi::Value load(const Napi::CallbackInfo & info) {
        Napi::Env env = info.Env();
        if (!info[0].IsArray()) {
            throw Napi::TypeError::New(env, "load(args): args must be an array of strings");
        }
        Napi::Array array = info[0].As<Napi::Array>();
        std::vector<std::string> args;
        for (uint32_t i = 0; i < array.Length(); i++) {
            Napi::Value arg = array.Get(i);
            if (!arg.IsString()) {
                throw Napi::TypeError::New(env, "load(args): args must be an array of strings");
            }
            args.push_back(arg.As<Napi::String>().Utf8Value());
        }
        const engine_wrap * owner = nullptr;
        if (!info[1].IsUndefined()) {
            const auto * holder = env.GetInstanceData<env_holder>();
            // an object inheriting from an engine is an instance, but wraps none
            void * wrapped = nullptr;
            if (!info[1].IsObject() || !info[1].As<Napi::Object>().InstanceOf(holder->engine_class.Value()) ||
                napi_unwrap(env, info[1], &wrapped) != napi_ok) {
                throw Napi::TypeError::New(env, "load(args, weightsFrom): weightsFrom must be an Engine");
            }
            owner = static_cast<const engine_wrap *>(wrapped);
        }

        auto deferred = Napi::Promise::Deferred::New(env);
        std::optional<shared_weights> weights;
        if (owner != nullptr) {
            std::lock_guard<std::mutex> lock(owner->core->mutex);
            if (owner->core->state != engine_state::ready) {
                const bool closed =
                    owner->core->state == engine_state::closing || owner->core->state == engine_state::closed;
                deferred.Reject(make_error(env, {503, "unavailable_error",
                                                 closed ? "the engine whose weights to share is closed"
                                                        : "the engine whose weights to share isn't loaded"}));
                return deferred.Promise();
            }
            const common_params & shared = owner->core->params;
            if (!shared.lora_adapters.empty() || !shared.control_vectors.empty()) {
                // they apply to a context, not to the weights, so the engine would run without them
                deferred.Reject(make_error(env, {400, "invalid_request_error",
                                                 "an engine loaded with --lora or --control-vector can't share its "
                                                 "weights"}));
                return deferred.Promise();
            }
            if (shared.rope_scaling_type != LLAMA_ROPE_SCALING_TYPE_UNSPECIFIED || shared.rope_freq_scale != 0.0f ||
                shared.yarn_orig_ctx != 0) {
                // RoPE scaling applies to a context too, and YaRN's writes a training context size into the model,
                // from which another context's scaling can't be derived again
                deferred.Reject(make_error(env, {400, "invalid_request_error",
                                                 "an engine loaded with RoPE scaling can't share its weights"}));
                return deferred.Promise();
            }
            weights = shared_weights{owner->core->model, owner->core->params.model.path};
        }
        {
            std::lock_guard<std::mutex> lock(core->mutex);
            if (core->state == engine_state::closing || core->state == engine_state::closed) {
                deferred.Reject(make_error(env, {503, "unavailable_error", "the engine is closed"}));
                return deferred.Promise();
            }
            if (core->state != engine_state::created) {
                deferred.Reject(make_error(env, {500, "server_error", "load() can only be called once"}));
                return deferred.Promise();
            }
            core->state = engine_state::loading;
        }
        auto context =
            std::make_unique<load_context>(load_context{deferred, Napi::Persistent(info.This().As<Napi::Object>())});
        load_tsfn tsfn;
        try {
            tsfn = load_tsfn::New(env, "llama-cpp-wrapper load", 0, 1, context.get(),
                                  [](Napi::Env, void *, load_context * context) { delete context; });
            context.release();
        } catch (const Napi::Error &) {
            std::lock_guard<std::mutex> lock(core->mutex);
            core->state = engine_state::created;
            throw;
        }
        auto run = [core = core.get(), tsfn, args = std::move(args), weights = std::move(weights)]() mutable {
            load_result result;
            try {
                // moved, so that a failed load holds no reference to the weights once it's reported
                result = core->load(args, std::move(weights));
            } catch (const std::exception & e) {
                result = engine_error{500, "server_error", e.what()};
            }
            if (std::holds_alternative<engine_error>(result)) {
                std::lock_guard<std::mutex> lock(core->mutex);
                if (core->state == engine_state::loading) {
                    core->state = engine_state::failed;
                } else if (core->state == engine_state::closing && std::get<engine_error>(result).type == "abort") {
                    result = load_closed;
                }
            }
            auto data = std::make_unique<load_result>(std::move(result));
            if (tsfn.BlockingCall(data.get()) == napi_ok) {
                data.release();
            }
            tsfn.Release();
        };
        try {
            core->load_thread = std::thread(std::move(run));
        } catch (const std::system_error & e) {
            {
                std::lock_guard<std::mutex> lock(core->mutex);
                core->state = engine_state::failed;
            }
            deferred.Reject(make_error(env, {500, "server_error", std::string("cannot start a thread: ") + e.what()}));
            tsfn.Release();
        }
        return deferred.Promise();
    }

    // only a load in progress can be cancelled; a cancel before load() doesn't carry over to it
    void cancel_load(const Napi::CallbackInfo &) {
        std::lock_guard<std::mutex> lock(core->mutex);
        if (core->state == engine_state::loading) {
            core->load_abort = true;
        }
    }

    Napi::Value request(const Napi::CallbackInfo & info) {
        Napi::Env env = info.Env();
        if (!info[0].IsString() || !info[1].IsString() || !(info[2].IsFunction() || info[2].IsUndefined())) {
            throw Napi::TypeError::New(env, "request(route: string, body: string, onChunk?: function)");
        }
        const std::string route = info[0].As<Napi::String>().Utf8Value();
        std::string body = info[1].As<Napi::String>().Utf8Value();
        auto deferred = Napi::Promise::Deferred::New(env);
        Napi::Object handle = Napi::Object::New(env);
        handle.Set("promise", deferred.Promise());

        auto request = std::make_shared<request_state>();
        handle.Set("cancel", Napi::Function::New(env, [request](const Napi::CallbackInfo &) {
                       request->cancelled = true;
                       request->stop = true;
                   }));

        const route_handler handler = find_route(route);
        if (handler == nullptr) {
            deferred.Reject(make_error(env, {404, "not_found_error", "unknown route: " + route}));
            return handle;
        }

        auto context = std::make_unique<request_context>(
            request_context{deferred, Napi::Persistent(info.This().As<Napi::Object>()), {}, {}, request});
        if (info[2].IsFunction()) {
            context->on_chunk = Napi::Persistent(info[2].As<Napi::Function>());
        }

        // threads of finished requests, reaped below and joined on every way out of this function
        struct joiner {
            std::vector<std::shared_ptr<request_state>> requests;
            ~joiner() {
                for (auto & request : requests) {
                    if (request->thread.joinable()) {
                        request->thread.join();
                    }
                }
            }
        } finished;
        {
            std::lock_guard<std::mutex> lock(core->mutex);
            if (core->state != engine_state::ready) {
                const bool closed = core->state == engine_state::closing || core->state == engine_state::closed;
                deferred.Reject(make_error(
                    env, {503, "unavailable_error", closed ? "the engine is closed" : "the engine isn't loaded"}));
                return handle;
            }
            auto tsfn = request_tsfn::New(env, "llama-cpp-wrapper request", 0, 1, context.get(),
                                          [](Napi::Env, void *, request_context * context) { delete context; });
            context.release();
            // reap the threads of finished requests, so a long-lived engine doesn't accumulate them
            auto & requests = core->requests;
            for (auto it = requests.begin(); it != requests.end();) {
                if ((*it)->done) {
                    finished.requests.push_back(std::move(*it));
                    it = requests.erase(it);
                } else {
                    ++it;
                }
            }
            // room to publish the request once its thread runs, which must not fail then
            requests.reserve(requests.size() + 1);
            try {
                request->thread = std::thread([core = core.get(), request, tsfn, handler,
                                               body = std::move(body)]() mutable {
                    const std::function<bool()> should_stop = [&request] { return request->stop.load(); };
                    try {
                        route_response response =
                            run_route(*core->routes, handler, body, should_stop, [&](std::string && chunk) {
                                if (!post_event(tsfn, std::make_unique<request_event>(
                                                          request_event{false, std::move(chunk), {}}))) {
                                    request->stop = true;
                                }
                            });
                        if (response.stopped_early) {
                            response = stopped_response(*request);
                        }
                        post_event(tsfn, std::make_unique<request_event>(request_event{true, "", std::move(response)}));
                    } catch (const std::exception & e) {
                        // settle the promise even so (this can only be an allocation failure)
                        LOG_ERR("llama-cpp-wrapper: request failed: %s\n", e.what());
                        try {
                            route_response error{
                                500, R"({"error":{"code":500,"message":"internal error","type":"server_error"}})"};
                            post_event(tsfn, std::make_unique<request_event>(request_event{true, "", error}));
                        } catch (const std::exception &) {
                            // nothing left to report with
                        }
                    }
                    tsfn.Release();
                    request->done = true;
                });
            } catch (const std::system_error & e) {
                deferred.Reject(
                    make_error(env, {500, "server_error", std::string("cannot start a thread: ") + e.what()}));
                tsfn.Release();
                return handle;
            }
            // published only once its thread runs, so close() always has a thread to join
            requests.push_back(request);
        }
        return handle;
    }

    Napi::Value close(const Napi::CallbackInfo & info) {
        Napi::Env env = info.Env();
        auto deferred = Napi::Promise::Deferred::New(env);
        bool closed;
        {
            std::lock_guard<std::mutex> lock(core->mutex);
            closed = core->state == engine_state::closed;
        }
        if (closed && !core->close_thread.joinable()) {
            deferred.Resolve(env.Undefined());
        } else {
            core->close_waiters.push_back(deferred);
            start_close(env, core);
        }
        return deferred.Promise();
    }

    std::shared_ptr<engine_core> core;
};

// The exit hooks of one Node environment, shared by its module instances (process.dlopen creates one each time).
struct exit_hooks {
    // each instance's engines; expired once the instance is gone
    std::vector<std::weak_ptr<env_data>> instances;
    // process.reallyExit as it was before it was wrapped
    Napi::FunctionReference really_exit;

    void close_all_instances() {
        for (const auto & instance : instances) {
            if (auto data = instance.lock()) {
                close_all(data.get());
            }
        }
    }
};

/*
 * Makes sure this module instance's engines are closed before exit() runs the C++ exit handlers, among them the
 * destructors of llama.cpp's function-local statics (e.g. the Vulkan shader cache) that a running model still uses.
 * process.exit() and uncaught exceptions emit 'exit' first: one listener, prepended so that another listener that
 * throws or exits can't skip it. Every exit path ends in process.reallyExit, which is wrapped too. Both are installed
 * once per Node environment, found through a symbol on `process`, and need no JavaScript to run: in a worker being
 * terminated JavaScript can't, and the environment's cleanup hook closes the engines instead.
 */
void install_exit_hooks(Napi::Env env, const std::shared_ptr<env_data> & data) {
    Napi::Object process = env.Global().Get("process").As<Napi::Object>();
    // versioned, so that another build of this addon loaded alongside never reads this build's exit_hooks
    Napi::Symbol key = Napi::Symbol::For(env, "llama-cpp-wrapper.exit.1 b" + std::to_string(llama_build_number()) +
                                                  " (" + llama_commit() + ")");
    Napi::Value existing = process.Get(key);
    exit_hooks * hooks;
    if (existing.IsExternal()) {
        hooks = existing.As<Napi::External<exit_hooks>>().Data();
    } else {
        hooks = new exit_hooks();
        process.Set(key, Napi::External<exit_hooks>::New(env, hooks, [](Napi::Env, exit_hooks * h) { delete h; }));
        process.Get("prependListener")
            .As<Napi::Function>()
            .Call(process,
                  {Napi::String::New(env, "exit"),
                   Napi::Function::New(env, [hooks](const Napi::CallbackInfo &) { hooks->close_all_instances(); })});
        Napi::Value really_exit = process.Get("reallyExit");
        if (really_exit.IsFunction()) {
            hooks->really_exit = Napi::Persistent(really_exit.As<Napi::Function>());
            process.Set("reallyExit", Napi::Function::New(env, [hooks](const Napi::CallbackInfo & info) {
                            hooks->close_all_instances();
                            std::vector<napi_value> args(info.Length());
                            for (size_t i = 0; i < info.Length(); i++) {
                                args[i] = info[i];
                            }
                            return hooks->really_exit.Call(info.This(), args);
                        }));
        }
    }
    hooks->instances.push_back(data);
}

} // namespace

void engine_init(Napi::Env env, Napi::Object exports) {
    auto data = std::make_shared<env_data>();
    {
        std::lock_guard<std::mutex> lock(env_registry_mutex);
        env_registry.insert(data.get());
    }
    auto * holder = new env_holder{data, {}};
    env.SetInstanceData<env_holder, forget_env>(holder);
    env.AddCleanupHook([raw = data.get()] { close_all(raw); });
    install_exit_hooks(env, data);
    Napi::Function engine_class = engine_wrap::define(env);
    holder->engine_class = Napi::Persistent(engine_class);
    exports.Set("Engine", engine_class);
    // tests check with it when weights are freed
    exports.Set("liveModels", Napi::Function::New(env, [](const Napi::CallbackInfo & info) {
        return Napi::Number::New(info.Env(), live_models.load());
    }, "liveModels"));
}
