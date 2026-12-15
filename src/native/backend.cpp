#include "backend.h"

#include "common.h"
#include "ggml-backend.h"
#include "llama.h"

#include <dirent.h>
#include <dlfcn.h>
#include <stdlib.h>

#include <mutex>
#include <stdexcept>

static std::mutex backend_mutex;
static int backend_refs = 0;
static bool backends_loaded = false;
static std::vector<std::string> load_failures;

// The directory containing this addon's own file (absolute, symlinks resolved).
// Written once per process, by the first backend_locate(); every later read
// happens after that call returned.
static std::string addon_dir;
static std::once_flag addon_dir_once;

static void find_addon_dir() {
    Dl_info info;
    if (dladdr(reinterpret_cast<void *>(&find_addon_dir), &info) == 0 || info.dli_fname == nullptr) {
        throw std::runtime_error("cannot locate the llama-cpp-wrapper addon file");
    }
    char * resolved = realpath(info.dli_fname, nullptr);
    if (resolved == nullptr) {
        throw std::runtime_error(std::string("cannot resolve the addon's path: ") + info.dli_fname);
    }
    std::string path = resolved;
    free(resolved);
    addon_dir = path.substr(0, path.find_last_of('/'));
}

void backend_locate() {
    std::call_once(addon_dir_once, find_addon_dir);
}

// Loads the backends from the addon's directory. Finding none at all is an
// error: llama.cpp would otherwise fall back to searching the executable's and
// the current directory.
static void load_backends() {
    ggml_backend_load_all_from_path(addon_dir.c_str());
    if (ggml_backend_reg_count() == 0) {
        throw std::runtime_error("no ggml backend could be loaded from " + addon_dir);
    }
}

// Finds the non-CPU backend libraries in `dir` that aren't loaded and records
// why each one can't be. CPU variants are skipped: ggml loads only the best one
// for the host and ignores the rest on purpose.
static std::vector<std::string> find_load_failures(const std::string & dir) {
    std::vector<std::string> failures;
    DIR * d = opendir(dir.c_str());
    if (d == nullptr) {
        return failures;
    }
    while (dirent * entry = readdir(d)) {
        const std::string name = entry->d_name;
        if (name.rfind("libggml-", 0) != 0 || name.rfind("libggml-base", 0) == 0 || name.rfind("libggml-cpu", 0) == 0) {
            continue;
        }
        const std::string path = dir + "/" + name;
        if (void * loaded = dlopen(path.c_str(), RTLD_NOW | RTLD_NOLOAD)) {
            dlclose(loaded);
            continue;
        }
        void * handle = dlopen(path.c_str(), RTLD_NOW | RTLD_LOCAL);
        if (handle == nullptr) {
            const char * error = dlerror();
            failures.push_back(name + ": " + (error ? error : "unknown error"));
        } else {
            dlclose(handle);
            failures.push_back(name + ": the backend reported that it isn't supported on this system");
        }
    }
    closedir(d);
    return failures;
}

void backend_acquire() {
    std::lock_guard<std::mutex> lock(backend_mutex);
    if (!backends_loaded) {
        common_init(); // as llama-server does: routes llama.cpp's logging through
                       // common_log, which honors
                       // --log-verbosity
        load_backends();
        load_failures = find_load_failures(addon_dir);
        backends_loaded = true;
    }
    if (backend_refs++ == 0) {
        llama_backend_init();
        llama_numa_init(GGML_NUMA_STRATEGY_DISABLED);
    }
}

void backend_release() {
    std::lock_guard<std::mutex> lock(backend_mutex);
    if (--backend_refs == 0) {
        llama_backend_free();
    }
}

std::vector<std::string> backend_names() {
    std::vector<std::string> names;
    for (size_t i = 0; i < ggml_backend_reg_count(); i++) {
        names.emplace_back(ggml_backend_reg_name(ggml_backend_reg_get(i)));
    }
    return names;
}

std::vector<std::string> backend_load_failures() {
    std::lock_guard<std::mutex> lock(backend_mutex);
    return load_failures;
}
