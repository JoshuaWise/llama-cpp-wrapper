#include "backend.h"

#include "ggml-backend.h"
#include "llama.h"

#include <dlfcn.h>

#include <mutex>
#include <stdexcept>

// The directory containing this addon's own file, found from one of its symbols so that no path needs to be passed
// in or read from the environment.
static std::string addon_dir() {
    Dl_info info;
    if (dladdr(reinterpret_cast<void *>(&addon_dir), &info) == 0 || info.dli_fname == nullptr) {
        throw std::runtime_error("cannot locate the llama-cpp-wrapper addon file");
    }
    std::string path = info.dli_fname;
    const size_t slash = path.find_last_of('/');
    return slash == std::string::npos ? std::string(".") : path.substr(0, slash);
}

void backend_init() {
    static std::once_flag once;
    std::call_once(once, [] {
        ggml_backend_load_all_from_path(addon_dir().c_str());
        llama_backend_init();
        llama_numa_init(GGML_NUMA_STRATEGY_DISABLED);
    });
}

std::vector<std::string> backend_names() {
    std::vector<std::string> names;
    for (size_t i = 0; i < ggml_backend_reg_count(); i++) {
        names.emplace_back(ggml_backend_reg_name(ggml_backend_reg_get(i)));
    }
    return names;
}
