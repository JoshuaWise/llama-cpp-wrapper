#include "backend.h"

#include "ggml-backend.h"
#include "llama.h"

#include <dlfcn.h>
#include <stdlib.h>

#include <mutex>
#include <stdexcept>

// The directory containing this addon's own file (absolute, symlinks resolved), set once by backend_locate().
static std::string addon_dir;

void backend_locate() {
    Dl_info info;
    if (dladdr(reinterpret_cast<void *>(&backend_locate), &info) == 0 || info.dli_fname == nullptr) {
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

void backend_init() {
    static std::once_flag once;
    std::call_once(once, [] {
        ggml_backend_load_all_from_path(addon_dir.c_str());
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
