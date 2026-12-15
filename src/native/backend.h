#pragma once

#include <string>
#include <vector>

// Initializes llama.cpp once per process and loads the dynamically loadable ggml backends from the directory that
// contains this addon. Safe to call repeatedly and from any thread.
void backend_init();

// Names of the ggml backends registered after backend_init().
std::vector<std::string> backend_names();
