#pragma once

#include <string>
#include <vector>

// Finds the directory containing this addon's own file (from one of its symbols, so no path is passed in or read from
// the environment); backends are loaded from there. Called at every module initialization (each Node environment);
// only the first call in the process does the work, so a relative load path is resolved before the working directory
// can change.
void backend_locate();

// Takes a reference on llama.cpp's process-wide state, initializing it on the first reference: the ggml backends are
// loaded from the directory containing this addon (once per process), then llama_backend_init() runs. Thread-safe.
void backend_acquire();

// Releases a reference taken by backend_acquire(); the last one runs llama_backend_free().
void backend_release();

// Names of the registered ggml backends.
std::vector<std::string> backend_names();

// The backend libraries in this addon's directory that failed to load, each as "<file>: <reason>".
std::vector<std::string> backend_load_failures();
