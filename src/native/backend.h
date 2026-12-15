#pragma once

#include <string>
#include <vector>

// Finds the directory containing this addon's own file (from one of its symbols, so no path is passed in or read from
// the environment); backends are loaded from there. Called at every module initialization (each Node environment);
// only the first call in the process does the work, so a relative load path is resolved before the working directory
// can change.
void backend_locate();

// Initializes llama.cpp once per process and loads the dynamically loadable ggml backends from the directory that
// contains this addon. Safe to call repeatedly and from any thread.
void backend_init();

// Names of the ggml backends registered after backend_init().
std::vector<std::string> backend_names();
