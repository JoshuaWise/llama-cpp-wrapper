#pragma once

#include <optional>
#include <string>
#include <vector>

struct common_params;

// Why an engine's arguments were rejected. `no_gpu` is set when they would run part of the work on the CPU.
struct args_error {
    std::string message;
    bool no_gpu;
};

// Parses an engine's arguments (llama-server's command-line flags, without the program name) into params, exactly as
// llama-server does, then applies the GPU-only placement rules and llama-server's own adjustments.
std::optional<args_error> parse_engine_args(const std::vector<std::string> & args, common_params & params);
