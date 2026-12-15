#pragma once

#include "routes.h"

#include <functional>
#include <string>

// What a route handler responded with. For a streamed response, `body` is empty: the stream went to on_chunk, and an
// error during the stream arrives as its last chunk. `stopped_early` is set if should_stop() ended it before its
// result was complete.
struct route_response {
    int status;
    std::string body;
    bool stopped_early = false;
};

// Runs one route handler to completion on the calling thread, passing each streamed chunk to on_chunk in order.
// The handler stops early once should_stop() returns true. Never throws: exceptions become error responses, exactly
// as llama-server reports them.
route_response run_route(server_routes & routes, route_handler handler, const std::string & body,
                         const std::function<bool()> & should_stop,
                         const std::function<void(std::string &&)> & on_chunk);
