#pragma once

#include "server-context.h"

#include <string>

// A route handler of llama.cpp's server, as a member of server_routes.
using route_handler = server_http_context::handler_t server_routes::*;

// The server_routes member for a route name (e.g. "chat_completions"), or nullptr if there's no such route.
route_handler find_route(const std::string & name);
