#pragma once

#include <napi.h>

// Registers the Engine class on the module's exports, and the cleanup hook that closes this environment's engines
// before it shuts down.
void engine_init(Napi::Env env, Napi::Object exports);
