#include "routes.h"

#include <map>

route_handler find_route(const std::string & name) {
    static const std::map<std::string, route_handler> routes = {
        {"chat_completions", &server_routes::post_chat_completions},
        {"completions", &server_routes::post_completions},
        {"chat_completions_count_tokens", &server_routes::post_chat_completions_tok},
        {"apply_template", &server_routes::post_apply_template},
        {"tokenize", &server_routes::post_tokenize},
        {"detokenize", &server_routes::post_detokenize},
        {"embeddings", &server_routes::post_embeddings_oai},
        {"control", &server_routes::post_control},
        {"props", &server_routes::get_props},
        {"slots", &server_routes::get_slots},
    };
    const auto it = routes.find(name);
    return it == routes.end() ? nullptr : it->second;
}
