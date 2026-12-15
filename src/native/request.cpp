#include "request.h"

#include "server-common.h"

#include <stdexcept>

// An error response in llama-server's format: {"error": {"code", "message", "type"}}.
static route_response error_response(const std::string & message, error_type type) {
    try {
        json error = format_error_response(message, type);
        return {json_value(error, "code", 500), safe_json_to_str({{"error", error}})};
    } catch (const std::exception &) {
        return {500, R"({"error":{"code":500,"message":"Internal Server Error","type":"server_error"}})"};
    }
}

route_response run_route(server_routes & routes, route_handler handler, const std::string & body,
                         const std::function<bool()> & should_stop,
                         const std::function<void(std::string &&)> & on_chunk) {
    server_http_req req{{}, {}, "", "", body, {}, should_stop};
    server_http_res_ptr res;
    try {
        res = (routes.*handler)(req);
    } catch (const std::invalid_argument & e) {
        return error_response(e.what(), ERROR_TYPE_INVALID_REQUEST);
    } catch (const common_json_error & e) {
        return error_response(e.what(), ERROR_TYPE_INVALID_REQUEST);
    } catch (const std::exception & e) {
        return error_response(e.what(), ERROR_TYPE_SERVER);
    } catch (...) {
        return error_response("unknown error", ERROR_TYPE_SERVER);
    }

    route_response response{res->status, ""};
    try {
        // a stopped non-streamed handler returns an empty response (or an error, if the engine stopped first); a
        // stopped stream just ends
        if (!res->is_stream() && (res->data.empty() || res->status >= 400) && should_stop()) {
            response.stopped_early = true;
        }
        if (res->is_stream()) {
            std::string chunk;
            bool more = true;
            while (more) {
                chunk.clear();
                const bool stop_requested = should_stop();
                more = res->next(chunk);
                // the generator ends with no output when stopped (or with an error event, if the engine stopped while
                // it waited); a stop requested after its final event doesn't count
                if (!more) {
                    const bool error_event = chunk.rfind("data: {\"error\"", 0) == 0;
                    response.stopped_early = stop_requested || ((chunk.empty() || error_event) && should_stop());
                }
                if (!chunk.empty()) {
                    on_chunk(std::move(chunk));
                }
            }
        } else {
            response.body = std::move(res->data);
        }
        res->on_complete();
    } catch (const std::exception & e) {
        response = error_response(e.what(), ERROR_TYPE_SERVER);
    } catch (...) {
        response = error_response("unknown error", ERROR_TYPE_SERVER);
    }
    return response;
}
