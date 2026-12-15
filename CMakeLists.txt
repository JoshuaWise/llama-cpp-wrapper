cmake_minimum_required(VERSION 3.22.1)
project(llama-cpp-wrapper C CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

# Every binary (the addon, llama.cpp's shared libraries, and the dynamically loaded backends) is written to one
# directory and finds its siblings relative to itself, so the directory can be copied anywhere.
set(CMAKE_RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)
set(CMAKE_LIBRARY_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)
set(CMAKE_BUILD_WITH_INSTALL_RPATH ON)
if (APPLE)
    set(CMAKE_INSTALL_RPATH "@loader_path")
    set(CMAKE_INSTALL_NAME_DIR "@rpath")
else()
    set(CMAKE_INSTALL_RPATH "$ORIGIN")
endif()

# cmake-js adds `-undefined dynamic_lookup` (macOS) to every shared library; only the addon needs it (Node's own
# symbols resolve at load time), and llama.cpp's libraries must still fail to link on a missing symbol.
string(REPLACE "-undefined dynamic_lookup" "" CMAKE_SHARED_LINKER_FLAGS "${CMAKE_SHARED_LINKER_FLAGS}")

# Linux: DT_RPATH instead of DT_RUNPATH, so that $ORIGIN takes precedence over LD_LIBRARY_PATH and the addon never
# picks up another llama.cpp installation's libraries.
if (NOT APPLE)
    set(CMAKE_SHARED_LINKER_FLAGS "${CMAKE_SHARED_LINKER_FLAGS} -Wl,--disable-new-dtags")
    set(CMAKE_MODULE_LINKER_FLAGS "${CMAKE_MODULE_LINKER_FLAGS} -Wl,--disable-new-dtags")
endif()

# llama.cpp: build only the libraries the addon needs (the server engine, mtmd, and their dependencies), as shared
# libraries with dynamically loaded backends, and never with download support. These are required by the packaging.
set(BUILD_SHARED_LIBS        ON  CACHE BOOL "" FORCE)
set(GGML_BACKEND_DL          ON  CACHE BOOL "" FORCE)
set(LLAMA_BUILD_COMMON       ON  CACHE BOOL "" FORCE)
set(LLAMA_BUILD_TOOLS        ON  CACHE BOOL "" FORCE)
set(LLAMA_BUILD_SERVER       ON  CACHE BOOL "" FORCE)
set(LLAMA_BUILD_TESTS        OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_EXAMPLES     OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_APP          OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_UI           OFF CACHE BOOL "" FORCE)
set(LLAMA_USE_PREBUILT_UI    OFF CACHE BOOL "" FORCE)
set(LLAMA_CONNECT            OFF CACHE BOOL "" FORCE)
set(LLAMA_OPENSSL            OFF CACHE BOOL "" FORCE)
set(LLAMA_TOOLS_INSTALL      OFF CACHE BOOL "" FORCE)

# Defaults for the published builds (build-native.mjs also passes them explicitly); `npm run build:native -- -DOPTION=value`
# overrides them.
set(GGML_NATIVE              OFF CACHE BOOL "")
# every CPU variant, picked at runtime; ggml supports that on Linux and Apple only
if (APPLE OR CMAKE_SYSTEM_NAME STREQUAL "Linux")
    set(GGML_CPU_ALL_VARIANTS ON CACHE BOOL "")
endif()
set(GGML_OPENMP              OFF CACHE BOOL "")
set(MTMD_VIDEO               ON  CACHE BOOL "")
if (APPLE)
    set(GGML_METAL                ON  CACHE BOOL "")
    set(GGML_METAL_EMBED_LIBRARY  ON  CACHE BOOL "")
    set(GGML_BLAS                 OFF CACHE BOOL "")
else()
    set(GGML_VULKAN               ON  CACHE BOOL "")
endif()

add_subdirectory(deps/llama.cpp EXCLUDE_FROM_ALL)

file(GLOB ADDON_SOURCES CONFIGURE_DEPENDS ${CMAKE_SOURCE_DIR}/src/native/*.cpp)
add_library(llama-cpp-wrapper SHARED ${ADDON_SOURCES} ${CMAKE_JS_SRC})
set_target_properties(llama-cpp-wrapper PROPERTIES
    PREFIX ""
    SUFFIX ".node"
    CXX_VISIBILITY_PRESET hidden
    VISIBILITY_INLINES_HIDDEN ON)
target_include_directories(llama-cpp-wrapper PRIVATE
    ${CMAKE_JS_INC}
    ${CMAKE_SOURCE_DIR}/deps/llama.cpp/tools/server
    ${CMAKE_SOURCE_DIR}/deps/llama.cpp/tools/mtmd
    ${CMAKE_SOURCE_DIR}/deps/llama.cpp)
# NODE_ADDON_API_CPP_EXCEPTIONS_ALL: a C++ exception that reaches a JS callback becomes a JS error instead of
# terminating the process; NODE_API_SWALLOW_UNTHROWABLE_EXCEPTIONS: likewise when the error can't be thrown because the
# environment is shutting down (e.g. a worker being terminated)
target_compile_definitions(llama-cpp-wrapper PRIVATE
    NAPI_VERSION=10 NAPI_CPP_EXCEPTIONS NODE_ADDON_API_CPP_EXCEPTIONS_ALL NODE_API_SWALLOW_UNTHROWABLE_EXCEPTIONS
    NODE_ADDON_API_DISABLE_DEPRECATED)
target_link_libraries(llama-cpp-wrapper PRIVATE server-context ${CMAKE_JS_LIB})
if (APPLE)
    target_link_options(llama-cpp-wrapper PRIVATE -undefined dynamic_lookup)
endif()

# llama.cpp's sanitizer options instrument only its own directories; the addon's threads need it too
foreach(sanitizer ADDRESS THREAD UNDEFINED)
    if (LLAMA_SANITIZE_${sanitizer})
        string(TOLOWER ${sanitizer} flag)
        target_compile_options(llama-cpp-wrapper PRIVATE -fsanitize=${flag} -fno-omit-frame-pointer)
        target_link_options(llama-cpp-wrapper PRIVATE -fsanitize=${flag})
    endif()
endforeach()
