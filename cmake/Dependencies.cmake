# --- nlohmann/json (internal header parser; never included by public headers) ---
if(TARGET nlohmann_json::nlohmann_json)
    message(STATUS "nlohmann_json: existing target")
else()
    find_package(nlohmann_json 3.10 QUIET)
    if(nlohmann_json_FOUND)
        message(STATUS "nlohmann_json: ${nlohmann_json_VERSION} (system package)")
    else()
        message(STATUS "nlohmann_json: system package not found; fetching v3.12.0")
        include(FetchContent)
        set(JSON_SystemInclude ON CACHE INTERNAL "")
        FetchContent_Declare(nlohmann_json
            URL https://github.com/nlohmann/json/releases/download/v3.12.0/json.tar.xz
            URL_HASH SHA256=42f6e95cad6ec532fd372391373363b62a14af6d771056dbfc86160e6dfff7aa
            DOWNLOAD_EXTRACT_TIMESTAMP TRUE
        )
        FetchContent_MakeAvailable(nlohmann_json)
    endif()
endif()

# --- LibTorch adapter (optional) ---
if(STIO_WITH_TORCH)
    find_package(Torch REQUIRED)
    message(STATUS "Torch: ${TORCH_VERSION} (${Torch_DIR})")
endif()

# --- GoogleTest (tests only) ---
if(STIO_BUILD_TESTS)
    find_package(GTest QUIET)
    if(GTest_FOUND)
        message(STATUS "GoogleTest: system package")
    else()
        message(STATUS "GoogleTest: system package not found; fetching release-1.12.1")
        include(FetchContent)
        FetchContent_Declare(googletest
            GIT_REPOSITORY https://github.com/google/googletest.git
            GIT_TAG release-1.12.1
            GIT_SHALLOW TRUE
        )
        set(gtest_force_shared_crt ON CACHE BOOL "" FORCE)
        FetchContent_MakeAvailable(googletest)
    endif()
endif()

# --- Python interpreter for interoperability tests (optional) ---
set(STIO_PYTHON_EXECUTABLE "" CACHE FILEPATH "Python interpreter for interoperability tests (auto-detected if empty)")
if(STIO_BUILD_TESTS AND NOT STIO_PYTHON_EXECUTABLE)
    find_package(Python3 COMPONENTS Interpreter QUIET)
    if(Python3_Interpreter_FOUND)
        set(STIO_PYTHON_EXECUTABLE "${Python3_EXECUTABLE}")
    endif()
endif()
