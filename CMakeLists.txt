cmake_minimum_required(VERSION 3.21)
project(safetensors_io VERSION 0.2.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(CMAKE_SOURCE_DIR STREQUAL PROJECT_SOURCE_DIR)
    set(STIO_IS_TOP_LEVEL ON)
else()
    set(STIO_IS_TOP_LEVEL OFF)
endif()

option(STIO_BUILD_TESTS "Build safetensors-io tests" ${STIO_IS_TOP_LEVEL})
option(STIO_BUILD_CLI "Build the stio inspect/verify CLI" ${STIO_IS_TOP_LEVEL})
option(STIO_WITH_TORCH "Build the LibTorch adapter (stio::torch)" OFF)
option(STIO_WERROR "Treat compiler warnings as errors" OFF)
option(STIO_SANITIZERS "Enable AddressSanitizer and UndefinedBehaviorSanitizer" OFF)
option(STIO_BUILD_FUZZERS "Build libFuzzer fuzz targets (requires Clang)" OFF)

set(PROJECT_WARNING_FLAGS
    -Wall -Wextra -Wpedantic -Wshadow -Wnon-virtual-dtor -Wold-style-cast
    -Wcast-align -Wunused -Woverloaded-virtual -Wconversion -Wsign-conversion
    -Wnull-dereference -Wdouble-promotion -Wformat=2 -Wimplicit-fallthrough
)
if(STIO_WERROR)
    list(APPEND PROJECT_WARNING_FLAGS -Werror)
endif()

if(STIO_SANITIZERS)
    add_compile_options(-fsanitize=address,undefined -fno-omit-frame-pointer)
    add_link_options(-fsanitize=address,undefined)
endif()

include(cmake/Dependencies.cmake)

if(STIO_BUILD_TESTS)
    enable_testing()
endif()

add_subdirectory(src)
if(STIO_BUILD_CLI)
    add_subdirectory(apps)
endif()
if(STIO_BUILD_TESTS OR STIO_BUILD_FUZZERS)
    add_subdirectory(tests)
endif()

include(GNUInstallDirs)
include(CMakePackageConfigHelpers)

set(STIO_INSTALL_TARGETS stio_core)
if(STIO_WITH_TORCH)
    list(APPEND STIO_INSTALL_TARGETS stio_torch)
endif()
install(TARGETS ${STIO_INSTALL_TARGETS}
    EXPORT stioTargets
    ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR}
    LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
    RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR}
    INCLUDES DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}
)
if(STIO_BUILD_CLI)
    install(TARGETS stio_cli RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR})
endif()
install(DIRECTORY include/stio DESTINATION ${CMAKE_INSTALL_INCLUDEDIR})
install(EXPORT stioTargets
    FILE stioTargets.cmake
    NAMESPACE stio::
    DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/safetensors-io
)

set(STIO_CONFIG_WITH_TORCH OFF)
if(STIO_WITH_TORCH)
    set(STIO_CONFIG_WITH_TORCH ON)
endif()
configure_package_config_file(
    cmake/safetensors-ioConfig.cmake.in
    "${CMAKE_CURRENT_BINARY_DIR}/safetensors-ioConfig.cmake"
    INSTALL_DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/safetensors-io
)
write_basic_package_version_file(
    "${CMAKE_CURRENT_BINARY_DIR}/safetensors-ioConfigVersion.cmake"
    VERSION ${PROJECT_VERSION}
    COMPATIBILITY SameMajorVersion
)
install(FILES
    "${CMAKE_CURRENT_BINARY_DIR}/safetensors-ioConfig.cmake"
    "${CMAKE_CURRENT_BINARY_DIR}/safetensors-ioConfigVersion.cmake"
    DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/safetensors-io
)
