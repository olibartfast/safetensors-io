add_library(stio_core STATIC
    dtype.cpp
    format.cpp
    io.cpp
    reader.cpp
    sharding.cpp
    storage.cpp
    tensor.cpp
    writer.cpp
)
add_library(stio::core ALIAS stio_core)
set_target_properties(stio_core PROPERTIES EXPORT_NAME core)
target_compile_features(stio_core PUBLIC cxx_std_20)
target_compile_options(stio_core PRIVATE ${PROJECT_WARNING_FLAGS})
target_include_directories(stio_core
    PUBLIC
        "$<BUILD_INTERFACE:${PROJECT_SOURCE_DIR}/include>"
        "$<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>"
)
# nlohmann/json is only used inside compiled core sources; no public header
# includes it and no link-time dependency is exported to consumers.
target_link_libraries(stio_core PRIVATE $<BUILD_INTERFACE:nlohmann_json::nlohmann_json>)
if(STIO_WITH_TORCH)
    target_compile_options(stio_core PRIVATE ${TORCH_CXX_FLAGS})
endif()

if(STIO_WITH_TORCH)
    add_library(stio_torch STATIC torch.cpp)
    add_library(stio::torch ALIAS stio_torch)
    set_target_properties(stio_torch PROPERTIES EXPORT_NAME torch)
    target_compile_features(stio_torch PUBLIC cxx_std_20)
    target_compile_options(stio_torch PRIVATE ${PROJECT_WARNING_FLAGS} ${TORCH_CXX_FLAGS})
    target_include_directories(stio_torch SYSTEM PUBLIC ${TORCH_INCLUDE_DIRS})
    target_link_libraries(stio_torch PUBLIC stio_core ${TORCH_LIBRARIES})
endif()
