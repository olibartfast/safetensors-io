if(STIO_BUILD_TESTS)
    add_executable(stio_tests
        test_dtype.cpp
        test_header.cpp
        test_reader.cpp
        test_writer.cpp
        test_sharding.cpp
    )
    if(STIO_WITH_TORCH)
        target_sources(stio_tests PRIVATE test_torch.cpp)
        target_link_libraries(stio_tests PRIVATE stio::torch)
    endif()
    target_compile_options(stio_tests PRIVATE ${PROJECT_WARNING_FLAGS})
    target_include_directories(stio_tests PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}")
    target_link_libraries(stio_tests PRIVATE stio::core GTest::gtest_main)
    add_test(NAME UnitTests COMMAND stio_tests)

    add_executable(stio_test_tool tools/stio_test_tool.cpp)
    target_compile_options(stio_test_tool PRIVATE ${PROJECT_WARNING_FLAGS})
    target_link_libraries(stio_test_tool PRIVATE stio::core)

    add_executable(stio_write_memory_probe tools/write_memory_probe.cpp)
    target_compile_options(stio_write_memory_probe PRIVATE ${PROJECT_WARNING_FLAGS})
    target_link_libraries(stio_write_memory_probe PRIVATE stio::core)
    add_test(NAME WriteMemoryStreams
        COMMAND stio_write_memory_probe "${CMAKE_CURRENT_BINARY_DIR}/memory_probe.safetensors" 8 32 128
    )
    set_tests_properties(WriteMemoryStreams PROPERTIES TIMEOUT 120)

    if(TARGET stio_cli)
        add_test(NAME CliVersion COMMAND stio_cli --version)
        set_tests_properties(CliVersion PROPERTIES PASS_REGULAR_EXPRESSION "stio 0\\.2\\.0")
        add_test(NAME CliHelp COMMAND stio_cli --help)
        set_tests_properties(CliHelp PROPERTIES PASS_REGULAR_EXPRESSION "inspect")
        add_test(NAME CliVerifyMissing
            COMMAND stio_cli verify "${CMAKE_CURRENT_SOURCE_DIR}/fixtures/does_not_exist.safetensors"
        )
        set_tests_properties(CliVerifyMissing PROPERTIES WILL_FAIL TRUE)
        if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/fixtures/sample.safetensors")
            add_test(NAME CliVerifySample COMMAND stio_cli verify "${CMAKE_CURRENT_SOURCE_DIR}/fixtures/sample.safetensors")
            set_tests_properties(CliVerifySample PROPERTIES PASS_REGULAR_EXPRESSION "OK .*safetensors")
            add_test(NAME CliInspectSampleJson COMMAND stio_cli inspect "${CMAKE_CURRENT_SOURCE_DIR}/fixtures/sample.safetensors" --json)
            set_tests_properties(CliInspectSampleJson PROPERTIES PASS_REGULAR_EXPRESSION "\"tensor_count\": 2")
        endif()
        if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/fixtures/sharded/model.safetensors.index.json")
            add_test(NAME CliVerifySharded
                COMMAND stio_cli verify "${CMAKE_CURRENT_SOURCE_DIR}/fixtures/sharded/model.safetensors.index.json"
            )
            set_tests_properties(CliVerifySharded PROPERTIES PASS_REGULAR_EXPRESSION "sharded safetensors")
            add_test(NAME CliInspectShardedJson
                COMMAND stio_cli inspect "${CMAKE_CURRENT_SOURCE_DIR}/fixtures/sharded/model.safetensors.index.json" --json
            )
            set_tests_properties(CliInspectShardedJson PROPERTIES PASS_REGULAR_EXPRESSION "\"format\": \"sharded-safetensors\"")
        endif()
    endif()

    if(STIO_PYTHON_EXECUTABLE)
        set(STIO_PYTHON_TEST_COMMAND
            "${STIO_PYTHON_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/python/test_roundtrip.py"
            --tool $<TARGET_FILE:stio_test_tool>
            --workdir "${CMAKE_CURRENT_BINARY_DIR}/python_roundtrip"
        )
        if(TARGET stio_cli)
            list(APPEND STIO_PYTHON_TEST_COMMAND --cli $<TARGET_FILE:stio_cli>)
        endif()
        add_test(NAME PythonRoundTrip COMMAND ${STIO_PYTHON_TEST_COMMAND})
        set_tests_properties(PythonRoundTrip PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 120)

        add_test(NAME ExporterUnitTests
            COMMAND "${STIO_PYTHON_EXECUTABLE}" -m unittest discover -s "${PROJECT_SOURCE_DIR}/python/tests" -v
        )
        set_tests_properties(ExporterUnitTests PROPERTIES
            ENVIRONMENT "PYTHONPATH=${PROJECT_SOURCE_DIR}/python"
            TIMEOUT 120
        )
        add_test(NAME ExporterIntegration
            COMMAND "${STIO_PYTHON_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/python/test_exporter_integration.py"
        )
        set_tests_properties(ExporterIntegration PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 300)
    endif()
endif()

if(STIO_BUILD_FUZZERS)
    if(NOT CMAKE_CXX_COMPILER_ID MATCHES "Clang")
        message(FATAL_ERROR "STIO_BUILD_FUZZERS requires Clang (libFuzzer)")
    endif()
    foreach(fuzzer fuzz_safetensors fuzz_index)
        add_executable(${fuzzer} "fuzz/${fuzzer}.cpp")
        target_compile_features(${fuzzer} PRIVATE cxx_std_20)
        target_compile_options(${fuzzer} PRIVATE -fsanitize=fuzzer,address,undefined -fno-omit-frame-pointer)
        target_link_options(${fuzzer} PRIVATE -fsanitize=fuzzer,address,undefined)
        target_link_libraries(${fuzzer} PRIVATE stio::core)
    endforeach()
endif()
