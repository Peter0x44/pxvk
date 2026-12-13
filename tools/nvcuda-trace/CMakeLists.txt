cmake_minimum_required(VERSION 3.20)

project(pxvk_nvcuda_trace LANGUAGES C)

if(NOT WIN32)
    message(FATAL_ERROR "pxvk-nvcuda-trace is a Windows-only DLL")
endif()
# Built with a 32-bit (i686) or 64-bit (x86_64) MinGW compiler, to match the
# traced program.

find_path(
    CUDA_DRIVER_INCLUDE_DIR
    NAMES cuda.h
    HINTS
        "$ENV{CUDA_PATH}/include"
        "C:/Program Files/NVIDIA GPU Computing Toolkit/CUDA/v13.3/include"
    REQUIRED
)

add_library(
    nvcuda
    SHARED
    src/launch_params.c
    src/nvcuda_trace.c
    src/capture.c
)
target_include_directories(
    nvcuda
    PRIVATE
        "${CUDA_DRIVER_INCLUDE_DIR}"
        "${CMAKE_CURRENT_SOURCE_DIR}/src"
)
target_compile_features(nvcuda PRIVATE c_std_11)
target_compile_definitions(nvcuda PRIVATE _WIN32_WINNT=0x0601)
target_compile_options(nvcuda PRIVATE -Wall -Wextra -Wno-cast-function-type)
target_link_options(nvcuda PRIVATE -static-libgcc -Wl,--kill-at)
set_target_properties(nvcuda PROPERTIES PREFIX "" OUTPUT_NAME "nvcuda")

add_executable(pxvk-trace src/launcher.c)
target_compile_features(pxvk-trace PRIVATE c_std_11)
target_compile_definitions(pxvk-trace PRIVATE _WIN32_WINNT=0x0601)
target_compile_options(pxvk-trace PRIVATE -Wall -Wextra -Wpedantic)
target_link_options(pxvk-trace PRIVATE -static-libgcc -municode)

include(CTest)
if(BUILD_TESTING)
    add_executable(
        launch_params_test
        src/launch_params.c
        tests/launch_params_test.c
    )
    target_include_directories(launch_params_test PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/src")
    target_compile_features(launch_params_test PRIVATE c_std_11)
    target_compile_options(launch_params_test PRIVATE -Wall -Wextra -Wpedantic)
    target_link_options(launch_params_test PRIVATE -static-libgcc)
    add_test(NAME launch_params COMMAND launch_params_test)
    add_executable(injected_smoke tests/injected_smoke.c)
    target_compile_features(injected_smoke PRIVATE c_std_11)
    target_compile_definitions(injected_smoke PRIVATE _WIN32_WINNT=0x0601)
    target_compile_options(injected_smoke PRIVATE -Wall -Wextra -Wpedantic)
    target_link_options(injected_smoke PRIVATE -static-libgcc)
    add_test(
        NAME launcher_smoke
        COMMAND
            pxvk-trace
            --output "${CMAKE_CURRENT_BINARY_DIR}/launcher-smoke-output"
            --
            "$<TARGET_FILE:injected_smoke>"
    )
    add_executable(array_smoke tests/array_smoke.c)
    target_include_directories(array_smoke PRIVATE "${CUDA_DRIVER_INCLUDE_DIR}")
    target_compile_features(array_smoke PRIVATE c_std_11)
    target_compile_definitions(array_smoke PRIVATE _WIN32_WINNT=0x0601)
    target_compile_options(array_smoke PRIVATE -Wall -Wextra)
    target_link_options(array_smoke PRIVATE -static-libgcc)
    target_link_libraries(array_smoke PRIVATE d3d11 dxgi)
    add_test(
        NAME array_smoke
        COMMAND
            pxvk-trace
            --output "${CMAKE_CURRENT_BINARY_DIR}/array-smoke-output"
            --
            "$<TARGET_FILE:array_smoke>"
    )
    if(CMAKE_SIZEOF_VOID_P EQUAL 8)
        # Leaves captures for pxvk-replay in capture-smoke-output.
        add_executable(capture_smoke tests/capture_smoke.c)
        target_include_directories(capture_smoke PRIVATE "${CUDA_DRIVER_INCLUDE_DIR}")
        target_compile_features(capture_smoke PRIVATE c_std_11)
        target_compile_definitions(capture_smoke PRIVATE _WIN32_WINNT=0x0601)
        target_compile_options(capture_smoke PRIVATE -Wall -Wextra -Wno-cast-function-type)
        target_link_options(capture_smoke PRIVATE -static-libgcc)
        add_test(
            NAME capture_smoke
            COMMAND
                pxvk-trace
                --output "${CMAKE_CURRENT_BINARY_DIR}/capture-smoke-output"
                --
                "$<TARGET_FILE:capture_smoke>"
        )
        set_tests_properties(
            capture_smoke
            PROPERTIES ENVIRONMENT "PXVK_CAPTURE_KERNEL=*;PXVK_CAPTURE_RERUNS=3"
        )
    endif()
endif()
