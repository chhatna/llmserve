cmake_minimum_required(VERSION 3.21)
project(llmserve CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

option(LLMSERVE_SANITIZE "Build with AddressSanitizer + UndefinedBehaviorSanitizer" OFF)
option(LLMSERVE_TSAN "Build with ThreadSanitizer" OFF)
option(LLMSERVE_NATIVE_SIMD "Enable AVX2+FMA on x86_64" ON)
option(LLMSERVE_BUILD_TESTS "Build tests, CLI, and benchmark" ${PROJECT_IS_TOP_LEVEL})

find_package(Threads REQUIRED)

add_library(llmserve_lib
  src/kernels/kernels.cpp
  src/kernels/quantize.cpp
  src/model/model.cpp
  src/model/tokenizer.cpp
  src/runtime/kv_cache.cpp
  src/runtime/sampler.cpp
  src/runtime/scheduler.cpp
  src/server/net.cpp
  src/server/server.cpp
  src/util/mmap.cpp
  src/util/thread_pool.cpp
)
target_include_directories(llmserve_lib PUBLIC include PRIVATE src)
target_link_libraries(llmserve_lib PUBLIC Threads::Threads)
if(WIN32)
  target_link_libraries(llmserve_lib PUBLIC ws2_32)
endif()

if(MSVC)
  target_compile_options(llmserve_lib PRIVATE /W4 /permissive-)
  if(LLMSERVE_NATIVE_SIMD AND CMAKE_SYSTEM_PROCESSOR MATCHES "(AMD64|x86_64)")
    target_compile_options(llmserve_lib PUBLIC /arch:AVX2)
  endif()
else()
  target_compile_options(llmserve_lib PRIVATE -Wall -Wextra -Wpedantic)
  if(LLMSERVE_NATIVE_SIMD AND CMAKE_SYSTEM_PROCESSOR MATCHES "(x86_64|AMD64)")
    target_compile_options(llmserve_lib PUBLIC -mavx2 -mfma)
  endif()
endif()

if(LLMSERVE_SANITIZE)
  target_compile_options(llmserve_lib PUBLIC -fsanitize=address,undefined -fno-omit-frame-pointer)
  target_link_options(llmserve_lib PUBLIC -fsanitize=address,undefined)
endif()
if(LLMSERVE_TSAN)
  target_compile_options(llmserve_lib PUBLIC -fsanitize=thread)
  target_link_options(llmserve_lib PUBLIC -fsanitize=thread)
endif()

if(LLMSERVE_BUILD_TESTS)
  add_executable(llmserve tools/llmserve_main.cpp)
  target_include_directories(llmserve PRIVATE src)
  target_link_libraries(llmserve PRIVATE llmserve_lib)

  add_executable(llmbench tools/llmbench.cpp)
  target_include_directories(llmbench PRIVATE src)
  target_link_libraries(llmbench PRIVATE llmserve_lib)

  add_executable(llmserve_tests
    tests/test_main.cpp
    tests/test_kernels.cpp
    tests/test_tokenizer.cpp
    tests/test_kv_cache.cpp
    tests/test_model_scheduler.cpp
    tests/test_server.cpp
  )
  target_include_directories(llmserve_tests PRIVATE src tests)
  target_link_libraries(llmserve_tests PRIVATE llmserve_lib)

  enable_testing()
  add_test(NAME llmserve_tests COMMAND llmserve_tests)
endif()
