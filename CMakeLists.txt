cmake_minimum_required(VERSION 3.16)
project(mpi_matrix_multiplication LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

option(MATMUL_WERROR "Treat compiler warnings as errors" OFF)
option(MATMUL_NATIVE "Use every instruction of the computer that compiles (-march=native)" ON)

add_compile_options(-Wall -Wextra -Wshadow -Wconversion)
if(MATMUL_WERROR)
  add_compile_options(-Werror)
endif()
if(MATMUL_NATIVE)
  # Without this the packed kernel has 2 doubles per register on x86-64.
  add_compile_options(-march=native)
endif()

# Only the C interface of MPI is used.
set(MPI_CXX_SKIP_MPICXX ON)
find_package(MPI REQUIRED COMPONENTS CXX)

add_library(matmul_core STATIC
  src/blocks.cpp
  src/cannon.cpp
  src/check.cpp
  src/demand.cpp
  src/kernel.cpp
  src/meter.cpp
  src/options.cpp
  src/packed.cpp
  src/rows.cpp
  src/serial.cpp
  src/summa.cpp)
target_include_directories(matmul_core PUBLIC src)
target_link_libraries(matmul_core PUBLIC MPI::MPI_CXX)

add_executable(matmul src/matmul.cpp)
target_link_libraries(matmul PRIVATE matmul_core)

add_executable(probe src/probe.cpp)
target_link_libraries(probe PRIVATE matmul_core)

include(CTest)
if(BUILD_TESTING)
  add_subdirectory(tests)
endif()
