# Tests start more processes than there are cores on a small machine.
set(launch ${MPIEXEC_EXECUTABLE} --bind-to none --oversubscribe ${MPIEXEC_NUMPROC_FLAG})

add_executable(test_core test_core.cpp)
target_link_libraries(test_core PRIVATE matmul_core)
add_test(NAME core COMMAND test_core)

# The kernels once as built for this computer, and once for each vector width.
add_executable(test_kernel test_kernel.cpp)
target_link_libraries(test_kernel PRIVATE matmul_core)
add_test(NAME kernel COMMAND test_kernel)
foreach(width 2 4 8)
  add_executable(test_kernel_${width} test_kernel.cpp
    ${PROJECT_SOURCE_DIR}/src/kernel.cpp ${PROJECT_SOURCE_DIR}/src/packed.cpp)
  target_include_directories(test_kernel_${width} PRIVATE ${PROJECT_SOURCE_DIR}/src)
  target_compile_definitions(test_kernel_${width} PRIVATE MATMUL_VECTOR_DOUBLES=${width})
  add_test(NAME kernel_width_${width} COMMAND test_kernel_${width})
endforeach()

add_executable(test_splits test_splits.cpp)
target_link_libraries(test_splits PRIVATE matmul_core)
foreach(processes RANGE 1 9)
  add_test(NAME splits_${processes}
    COMMAND ${launch} ${processes} $<TARGET_FILE:test_splits>)
  # So that ctest -j does not start more processes at once than it was told to.
  set_tests_properties(splits_${processes} PROPERTIES PROCESSORS ${processes})
endforeach()

# matmul with a rows split that gets one element wrong: the program must notice.
add_executable(matmul_wrong ${PROJECT_SOURCE_DIR}/src/matmul.cpp wrong_rows.cpp)
target_link_libraries(matmul_wrong PRIVATE matmul_core)

# matmul with a rows split that works once only: every repeat must be checked, each with a
# cleared c.
add_executable(matmul_lazy ${PROJECT_SOURCE_DIR}/src/matmul.cpp lazy_rows.cpp)
target_link_libraries(matmul_lazy PRIVATE matmul_core)

add_test(NAME program
  COMMAND bash ${CMAKE_CURRENT_SOURCE_DIR}/program.sh
          $<TARGET_FILE:matmul> $<TARGET_FILE:matmul_wrong>
          $<TARGET_FILE:matmul_lazy> $<TARGET_FILE:probe> ${launch})

add_test(NAME meter_covers
  COMMAND ${CMAKE_COMMAND} -DSOURCE_DIR=${PROJECT_SOURCE_DIR}/src
          -P ${CMAKE_CURRENT_SOURCE_DIR}/meter_covers.cmake)

# A mistake in message passing shows as a program that waits for ever.
get_property(all_tests DIRECTORY PROPERTY TESTS)
set_tests_properties(${all_tests} PROPERTIES TIMEOUT 60)

# In a build with AddressSanitizer: Open MPI leaks memory itself, and its hooks into the
# memory allocator ("patcher") crash together with the sanitizer's own.
if(CMAKE_CXX_FLAGS MATCHES "fsanitize=[a-z,]*address")
  set_tests_properties(${all_tests} PROPERTIES
    ENVIRONMENT "ASAN_OPTIONS=detect_leaks=0;OMPI_MCA_memory=^patcher")
endif()
