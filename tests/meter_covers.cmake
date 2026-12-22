# Every MPI call in src/ that moves matrix data must have a wrapper in src/meter.cpp, or
# the byte counts are too low without anyone noticing. A call that is new to this list
# makes the test fail until it is wrapped or named below as moving no matrix data.
set(no_matrix_data
  Abort Barrier Comm_free Comm_rank Comm_size Comm_split Dims_create Finalize Init
  Type_commit Type_free Type_vector Win_allocate Win_flush Win_free Win_lock_all Win_sync
  Win_unlock_all Wtime
  Recv          # counted by the sender
  Fetch_and_op  # the counter of the demand split
  Reduce        # times and byte counts, after the clock has stopped
  Gather)       # probe's speeds

file(READ ${SOURCE_DIR}/meter.cpp meter)
file(GLOB sources ${SOURCE_DIR}/*.cpp ${SOURCE_DIR}/*.hpp)
list(REMOVE_ITEM sources ${SOURCE_DIR}/meter.cpp)

set(missing "")
set(found 0)
foreach(source ${sources})
  file(READ ${source} text)
  string(REGEX MATCHALL "[^A-Za-z_]MPI_[A-Z][a-z_]*\\(" calls "${text}")
  foreach(call ${calls})
    string(REGEX REPLACE ".*MPI_([A-Za-z_]+)\\($" "\\1" name "${call}")
    math(EXPR found "${found} + 1")
    if(NOT name IN_LIST no_matrix_data AND NOT meter MATCHES "\nint MPI_${name}\\(")
      list(APPEND missing "MPI_${name} (${source})")
    endif()
  endforeach()
endforeach()

if(found EQUAL 0)
  message(FATAL_ERROR "no MPI calls found in ${SOURCE_DIR}")
endif()
if(missing)
  message(FATAL_ERROR "no wrapper in meter.cpp for: ${missing}")
endif()
