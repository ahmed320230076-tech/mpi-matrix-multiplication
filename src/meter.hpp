// Counts the bytes of matrix data that the calling process's MPI calls move to another
// process. The algorithms do not know about it: meter.cpp stands in for the MPI functions
// (MPI's profiling interface) and passes every call on to PMPI_*.
#pragma once

// Bytes counted in this process so far. Take the difference around the code of interest
// and sum it over all processes. Each transfer is counted by exactly one process.
long long meter_bytes();
