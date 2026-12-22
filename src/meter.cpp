// Every MPI function is also available as PMPI_*, so a program may define MPI_* itself.
// The declarations in mpi.h give these definitions C linkage. MPI_Recv is not here: what
// it receives was already counted by the sender.
#include "meter.hpp"

#include <mpi.h>

namespace {

long long counted = 0;

void count(int elements, MPI_Datatype type) {
    int size = 0;
    PMPI_Type_size(type, &size);  // for a vector type: the bytes of data, without the gaps
    counted += static_cast<long long>(elements) * size;
}

int rank_in(MPI_Comm comm) {
    int rank = 0;
    PMPI_Comm_rank(comm, &rank);
    return rank;
}

bool is_another(int peer, MPI_Comm comm) { return peer != MPI_PROC_NULL && peer != rank_in(comm); }

bool is_another(int target, MPI_Win window) {
    MPI_Group group;
    PMPI_Win_get_group(window, &group);
    int rank = 0;
    PMPI_Group_rank(group, &rank);
    PMPI_Group_free(&group);
    return target != rank;
}

}  // namespace

long long meter_bytes() { return counted; }

int MPI_Send(const void* buffer, int elements, MPI_Datatype type, int to, int tag, MPI_Comm comm) {
    if (is_another(to, comm)) count(elements, type);
    return PMPI_Send(buffer, elements, type, to, tag, comm);
}

int MPI_Sendrecv(const void* out, int out_count, MPI_Datatype out_type, int to, int out_tag,
                 void* in, int in_count, MPI_Datatype in_type, int from, int in_tag, MPI_Comm comm,
                 MPI_Status* status) {
    if (is_another(to, comm)) count(out_count, out_type);
    return PMPI_Sendrecv(out, out_count, out_type, to, out_tag, in, in_count, in_type, from,
                         in_tag, comm, status);
}

// In the three collectives every process but the root counts what it gets or gives.
int MPI_Bcast(void* buffer, int elements, MPI_Datatype type, int root, MPI_Comm comm) {
    if (rank_in(comm) != root) count(elements, type);
    return PMPI_Bcast(buffer, elements, type, root, comm);
}

int MPI_Scatterv(const void* out, const int out_counts[], const int starts[],
                 MPI_Datatype out_type, void* in, int in_count, MPI_Datatype in_type, int root,
                 MPI_Comm comm) {
    if (rank_in(comm) != root) count(in_count, in_type);
    return PMPI_Scatterv(out, out_counts, starts, out_type, in, in_count, in_type, root, comm);
}

int MPI_Gatherv(const void* out, int out_count, MPI_Datatype out_type, void* in,
                const int in_counts[], const int starts[], MPI_Datatype in_type, int root,
                MPI_Comm comm) {
    if (rank_in(comm) != root) count(out_count, out_type);
    return PMPI_Gatherv(out, out_count, out_type, in, in_counts, starts, in_type, root, comm);
}

// One-sided: Get brings data to the caller, Put takes it to the target.
int MPI_Get(void* in, int in_count, MPI_Datatype in_type, int target, MPI_Aint offset,
            int target_count, MPI_Datatype target_type, MPI_Win window) {
    if (is_another(target, window)) count(in_count, in_type);
    return PMPI_Get(in, in_count, in_type, target, offset, target_count, target_type, window);
}

int MPI_Put(const void* out, int out_count, MPI_Datatype out_type, int target, MPI_Aint offset,
            int target_count, MPI_Datatype target_type, MPI_Win window) {
    if (is_another(target, window)) count(out_count, out_type);
    return PMPI_Put(out, out_count, out_type, target, offset, target_count, target_type, window);
}
