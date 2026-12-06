#include <cuda/functional>

__host__ __device__ int reduction_functors(int lhs, int rhs) {
    return cuda::maximum<>{}(lhs, rhs) - cuda::minimum<>{}(lhs, rhs);
}

__global__ void reduction_functors_kernel(int* result) {
    *result = reduction_functors(-3, 7);
}
