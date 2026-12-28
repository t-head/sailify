// CUDA occupancy-calculator API (cuda_occupancy.h spelling).
// Needs PPU SDK >= 2.3.
#include <cuda_occupancy.h>

TEST(occupancy_api, enum_constants) {
    cudaOccFuncAttributes attr;
    attr.partitionedGCConfig = PARTITIONED_GC_OFF;
    attr.shmemLimitConfig = FUNC_SHMEM_LIMIT_DEFAULT;
    int a = CACHE_PREFER_NONE + CACHE_PREFER_L1 + CACHE_PREFER_EQUAL;
    int b = PARTITIONED_GC_ON + PARTITIONED_GC_ON_STRICT;
    int c = PARTITIONED_GC_NOT_SUPPORTED + PARTITIONED_GC_SUPPORTED;
    int d = FUNC_SHMEM_LIMIT_OPTIN + SHAREDMEM_CARVEOUT_DEFAULT;
    int e = SHAREDMEM_CARVEOUT_HALF + SHAREDMEM_CARVEOUT_MAX_L1;
    cudaOccCacheConfig cache = static_cast<cudaOccCacheConfig>(CACHE_PREFER_SHARED);
    cudaOccCarveoutConfig carveout =
        static_cast<cudaOccCarveoutConfig>(SHAREDMEM_CARVEOUT_MAX_SHARED);
    cudaOccFuncShmemConfig shmem = static_cast<cudaOccFuncShmemConfig>(FUNC_SHMEM_LIMIT_OPTIN);
    cudaOccPartitionedGCConfig gc = static_cast<cudaOccPartitionedGCConfig>(PARTITIONED_GC_OFF);
    cudaOccPartitionedGCSupport support =
        static_cast<cudaOccPartitionedGCSupport>(PARTITIONED_GC_SUPPORTED);
    cudaOccError_enum err = (cudaOccError_enum)0;
    cudaOccCacheConfig_enum ce = (cudaOccCacheConfig_enum)0;
    cudaOccCarveoutConfig_enum cv = (cudaOccCarveoutConfig_enum)0;
    cudaOccFuncShmemConfig_enum fs = (cudaOccFuncShmemConfig_enum)0;
    cudaOccLimitingFactor_enum lf = (cudaOccLimitingFactor_enum)0;
    cudaOccPartitionedGCConfig_enum pg = (cudaOccPartitionedGCConfig_enum)0;
    cudaOccPartitionedGCSupport_enum ps = (cudaOccPartitionedGCSupport_enum)0;
    int ver = __CUDA_OCC_MAJOR__ * 100 + __CUDA_OCC_MINOR__;
    int helpers = __occDivideRoundUp(64, 32) + __occMin(64, 32) + __occRoundUp(64, 32);
    EXPECT_GT(a + b + c + d + e + cache + carveout + shmem + gc + support
              + err + ce + cv + fs + lf + pg + ps + ver + helpers, 0);
}

// OCC_LIMIT_* keeps its CUDA spelling here; sailify selects the SDK spelling.
TEST(occupancy_api, limiting_factors) {
    unsigned int limited = OCC_LIMIT_WARPS | OCC_LIMIT_REGISTERS
        | OCC_LIMIT_SHARED_MEMORY | OCC_LIMIT_BLOCKS | OCC_LIMIT_BARRIERS;
    cudaOccLimitingFactor factor = static_cast<cudaOccLimitingFactor>(limited);
    EXPECT_GT(factor, 0);
}
