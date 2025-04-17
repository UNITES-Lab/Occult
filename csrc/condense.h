#include <assert.h>
#include <cstdint>
#include <stdio.h>
#include <stdlib.h>
#include <float.h>
#include <vector>
#include <algorithm>
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <mma.h>
#include <torch/types.h>
#include <torch/extension.h>
#include <c10/cuda/CUDAStream.h>

using namespace nvcuda;

#define WARP_SIZE 32
#define DEVICE_INLINE __device__ inline
#define HOST_DEVICE_INLINE __device__ __host__ inline
#define CP_ASYNC_COMMIT_GROUP() asm volatile("cp.async.commit_group;\n" ::)
#define CP_ASYNC_WAIT_GROUP(n) asm volatile("cp.async.wait_group %0;\n" ::"n"(n))
// ca(cache all, L1 + L2): support 4, 8, 16 bytes, cg(cache global, L2): only support 16 bytes.
#define CP_ASYNC_CA(dst, src, bytes) asm volatile("cp.async.ca.shared.global.L2::128B [%0], [%1], %2;\n" ::"r"(dst), "l"(src), "n"(bytes))
#define CP_ASYNC_CG(dst, src, bytes) asm volatile("cp.async.cg.shared.global.L2::128B [%0], [%1], %2;\n" ::"r"(dst), "l"(src), "n"(bytes))
// Only Support X and W with row-major to adapt to torch

HOST_DEVICE_INLINE 
int div_ceil(int a, int b) { return (a % b != 0) ? (a / b + 1) : (a / b); }


// --------------------- PyTorch bindings for custom kernel -----------------------
#define STRINGFY(str) #str
#define TORCH_BINDING_COMMON_EXTENSION(func)   \
  m.def(STRINGFY(func), &func, STRINGFY(func));

#define CHECK_TORCH_TENSOR_DTYPE(T, th_type)                 \
if(((T).options().dtype() != (th_type))) {                   \
  std::cout << "Tensor Info:" << (T).options() << std::endl; \
  throw std::runtime_error("values must be "#th_type);       \
}


#define CUDA_CALL(code)					    \
  do {                                                      \
    cudaError_t status = code;                              \
    std::string err = cudaGetErrorString(status);           \
    TORCH_CHECK(status == cudaSuccess, err);		    \
  } while (0)

namespace occult {

template <typename T>
__global__ void __launch_bounds__(128) 
brim_condense_kernel(
    int16_t* exps_list, int* tiles_sfd, int* tiles_epd, T* tiles_w,
    const int* brim, const T* brim_w,
    const int* exp_bounds,
    int num_sfd_tokens,
    int stride_exps_list,
    int stride_tiles_sfd_0, int stride_tiles_sfd_1,
    int stride_tiles_epd_0, int stride_tiles_epd_1,
    int stride_tiles_w_0, int stride_tiles_w_1,
    int stride_brim_0, int stride_brim_1,
    int stride_brim_w_0, int stride_brim_w_1,
    int stride_exp_bounds
) {
    const int tid = threadIdx.x; // thread idx 0 ~ 127
    const int16_t eid = blockIdx.x; // expert idx 
    const int num_tiles = div_ceil(num_sfd_tokens, 128);
    
    __shared__ int read_brim_buffer[128], 
        write_sfd_buffer[2][128], write_epd_buffer[2][128];
    __shared__ T read_brim_w_buffer[128], write_w_buffer[2][128];

    int write_gmem_row_idx = 
        eid > 0 ? exp_bounds[(eid - 1) * stride_exp_bounds] : 0;
    int write_smem_row_idx = 0;
    int write_smem_col_idx = 0;
    bool write_ready = false;

    for (int k = 0; k < num_tiles; k += 1) {
      // Load brim and brim_w
      if (k * 128 + tid < num_sfd_tokens) {
        read_brim_buffer[tid] = 
          brim[(k * 128 + tid) * stride_brim_0 + eid * stride_brim_1];
        read_brim_w_buffer[tid] = 
          brim_w[(k * 128 + tid) * stride_brim_w_0 + eid * stride_brim_w_1];
      } else {
        read_brim_buffer[tid] = -1;
      }
      __syncthreads();

      // Process using 1 thread
      for (int i = 0; i < min(128, num_sfd_tokens - k * 128); i += 1) {
        if (read_brim_buffer[i] >= 0) {
          write_sfd_buffer[write_smem_row_idx][write_smem_col_idx] = 
            k * 128 + i;
          write_epd_buffer[write_smem_row_idx][write_smem_col_idx] = 
            read_brim_buffer[i];
          write_w_buffer[write_smem_row_idx][write_smem_col_idx] = 
            read_brim_w_buffer[i];
          write_smem_col_idx += 1;
          if (write_smem_col_idx == 128) {
            write_smem_col_idx = 0;
            write_smem_row_idx = (write_smem_row_idx + 1) % 2;
            write_ready = true;
          }
        }
      }
      __syncthreads();

      // Write back if ready
      if (write_ready) {
        exps_list[write_gmem_row_idx * stride_exps_list] = eid;
        tiles_sfd[write_gmem_row_idx * stride_tiles_sfd_0 + tid * stride_tiles_sfd_1] = 
          write_sfd_buffer[(write_smem_row_idx + 1) % 2][tid];
        tiles_epd[write_gmem_row_idx * stride_tiles_epd_0 + tid * stride_tiles_epd_1] = 
          write_epd_buffer[(write_smem_row_idx + 1) % 2][tid];
        tiles_w[write_gmem_row_idx * stride_tiles_w_0 + tid * stride_tiles_w_1] = 
          write_w_buffer[(write_smem_row_idx + 1) % 2][tid];

        write_gmem_row_idx += 1;
        write_ready = false;
      }
      __syncthreads();
    }

    // Write the last tile back
    if (write_smem_col_idx > 0) {
      if (tid < write_smem_col_idx) {
        exps_list[write_gmem_row_idx] = eid;
        tiles_sfd[write_gmem_row_idx * stride_tiles_sfd_0 + tid * stride_tiles_sfd_1] = 
          write_sfd_buffer[write_smem_row_idx][tid];
        tiles_epd[write_gmem_row_idx * stride_tiles_epd_0 + tid * stride_tiles_epd_1] = 
          write_epd_buffer[write_smem_row_idx][tid];
        tiles_w[write_gmem_row_idx * stride_tiles_w_0 + tid * stride_tiles_w_1] = 
          write_w_buffer[write_smem_row_idx][tid];
      }
    }
}

void brim_condense(
  torch::Tensor exps_list, torch::Tensor tiles_sfd, torch::Tensor tiles_epd, torch::Tensor tiles_w,
  torch::Tensor brim, torch::Tensor brim_w, torch::Tensor exp_bounds
) {
  // Check input tensors
  TORCH_CHECK(exps_list.is_cuda() && tiles_sfd.is_cuda() && tiles_epd.is_cuda() && 
              tiles_w.is_cuda() && brim.is_cuda() && brim_w.is_cuda() && exp_bounds.is_cuda());
  TORCH_CHECK(exps_list.numel() == tiles_sfd.size(0) && exps_list.numel() == tiles_epd.size(0) && 
              exps_list.numel() == tiles_w.size(0));
  TORCH_CHECK(tiles_sfd.size(1) == 128 && tiles_epd.size(1) == 128 && tiles_w.size(1) == 128);
  TORCH_CHECK(brim.size(0) == brim_w.size(0) && brim.size(1) == brim_w.size(1) &&
              brim.size(1) == exp_bounds.numel());

  // const size
  const int num_sfd_tokens = brim.size(0);
  const int num_exps = brim.size(1);

  // const stride
  const int stride_exps_list = exps_list.stride(0);
  const int stride_tiles_sfd_0 = tiles_sfd.stride(0);
  const int stride_tiles_sfd_1 = tiles_sfd.stride(1);
  const int stride_tiles_epd_0 = tiles_epd.stride(0);
  const int stride_tiles_epd_1 = tiles_epd.stride(1);
  const int stride_tiles_w_0 = tiles_w.stride(0);
  const int stride_tiles_w_1 = tiles_w.stride(1);
  const int stride_brim_0 = brim.stride(0);
  const int stride_brim_1 = brim.stride(1);
  const int stride_brim_w_0 = brim_w.stride(0);
  const int stride_brim_w_1 = brim_w.stride(1);
  const int stride_exp_bounds = exp_bounds.stride(0);
  
  dim3 block(128);
  dim3 grid(num_exps);

  switch (brim_w.scalar_type()) {
    case torch::kFloat16:
      brim_condense_kernel<<<grid, block>>>(
        reinterpret_cast<int16_t*>(exps_list.data_ptr()),
        reinterpret_cast<int*>(tiles_sfd.data_ptr()),
        reinterpret_cast<int*>(tiles_epd.data_ptr()),
        reinterpret_cast<half*>(tiles_w.data_ptr()),
        reinterpret_cast<int*>(brim.data_ptr()),
        reinterpret_cast<half*>(brim_w.data_ptr()),
        reinterpret_cast<int*>(exp_bounds.data_ptr()),
        num_sfd_tokens,
        stride_exps_list,
        stride_tiles_sfd_0, stride_tiles_sfd_1,
        stride_tiles_epd_0, stride_tiles_epd_1,
        stride_tiles_w_0, stride_tiles_w_1,
        stride_brim_0, stride_brim_1,
        stride_brim_w_0, stride_brim_w_1,
        stride_exp_bounds
      );
      return;
    case torch::kBFloat16:
      brim_condense_kernel<<<grid, block>>>(
        reinterpret_cast<int16_t*>(exps_list.data_ptr()),
        reinterpret_cast<int*>(tiles_sfd.data_ptr()),
        reinterpret_cast<int*>(tiles_epd.data_ptr()),
        reinterpret_cast<__nv_bfloat16*>(tiles_w.data_ptr()),
        reinterpret_cast<int*>(brim.data_ptr()),
        reinterpret_cast<__nv_bfloat16*>(brim_w.data_ptr()),
        reinterpret_cast<int*>(exp_bounds.data_ptr()),
        num_sfd_tokens,
        stride_exps_list,
        stride_tiles_sfd_0, stride_tiles_sfd_1,
        stride_tiles_epd_0, stride_tiles_epd_1,
        stride_tiles_w_0, stride_tiles_w_1,
        stride_brim_0, stride_brim_1,
        stride_brim_w_0, stride_brim_w_1,
        stride_exp_bounds
      );
      return;
  }
  return;
}

}
