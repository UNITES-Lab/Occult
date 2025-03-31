#include <assert.h>
#include <cstdint>
#include <cub/cub.cuh>
#include <c10/util/Half.h>
#include <c10/util/BFloat16.h>
#include <c10/cuda/CUDAStream.h>
#include <torch/extension.h>
#include <ATen/native/cuda/KernelUtils.cuh>

#define CUDA_CALL(code)					    \
  do {                                                      \
    cudaError_t status = code;                              \
    std::string err = cudaGetErrorString(status);           \
    TORCH_CHECK(status == cudaSuccess, err);		    \
  } while (0)

#define MAX_DEVICES 64
#define MAX_EXPERTS_PER_DEVICE 128 // Equals to max number of threads per block
#define MAX_TOP_K 64
#define MAX_QUALIFIED_DEVICES 8

namespace occult {
namespace rerout {

template <int kThreadsPerBlock>
__global__ void __launch_bounds__(kThreadsPerBlock)
  ReRoutingTopkKernel(
    short * __restrict__ selected_experts,
    const short * __restrict__ sorted_experts,
    const short * __restrict__ local_experts,
    int num_devices,
    int num_experts_per_device,
    int max_devices_per_tok,
    int num_tokens,
    int num_experts,
    int top_k) {
  int tok_idx = blockIdx.x * blockDim.x + threadIdx.x;

  __shared__ short loc_exps[MAX_DEVICES][MAX_EXPERTS_PER_DEVICE];

  // Load from local_experts
  if (threadIdx.x < num_experts_per_device) {
    for (int d = 0; d < num_devices; d += 1) {
        loc_exps[d][threadIdx.x] = local_experts[d * num_experts_per_device + threadIdx.x];
    }
  }
  __syncthreads();

  if (tok_idx < num_tokens) {
    short Qualified_Devices[MAX_QUALIFIED_DEVICES];
    short num_qualified_devices = 0;
    bool stop_flag = false;

    for (int i = 0; i < top_k; i += 1) {
      if (stop_flag == true)
          break;
      short this_exp = sorted_experts[tok_idx * num_experts + i];
      // Search for the device index of the original top-k experts
      for (int j = 0; j < num_devices * num_experts_per_device; j += 1) {
          if (this_exp == loc_exps[j / num_experts_per_device][j % num_experts_per_device]) {
              if (num_qualified_devices == 0) {
                  Qualified_Devices[num_qualified_devices] = j / num_experts_per_device;
                  num_qualified_devices += 1;
                  if (num_qualified_devices == max_devices_per_tok)
                      stop_flag = true;
                  break;
              } else {
                  // Traverse Qualified_Devices to search whether this device index is in it
                  for (int k = 0; k < num_qualified_devices; k += 1) {
                      if (Qualified_Devices[k] == j / num_experts_per_device) {
                          break;
                      }
                  }
                  Qualified_Devices[num_qualified_devices] = j / num_experts_per_device;
                  num_qualified_devices += 1;
                  if (num_qualified_devices == max_devices_per_tok)
                      stop_flag = true;
                  break;
              }
          }
      }
    }

    short ctr = 0;
    bool stop_flag_2 = false;
    for (int i = 0; i < num_experts; i += 1) {
      if (stop_flag_2 == true)
          break;
      short this_exp = sorted_experts[tok_idx * num_experts + i];
      // Search for the device index of this expert
      for (int j = 0; j < num_devices * num_experts_per_device; j += 1) {
          if (this_exp == loc_exps[j / num_experts_per_device][j % num_experts_per_device]) {
              // Check whether it is a qualified expert
              for (int k = 0; k < num_qualified_devices; k += 1) {
                  if (Qualified_Devices[k] == j / num_experts_per_device) {
                      selected_experts[tok_idx * top_k + ctr] = this_exp;
                      ctr += 1;
                      if (ctr == top_k)
                          stop_flag_2 = true;
                      break;
                  }
              }
              break;
          }
      }
    }
    assert (ctr == top_k);
  }
}

template <typename T, int kThreadsPerBlock>
__global__ void __launch_bounds__(kThreadsPerBlock)
  ReRoutingDistKernel(
    T * __restrict__ weights_distribution,
    const T * __restrict__ unsorted_weights,
    const short * __restrict__ selected_experts,
    const short * __restrict__ sorted_experts,
    int max_devices_per_tok,
    int num_tokens,
    int num_experts,
    int top_k) {
  int tok_idx = blockIdx.x * blockDim.x + threadIdx.x;

  if (tok_idx < num_tokens) {
    // 4 Sets for weights swapping
    short ori_topk[MAX_TOP_K];
    short new_topk[MAX_TOP_K];
    short pulled_in[MAX_TOP_K];
    short moved_out[MAX_TOP_K];

    // Assign for the ori_topk set
    for (int i = 0; i < top_k; i += 1) {
      ori_topk[i] = sorted_experts[tok_idx * num_experts + i];
    }

    // Assign for the new_topk set
    for (int i = 0; i < top_k; i += 1) {
      new_topk[i] = selected_experts[tok_idx * top_k + i];
    }

    // Assign for the pulled_in set and moved_out set
    // Experts in new_topk set and not in ori_topk set are exactly the pulled_in set
    // Experts in ori_topk set and not in new_topk set are exactly the moved_out set
    short ctr_pull = 0;
    for (int i = 0; i < top_k; i += 1) {
      short this_exp_new = new_topk[i];
      // Check whether it is in ori_topk
      bool exist_flag = false;
      for (int j = 0; j < top_k; j += 1) {
          if (ori_topk[j] == this_exp_new) {
              exist_flag = true;
              break;
          }
      }
      if (exist_flag == false) {
          pulled_in[ctr_pull] = this_exp_new;
          ctr_pull += 1;
      }
    }
    short num_movements = ctr_pull;

    short ctr_move = 0;
    for (int i = 0; i < top_k; i += 1) {
      short this_exp_ori = ori_topk[i];
      // Check whether it is in new_topk
      bool exist_flag = false;
      for (int j = 0; j < top_k; j += 1) {
          if (new_topk[j] == this_exp_ori) {
              exist_flag = true;
              break;
          }
      }
      if (exist_flag == false) {
          moved_out[ctr_move] = this_exp_ori;
          ctr_move += 1;
      }
    }
    assert (ctr_move == num_movements);

    bool in_new_topk_flag = false;
    bool in_moved_out_flag = false;
    // Traverse the sorted_experts and write the weights to weights_distribution
    for (int i = 0; i < num_experts; i += 1) {
      short this_exp_sorted = sorted_experts[tok_idx * num_experts + i];
      in_new_topk_flag = false;
      in_moved_out_flag = false;
      // Check whether it is in new_topk
      for (int j = 0; j < top_k; j += 1) {
          if (this_exp_sorted == new_topk[j]) {
              if (in_new_topk_flag == false) {
                  weights_distribution[tok_idx * num_experts + sorted_experts[tok_idx * num_experts + i]] = unsorted_weights[tok_idx * num_experts + ori_topk[j]];
              }
              in_new_topk_flag = true;
          }
      }
      // Check whether it is in moved_out
      for (int j = 0; j < num_movements; j += 1) {
          if (this_exp_sorted == moved_out[j]) {
              if ((in_new_topk_flag == false) && (in_moved_out_flag == false)) {
                  weights_distribution[tok_idx * num_experts + sorted_experts[tok_idx * num_experts + i]] = unsorted_weights[tok_idx * num_experts + pulled_in[j]];
              }
              in_moved_out_flag = true;
          }
      }
      // Otherwise copy the weight
      if ((in_moved_out_flag == false) && (in_new_topk_flag == false)) {
          weights_distribution[tok_idx * num_experts + sorted_experts[tok_idx * num_experts + i]] = unsorted_weights[tok_idx * num_experts + this_exp_sorted];
      }
    }
  }
}

cudaError_t ReRoutingTopk(
    short * __restrict__ selected_experts,
    const short * __restrict__ sorted_experts,
    const short * __restrict__ local_experts,
    int num_devices,
    int num_experts_per_device,
    int max_devices_per_tok,
    int num_tokens,
    int num_experts,
    int top_k,
    cudaStream_t stream) {
  const int kThreadsPerBlock = 128;
  dim3 block_dim(kThreadsPerBlock, 1, 1);
  int num_tok_chunks = std::ceil((float)(num_tokens) / kThreadsPerBlock);
  dim3 grid_dim(num_tok_chunks, 1, 1);
  // A thread is assigned to process a token
  ReRoutingTopkKernel<kThreadsPerBlock><<<
    grid_dim, block_dim, 0, stream>>>(
        selected_experts,
        sorted_experts,
        local_experts,
        num_devices,
        num_experts_per_device,
        max_devices_per_tok,
        num_tokens,
        num_experts,
        top_k);
  return cudaGetLastError();
}

template <typename T>
cudaError_t ReRoutingDist(
        T * __restrict__ weights_distribution,
        const T * __restrict__ unsorted_weights,
        const short * __restrict__ selected_experts,
        const short * __restrict__ sorted_experts,
        int max_devices_per_tok,
        int num_tokens,
        int num_experts,
        int top_k,
        cudaStream_t stream) {
  const int kThreadsPerBlock = 128;
  dim3 block_dim(kThreadsPerBlock, 1, 1);
  int num_tok_chunks = std::ceil((float)(num_tokens) / kThreadsPerBlock);
  dim3 grid_dim(num_tok_chunks, 1, 1);
  // A thread is assigned to process a token
  ReRoutingDistKernel<T, kThreadsPerBlock><<<
    grid_dim, block_dim, 0, stream>>>(
          weights_distribution,
          unsorted_weights,
          selected_experts,
          sorted_experts,
          max_devices_per_tok,
          num_tokens,
          num_experts,
          top_k);
  return cudaGetLastError();
}

}

void rerouting_topk(
    torch::Tensor selected_experts,
    torch::Tensor sorted_experts,
    torch::Tensor local_experts,
    int num_devices,
    int num_experts_per_device,
    int max_devices_per_tok,
    int num_tokens,
    int num_experts,
    int top_k) {
  TORCH_CHECK(selected_experts.is_cuda());
  TORCH_CHECK(selected_experts.ndimension() == 1);
  TORCH_CHECK(selected_experts.scalar_type() == torch::kInt16);
  TORCH_CHECK(selected_experts.numel() == num_tokens * top_k);

  TORCH_CHECK(sorted_experts.is_cuda());
  TORCH_CHECK(sorted_experts.ndimension() == 1);
  TORCH_CHECK(sorted_experts.scalar_type() == torch::kInt16);
  TORCH_CHECK(sorted_experts.numel() == num_tokens * num_experts);

  TORCH_CHECK(local_experts.is_cuda());
  TORCH_CHECK(local_experts.ndimension() == 1);
  TORCH_CHECK(local_experts.scalar_type() == torch::kInt16);
  TORCH_CHECK(local_experts.numel() == num_devices * num_experts_per_device);

  // Exit early if there is no work to do.
  if (selected_experts.numel() == 0) return;

  CUDA_CALL(rerout::ReRoutingTopk(
        selected_experts.data_ptr<short>(),
        sorted_experts.data_ptr<short>(),
        local_experts.data_ptr<short>(),
        num_devices,
        num_experts_per_device,
        max_devices_per_tok,
        num_tokens,
        num_experts,
        top_k,
        c10::cuda::getCurrentCUDAStream()));
}

void rerouting_dist(
    torch::Tensor weights_distribution,
    torch::Tensor unsorted_weights,
    torch::Tensor selected_experts,
    torch::Tensor sorted_experts,
    int max_devices_per_tok,
    int num_tokens,
    int num_experts,
    int top_k) {
  TORCH_CHECK(weights_distribution.is_cuda());
  TORCH_CHECK(weights_distribution.ndimension() == 1);
  TORCH_CHECK(weights_distribution.numel() == num_tokens * num_experts);

  TORCH_CHECK(selected_experts.is_cuda());
  TORCH_CHECK(selected_experts.ndimension() == 1);
  TORCH_CHECK(selected_experts.scalar_type() == torch::kInt16);
  TORCH_CHECK(selected_experts.numel() == num_tokens * top_k);

  TORCH_CHECK(sorted_experts.is_cuda());
  TORCH_CHECK(sorted_experts.ndimension() == 1);
  TORCH_CHECK(sorted_experts.scalar_type() == torch::kInt16);
  TORCH_CHECK(sorted_experts.numel() == num_tokens * num_experts);

  TORCH_CHECK(unsorted_weights.is_cuda());
  TORCH_CHECK(unsorted_weights.ndimension() == 1);
  TORCH_CHECK(unsorted_weights.numel() == num_tokens * num_experts);

  TORCH_CHECK(weights_distribution.scalar_type() == unsorted_weights.scalar_type());

  // Exit early if there is no work to do.
  if (selected_experts.numel() == 0 or weights_distribution.numel() == 0) return;

  switch (weights_distribution.scalar_type()) {
    case torch::kFloat16:
      CUDA_CALL(rerout::ReRoutingDist(
          weights_distribution.data_ptr<c10::Half>(),
          unsorted_weights.data_ptr<c10::Half>(),
          selected_experts.data_ptr<short>(),
          sorted_experts.data_ptr<short>(),
          max_devices_per_tok,
          num_tokens,
          num_experts,
          top_k,
          c10::cuda::getCurrentCUDAStream()));
    case torch::kFloat32:
      CUDA_CALL(rerout::ReRoutingDist(
          weights_distribution.data_ptr<float>(),
          unsorted_weights.data_ptr<float>(),
          selected_experts.data_ptr<short>(),
          sorted_experts.data_ptr<short>(),
          max_devices_per_tok,
          num_tokens,
          num_experts,
          top_k,
          c10::cuda::getCurrentCUDAStream()));
    case torch::kBFloat16:
      CUDA_CALL(rerout::ReRoutingDist(
          weights_distribution.data_ptr<c10::BFloat16>(),
          unsorted_weights.data_ptr<c10::BFloat16>(),
          selected_experts.data_ptr<short>(),
          sorted_experts.data_ptr<short>(),
          max_devices_per_tok,
          num_tokens,
          num_experts,
          top_k,
          c10::cuda::getCurrentCUDAStream()));
  }
}

}