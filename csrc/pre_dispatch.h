#include <assert.h>
#include <cstdint>
#include <cub/cub.cuh>
#include <c10/util/Half.h>
#include <c10/util/BFloat16.h>
#include <c10/cuda/CUDAStream.h>
#include <torch/extension.h>

#define CUDA_CALL(code)					    \
  do {                                                      \
    cudaError_t status = code;                              \
    std::string err = cudaGetErrorString(status);           \
    TORCH_CHECK(status == cudaSuccess, err);		    \
  } while (0)

namespace occult {
namespace pre_dispatch {

__global__ void PreDispatchCountKernel(
        int * __restrict__ num_tokens_per_device,
        int * __restrict__ token_idx_per_device,
        const short * __restrict__ top_expert,
        const short * __restrict__ global_experts,
        const short * __restrict__ expert_device_bound,
        int num_tokens,
			  int num_experts,
			  int num_devices,
        int top_k) {
  int device_idx = threadIdx.x;
  int loc_tokens_sum = 0;

  for (int i = 0; i < num_tokens; i += 1) {
    for (int j = 0; j < top_k; j += 1) {
      short this_exp = top_expert[i * top_k + j];
      short this_exp_idx = -1;

      // search for the index in `global_experts`
      for (int k = 0; k < num_experts; k += 1) {
        if (global_experts[k] == this_exp) {
          this_exp_idx = k;
          break;
        }
      }
      assert (this_exp_idx >= 0);
      short this_device_idx = -1;

      // search for the index in `expert_device_bound`
      for (int k = 0; k < num_devices; k += 1) {
        if (this_exp_idx < expert_device_bound[k]) {
          this_device_idx = k;
          break;
        }
      }
      assert (this_device_idx >= 0);

      if (this_device_idx == device_idx) {
        token_idx_per_device[device_idx * num_tokens + loc_tokens_sum] = i;
        assert (loc_tokens_sum <= i);
        loc_tokens_sum += 1;
        break;
      }
    }
  }
  num_tokens_per_device[device_idx] = loc_tokens_sum;
}

__global__ void PreDispatch0Kernel(
        int * __restrict__ re_idx_mat,
        const short * __restrict__ top_expert,
        const short * __restrict__ global_experts,
        const short * __restrict__ expert_device_bound,
        int num_tokens,
			  int num_experts,
			  int num_devices,
        int top_k) {
  int tok_idx = blockIdx.x;
  int device_idx = threadIdx.x;

  for (int i = 0; i < top_k; i += 1) {
    short this_exp_idx = top_expert[tok_idx * top_k + i];
    // Search from global_experts to index this expert via expert_device_bound
    for (int j = 0; j < num_experts; j += 1) {
      if (global_experts[j] == this_exp_idx) {
        // Locate the device index and check whether it is exactly this device
        for (int k = 0; k < num_devices; k += 1) {
          if (j < expert_device_bound[k]) {
            if (k == device_idx) 
              re_idx_mat[tok_idx * num_devices + device_idx] = 1;
            break;
          }
        }
        break;
      }
    }
  }
}

__global__ void PreDispatch1Kernel(
        int * __restrict__ re_idx_mat,
        const int * __restrict__ cum_idx_tokens,
        int num_tokens,
        int num_devices) {
  int device_idx = threadIdx.x;
  int tok_sum_this_device = 0;

  if (device_idx > 0)
    tok_sum_this_device = cum_idx_tokens[device_idx - 1];

  for (int i = 0; i < num_tokens; i += 1) {
    if (re_idx_mat[i * num_devices + device_idx] >= 0) {
      re_idx_mat[i * num_devices + device_idx] = tok_sum_this_device;
      tok_sum_this_device += 1;
    }
  }

  assert (tok_sum_this_device == cum_idx_tokens[device_idx]);
}

template <typename T, int kThreadsPerBlock>
__global__ void __launch_bounds__(kThreadsPerBlock)
  PreDispatchAssignReIdxKernel(
        T * __restrict__ x_sfd,
        short * __restrict__ te_sfd,
        T * __restrict__ ew_sfd,
        const T * __restrict__ x,
        const short * __restrict__ te,
        const T * __restrict__ ew,
        const int * __restrict__ re_idx_mat,
        int num_orig_toks, 
        int num_features, 
        int top_k,
        int num_devices) {
  int feat_idx = blockIdx.z * blockDim.x + threadIdx.x;
  int device_idx = blockIdx.y;
  int orig_tok_idx = blockIdx.x;

  assert (device_idx < num_devices);
  assert (orig_tok_idx < num_orig_toks);

  int sfd_tok_idx = re_idx_mat[orig_tok_idx * num_devices + device_idx];

  if ((sfd_tok_idx >= 0) && (feat_idx < num_features + 2 * top_k)) {
    if (feat_idx < num_features) {
      x_sfd[sfd_tok_idx * num_features + feat_idx] = x[orig_tok_idx * num_features + feat_idx];
    } else if (feat_idx < num_features + top_k) {
      te_sfd[sfd_tok_idx * top_k + (feat_idx - num_features)] = \
          te[orig_tok_idx * top_k + (feat_idx - num_features)];
    } else {
      ew_sfd[sfd_tok_idx * top_k + (feat_idx - num_features - top_k)] = \
          ew[orig_tok_idx * top_k + (feat_idx - num_features - top_k)];
    }
  }
}

cudaError_t PreDispatch1(
        int * __restrict__ re_idx_mat,
        const int * __restrict__ cum_idx_tokens,
        int num_tokens,
        int num_devices,
        cudaStream_t stream) {
  dim3 block_dim(num_devices, 1, 1);
  PreDispatch1Kernel<<<1, block_dim, 0, stream>>>(
          re_idx_mat,
          cum_idx_tokens,
          num_tokens,
          num_devices);
  return cudaGetLastError();
}

template <typename T>
cudaError_t PreDispatchAssignReIdx(
        T * __restrict__ x_sfd,
        short * __restrict__ te_sfd,
        T * __restrict__ ew_sfd,
        const T * __restrict__ x,
        const short * __restrict__ te,
        const T * __restrict__ ew,
        const int * __restrict__ re_idx_mat,
        int num_orig_toks, 
        int num_features, 
        int top_k,
        int num_devices,
        cudaStream_t stream) {
  const int kThreadsPerBlock = 128;
  dim3 block_dim(kThreadsPerBlock, 1, 1);
  int num_feat_chunks = std::ceil((float)(num_features + 2 * top_k) / kThreadsPerBlock);
  dim3 grid_dim(num_orig_toks, num_devices, num_feat_chunks);
  PreDispatchAssignReIdxKernel<T, kThreadsPerBlock><<<
    grid_dim, block_dim, 0, stream>>>(
          x_sfd,
          te_sfd,
          ew_sfd,
          x,
          te,
          ew,
          re_idx_mat,
          num_orig_toks,
          num_features,
          top_k,
          num_devices);
  return cudaGetLastError();
}

cudaError_t PreDispatch0(
        int * __restrict__ re_idx_mat,
        const short * __restrict__ top_expert,
        const short * __restrict__ global_experts,
        const short * __restrict__ expert_device_bound,
        int num_tokens,
        int num_experts,
        int num_devices,
        int top_k,
        cudaStream_t stream) {
  dim3 block_dim(num_devices, 1, 1);
  dim3 grid_dim(num_tokens, 1, 1);
  PreDispatch0Kernel<<<grid_dim, block_dim, 0, stream>>>(
          re_idx_mat,
          top_expert,
          global_experts,
          expert_device_bound,
          num_tokens,
          num_experts,
          num_devices,
          top_k);
  return cudaGetLastError();
}

cudaError_t PreDispatchCount(
        int * __restrict__ num_tokens_per_device,
        int * __restrict__ token_idx_per_device,
        const short * __restrict__ top_expert,
        const short * __restrict__ global_experts,
        const short * __restrict__ expert_device_bound,
        int num_tokens,
        int num_experts,
        int num_devices,
        int top_k,
        cudaStream_t stream) {
  dim3 block_dim(num_devices, 1, 1);
  PreDispatchCountKernel<<<1, block_dim, 0, stream>>>(
          num_tokens_per_device,
          token_idx_per_device,
          top_expert,
          global_experts,
          expert_device_bound,
          num_tokens,
          num_experts,
          num_devices,
          top_k);
  return cudaGetLastError();
}

}  // namespace pre_dispatch

void pre_dispatch_count(
        torch::Tensor num_tokens_per_device,
        torch::Tensor token_idx_per_device,
        torch::Tensor top_expert,
        torch::Tensor global_experts,
        torch::Tensor expert_device_bound,
        int num_tokens,
        int top_k) {
  TORCH_CHECK(num_tokens_per_device.is_cuda());
  TORCH_CHECK(num_tokens_per_device.ndimension() == 1);
  TORCH_CHECK(num_tokens_per_device.scalar_type() == torch::kInt);

  TORCH_CHECK(token_idx_per_device.is_cuda());
  TORCH_CHECK(token_idx_per_device.ndimension() == 1);
  TORCH_CHECK(token_idx_per_device.scalar_type() == torch::kInt);
  TORCH_CHECK(token_idx_per_device.numel() == num_tokens_per_device.numel() * num_tokens);

  TORCH_CHECK(top_expert.is_cuda());
  TORCH_CHECK(top_expert.ndimension() == 1);
  TORCH_CHECK(top_expert.scalar_type() == torch::kInt16);
  TORCH_CHECK(top_expert.numel() == top_k * num_tokens);

  TORCH_CHECK(global_experts.is_cuda());
  TORCH_CHECK(global_experts.ndimension() == 1);
  TORCH_CHECK(global_experts.scalar_type() == torch::kInt16);

  TORCH_CHECK(expert_device_bound.is_cuda());
  TORCH_CHECK(expert_device_bound.ndimension() == 1);
  TORCH_CHECK(expert_device_bound.scalar_type() == torch::kInt16);
  TORCH_CHECK(expert_device_bound.numel() == num_tokens_per_device.numel());

  // Exit early if there is no work to do.
  if (num_tokens_per_device.numel() == 0) return;

  CUDA_CALL(pre_dispatch::PreDispatchCount(
        num_tokens_per_device.data_ptr<int>(),
        token_idx_per_device.data_ptr<int>(),
        top_expert.data_ptr<short>(),
        global_experts.data_ptr<short>(),
        expert_device_bound.data_ptr<short>(),
        num_tokens,
        global_experts.numel(),
        expert_device_bound.numel(),
        top_k,
        c10::cuda::getCurrentCUDAStream()));
}

void pre_dispatch_0(
        torch::Tensor re_idx_mat,
        torch::Tensor top_expert,
        torch::Tensor global_experts,
        torch::Tensor expert_device_bound,
        int num_tokens,
        int top_k) {
  TORCH_CHECK(re_idx_mat.is_cuda());
  TORCH_CHECK(re_idx_mat.ndimension() == 1);
  TORCH_CHECK(re_idx_mat.scalar_type() == torch::kInt);
  TORCH_CHECK(re_idx_mat.numel() == num_tokens * expert_device_bound.numel());

  TORCH_CHECK(top_expert.is_cuda());
  TORCH_CHECK(top_expert.ndimension() == 1);
  TORCH_CHECK(top_expert.scalar_type() == torch::kInt16);
  TORCH_CHECK(top_expert.numel() == num_tokens * top_k);

  TORCH_CHECK(global_experts.is_cuda());
  TORCH_CHECK(global_experts.ndimension() == 1);
  TORCH_CHECK(global_experts.scalar_type() == torch::kInt16);

  TORCH_CHECK(expert_device_bound.is_cuda());
  TORCH_CHECK(expert_device_bound.ndimension() == 1);
  TORCH_CHECK(expert_device_bound.scalar_type() == torch::kInt16);

  // Exit early if there is no work to do.
  if (re_idx_mat.numel() == 0) return;

  CUDA_CALL(pre_dispatch::PreDispatch0(
        re_idx_mat.data_ptr<int>(),
        top_expert.data_ptr<short>(),
        global_experts.data_ptr<short>(),
        expert_device_bound.data_ptr<short>(),
        num_tokens,
        global_experts.numel(),
        expert_device_bound.numel(),
        top_k,
        c10::cuda::getCurrentCUDAStream()));
}

void pre_dispatch_1(
        torch::Tensor re_idx_mat,
        torch::Tensor cum_idx_tokens,
        int num_tokens) {
  TORCH_CHECK(re_idx_mat.is_cuda());
  TORCH_CHECK(re_idx_mat.ndimension() == 1);
  TORCH_CHECK(re_idx_mat.scalar_type() == torch::kInt);
  TORCH_CHECK(re_idx_mat.numel() == cum_idx_tokens.numel() * num_tokens);
  
  TORCH_CHECK(cum_idx_tokens.is_cuda());
  TORCH_CHECK(cum_idx_tokens.ndimension() == 1);
  TORCH_CHECK(cum_idx_tokens.scalar_type() == torch::kInt);

  // Exit early if there is no work to do.
  if (re_idx_mat.numel() == 0) return;

  CUDA_CALL(pre_dispatch::PreDispatch1(
        re_idx_mat.data_ptr<int>(),
        cum_idx_tokens.data_ptr<int>(),
        num_tokens,
        cum_idx_tokens.numel(),
        c10::cuda::getCurrentCUDAStream()));
} 

void pre_dispatch_assign_re_idx(
    torch::Tensor x_sfd, 
    torch::Tensor te_sfd, 
    torch::Tensor ew_sfd, 
    torch::Tensor x, 
    torch::Tensor te, 
    torch::Tensor ew, 
    torch::Tensor re_idx_mat,
    int num_orig_toks, 
    int num_features, 
    int top_k,
    int num_devices) {
  TORCH_CHECK(x_sfd.is_cuda());
  TORCH_CHECK(x_sfd.ndimension() == 1);
  TORCH_CHECK(x_sfd.scalar_type() == x.scalar_type());
  
  TORCH_CHECK(te_sfd.is_cuda());
  TORCH_CHECK(te_sfd.ndimension() == 1);
  TORCH_CHECK(te_sfd.scalar_type() == torch::kInt16);
  TORCH_CHECK(te_sfd.scalar_type() == te.scalar_type());

  TORCH_CHECK(ew_sfd.is_cuda());
  TORCH_CHECK(ew_sfd.ndimension() == 1);
  TORCH_CHECK(ew_sfd.scalar_type() == ew.scalar_type());

  TORCH_CHECK(x.is_cuda());
  TORCH_CHECK(x.ndimension() == 1);
  TORCH_CHECK(x.numel() == num_orig_toks * num_features);

  TORCH_CHECK(te.is_cuda());
  TORCH_CHECK(te.ndimension() == 1);
  TORCH_CHECK(te.numel() == num_orig_toks * top_k);

  TORCH_CHECK(ew.is_cuda());
  TORCH_CHECK(ew.ndimension() == 1);
  TORCH_CHECK(ew.numel() == num_orig_toks * top_k);

  TORCH_CHECK(re_idx_mat.is_cuda());
  TORCH_CHECK(re_idx_mat.ndimension() == 1);
  TORCH_CHECK(re_idx_mat.scalar_type() == torch::kInt);
  TORCH_CHECK(re_idx_mat.numel() == num_orig_toks * num_devices);

  // Exit early if there is no work to do.
  if (x_sfd.numel() == 0 or te_sfd.numel() == 0 or ew_sfd.numel() == 0) return;

  switch (x_sfd.scalar_type()) {
    case torch::kFloat16:
      CUDA_CALL(pre_dispatch::PreDispatchAssignReIdx(
          x_sfd.data_ptr<c10::Half>(),
          te_sfd.data_ptr<short>(),
          ew_sfd.data_ptr<c10::Half>(),
          x.data_ptr<c10::Half>(),
          te.data_ptr<short>(),
          ew.data_ptr<c10::Half>(),
          re_idx_mat.data_ptr<int>(),
          num_orig_toks, 
          num_features, 
          top_k,
          num_devices,
          c10::cuda::getCurrentCUDAStream()));
    case torch::kFloat32:
      CUDA_CALL(pre_dispatch::PreDispatchAssignReIdx(
          x_sfd.data_ptr<float>(),
          te_sfd.data_ptr<short>(),
          ew_sfd.data_ptr<float>(),
          x.data_ptr<float>(),
          te.data_ptr<short>(),
          ew.data_ptr<float>(),
          re_idx_mat.data_ptr<int>(),
          num_orig_toks, 
          num_features, 
          top_k,
          num_devices,
          c10::cuda::getCurrentCUDAStream()));
    case torch::kBFloat16:
      CUDA_CALL(pre_dispatch::PreDispatchAssignReIdx(
          x_sfd.data_ptr<c10::BFloat16>(),
          te_sfd.data_ptr<short>(),
          ew_sfd.data_ptr<c10::BFloat16>(),
          x.data_ptr<c10::BFloat16>(),
          te.data_ptr<short>(),
          ew.data_ptr<c10::BFloat16>(),
          re_idx_mat.data_ptr<int>(),
          num_orig_toks, 
          num_features, 
          top_k,
          num_devices,
          c10::cuda::getCurrentCUDAStream()));
  }
}

} // namespace occult
