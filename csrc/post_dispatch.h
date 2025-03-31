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
namespace post_dispatch {

__global__ void PostDispatchCountKernel(
        int * __restrict__ num_epd_x,
        const short * __restrict__ summed_te_sfd,
        const short * __restrict__ local_experts,
        int num_sfd_tokens,
        int num_local_experts,
        int top_k) {
  int this_sfd_tok_idx = blockIdx.x;
  int this_token_sum = 0;

  for (int i = 0; i < top_k; i += 1) {
    short this_exp_idx = summed_te_sfd[this_sfd_tok_idx * top_k + i];
    for (int j = 0; j < num_local_experts; j += 1) {
      if (this_exp_idx == local_experts[j]) {
        this_token_sum += 1;
        break;
      }
    }
  }

  assert (this_token_sum > 0);

  num_epd_x[this_sfd_tok_idx] = this_token_sum;
}

__global__ void PostDispatchAssignEKernel(
        short * __restrict__ epd_x_e_indices,
        const int * __restrict__ epd_x_bins,
        const short * __restrict__ summed_te_sfd,
        const short * __restrict__ local_experts,
        int num_sfd_tokens,
        int num_local_experts,
        int top_k) {
  int this_sfd_tok_idx = blockIdx.x;
  int this_epd_start = 0;
  short this_tok_times = 0, ctr = 0;

  if (this_sfd_tok_idx > 0) {
    this_epd_start = epd_x_bins[this_sfd_tok_idx - 1];
    this_tok_times = epd_x_bins[this_sfd_tok_idx] - epd_x_bins[this_sfd_tok_idx - 1];
  } else {
    this_tok_times = epd_x_bins[0];
  }

  for (int i = 0; i < top_k; i += 1) {
    short this_exp_idx = summed_te_sfd[this_sfd_tok_idx * top_k + i];
    for (int j = 0; j < num_local_experts; j += 1) {
      short this_loc_exp_idx = local_experts[j];
      if (this_exp_idx == this_loc_exp_idx) {
        epd_x_e_indices[this_epd_start] = this_loc_exp_idx;
        this_epd_start += 1;
        ctr += 1;
        break;
      }
    }
  }

  assert (ctr == this_tok_times);
}

__global__ void PostDispatchAssignTokKernel(
        int * __restrict__ sfd_tokens_indices,
        int * __restrict__ epd_tokens_indices,
        const int * __restrict__ epd_x_bins,
        const short * __restrict__ epd_x_e_indices,
        const short * __restrict__ local_experts,
        int num_sfd_tokens) {
  int this_exp_idx = local_experts[blockIdx.x];
  int this_sfd_tok_idx = 0, write_sfd_tok_idx = 0, write_epd_tok_idx = 0;

  for (int j = this_sfd_tok_idx; j < epd_x_bins[this_sfd_tok_idx]; j += 1) {
    if (epd_x_e_indices[j] == this_exp_idx) {
      sfd_tokens_indices[blockIdx.x * num_sfd_tokens + write_sfd_tok_idx] = this_sfd_tok_idx;
      epd_tokens_indices[blockIdx.x * num_sfd_tokens + write_epd_tok_idx] = j;
      write_sfd_tok_idx += 1;
      write_epd_tok_idx += 1;
      break;
    }
  }

  for (int i = 1; i < num_sfd_tokens; i += 1) {
    this_sfd_tok_idx = i;
    for (int j = epd_x_bins[this_sfd_tok_idx - 1]; j < epd_x_bins[this_sfd_tok_idx]; j += 1) {
      if (epd_x_e_indices[j] == this_exp_idx) {
        sfd_tokens_indices[blockIdx.x * num_sfd_tokens + write_sfd_tok_idx] = this_sfd_tok_idx;
        epd_tokens_indices[blockIdx.x * num_sfd_tokens + write_epd_tok_idx] = j;
        write_sfd_tok_idx += 1;
        write_epd_tok_idx += 1;
        break;
      }
    }
  }
}

template <typename T>
__global__ void PostDispatch0Kernel(
        int * __restrict__ re_idx_mat,
        T * __restrict__ re_idx_mat_w,
        const short * __restrict__ summed_te_sfd_r,
        const T * __restrict__ summed_ew_sfd_r,
        const short * __restrict__ local_experts,
        int num_sfd_tokens,
        int num_local_experts,
        int top_k) {
  int sfd_tok_idx = blockIdx.x;
  int loc_exp_idx = threadIdx.x;

  for (int i = 0; i < top_k; i += 1) {
    short this_exp = summed_te_sfd_r[sfd_tok_idx * top_k + i];
    // Locate this expert in local_experts
    for (int j = 0; j < num_local_experts; j += 1) {
      if (local_experts[j] == this_exp) {
        if (j == loc_exp_idx) {
          re_idx_mat[sfd_tok_idx * num_local_experts + loc_exp_idx] = 1;
          re_idx_mat_w[sfd_tok_idx * num_local_experts + loc_exp_idx] = \
            summed_ew_sfd_r[sfd_tok_idx * top_k + i];
        }
        break;
      }
    }
  }
}

__global__ void PostDispatch1Kernel(
        int * __restrict__ re_idx_mat,
        const int * __restrict__ cum_idx_tokens,
        int num_sfd_tokens,
        int num_local_experts) {
  int loc_exp_idx = threadIdx.x;
  int tok_sum_this_expert = 0;

  if (loc_exp_idx > 0)
    tok_sum_this_expert = cum_idx_tokens[loc_exp_idx - 1];

  for (int i = 0; i < num_sfd_tokens; i += 1) {
    if (re_idx_mat[i * num_local_experts + loc_exp_idx] >= 0) {
      re_idx_mat[i * num_local_experts + loc_exp_idx] = tok_sum_this_expert;
      tok_sum_this_expert += 1;
    }
  }

  assert (tok_sum_this_expert == cum_idx_tokens[loc_exp_idx]);
}

template <typename T, int kThreadsPerBlock>
__global__ void __launch_bounds__(kThreadsPerBlock)
  PostDispatchMergeRKernel(
        T * __restrict__ input_sfd_grad, 
        const T * __restrict__ input_epd_grad, 
        const int * __restrict__ re_idx_mat, 
        int num_in_features, 
        int num_local_experts) {
  int feat_idx = threadIdx.x + kThreadsPerBlock * blockIdx.y;
  int sfd_tok_idx = blockIdx.x;
  
  T tok_sum = 0.0;
  // Re-index the epd token index
  if (feat_idx < num_in_features) {
    for (int i = 0; i < num_local_experts; i += 1) {
      int epd_tok_idx = re_idx_mat[sfd_tok_idx * num_local_experts + i];
      if (epd_tok_idx >= 0) {
        tok_sum += input_epd_grad[epd_tok_idx * num_in_features + feat_idx];
      }
    }

    // Write back to input_sfd_grad
    input_sfd_grad[sfd_tok_idx * num_in_features + feat_idx] = tok_sum;
  }
}

cudaError_t PostDispatchCount(
        int * __restrict__ num_epd_x,
        const short * __restrict__ summed_te_sfd,
        const short * __restrict__ local_experts,
        int num_sfd_tokens,
        int num_local_experts,
        int top_k,
        cudaStream_t stream) {
  dim3 grid_dim(num_sfd_tokens, 1, 1);
  PostDispatchCountKernel<<<grid_dim, 1, 0, stream>>>(
          num_epd_x,
          summed_te_sfd,
          local_experts,
          num_sfd_tokens,
          num_local_experts,
          top_k);
  return cudaGetLastError();
}

cudaError_t PostDispatchAssignE(
        short * __restrict__ epd_x_e_indices,
        const int * __restrict__ epd_x_bins,
        const short * __restrict__ summed_te_sfd,
        const short * __restrict__ local_experts,
        int num_sfd_tokens,
        int num_local_experts,
        int top_k,
        cudaStream_t stream) {
  dim3 grid_dim(num_sfd_tokens, 1, 1);
  PostDispatchAssignEKernel<<<grid_dim, 1, 0, stream>>>(
          epd_x_e_indices,
          epd_x_bins,
          summed_te_sfd,
          local_experts,
          num_sfd_tokens,
          num_local_experts,
          top_k);
  return cudaGetLastError();
}

cudaError_t PostDispatchAssignTok(
        int * __restrict__ sfd_tokens_indices,
        int * __restrict__ epd_tokens_indices,
        const int * __restrict__ epd_x_bins,
        const short * __restrict__ epd_x_e_indices,
        const short * __restrict__ local_experts,
        int num_sfd_tokens,
        int num_local_experts,
        cudaStream_t stream) {
  dim3 grid_dim(num_local_experts, 1, 1);
  PostDispatchAssignTokKernel<<<grid_dim, 1, 0, stream>>>(
          sfd_tokens_indices,
          epd_tokens_indices,
          epd_x_bins,
          epd_x_e_indices,
          local_experts,
          num_sfd_tokens);
  return cudaGetLastError();
}

cudaError_t PostDispatch1(
        int * __restrict__ re_idx_mat,
        const int * __restrict__ cum_idx_tokens,
        int num_sfd_tokens,
        int num_local_experts,
        cudaStream_t stream) {
  dim3 block_dim(num_local_experts, 1, 1);
  PostDispatch1Kernel<<<1, block_dim, 0, stream>>>(
          re_idx_mat,
          cum_idx_tokens,
          num_sfd_tokens,
          num_local_experts);
  return cudaGetLastError();
}

template <typename T>
cudaError_t PostDispatch0(
        int * __restrict__ re_idx_mat,
        T * __restrict__ re_idx_mat_w,
        const short * __restrict__ summed_te_sfd_r,
        const T * __restrict__ summed_ew_sfd_r,
        const short * __restrict__ local_experts,
        int num_sfd_tokens,
        int num_local_experts,
        int top_k,
        cudaStream_t stream) {
  dim3 grid_dim(num_sfd_tokens, 1, 1);
  dim3 block_dim(num_local_experts, 1, 1);
  PostDispatch0Kernel<T><<<grid_dim, block_dim, 0, stream>>>(
          re_idx_mat,
          re_idx_mat_w,
          summed_te_sfd_r,
          summed_ew_sfd_r,
          local_experts,
          num_sfd_tokens,
          num_local_experts,
          top_k);
  return cudaGetLastError();
}

template <typename T>
cudaError_t PostDispatchMergeR(
        T * __restrict__ input_sfd_grad, 
        const T * __restrict__ input_epd_grad, 
        const int * __restrict__ re_idx_mat, 
        int num_sfd_tokens, 
        int num_in_features, 
        int num_local_experts,
        cudaStream_t stream) {
  const int kThreadsPerBlock = 128;
  dim3 block_dim(kThreadsPerBlock, 1, 1);
  int num_feat_chunks = std::ceil((float)num_in_features / kThreadsPerBlock);
  dim3 grid_dim(num_sfd_tokens, num_feat_chunks, 1);
  PostDispatchMergeRKernel<T, kThreadsPerBlock><<<
    grid_dim, block_dim, 0, stream>>>(
          input_sfd_grad,
          input_epd_grad, 
          re_idx_mat, 
          num_in_features, 
          num_local_experts);
  return cudaGetLastError();
}

}  // post_dispatch namespace

void post_dispatch_count(
        torch::Tensor num_epd_x,
        torch::Tensor summed_te_sfd,
        torch::Tensor local_experts,
        int num_sfd_tokens,
        int top_k) {
  TORCH_CHECK(num_epd_x.is_cuda());
  TORCH_CHECK(num_epd_x.ndimension() == 1);
  TORCH_CHECK(num_epd_x.scalar_type() == torch::kInt);
  TORCH_CHECK(num_epd_x.numel() == num_sfd_tokens);

  TORCH_CHECK(summed_te_sfd.is_cuda());
  TORCH_CHECK(summed_te_sfd.ndimension() == 1);
  TORCH_CHECK(summed_te_sfd.scalar_type() == torch::kInt16);
  TORCH_CHECK(summed_te_sfd.numel() == num_sfd_tokens * top_k);

  TORCH_CHECK(local_experts.is_cuda());
  TORCH_CHECK(local_experts.ndimension() == 1);
  TORCH_CHECK(local_experts.scalar_type() == torch::kInt16);

  // Exit early if there is no work to do.
  if (num_epd_x.numel() == 0) return;

  CUDA_CALL(post_dispatch::PostDispatchCount(
        num_epd_x.data_ptr<int>(),
        summed_te_sfd.data_ptr<short>(),
        local_experts.data_ptr<short>(),
        num_sfd_tokens,
        local_experts.numel(),
        top_k,
        c10::cuda::getCurrentCUDAStream()));
}

void post_dispatch_assign_e(
        torch::Tensor epd_x_e_indices,
        torch::Tensor epd_x_bins,
        torch::Tensor summed_te_sfd,
        torch::Tensor local_experts,
        int num_sfd_tokens,
        int top_k) {
  TORCH_CHECK(epd_x_e_indices.is_cuda());
  TORCH_CHECK(epd_x_e_indices.ndimension() == 1);
  TORCH_CHECK(epd_x_e_indices.scalar_type() == torch::kInt16);
  
  TORCH_CHECK(epd_x_bins.is_cuda());
  TORCH_CHECK(epd_x_bins.ndimension() == 1);
  TORCH_CHECK(epd_x_bins.scalar_type() == torch::kInt);
  TORCH_CHECK(epd_x_bins.numel() == num_sfd_tokens);

  TORCH_CHECK(summed_te_sfd.is_cuda());
  TORCH_CHECK(summed_te_sfd.ndimension() == 1);
  TORCH_CHECK(summed_te_sfd.scalar_type() == torch::kInt16);
  TORCH_CHECK(summed_te_sfd.numel() == num_sfd_tokens * top_k);

  TORCH_CHECK(local_experts.is_cuda());
  TORCH_CHECK(local_experts.ndimension() == 1);
  TORCH_CHECK(local_experts.scalar_type() == torch::kInt16);

  // Exit early if there is no work to do.
  if (epd_x_e_indices.numel() == 0) return;

  CUDA_CALL(post_dispatch::PostDispatchAssignE(
        epd_x_e_indices.data_ptr<short>(),
        epd_x_bins.data_ptr<int>(),
        summed_te_sfd.data_ptr<short>(),
        local_experts.data_ptr<short>(),
        num_sfd_tokens,
        local_experts.numel(),
        top_k,
        c10::cuda::getCurrentCUDAStream()));
}

void post_dispatch_assign_idx(
        torch::Tensor sfd_tokens_indices,
        torch::Tensor epd_tokens_indices,
        torch::Tensor epd_x_bins,
        torch::Tensor epd_x_e_indices,
        torch::Tensor local_experts,
        int num_sfd_tokens) {
  TORCH_CHECK(sfd_tokens_indices.is_cuda());
  TORCH_CHECK(sfd_tokens_indices.ndimension() == 1);
  TORCH_CHECK(sfd_tokens_indices.scalar_type() == torch::kInt);
  TORCH_CHECK(sfd_tokens_indices.numel() == local_experts.numel() * num_sfd_tokens);

  TORCH_CHECK(epd_tokens_indices.is_cuda());
  TORCH_CHECK(epd_tokens_indices.ndimension() == 1);
  TORCH_CHECK(epd_tokens_indices.scalar_type() == torch::kInt);
  TORCH_CHECK(epd_tokens_indices.numel() == local_experts.numel() * num_sfd_tokens);

  TORCH_CHECK(epd_x_bins.is_cuda());
  TORCH_CHECK(epd_x_bins.ndimension() == 1);
  TORCH_CHECK(epd_x_bins.scalar_type() == torch::kInt);
  TORCH_CHECK(epd_x_bins.numel() == num_sfd_tokens);

  TORCH_CHECK(epd_x_e_indices.is_cuda());
  TORCH_CHECK(epd_x_e_indices.ndimension() == 1);
  TORCH_CHECK(epd_x_e_indices.scalar_type() == torch::kInt16);
  
  TORCH_CHECK(local_experts.is_cuda());
  TORCH_CHECK(local_experts.ndimension() == 1);
  TORCH_CHECK(local_experts.scalar_type() == torch::kInt16);

  // Exit early if there is no work to do.
  if (sfd_tokens_indices.numel() == 0 or epd_tokens_indices.numel() == 0) return;

  CUDA_CALL(post_dispatch::PostDispatchAssignTok(
        sfd_tokens_indices.data_ptr<int>(),
        epd_tokens_indices.data_ptr<int>(),
        epd_x_bins.data_ptr<int>(),
        epd_x_e_indices.data_ptr<short>(),
        local_experts.data_ptr<short>(),
        num_sfd_tokens,
        local_experts.numel(),
        c10::cuda::getCurrentCUDAStream()));
}

void post_dispatch_0(
        torch::Tensor re_idx_mat, 
        torch::Tensor re_idx_mat_w, 
        torch::Tensor summed_te_sfd_r, 
        torch::Tensor summed_ew_sfd_r, 
        torch::Tensor local_experts, 
        int num_sfd_tokens, 
        int num_local_experts, 
        int top_k) {
  TORCH_CHECK(re_idx_mat.is_cuda());
  TORCH_CHECK(re_idx_mat.ndimension() == 1);
  TORCH_CHECK(re_idx_mat.scalar_type() == torch::kInt);
  TORCH_CHECK(re_idx_mat.numel() == local_experts.numel() * num_sfd_tokens);

  TORCH_CHECK(re_idx_mat_w.is_cuda());
  TORCH_CHECK(re_idx_mat_w.ndimension() == 1);
  TORCH_CHECK(re_idx_mat_w.scalar_type() == summed_ew_sfd_r.scalar_type());
  TORCH_CHECK(re_idx_mat_w.numel() == local_experts.numel() * num_sfd_tokens);

  TORCH_CHECK(summed_te_sfd_r.is_cuda());
  TORCH_CHECK(summed_te_sfd_r.ndimension() == 1);
  TORCH_CHECK(summed_te_sfd_r.scalar_type() == torch::kInt16);
  TORCH_CHECK(summed_te_sfd_r.numel() == top_k * num_sfd_tokens);

  TORCH_CHECK(summed_ew_sfd_r.is_cuda());
  TORCH_CHECK(summed_ew_sfd_r.ndimension() == 1);
  TORCH_CHECK(summed_ew_sfd_r.numel() == top_k * num_sfd_tokens);

  TORCH_CHECK(local_experts.is_cuda());
  TORCH_CHECK(local_experts.ndimension() == 1);
  TORCH_CHECK(local_experts.scalar_type() == torch::kInt16);

  // Exit early if there is no work to do.
  if (re_idx_mat.numel() == 0 or re_idx_mat_w.numel() == 0) return;

  switch (summed_ew_sfd_r.scalar_type()) {
    case torch::kFloat16:
      CUDA_CALL(post_dispatch::PostDispatch0(
          re_idx_mat.data_ptr<int>(),
          re_idx_mat_w.data_ptr<c10::Half>(),
          summed_te_sfd_r.data_ptr<short>(),
          summed_ew_sfd_r.data_ptr<c10::Half>(),
          local_experts.data_ptr<short>(),
          num_sfd_tokens, 
          num_local_experts, 
          top_k,
          c10::cuda::getCurrentCUDAStream()));
    case torch::kFloat32:
      CUDA_CALL(post_dispatch::PostDispatch0(
          re_idx_mat.data_ptr<int>(),
          re_idx_mat_w.data_ptr<float>(),
          summed_te_sfd_r.data_ptr<short>(),
          summed_ew_sfd_r.data_ptr<float>(),
          local_experts.data_ptr<short>(),
          num_sfd_tokens, 
          num_local_experts, 
          top_k,
          c10::cuda::getCurrentCUDAStream()));
    case torch::kBFloat16:
      CUDA_CALL(post_dispatch::PostDispatch0(
          re_idx_mat.data_ptr<int>(),
          re_idx_mat_w.data_ptr<c10::BFloat16>(),
          summed_te_sfd_r.data_ptr<short>(),
          summed_ew_sfd_r.data_ptr<c10::BFloat16>(),
          local_experts.data_ptr<short>(),
          num_sfd_tokens, 
          num_local_experts, 
          top_k,
          c10::cuda::getCurrentCUDAStream()));
  }
}

void post_dispatch_1(
        torch::Tensor re_idx_mat, 
        torch::Tensor cum_idx_tokens,
        int num_sfd_tokens,
        int num_local_experts) {
  TORCH_CHECK(re_idx_mat.is_cuda());
  TORCH_CHECK(re_idx_mat.ndimension() == 1);
  TORCH_CHECK(re_idx_mat.scalar_type() == torch::kInt);
  TORCH_CHECK(re_idx_mat.numel() == num_sfd_tokens * num_local_experts);
  
  TORCH_CHECK(cum_idx_tokens.is_cuda());
  TORCH_CHECK(cum_idx_tokens.ndimension() == 1);
  TORCH_CHECK(cum_idx_tokens.scalar_type() == torch::kInt);
  TORCH_CHECK(cum_idx_tokens.numel() == num_local_experts);

  // Exit early if there is no work to do.
  if (re_idx_mat.numel() == 0) return;

  CUDA_CALL(post_dispatch::PostDispatch1(
          re_idx_mat.data_ptr<int>(),
          cum_idx_tokens.data_ptr<int>(),
          num_sfd_tokens,
          num_local_experts,
          c10::cuda::getCurrentCUDAStream()));
}

void post_dispatch_merge_r(
        torch::Tensor input_sfd_grad, 
        torch::Tensor input_epd_grad, 
        torch::Tensor re_idx_mat, 
        int num_sfd_tokens, 
        int num_epd_tokens,
        int num_in_features, 
        int num_local_experts) {
  TORCH_CHECK(input_sfd_grad.is_cuda());
  TORCH_CHECK(input_sfd_grad.ndimension() == 1);
  TORCH_CHECK(input_sfd_grad.scalar_type() == input_epd_grad.scalar_type());
  TORCH_CHECK(input_sfd_grad.numel() == num_sfd_tokens * num_in_features);

  TORCH_CHECK(input_epd_grad.is_cuda());
  TORCH_CHECK(input_epd_grad.ndimension() == 1);
  TORCH_CHECK(input_epd_grad.numel() == num_epd_tokens * num_in_features);

  TORCH_CHECK(re_idx_mat.is_cuda());
  TORCH_CHECK(re_idx_mat.ndimension() == 1);
  TORCH_CHECK(re_idx_mat.scalar_type() == torch::kInt);
  TORCH_CHECK(re_idx_mat.numel() == num_sfd_tokens * num_local_experts);

  // Exit early if there is no work to do.
  if (input_sfd_grad.numel() == 0) return;

  switch (input_sfd_grad.scalar_type()) {
    case torch::kFloat16:
      CUDA_CALL(post_dispatch::PostDispatchMergeR(
          input_sfd_grad.data_ptr<c10::Half>(),
          input_epd_grad.data_ptr<c10::Half>(),
          re_idx_mat.data_ptr<int>(),
          num_sfd_tokens, 
          num_in_features, 
          num_local_experts,
          c10::cuda::getCurrentCUDAStream()));
    case torch::kFloat32:
      CUDA_CALL(post_dispatch::PostDispatchMergeR(
          input_sfd_grad.data_ptr<float>(),
          input_epd_grad.data_ptr<float>(),
          re_idx_mat.data_ptr<int>(),
          num_sfd_tokens, 
          num_in_features, 
          num_local_experts,
          c10::cuda::getCurrentCUDAStream()));
    case torch::kBFloat16:
      CUDA_CALL(post_dispatch::PostDispatchMergeR(
          input_sfd_grad.data_ptr<c10::BFloat16>(),
          input_epd_grad.data_ptr<c10::BFloat16>(),
          re_idx_mat.data_ptr<int>(),
          num_sfd_tokens, 
          num_in_features, 
          num_local_experts,
          c10::cuda::getCurrentCUDAStream()));
  }
}

}  // namespace occult