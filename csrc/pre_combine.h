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
namespace pre_combine {

__global__ void PreCombineReAssignKernel(
        int * __restrict__ re_idx_vec,
        const int * __restrict__ epd_x_bins,
        const short * __restrict__ epd_x_e_indices,
        const short * __restrict__ summed_te_sfd,
        int num_epd_toks,
        int num_sfd_toks,
        int top_k) {
  int this_sfd_tok_idx = blockIdx.x;
  int this_epd_start = 0, this_epd_end = epd_x_bins[this_sfd_tok_idx];
  int ctr = 0;
  if (this_sfd_tok_idx > 0) {
    this_epd_start = epd_x_bins[this_sfd_tok_idx - 1];
  }

  for (int i = this_epd_start; i < this_epd_end; i++) {
    short this_epd_expert_idx = epd_x_e_indices[i];
    for (int j = 0; j < top_k; j++) {
      if (summed_te_sfd[this_sfd_tok_idx * top_k + j] == this_epd_expert_idx) {
        re_idx_vec[i] = this_sfd_tok_idx * top_k + j;
        ctr += 1;
        break;
      }
    }
  }

  assert (ctr == this_epd_end - this_epd_start);
}

template <typename T, int kThreadsPerBlock>
__global__ void __launch_bounds__(kThreadsPerBlock)
  PreCombineMergeKernel(
        T * __restrict__ tokens_sfd,
        const T * __restrict__ tokens_epd,
        const int * __restrict__ epd_x_bins,
        const short * __restrict__ epd_x_e_indices,
        const short * __restrict__ summed_te_sfd,
        const T * __restrict__ summed_ew_sfd,
        int num_epd_toks,
        int num_sfd_toks,
        int num_features,
        int top_k) {
  int feat_idx = threadIdx.x + kThreadsPerBlock * blockIdx.y;
  int sfd_tok_idx = blockIdx.x;

  int epd_tok_start = 0, epd_tok_end = epd_x_bins[sfd_tok_idx];
  if (sfd_tok_idx > 0) {
    epd_tok_start = epd_x_bins[sfd_tok_idx - 1];
  }

  T loc_sum = 0;
  for (int i = epd_tok_start; i < epd_tok_end; i += 1) {
    short this_exp_idx = epd_x_e_indices[i];
    for (int j = 0; j < top_k; j += 1) {
      if (summed_te_sfd[sfd_tok_idx * top_k + j] == this_exp_idx) {
        loc_sum += summed_ew_sfd[sfd_tok_idx * top_k + j] * tokens_epd[i * num_features + feat_idx];
        break;
      }
    }
  }

  // Write back to tokens_sfd
  tokens_sfd[sfd_tok_idx * num_features + feat_idx] = loc_sum;
}

template <typename T, int kThreadsPerBlock>
__global__ void __launch_bounds__(kThreadsPerBlock)
  PreCombineMergeRKernel(
        T * __restrict__ tokens_sfd,
        const T * __restrict__ tokens_epd,
        const int * __restrict__ re_idx_mat,
        const T * __restrict__ re_idx_mat_w,
        int num_sfd_tokens, 
        int num_features, 
        int num_local_experts) {
  int feat_idx = threadIdx.x + kThreadsPerBlock * blockIdx.y;
  int sfd_tok_idx = blockIdx.x;
  
  T tok_sum = 0.0;
  // Re-index the epd token index
  if (feat_idx < num_features) {
    for (int i = 0; i < num_local_experts; i += 1) {
      int epd_tok_idx = re_idx_mat[sfd_tok_idx * num_local_experts + i];
      if (epd_tok_idx >= 0) {
        tok_sum += re_idx_mat_w[sfd_tok_idx * num_local_experts + i] * \
            tokens_epd[epd_tok_idx * num_features + feat_idx];
      }
    }

    // Write back to tokens_sfd
    tokens_sfd[sfd_tok_idx * num_features + feat_idx] = tok_sum;
  }
}

template <typename T, int kThreadsPerBlock>
__global__ void __launch_bounds__(kThreadsPerBlock)
  PreCombineAssignRKernel(
        T * __restrict__ tokens_epd_grad,
        const T * __restrict__ tokens_sfd_grad,
        const int * __restrict__ re_idx_mat,
        const T * __restrict__ re_idx_mat_w,
        int num_sfd_tokens, 
        int num_features, 
        int num_local_experts) {
  int feat_idx = threadIdx.x + kThreadsPerBlock * blockIdx.z;
  int loc_exp_idx = blockIdx.y;
  int sfd_tok_idx = blockIdx.x;

  if (feat_idx < num_features) {
    int epd_tok_idx = re_idx_mat[sfd_tok_idx * num_local_experts + loc_exp_idx];
    if (epd_tok_idx >= 0) {
      tokens_epd_grad[epd_tok_idx * num_features + feat_idx] = \
        re_idx_mat_w[sfd_tok_idx * num_local_experts + loc_exp_idx] * \
          tokens_sfd_grad[sfd_tok_idx * num_features + feat_idx];
    }
  }
}

cudaError_t PreCombineReAssign(
        int * __restrict__ re_idx_vec,
        const int * __restrict__ epd_x_bins,
        const short * __restrict__ epd_x_e_indices,
        const short * __restrict__ summed_te_sfd,
        int num_epd_toks,
        int num_sfd_toks,
        int top_k,
        cudaStream_t stream) {
  dim3 grid_dim(num_sfd_toks, 1, 1);
  PreCombineReAssignKernel<<<grid_dim, 1, 0, stream>>>(
          re_idx_vec,
          epd_x_bins,
          epd_x_e_indices,
          summed_te_sfd,
          num_epd_toks,
          num_sfd_toks,
          top_k);
  return cudaGetLastError();
}

template <typename T>
cudaError_t PreCombineMergeR(
        T * __restrict__ tokens_sfd,
        const T * __restrict__ tokens_epd,
        const int * __restrict__ re_idx_mat,
        const T * __restrict__ re_idx_mat_w,
        int num_sfd_tokens, 
        int num_features, 
        int num_local_experts,
        cudaStream_t stream) {
  const int kThreadsPerBlock = 128;
  dim3 block_dim(kThreadsPerBlock, 1, 1);
  int num_feat_chunks = std::ceil((float)num_features / kThreadsPerBlock);
  dim3 grid_dim(num_sfd_tokens, num_local_experts, num_feat_chunks);
  PreCombineMergeRKernel<T, kThreadsPerBlock><<<
    grid_dim, block_dim, 0, stream>>>(
          tokens_sfd,
          tokens_epd,
          re_idx_mat,
          re_idx_mat_w,
          num_sfd_tokens,
          num_features,
          num_local_experts);
  return cudaGetLastError();
}

template <typename T>
cudaError_t PreCombineMerge(
        T * __restrict__ tokens_sfd,
        const T * __restrict__ tokens_epd,
        const int * __restrict__ epd_x_bins,
        const short * __restrict__ epd_x_e_indices,
        const short * __restrict__ summed_te_sfd,
        const T * __restrict__ summed_ew_sfd,
        int num_epd_toks,
        int num_sfd_toks,
        int num_features,
        int top_k,
        cudaStream_t stream) {
  const int kThreadsPerBlock = 128;
  dim3 block_dim(kThreadsPerBlock, 1, 1);
  int num_feat_chunks = std::ceil((float)num_features / kThreadsPerBlock);
  dim3 grid_dim(num_sfd_toks, num_feat_chunks, 1);
  PreCombineMergeKernel<T, kThreadsPerBlock><<<
    grid_dim, block_dim, 0, stream>>>(
          tokens_sfd,
          tokens_epd,
          epd_x_bins,
          epd_x_e_indices,
          summed_te_sfd,
          summed_ew_sfd,
          num_epd_toks,
          num_sfd_toks,
          num_features,
          top_k);
  return cudaGetLastError();
}

template <typename T>
cudaError_t PreCombineAssignR(
        T * __restrict__ tokens_epd_grad,
        const T * __restrict__ tokens_sfd_grad,
        const int * __restrict__ re_idx_mat,
        const T * __restrict__ re_idx_mat_w,
        int num_sfd_tokens, 
        int num_features, 
        int num_local_experts,
        cudaStream_t stream) {
  const int kThreadsPerBlock = 128;
  dim3 block_dim(kThreadsPerBlock, 1, 1);
  int num_feat_chunks = std::ceil((float)num_features / kThreadsPerBlock);
  dim3 grid_dim(num_sfd_tokens, num_local_experts, num_feat_chunks);
  PreCombineAssignRKernel<T, kThreadsPerBlock><<<
    grid_dim, block_dim, 0, stream>>>(
          tokens_epd_grad,
          tokens_sfd_grad,
          re_idx_mat,
          re_idx_mat_w,
          num_sfd_tokens, 
          num_features, 
          num_local_experts);
  return cudaGetLastError();
}

} // namespace pre_combine

void re_idx_pre_combine(
        torch::Tensor re_idx_vec, 
        torch::Tensor epd_x_bins, 
        torch::Tensor epd_x_e_indices, 
        torch::Tensor summed_te_sfd, 
        int top_k) {
  TORCH_CHECK(re_idx_vec.is_cuda());
  TORCH_CHECK(re_idx_vec.ndimension() == 1);
  TORCH_CHECK(re_idx_vec.scalar_type() == torch::kInt);

  TORCH_CHECK(epd_x_bins.is_cuda());
  TORCH_CHECK(epd_x_bins.ndimension() == 1);
  TORCH_CHECK(epd_x_bins.scalar_type() == torch::kInt);

  TORCH_CHECK(epd_x_e_indices.is_cuda());
  TORCH_CHECK(epd_x_e_indices.ndimension() == 1);
  TORCH_CHECK(epd_x_e_indices.scalar_type() == torch::kInt16);
  TORCH_CHECK(epd_x_e_indices.numel() == re_idx_vec.numel());

  TORCH_CHECK(summed_te_sfd.is_cuda());
  TORCH_CHECK(summed_te_sfd.ndimension() == 1);
  TORCH_CHECK(summed_te_sfd.scalar_type() == torch::kInt16);
  TORCH_CHECK(summed_te_sfd.numel() == epd_x_bins.numel() * top_k);

  // Exit early if there is no work to do.
  if (re_idx_vec.numel() == 0) return;

  CUDA_CALL(pre_combine::PreCombineReAssign(
        re_idx_vec.data_ptr<int>(),
        epd_x_bins.data_ptr<int>(),
        epd_x_e_indices.data_ptr<short>(),
        summed_te_sfd.data_ptr<short>(),
        re_idx_vec.numel(),
        epd_x_bins.numel(),
        top_k,
        c10::cuda::getCurrentCUDAStream()));
}

void pre_combine_merge(
    torch::Tensor tokens_sfd, 
    torch::Tensor tokens_epd, 
    torch::Tensor epd_x_bins, 
    torch::Tensor epd_x_e_indices, 
    torch::Tensor summed_te_sfd, 
    torch::Tensor summed_ew_sfd,
    int num_epd_toks,
    int num_sfd_toks,
    int num_features,
    int top_k) {
  TORCH_CHECK(tokens_sfd.is_cuda());
  TORCH_CHECK(tokens_sfd.ndimension() == 1);
  TORCH_CHECK(tokens_sfd.scalar_type() == tokens_epd.scalar_type());
  TORCH_CHECK(tokens_sfd.numel() == num_sfd_toks * num_features);

  TORCH_CHECK(tokens_epd.is_cuda());
  TORCH_CHECK(tokens_epd.ndimension() == 1);
  TORCH_CHECK(tokens_epd.numel() == num_epd_toks * num_features);

  TORCH_CHECK(epd_x_bins.is_cuda());
  TORCH_CHECK(epd_x_bins.ndimension() == 1);
  TORCH_CHECK(epd_x_bins.scalar_type() == torch::kInt);
  TORCH_CHECK(epd_x_bins.numel() == num_sfd_toks);

  TORCH_CHECK(epd_x_e_indices.is_cuda());
  TORCH_CHECK(epd_x_e_indices.ndimension() == 1);
  TORCH_CHECK(epd_x_e_indices.scalar_type() == torch::kInt16);
  TORCH_CHECK(epd_x_e_indices.numel() == num_epd_toks);

  TORCH_CHECK(summed_te_sfd.is_cuda());
  TORCH_CHECK(summed_te_sfd.ndimension() == 1);
  TORCH_CHECK(summed_te_sfd.scalar_type() == torch::kInt16);
  TORCH_CHECK(summed_te_sfd.numel() == num_sfd_toks * top_k);

  TORCH_CHECK(summed_ew_sfd.is_cuda());
  TORCH_CHECK(summed_ew_sfd.ndimension() == 1);
  TORCH_CHECK(summed_ew_sfd.scalar_type() == tokens_epd.scalar_type());
  TORCH_CHECK(summed_ew_sfd.numel() == num_sfd_toks * top_k);

  // Exit early if there is no work to do.
  if (tokens_sfd.numel() == 0) return;

  switch (tokens_sfd.scalar_type()) {
    case torch::kFloat16:
      CUDA_CALL(pre_combine::PreCombineMerge(
          tokens_sfd.data_ptr<c10::Half>(),
          tokens_epd.data_ptr<c10::Half>(),
          epd_x_bins.data_ptr<int>(),
          epd_x_e_indices.data_ptr<short>(),
          summed_te_sfd.data_ptr<short>(),
          summed_ew_sfd.data_ptr<c10::Half>(),
          num_epd_toks,
          num_sfd_toks,
          num_features,
          top_k,
          c10::cuda::getCurrentCUDAStream()));
    case torch::kFloat32:
      CUDA_CALL(pre_combine::PreCombineMerge(
          tokens_sfd.data_ptr<float>(),
          tokens_epd.data_ptr<float>(),
          epd_x_bins.data_ptr<int>(),
          epd_x_e_indices.data_ptr<short>(),
          summed_te_sfd.data_ptr<short>(),
          summed_ew_sfd.data_ptr<float>(),
          num_epd_toks,
          num_sfd_toks,
          num_features,
          top_k,
          c10::cuda::getCurrentCUDAStream()));
    case torch::kBFloat16:
      CUDA_CALL(pre_combine::PreCombineMerge(
          tokens_sfd.data_ptr<c10::BFloat16>(),
          tokens_epd.data_ptr<c10::BFloat16>(),
          epd_x_bins.data_ptr<int>(),
          epd_x_e_indices.data_ptr<short>(),
          summed_te_sfd.data_ptr<short>(),
          summed_ew_sfd.data_ptr<c10::BFloat16>(),
          num_epd_toks,
          num_sfd_toks,
          num_features,
          top_k,
          c10::cuda::getCurrentCUDAStream()));
  }
}

void pre_combine_merge_r(
    torch::Tensor tokens_sfd,
    torch::Tensor tokens_epd,
    torch::Tensor re_idx_mat,
    torch::Tensor re_idx_mat_w,
    int num_sfd_tokens, 
    int num_features, 
    int num_local_experts) {
  TORCH_CHECK(tokens_sfd.is_cuda());
  TORCH_CHECK(tokens_sfd.ndimension() == 1);
  TORCH_CHECK(tokens_sfd.scalar_type() == tokens_epd.scalar_type());
  TORCH_CHECK(tokens_sfd.numel() == num_sfd_tokens * num_features);

  TORCH_CHECK(tokens_epd.is_cuda());
  TORCH_CHECK(tokens_epd.ndimension() == 1);

  TORCH_CHECK(re_idx_mat.is_cuda());
  TORCH_CHECK(re_idx_mat.ndimension() == 1);
  TORCH_CHECK(re_idx_mat.scalar_type() == torch::kInt);
  TORCH_CHECK(re_idx_mat.numel() == num_sfd_tokens * num_local_experts);

  TORCH_CHECK(re_idx_mat_w.is_cuda());
  TORCH_CHECK(re_idx_mat_w.ndimension() == 1);
  TORCH_CHECK(re_idx_mat_w.scalar_type() == tokens_epd.scalar_type());
  TORCH_CHECK(re_idx_mat_w.numel() == num_sfd_tokens * num_local_experts);

  // Exit early if there is no work to do.
  if (tokens_sfd.numel() == 0) return;

  switch (tokens_sfd.scalar_type()) {
    case torch::kFloat16:
      CUDA_CALL(pre_combine::PreCombineMergeR(
          tokens_sfd.data_ptr<c10::Half>(),
          tokens_epd.data_ptr<c10::Half>(),
          re_idx_mat.data_ptr<int>(),
          re_idx_mat_w.data_ptr<c10::Half>(),
          num_sfd_tokens,
          num_features,
          num_local_experts,
          c10::cuda::getCurrentCUDAStream()));
    case torch::kFloat32:
      CUDA_CALL(pre_combine::PreCombineMergeR(
          tokens_sfd.data_ptr<float>(),
          tokens_epd.data_ptr<float>(),
          re_idx_mat.data_ptr<int>(),
          re_idx_mat_w.data_ptr<float>(),
          num_sfd_tokens,
          num_features,
          num_local_experts,
          c10::cuda::getCurrentCUDAStream()));
    case torch::kBFloat16:
      CUDA_CALL(pre_combine::PreCombineMergeR(
          tokens_sfd.data_ptr<c10::BFloat16>(),
          tokens_epd.data_ptr<c10::BFloat16>(),
          re_idx_mat.data_ptr<int>(),
          re_idx_mat_w.data_ptr<c10::BFloat16>(),
          num_sfd_tokens,
          num_features,
          num_local_experts,
          c10::cuda::getCurrentCUDAStream()));
  }
}

void pre_combine_assign_r(
    torch::Tensor tokens_epd_grad, 
    torch::Tensor tokens_sfd_grad, 
    torch::Tensor re_idx_mat, 
    torch::Tensor re_idx_mat_w, 
    int num_sfd_tokens, 
    int num_features, 
    int num_local_experts) {
  TORCH_CHECK(tokens_epd_grad.is_cuda());
  TORCH_CHECK(tokens_epd_grad.ndimension() == 1);
  TORCH_CHECK(tokens_epd_grad.scalar_type() == tokens_sfd_grad.scalar_type());
  
  TORCH_CHECK(tokens_sfd_grad.is_cuda());
  TORCH_CHECK(tokens_sfd_grad.ndimension() == 1);
  TORCH_CHECK(tokens_sfd_grad.scalar_type() == re_idx_mat_w.scalar_type());
  TORCH_CHECK(tokens_sfd_grad.numel() == num_sfd_tokens * num_features);

  TORCH_CHECK(re_idx_mat.is_cuda());
  TORCH_CHECK(re_idx_mat.ndimension() == 1);
  TORCH_CHECK(re_idx_mat.scalar_type() == torch::kInt);
  TORCH_CHECK(re_idx_mat.numel() == num_sfd_tokens * num_local_experts);

  TORCH_CHECK(re_idx_mat_w.is_cuda());
  TORCH_CHECK(re_idx_mat_w.ndimension() == 1);
  TORCH_CHECK(re_idx_mat_w.numel() == num_sfd_tokens * num_local_experts);

  // Exit early if there is no work to do.
  if (tokens_epd_grad.numel() == 0) return;

  switch (tokens_epd_grad.scalar_type()) {
    case torch::kFloat16:
      CUDA_CALL(pre_combine::PreCombineAssignR(
          tokens_epd_grad.data_ptr<c10::Half>(),
          tokens_sfd_grad.data_ptr<c10::Half>(),
          re_idx_mat.data_ptr<int>(),
          re_idx_mat_w.data_ptr<c10::Half>(),
          num_sfd_tokens, 
          num_features, 
          num_local_experts,
          c10::cuda::getCurrentCUDAStream()));
    case torch::kFloat32:
      CUDA_CALL(pre_combine::PreCombineAssignR(
          tokens_epd_grad.data_ptr<float>(),
          tokens_sfd_grad.data_ptr<float>(),
          re_idx_mat.data_ptr<int>(),
          re_idx_mat_w.data_ptr<float>(),
          num_sfd_tokens, 
          num_features, 
          num_local_experts,
          c10::cuda::getCurrentCUDAStream()));
    case torch::kBFloat16:
      CUDA_CALL(pre_combine::PreCombineAssignR(
          tokens_epd_grad.data_ptr<c10::BFloat16>(),
          tokens_sfd_grad.data_ptr<c10::BFloat16>(),
          re_idx_mat.data_ptr<int>(),
          re_idx_mat_w.data_ptr<c10::BFloat16>(),
          num_sfd_tokens, 
          num_features, 
          num_local_experts,
          c10::cuda::getCurrentCUDAStream()));
  }
}

} // namespace occult