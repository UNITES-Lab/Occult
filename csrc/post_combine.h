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
namespace post_combine {

__global__ void PostCombineReAssignKernel(
        int * __restrict__ re_index_mat,
        const int * __restrict__ indices_sfd,
        const int * __restrict__ bins_sfd,
        int num_tokens,
        int num_devices) {
  int device_idx = blockIdx.x;
  int tok_idx = blockIdx.y;

  int this_idx_sfd = indices_sfd[device_idx * num_tokens + tok_idx];
  if (this_idx_sfd >= 0) {
    int this_epd_start = 0;
    if (device_idx > 0) {
      this_epd_start = bins_sfd[device_idx - 1];
    }
    re_index_mat[this_idx_sfd * num_devices + device_idx] = \
      this_epd_start + tok_idx;
  }
}

template <typename T, int kThreadsPerBlock>
__global__ void __launch_bounds__(kThreadsPerBlock) 
  PostCombineMergeKernel(
        T * __restrict__ tokens_merged,
        const T * __restrict__ tokens_all_devices,
        const int * __restrict__ indices_sfd,
        const int * __restrict__ bins_sfd,
        int num_toks_sfd,
        int num_features, 
        int num_devices) {
  int feat_idx = threadIdx.x + kThreadsPerBlock * blockIdx.y;
  int sfd_tok_idx = blockIdx.x;

  T loc_sum = 0;
  for (int i = 0; i < num_devices; i += 1) {
    int this_idx_sfd = indices_sfd[i * num_toks_sfd + sfd_tok_idx];
    if (this_idx_sfd >= 0) {
      int this_epd_start = 0;
      if (i > 0) {
        this_epd_start = bins_sfd[i - 1];
      }
      loc_sum += tokens_all_devices[(this_epd_start + sfd_tok_idx) * num_features + feat_idx];
    }
  }

  // tokens_merged[]
}

template <typename T, int kThreadsPerBlock>
__global__ void __launch_bounds__(kThreadsPerBlock) 
  PostCombineAssignRKernel(
        T * __restrict__ tokens_all_devices_grad,
        const T * __restrict__ tokens_merged_grad,
        const int * __restrict__ re_idx_mat,
        int num_toks_orig, 
        int num_sfd_tokens,
        int num_features, 
        int num_devices) {
  int feat_idx = threadIdx.x + kThreadsPerBlock * blockIdx.z;
  int device_idx = blockIdx.y;
  int orig_tok_idx = blockIdx.x;

  if (feat_idx < num_features) {
    int this_idx_sfd = re_idx_mat[orig_tok_idx * num_devices + device_idx];
    if (this_idx_sfd >= 0) {
      tokens_all_devices_grad[this_idx_sfd * num_features + feat_idx] = \
        tokens_merged_grad[orig_tok_idx * num_features + feat_idx];
    }
  }
}

template <typename T, int kThreadsPerBlock>
__global__ void __launch_bounds__(kThreadsPerBlock) 
  PostCombineMergeRKernel(
        T * __restrict__ tokens_merged,
        const T * __restrict__ tokens_all_devices,
        const int * __restrict__ re_idx_mat,
        int num_toks_orig,
        int num_features, 
        int num_devices) {
  int feat_idx = threadIdx.x + kThreadsPerBlock * blockIdx.y;
  int orig_tok_idx = blockIdx.x;

  T tok_sum = 0.0;
  // Re-index the sfd token index
  if (feat_idx < num_features) {
    for (int i = 0; i < num_devices; i += 1) {
      int this_idx_sfd = re_idx_mat[orig_tok_idx * num_devices + i];
      if (this_idx_sfd >= 0) {
        tok_sum += tokens_all_devices[this_idx_sfd * num_features + feat_idx];
      }
    }
  
    // Write back to tokens_merged
    tokens_merged[orig_tok_idx * num_features + feat_idx] = tok_sum;
  }
}

cudaError_t PostCombineReAssign(
        int * __restrict__ re_index_mat,
        const int * __restrict__ indices_sfd,
        const int * __restrict__ bins_sfd,
        int num_tokens,
        int num_devices,
        cudaStream_t stream) {
  dim3 grid_dim(num_devices, num_tokens, 1);
  PostCombineReAssignKernel<<<grid_dim, 1, 0, stream>>>(
          re_index_mat,
          indices_sfd,
          bins_sfd,
          num_tokens,
          num_devices);
  return cudaGetLastError();
}

template <typename T>
cudaError_t PostCombineMerge(
        T * __restrict__ tokens_merged,
        const T * __restrict__ tokens_all_devices,
        const int * __restrict__ indices_sfd,
        const int * __restrict__ bins_sfd,
        int num_toks_sfd,
        int num_features, 
        int num_devices,
        cudaStream_t stream) {
  const int kThreadsPerBlock = 128;
  dim3 block_dim(kThreadsPerBlock, 1, 1);
  int num_feat_chunks = std::ceil((float)num_features / kThreadsPerBlock);
  dim3 grid_dim(num_toks_sfd, num_feat_chunks, 1);
  PostCombineMergeKernel<T, kThreadsPerBlock><<<
    grid_dim, block_dim, 0, stream>>>(
          tokens_merged,
          tokens_all_devices,
          indices_sfd,
          bins_sfd,
          num_toks_sfd,
          num_features, 
          num_devices);
  return cudaGetLastError();
}

template <typename T>
cudaError_t PostCombineMergeR(
        T * __restrict__ tokens_merged,
        const T * __restrict__ tokens_all_devices,
        const int * __restrict__ re_idx_mat,
        int num_toks_orig,
        int num_features, 
        int num_devices,
        cudaStream_t stream) {
  const int kThreadsPerBlock = 128;
  dim3 block_dim(kThreadsPerBlock, 1, 1);
  int num_feat_chunks = std::ceil((float)num_features / kThreadsPerBlock);
  dim3 grid_dim(num_toks_orig, num_feat_chunks, 1);
  PostCombineMergeRKernel<T, kThreadsPerBlock><<<
    grid_dim, block_dim, 0, stream>>>(
          tokens_merged,
          tokens_all_devices,
          re_idx_mat,
          num_toks_orig,
          num_features, 
          num_devices);
  return cudaGetLastError();
}

template <typename T>
cudaError_t PostCombineAssignR(
        T * __restrict__ tokens_all_devices_grad,
        const T * __restrict__ tokens_merged_grad,
        const int * __restrict__ re_idx_mat,
        int num_toks_orig, 
        int num_sfd_tokens,
        int num_features, 
        int num_devices,
        cudaStream_t stream) {
  const int kThreadsPerBlock = 128;
  dim3 block_dim(kThreadsPerBlock, 1, 1);
  int num_feat_chunks = std::ceil((float)num_features / kThreadsPerBlock);
  dim3 grid_dim(num_toks_orig, num_devices, num_feat_chunks);
  PostCombineAssignRKernel<T, kThreadsPerBlock><<<
    grid_dim, block_dim, 0, stream>>>(
          tokens_all_devices_grad,
          tokens_merged_grad,
          re_idx_mat,
          num_toks_orig, 
          num_sfd_tokens,
          num_features, 
          num_devices);
  return cudaGetLastError();
}

} // namespace post_combine

void re_idx_post_combine(
    torch::Tensor re_index_mat, 
    torch::Tensor indices_sfd, 
    torch::Tensor bins_sfd, 
    int num_tokens) {
  TORCH_CHECK(re_index_mat.is_cuda());
  TORCH_CHECK(re_index_mat.ndimension() == 1);
  TORCH_CHECK(re_index_mat.scalar_type() == torch::kInt);
  TORCH_CHECK(re_index_mat.numel() == num_tokens * bins_sfd.numel());

  TORCH_CHECK(indices_sfd.is_cuda());
  TORCH_CHECK(indices_sfd.ndimension() == 1);
  TORCH_CHECK(indices_sfd.scalar_type() == torch::kInt);
  TORCH_CHECK(indices_sfd.numel() == num_tokens * bins_sfd.numel());

  TORCH_CHECK(bins_sfd.is_cuda());
  TORCH_CHECK(bins_sfd.ndimension() == 1);
  TORCH_CHECK(bins_sfd.scalar_type() == torch::kInt);

  // Exit early if there is no work to do.
  if (re_index_mat.numel() == 0) return;

  CUDA_CALL(post_combine::PostCombineReAssign(
        re_index_mat.data_ptr<int>(),
        indices_sfd.data_ptr<int>(),
        bins_sfd.data_ptr<int>(),
        num_tokens,
        bins_sfd.numel(),
        c10::cuda::getCurrentCUDAStream()));
}

void post_combine_merge(
    torch::Tensor tokens_merged, 
    torch::Tensor tokens_all_devices, 
    torch::Tensor indices_sfd, 
    torch::Tensor bins_sfd,
    int num_toks_sfd, 
    int num_features, 
    int num_devices) {
  TORCH_CHECK(tokens_merged.is_cuda());
  TORCH_CHECK(tokens_merged.ndimension() == 1);
  TORCH_CHECK(tokens_merged.scalar_type() == tokens_all_devices.scalar_type());
  TORCH_CHECK(tokens_merged.numel() == num_toks_sfd * num_features);

  TORCH_CHECK(tokens_all_devices.is_cuda());
  TORCH_CHECK(tokens_all_devices.ndimension() == 1);
  
  TORCH_CHECK(indices_sfd.is_cuda());
  TORCH_CHECK(indices_sfd.ndimension() == 1);
  TORCH_CHECK(indices_sfd.scalar_type() == torch::kInt);
  TORCH_CHECK(indices_sfd.numel() == num_toks_sfd * num_devices);

  TORCH_CHECK(bins_sfd.is_cuda());
  TORCH_CHECK(bins_sfd.ndimension() == 1);
  TORCH_CHECK(bins_sfd.scalar_type() == torch::kInt);
  TORCH_CHECK(bins_sfd.numel() == num_devices);

  // Exit early if there is no work to do.
  if (tokens_merged.numel() == 0) return;

  switch (tokens_merged.scalar_type()) {
    case torch::kFloat16:
      CUDA_CALL(post_combine::PostCombineMerge(
          tokens_merged.data_ptr<c10::Half>(),
          tokens_all_devices.data_ptr<c10::Half>(),
          indices_sfd.data_ptr<int>(),
          bins_sfd.data_ptr<int>(),
          num_toks_sfd,
          num_features, 
          num_devices,
          c10::cuda::getCurrentCUDAStream()));
    case torch::kFloat32:
      CUDA_CALL(post_combine::PostCombineMerge(
          tokens_merged.data_ptr<float>(),
          tokens_all_devices.data_ptr<float>(),
          indices_sfd.data_ptr<int>(),
          bins_sfd.data_ptr<int>(),
          num_toks_sfd,
          num_features, 
          num_devices,
          c10::cuda::getCurrentCUDAStream()));
    case torch::kBFloat16:
      CUDA_CALL(post_combine::PostCombineMerge(
          tokens_merged.data_ptr<c10::BFloat16>(),
          tokens_all_devices.data_ptr<c10::BFloat16>(),
          indices_sfd.data_ptr<int>(),
          bins_sfd.data_ptr<int>(),
          num_toks_sfd,
          num_features, 
          num_devices,
          c10::cuda::getCurrentCUDAStream()));
  }
}

void post_combine_merge_r(
    torch::Tensor tokens_merged, 
    torch::Tensor tokens_all_devices, 
    torch::Tensor re_idx_mat, 
    int num_toks_orig, 
    int num_features, 
    int num_devices) {
  TORCH_CHECK(tokens_merged.is_cuda());
  TORCH_CHECK(tokens_merged.ndimension() == 1);
  TORCH_CHECK(tokens_merged.scalar_type() == tokens_all_devices.scalar_type());
  TORCH_CHECK(tokens_merged.numel() == num_toks_orig * num_features);

  TORCH_CHECK(tokens_all_devices.is_cuda());
  TORCH_CHECK(tokens_all_devices.ndimension() == 1);

  TORCH_CHECK(re_idx_mat.is_cuda());
  TORCH_CHECK(re_idx_mat.ndimension() == 1);
  TORCH_CHECK(re_idx_mat.scalar_type() == torch::kInt);
  TORCH_CHECK(re_idx_mat.numel() == num_toks_orig * num_devices);

  // Exit early if there is no work to do.
  if (tokens_merged.numel() == 0) return;

  switch (tokens_merged.scalar_type()) {
    case torch::kFloat16:
      CUDA_CALL(post_combine::PostCombineMergeR(
          tokens_merged.data_ptr<c10::Half>(),
          tokens_all_devices.data_ptr<c10::Half>(),
          re_idx_mat.data_ptr<int>(),
          num_toks_orig,
          num_features, 
          num_devices,
          c10::cuda::getCurrentCUDAStream()));
    case torch::kFloat32:
      CUDA_CALL(post_combine::PostCombineMergeR(
          tokens_merged.data_ptr<float>(),
          tokens_all_devices.data_ptr<float>(),
          re_idx_mat.data_ptr<int>(),
          num_toks_orig,
          num_features, 
          num_devices,
          c10::cuda::getCurrentCUDAStream()));
    case torch::kBFloat16:
      CUDA_CALL(post_combine::PostCombineMergeR(
          tokens_merged.data_ptr<c10::BFloat16>(),
          tokens_all_devices.data_ptr<c10::BFloat16>(),
          re_idx_mat.data_ptr<int>(),
          num_toks_orig,
          num_features, 
          num_devices,
          c10::cuda::getCurrentCUDAStream()));
  }
}

void post_combine_assign_r(
    torch::Tensor tokens_all_devices_grad, 
    torch::Tensor tokens_merged_grad, 
    torch::Tensor re_idx_mat, 
    int num_toks_orig, 
    int num_sfd_tokens,
    int num_features, 
    int num_devices) {
  TORCH_CHECK(tokens_all_devices_grad.is_cuda());
  TORCH_CHECK(tokens_all_devices_grad.ndimension() == 1);
  TORCH_CHECK(tokens_all_devices_grad.scalar_type() == tokens_merged_grad.scalar_type());
  TORCH_CHECK(tokens_all_devices_grad.numel() == num_sfd_tokens * num_features);

  TORCH_CHECK(tokens_merged_grad.is_cuda());
  TORCH_CHECK(tokens_merged_grad.ndimension() == 1);
  TORCH_CHECK(tokens_merged_grad.numel() == num_toks_orig * num_features);

  TORCH_CHECK(re_idx_mat.is_cuda());
  TORCH_CHECK(re_idx_mat.ndimension() == 1);
  TORCH_CHECK(re_idx_mat.scalar_type() == torch::kInt);
  TORCH_CHECK(re_idx_mat.numel() == num_toks_orig * num_devices);

  // Exit early if there is no work to do.
  if (tokens_all_devices_grad.numel() == 0) return;

  switch (tokens_all_devices_grad.scalar_type()) {
    case torch::kFloat16:
      CUDA_CALL(post_combine::PostCombineAssignR(
          tokens_all_devices_grad.data_ptr<c10::Half>(),
          tokens_merged_grad.data_ptr<c10::Half>(),
          re_idx_mat.data_ptr<int>(),
          num_toks_orig, 
          num_sfd_tokens,
          num_features, 
          num_devices,
          c10::cuda::getCurrentCUDAStream()));
    case torch::kFloat32:
      CUDA_CALL(post_combine::PostCombineAssignR(
          tokens_all_devices_grad.data_ptr<float>(),
          tokens_merged_grad.data_ptr<float>(),
          re_idx_mat.data_ptr<int>(),
          num_toks_orig, 
          num_sfd_tokens,
          num_features, 
          num_devices,
          c10::cuda::getCurrentCUDAStream()));
    case torch::kBFloat16:
      CUDA_CALL(post_combine::PostCombineAssignR(
          tokens_all_devices_grad.data_ptr<c10::BFloat16>(),
          tokens_merged_grad.data_ptr<c10::BFloat16>(),
          re_idx_mat.data_ptr<int>(),
          num_toks_orig, 
          num_sfd_tokens,
          num_features, 
          num_devices,
          c10::cuda::getCurrentCUDAStream()));
  }
}

} // namespace occult