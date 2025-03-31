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

namespace occult {
namespace collaborate {

__global__ void BuildCollaborateGraphKernel(
        int * __restrict__ graph,
        const short * __restrict__ te,
        int kTokensPerBlock,
        int num_tokens,
        int top_k,
        int num_experts) {
  int tok_chunk_start = kTokensPerBlock * blockIdx.x;

  for (int i = 0; i < kTokensPerBlock; i += 1) {
    int tok_idx = tok_chunk_start + i;
    if (tok_idx < num_tokens) {
        for (int j = 0; j < top_k; j += 1) {
            for (int k = 0; k < top_k; k += 1) {
                if (k != j) {
                    at::native::fastAtomicAdd(graph, te[tok_idx * top_k + j] * num_experts + te[tok_idx * top_k + k], \
                        num_experts * num_experts, 1, true);
                }
            }
        }
    }
  }
}

cudaError_t BuildCollaborateGraph(
        int * __restrict__ graph,
        const short * __restrict__ te,
        int num_tokens,
        int top_k,
        int num_experts,
        cudaStream_t stream) {
  const int kTokensPerBlock = 32;
  int num_tok_chunks = std::ceil((float)num_tokens / kTokensPerBlock);
  dim3 grid_dim(num_tok_chunks, 1, 1);
  BuildCollaborateGraphKernel<<<grid_dim, 1, 0, stream>>>(
          graph,
          te,
          kTokensPerBlock,
          num_tokens,
          top_k,
          num_experts);
  return cudaGetLastError();
}

}

void build_collaborate_graph(
    torch::Tensor graph,
    torch::Tensor te,
    int num_tokens,
    int top_k,
    int num_experts) {
  TORCH_CHECK(graph.is_cuda());
  TORCH_CHECK(graph.ndimension() == 1);
  TORCH_CHECK(graph.scalar_type() == torch::kInt);
  TORCH_CHECK(graph.numel() == num_experts * num_experts);

  TORCH_CHECK(te.is_cuda());
  TORCH_CHECK(te.ndimension() == 1);
  TORCH_CHECK(te.scalar_type() == torch::kInt16);
  TORCH_CHECK(te.numel() == num_tokens * top_k);

  // Exit early if there is no work to do.
  if (graph.numel() == 0) return;

  CUDA_CALL(collaborate::BuildCollaborateGraph(
          graph.data_ptr<int>(),
          te.data_ptr<short>(),
          num_tokens,
          top_k,
          num_experts,
          c10::cuda::getCurrentCUDAStream()));
}

}