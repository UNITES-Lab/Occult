#include "pre_dispatch.h"
#include "post_dispatch.h"
#include "pre_combine.h"
#include "post_combine.h"
#include "graph.h"
#include "re_rout.h"
#include "condense.h"

#include <torch/extension.h>

namespace occult {

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("pre_dispatch_count", &pre_dispatch_count, "(fwd) count the number of tokens dispatched to each device.");
  m.def("post_dispatch_count", &post_dispatch_count, "(fwd) count the repeating times for each token.");
  m.def("post_dispatch_assign_e", &post_dispatch_assign_e, "(fwd) assign the expert index to the expanded vector.");
  m.def("post_dispatch_assign_idx", &post_dispatch_assign_idx, "(fwd) assign the token index to the expanded vector.");
  m.def("re_idx_pre_combine", &re_idx_pre_combine, "(fwd)");
  m.def("re_idx_post_combine", &re_idx_post_combine, "(fwd)");
  m.def("pre_combine_merge", &pre_combine_merge, "(test)");
  m.def("pre_dispatch_0", &pre_dispatch_0, "(test)");
  m.def("pre_dispatch_1", &pre_dispatch_1, "(test)");
  m.def("post_dispatch_0", &post_dispatch_0, "(test)");
  m.def("post_dispatch_1", &post_dispatch_1, "(test)");
  m.def("post_dispatch_merge_r", &post_dispatch_merge_r, "(test)");
  m.def("pre_combine_merge_r", &pre_combine_merge_r, "(test)");
  m.def("pre_combine_assign_r", &pre_combine_assign_r, "(test)");
  m.def("post_combine_merge_r", &post_combine_merge_r, "(test)");
  m.def("post_combine_assign_r", &post_combine_assign_r, "(test)");
  m.def("pre_dispatch_assign_re_idx", &pre_dispatch_assign_re_idx, "(test)");
  m.def("build_collaborate_graph", &build_collaborate_graph, "(test)");
  m.def("rerouting_dist", &rerouting_dist, "(test)");
  m.def("rerouting_topk", &rerouting_topk, "(test)");
  m.def("brim_condense", &brim_condense, "brim condense");
}

}  // namespace occult
