// Python bindings for the POC transports and helpers. Tensors in, raw pointers to the C++ layer.
#include <ATen/cuda/CUDAContext.h>
#include <torch/extension.h>

#include <optional>
#include <vector>

#include "gin_kv.h"
#include "kvutil.h"
#include "verbs_kv.h"
#include "raw_gdaki.h"

namespace py = pybind11;
using namespace hpoc;

static cudaStream_t cur() { return at::cuda::getCurrentCUDAStream().stream(); }
template <typename T>
static T* ptr_or_null(const std::optional<torch::Tensor>& t) {
  return t.has_value() ? (T*)t->data_ptr() : nullptr;
}
// device-visible pointer of a pinned host int32 tensor (zero-copy request descriptor), or null
static const int* host_index_ptr(const std::optional<torch::Tensor>& t) {
  if (!t.has_value()) return nullptr;
  TORCH_CHECK(!t->is_cuda() && t->is_pinned() && t->scalar_type() == torch::kInt32, "var: pinned CPU int32 tensor");
  void* d = nullptr;
  if (cudaHostGetDevicePointer(&d, t->data_ptr(), 0) != cudaSuccess) {
    cudaGetLastError();
    d = t->data_ptr();   // UVA: pinned host memory is device-accessible at its host address
  }
  return (const int*)d;
}
static void need_cuda(const torch::Tensor& t, const char* what) {
  TORCH_CHECK(t.is_cuda() && t.is_contiguous(), what, " must be a contiguous CUDA tensor");
}

static torch::Tensor gin_local_tensor(GinKV& g) {
  auto opts = torch::TensorOptions().dtype(torch::kUInt8);
  if (g.on_host()) {
    opts = opts.device(torch::kCPU);
  } else {
    int dev = 0;
    cudaGetDevice(&dev);
    opts = opts.device(torch::kCUDA, dev);
  }
  return torch::from_blob(g.local_ptr(), {g.local_bytes()}, [](void*) {}, opts);
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("gin_unique_id", []() { return py::bytes(gin_unique_id()); });

  py::class_<GinKV>(m, "GinKV")
      .def(py::init([](py::bytes uid, int rank, int nranks, int64_t bytes, bool on_host, int n_ctx, int qdepth,
                       bool strong, int n_signals) {
             return new GinKV(std::string(uid), rank, nranks, bytes, on_host, n_ctx, qdepth, strong, n_signals);
           }),
           py::arg("uid"), py::arg("rank"), py::arg("nranks"), py::arg("local_bytes"), py::arg("on_host"),
           py::arg("n_ctx") = 2, py::arg("queue_depth") = 1024, py::arg("strong_signals") = true,
           py::arg("n_signals") = 4)
      .def("local", &gin_local_tensor)
      .def("rank", &GinKV::rank)
      .def("nranks", &GinKV::nranks)
      .def("post_gets",
           [](GinKV& g, torch::Tensor segs, torch::Tensor layer_ptr, torch::Tensor tickets, int peer, int ctx0,
              int n_ctx, std::optional<torch::Tensor> t_post, std::optional<torch::Tensor> var, int64_t var_stride) {
             need_cuda(segs, "segs");
             need_cuda(layer_ptr, "layer_ptr");
             need_cuda(tickets, "tickets");
             TORCH_CHECK(segs.scalar_type() == torch::kInt64 && segs.dim() == 2 && segs.size(1) == 4, "segs [n,4] int64");
             TORCH_CHECK(layer_ptr.scalar_type() == torch::kInt32, "layer_ptr int32");
             TORCH_CHECK(tickets.numel() * tickets.element_size() >= 16 * n_ctx * (layer_ptr.numel() - 1),
                         "tickets too small");
             TORCH_CHECK(n_ctx >= 1 && n_ctx <= 32, "n_ctx in [1, 32]");
             g.post_gets((const Seg*)segs.data_ptr(), layer_ptr.data_ptr<int>(), (int)layer_ptr.numel() - 1,
                         tickets.data_ptr(), peer, ctx0, n_ctx, ptr_or_null<uint64_t>(t_post), cur(),
                         host_index_ptr(var), var_stride);
           },
           py::arg("segs"), py::arg("layer_ptr"), py::arg("tickets"), py::arg("peer"), py::arg("ctx0") = 0,
           py::arg("n_ctx") = 2, py::arg("t_post") = py::none(), py::arg("var") = py::none(),
           py::arg("var_stride") = 0)
      .def("wait_layer",
           [](GinKV& g, torch::Tensor tickets, int layer, int ctx0, int n_ctx, std::optional<torch::Tensor> t_done) {
             g.wait_layer(tickets.data_ptr(), layer, ctx0, n_ctx, ptr_or_null<uint64_t>(t_done), cur());
           },
           py::arg("tickets"), py::arg("layer"), py::arg("ctx0") = 0, py::arg("n_ctx") = 2,
           py::arg("t_done") = py::none())
      .def("put_segs",
           [](GinKV& g, torch::Tensor segs, std::optional<torch::Tensor> ticket, int peer, int ctx, int threads) {
             need_cuda(segs, "segs");
             g.put_segs((const Seg*)segs.data_ptr(), (int)segs.size(0), ptr_or_null<void>(ticket), peer, ctx, threads,
                        cur());
           },
           py::arg("segs"), py::arg("ticket"), py::arg("peer"), py::arg("ctx") = 1, py::arg("threads") = 32)
      .def("poll",
           [](GinKV& g, torch::Tensor tickets, int n_layers, int ctx0, int n_ctx, torch::Tensor seq, torch::Tensor ready) {
             g.poll(tickets.data_ptr(), n_layers, ctx0, n_ctx, (const uint32_t*)seq.data_ptr(), (uint32_t*)ready.data_ptr(), cur());
           })
      .def("post_gets_tiled",
           [](GinKV& g, torch::Tensor segs, torch::Tensor layer_ptr, torch::Tensor tickets, int peer, int ctx0, int n_ctx,
              int max_steps, int64_t tile_bytes, torch::Tensor tsteps, std::optional<torch::Tensor> var,
              int64_t var_stride) {
             need_cuda(segs, "segs");
             need_cuda(layer_ptr, "layer_ptr");
             need_cuda(tickets, "tickets");
             need_cuda(tsteps, "tsteps");
             const int64_t nl = layer_ptr.numel() - 1;
             TORCH_CHECK(tickets.numel() * tickets.element_size() >= 16 * n_ctx * nl * max_steps, "tickets too small");
             TORCH_CHECK(n_ctx >= 1 && n_ctx <= 32 && max_steps >= 1 && tile_bytes > 0, "bad tiled arguments");
             g.post_gets_tiled((const Seg*)segs.data_ptr(), layer_ptr.data_ptr<int>(), (int)nl, tickets.data_ptr(), peer,
                               ctx0, n_ctx, max_steps, tile_bytes, (int*)tsteps.data_ptr(), cur(), host_index_ptr(var),
                               var_stride);
           },
           py::arg("segs"), py::arg("layer_ptr"), py::arg("tickets"), py::arg("peer"), py::arg("ctx0"), py::arg("n_ctx"),
           py::arg("max_steps"), py::arg("tile_bytes"), py::arg("tsteps"), py::arg("var") = py::none(),
           py::arg("var_stride") = 0)
      .def("put_multi",
           [](GinKV& g, torch::Tensor segs, int peer, int ctx0, int n_ctx) {
             need_cuda(segs, "segs");
             g.put_multi((const Seg*)segs.data_ptr(), (int)segs.size(0), peer, ctx0, n_ctx, cur());
           },
           py::arg("segs"), py::arg("peer"), py::arg("ctx0"), py::arg("n_ctx") = 2)
      .def("fence",
           [](GinKV& g, int peer, int ctx0, int n_ctx, int64_t remote_off, int64_t local_off, int sig,
              std::optional<torch::Tensor> t_done) {
             g.fence(peer, ctx0, n_ctx, remote_off, local_off, sig, ptr_or_null<uint64_t>(t_done), cur());
           },
           py::arg("peer"), py::arg("ctx0"), py::arg("n_ctx"), py::arg("remote_off"), py::arg("local_off"),
           py::arg("sig") = -1, py::arg("t_done") = py::none())
      .def("wait_ticket", [](GinKV& g, torch::Tensor ticket, int ctx) { g.wait_ticket(ticket.data_ptr(), ctx, cur()); },
           py::arg("ticket"), py::arg("ctx") = 1)
      .def("commit", [](GinKV& g, int peer, int ctx, int sig) { g.commit(peer, ctx, sig, cur()); }, py::arg("peer"),
           py::arg("ctx") = 1, py::arg("sig") = 0)
      .def("wait_signal", [](GinKV& g, int ctx, int sig, uint64_t v) { g.wait_signal(ctx, sig, v, cur()); },
           py::arg("ctx"), py::arg("sig"), py::arg("value"))
      .def("read_signal", &GinKV::read_signal_host, py::arg("ctx"), py::arg("sig"))
      .def("destroy", &GinKV::destroy);

  m.def("fill_pattern_host",
        [](torch::Tensor dst, int64_t user, int64_t layer, int64_t word0, int64_t seed) {
          TORCH_CHECK(!dst.is_cuda() && dst.is_contiguous() && dst.nbytes() % 8 == 0, "host uint8 view, 8-B multiple");
          py::gil_scoped_release nogil;
          fill_pattern_host(dst.data_ptr(), (int64_t)dst.nbytes() / 8, user, layer, word0, seed);
        },
        py::arg("dst"), py::arg("user"), py::arg("layer"), py::arg("word0"), py::arg("seed"));
  m.def("check_pattern_gpu",
        [](torch::Tensor base, torch::Tensor rows, int64_t seed, torch::Tensor bad) {
          need_cuda(rows, "rows");
          check_pattern_gpu(base.data_ptr(), rows.data_ptr<int64_t>(), (int)rows.size(0), seed,
                            (unsigned long long*)bad.data_ptr(), cur());
        },
        py::arg("base"), py::arg("rows"), py::arg("seed"), py::arg("bad"));
  m.def("fill_pattern_gpu",
        [](torch::Tensor base, torch::Tensor rows, int64_t seed) {
          need_cuda(rows, "rows");
          fill_pattern_gpu(base.data_ptr(), rows.data_ptr<int64_t>(), (int)rows.size(0), seed, cur());
        },
        py::arg("base"), py::arg("rows"), py::arg("seed"));
  m.def("check_pattern_host",
        [](torch::Tensor base, torch::Tensor rows, int64_t seed) {
          TORCH_CHECK(!rows.is_cuda(), "rows on CPU");
          py::gil_scoped_release nogil;
          return check_pattern_host(base.data_ptr(), rows.data_ptr<int64_t>(), (int)rows.size(0), seed);
        },
        py::arg("base"), py::arg("rows"), py::arg("seed"));
  m.def("enable_peer", [](int peer) {
    cudaError_t e = cudaDeviceEnablePeerAccess(peer, 0);
    if (e == cudaErrorPeerAccessAlreadyEnabled) cudaGetLastError();
    else TORCH_CHECK(e == cudaSuccess, cudaGetErrorString(e));
  });
  m.def("peer_copy", [](torch::Tensor dst, torch::Tensor src) {
    TORCH_CHECK(dst.is_cuda() && src.is_cuda() && dst.is_contiguous() && src.is_contiguous(), "contiguous GPU ranges required");
    TORCH_CHECK(dst.nbytes() == src.nbytes(), "peer copy byte mismatch");
    // P2P is enabled explicitly and both buffers use cudaMalloc. This form is
    // graph-capturable on the target stack, unlike cudaMemcpyPeerAsync there.
    cudaError_t e = cudaMemcpyAsync(dst.data_ptr(), src.data_ptr(), dst.nbytes(), cudaMemcpyDeviceToDevice, cur());
    TORCH_CHECK(e == cudaSuccess, cudaGetErrorString(e));
  });
  py::class_<VerbsKV>(m, "VerbsKV")
      .def(py::init<const std::string&, int64_t, bool, int, int, int, int, uint64_t, bool>(), py::arg("dev"), py::arg("bytes"),
           py::arg("gpu_buffer"), py::arg("nqp") = 2, py::arg("max_layers") = 64, py::arg("flush_mode") = 0,
           py::arg("cpu_core") = -1, py::arg("external_buffer") = 0, py::arg("host_reader") = false)
      .def("local_info", &VerbsKV::local_info)
      .def("connect", &VerbsKV::connect)
      .def("local", [](VerbsKV& v) {
        auto opts = torch::TensorOptions().dtype(torch::kUInt8);
        if (v.is_gpu_buffer()) {
          int dev = 0;
          cudaGetDevice(&dev);
          opts = opts.device(torch::kCUDA, dev);
        }
        return torch::from_blob(v.buffer(), {v.bytes()}, [](void*) {}, opts);
      })
      .def("publish_layer", &VerbsKV::publish_layer)
      .def("flags_ptr", &VerbsKV::flags_device_ptr)
      .def("post_reads",
           [](VerbsKV& v, torch::Tensor segs, torch::Tensor layer_ptr, uint32_t seq) {
             TORCH_CHECK(!segs.is_cuda() && segs.scalar_type() == torch::kInt64 && segs.is_contiguous(), "segs cpu int64");
             TORCH_CHECK(!layer_ptr.is_cuda() && layer_ptr.scalar_type() == torch::kInt32, "layer_ptr cpu int32");
             v.post_reads(segs.data_ptr<int64_t>(), layer_ptr.data_ptr<int>(), (int)layer_ptr.numel() - 1, seq);
           })
      .def("post_writes",
           [](VerbsKV& vk, torch::Tensor segs, torch::Tensor layer_ptr, uint32_t seq, int64_t fr, int64_t fl) {
             TORCH_CHECK(!segs.is_cuda() && segs.scalar_type() == torch::kInt64 && segs.is_contiguous(), "segs cpu int64");
             vk.post_writes(segs.data_ptr<int64_t>(), layer_ptr.data_ptr<int>(), (int)layer_ptr.numel() - 1, seq, fr, fl);
           })
      .def("wflags_ptr", &VerbsKV::wflags_device_ptr)
      .def("done_ptr", &VerbsKV::done_device_ptr)
      .def("write_sync",
           [](VerbsKV& v, torch::Tensor segs) {
             py::gil_scoped_release nogil;
             v.write_sync(segs.data_ptr<int64_t>(), (int)segs.size(0));
           })
      .def("wait_idle", [](VerbsKV& v) {
        py::gil_scoped_release nogil;
        v.wait_idle();
      })
      .def("worker_cpu_s", &VerbsKV::worker_cpu_s)
      .def("requests_done", &VerbsKV::requests_done)
      .def("gdr_writes_ordering", &VerbsKV::gdr_writes_ordering)
      .def("set_spin", &VerbsKV::set_spin)
      .def("progress_ptr", &VerbsKV::progress_device_ptr)
      .def("enable_gdr_progress", [](VerbsKV& v) {
        py::gil_scoped_release nogil;
        v.enable_gdr_progress();
      })
      .def("progress_gdr_ptr", &VerbsKV::progress_gdr_device_ptr)
      .def("post_reads_tiled",
           [](VerbsKV& v, torch::Tensor segs, torch::Tensor layer_ptr, uint32_t seq, int64_t tile_bytes,
              int first_layers) {
             TORCH_CHECK(!segs.is_cuda() && segs.scalar_type() == torch::kInt64 && segs.is_contiguous(), "segs cpu int64");
             TORCH_CHECK(!layer_ptr.is_cuda() && layer_ptr.scalar_type() == torch::kInt32, "layer_ptr cpu int32");
             TORCH_CHECK(tile_bytes > 0, "tile_bytes > 0");
             v.post_reads_tiled(segs.data_ptr<int64_t>(), layer_ptr.data_ptr<int>(), (int)layer_ptr.numel() - 1, seq,
                                tile_bytes, first_layers);
           },
           py::arg("segs"), py::arg("layer_ptr"), py::arg("seq"), py::arg("tile_bytes"), py::arg("first_layers") = 0)
      .def("post_rest", &VerbsKV::post_rest)
      .def("set_inline_post", &VerbsKV::set_inline_post)
      .def("set_trace", &VerbsKV::set_trace)
      .def("trace_read", &VerbsKV::trace_read)
      .def("destroy", &VerbsKV::destroy);
  py::class_<RawGdaki>(m, "RawGdaki")
      .def(py::init<const std::string&, int64_t, int, int>(), py::arg("dev"), py::arg("bytes"), py::arg("nqp") = 4,
           py::arg("sq_depth") = 4096)
      .def("local_info", &RawGdaki::local_info)
      .def("connect", &RawGdaki::connect)
      .def("local", [](RawGdaki& r) {
        int dev = 0;
        cudaGetDevice(&dev);
        return torch::from_blob(r.buffer(), {r.bytes()}, [](void*) {},
                                torch::TensorOptions().dtype(torch::kUInt8).device(torch::kCUDA, dev));
      })
      .def("nqp", &RawGdaki::nqp)
      .def("post_gets",
           [](RawGdaki& r, torch::Tensor segs, torch::Tensor layer_ptr, torch::Tensor tickets,
              std::optional<torch::Tensor> t_post, std::optional<torch::Tensor> var, int64_t var_stride) {
             need_cuda(segs, "segs");
             need_cuda(layer_ptr, "layer_ptr");
             TORCH_CHECK(tickets.numel() >= (int64_t)r.nqp() * (layer_ptr.numel() - 1), "tickets too small");
             r.post_gets((const Seg*)segs.data_ptr(), layer_ptr.data_ptr<int>(), (int)layer_ptr.numel() - 1,
                         (uint64_t*)tickets.data_ptr(), ptr_or_null<uint64_t>(t_post), cur(), host_index_ptr(var),
                         var_stride);
           },
           py::arg("segs"), py::arg("layer_ptr"), py::arg("tickets"), py::arg("t_post") = py::none(),
           py::arg("var") = py::none(), py::arg("var_stride") = 0)
      .def("wait_layer",
           [](RawGdaki& r, torch::Tensor tickets, int layer, std::optional<torch::Tensor> t_done) {
             r.wait_layer((const uint64_t*)tickets.data_ptr(), layer, ptr_or_null<uint64_t>(t_done), cur());
           },
           py::arg("tickets"), py::arg("layer"), py::arg("t_done") = py::none())
      .def("poll",
           [](RawGdaki& r, torch::Tensor tickets, int n_layers, torch::Tensor seq, torch::Tensor ready,
              std::optional<torch::Tensor> trace) {
             r.poll((const uint64_t*)tickets.data_ptr(), n_layers, (const uint32_t*)seq.data_ptr(), (uint32_t*)ready.data_ptr(), cur(),
                    ptr_or_null<unsigned long long>(trace));
           },
           py::arg("tickets"), py::arg("n_layers"), py::arg("seq"), py::arg("ready"), py::arg("trace") = py::none())
      .def("post_gets_tiled",
           [](RawGdaki& r, torch::Tensor segs, torch::Tensor layer_ptr, torch::Tensor tickets, int max_steps,
              int64_t tile_bytes, torch::Tensor tsteps, std::optional<torch::Tensor> var, int64_t var_stride,
              std::optional<torch::Tensor> trace, int version, std::optional<torch::Tensor> prog, int64_t seq,
              std::optional<torch::Tensor> seq_dev, int64_t slow_ns, int pub_ns, int64_t var_ptr) {
             need_cuda(segs, "segs");
             need_cuda(layer_ptr, "layer_ptr");
             need_cuda(tickets, "tickets");
             need_cuda(tsteps, "tsteps");
             const int64_t nl = layer_ptr.numel() - 1;
             TORCH_CHECK(tickets.numel() >= (int64_t)r.nqp() * nl * max_steps, "tickets too small");
             TORCH_CHECK(max_steps >= 1 && tile_bytes > 0, "bad tiled arguments");
             // var_ptr: a device address of the table index (enable_gdr_index) instead of a pinned host word
             const int* vp = var_ptr ? (const int*)var_ptr : host_index_ptr(var);
             r.post_gets_tiled((const Seg*)segs.data_ptr(), layer_ptr.data_ptr<int>(), (int)nl, (uint64_t*)tickets.data_ptr(),
                               max_steps, tile_bytes, (int*)tsteps.data_ptr(), cur(), vp, var_stride,
                               ptr_or_null<unsigned long long>(trace), version, ptr_or_null<uint64_t>(prog), (uint64_t)seq,
                               ptr_or_null<uint32_t>(seq_dev), slow_ns, pub_ns);
           },
           py::arg("segs"), py::arg("layer_ptr"), py::arg("tickets"), py::arg("max_steps"), py::arg("tile_bytes"),
           py::arg("tsteps"), py::arg("var") = py::none(), py::arg("var_stride") = 0, py::arg("trace") = py::none(),
           py::arg("version") = 1, py::arg("prog") = py::none(), py::arg("seq") = 0, py::arg("seq_dev") = py::none(),
           py::arg("slow_ns") = 0, py::arg("pub_ns") = 0, py::arg("var_ptr") = 0)
      .def("post_plan",
           [](RawGdaki& r, torch::Tensor desc, torch::Tensor woff, torch::Tensor tot, torch::Tensor watch,
              std::optional<torch::Tensor> var, int64_t var_ptr, std::optional<torch::Tensor> trace, int64_t slow_ns) {
             need_cuda(desc, "desc");
             need_cuda(woff, "woff");
             need_cuda(tot, "tot");
             need_cuda(watch, "watch");
             TORCH_CHECK(desc.dim() == 4 && desc.size(1) == r.nqp() && desc.size(3) == 3 &&
                         desc.scalar_type() == torch::kInt64 && desc.is_contiguous(), "desc: int64 [sets][nqp][rmax][3]");
             TORCH_CHECK(woff.dim() == 2 && woff.size(0) == desc.size(0) && woff.scalar_type() == torch::kInt32 &&
                         woff.is_contiguous(), "woff: int32 [sets][nwords]");
             TORCH_CHECK(tot.dim() == 2 && tot.size(0) == desc.size(0) && tot.size(1) == r.nqp() &&
                         tot.scalar_type() == torch::kInt32, "tot: int32 [sets][nqp]");
             TORCH_CHECK(watch.numel() >= woff.size(1) && watch.scalar_type() == torch::kInt64, "watch: int64 [nwords]");
             const int* vp = var_ptr ? (const int*)var_ptr : host_index_ptr(var);
             r.post_plan((const int64_t*)desc.data_ptr(), (int)desc.size(2), woff.data_ptr<int>(), (int)woff.size(1),
                         tot.data_ptr<int>(), (uint64_t*)watch.data_ptr(), vp, ptr_or_null<unsigned long long>(trace),
                         slow_ns, cur());
           },
           py::arg("desc"), py::arg("woff"), py::arg("tot"), py::arg("watch"), py::arg("var") = py::none(),
           py::arg("var_ptr") = 0, py::arg("trace") = py::none(), py::arg("slow_ns") = 0)
      .def("enable_gdr_index", &RawGdaki::enable_gdr_index)
      .def("set_index", &RawGdaki::set_index)
      .def("destroy", &RawGdaki::destroy);
  m.def("seq_inc", [](torch::Tensor seq) { seq_inc_gpu((uint32_t*)seq.data_ptr(), cur()); });
  // raw GDAKI single stream (HPOC_RAW_PRELAUNCH=3), after capture and before instantiation (CUDAGraph(keep_graph=True)):
  // the edge from the post kernel to the kernel after it becomes a programmatic edge (from the post kernel's
  // programmatic port), so that kernel may start once the post kernel triggers (on entry). Setting the edge during the
  // capture instead makes PyTorch's own capture queries fail (cudaErrorLossyQuery). Returns the number of edges changed.
  m.def("graph_programmatic_after_post", [](int64_t graph_ptr) {
    const cudaGraph_t g = (cudaGraph_t)graph_ptr;
    const void* target = raw_post_plan_kernel_ptr();
    auto ok = [](cudaError_t e, const char* what) {
      TORCH_CHECK(e == cudaSuccess, "graph_programmatic_after_post: ", what, ": ", cudaGetErrorString(e));
    };
    size_t n = 0;
    ok(cudaGraphGetNodes(g, nullptr, &n), "cudaGraphGetNodes");
    std::vector<cudaGraphNode_t> nodes(n);
    ok(cudaGraphGetNodes(g, nodes.data(), &n), "cudaGraphGetNodes");
    int changed = 0;
    for (cudaGraphNode_t node : nodes) {
      cudaGraphNodeType ty;
      if (cudaGraphNodeGetType(node, &ty) != cudaSuccess || ty != cudaGraphNodeTypeKernel) continue;
      cudaKernelNodeParams p{};
      if (cudaGraphKernelNodeGetParams(node, &p) != cudaSuccess) {   // e.g. driver-API kernels: not ours
        cudaGetLastError();
        continue;
      }
      if (p.func != target) continue;
      size_t m = 0;
      ok(cudaGraphNodeGetDependentNodes(node, nullptr, nullptr, &m), "cudaGraphNodeGetDependentNodes");
      std::vector<cudaGraphNode_t> outs(m);
      std::vector<cudaGraphEdgeData> eds(m);
      ok(cudaGraphNodeGetDependentNodes(node, outs.data(), eds.data(), &m), "cudaGraphNodeGetDependentNodes");
      for (size_t k = 0; k < m; ++k) {
        cudaGraphNodeType t2;
        ok(cudaGraphNodeGetType(outs[k], &t2), "cudaGraphNodeGetType");
        TORCH_CHECK(t2 == cudaGraphNodeTypeKernel, "graph_programmatic_after_post: the node after the post kernel is "
                    "not a kernel (type ", (int)t2, ")");
        ok(cudaGraphRemoveDependencies(g, &node, &outs[k], &eds[k], 1), "cudaGraphRemoveDependencies");
        cudaGraphEdgeData d = {};
        d.type = cudaGraphDependencyTypeProgrammatic;
        d.from_port = cudaGraphKernelNodePortProgrammatic;
        ok(cudaGraphAddDependencies(g, &node, &outs[k], &d, 1), "cudaGraphAddDependencies");
        ++changed;
      }
    }
    return changed;
  });
  // the same increment launched with programmatic stream serialization (raw GDAKI single stream: the bridge)
  m.def("seq_inc_pdl", [](torch::Tensor seq) {
    const cudaError_t e = seq_inc_pdl_gpu((uint32_t*)seq.data_ptr(), cur());
    TORCH_CHECK(e == cudaSuccess, "seq_inc_pdl: ", cudaGetErrorString(e));
  });
  m.def("trace_words", []() { return trace_words(); });
  // launch an instantiated CUDA graph (torch.cuda.CUDAGraph.raw_cuda_graph_exec()) on a stream, without Python's stream
  // context (raw GDAKI v3: the post graph right before the request graph)
  m.def("graph_launch", [](int64_t exec, int64_t stream) {
    cudaError_t e = cudaGraphLaunch((cudaGraphExec_t)exec, (cudaStream_t)stream);
    TORCH_CHECK(e == cudaSuccess, "cudaGraphLaunch: ", cudaGetErrorString(e));
  });
  m.def("calibrate_clock", [](int n) {
    py::gil_scoped_release nogil;
    return calibrate_clock(n);
  });
  m.def("relay_tiles", [](int64_t prog, int64_t host_flags, int n_layers, torch::Tensor seq, torch::Tensor tsteps,
                          std::optional<torch::Tensor> trace, int version) {
    relay_tiles_gpu((const volatile unsigned long long*)prog, (const volatile uint32_t*)host_flags, n_layers,
                    (const uint32_t*)seq.data_ptr(), (int32_t*)tsteps.data_ptr(), cur(), ptr_or_null<unsigned long long>(trace),
                    version);
  }, py::arg("prog"), py::arg("host_flags"), py::arg("n_layers"), py::arg("seq"), py::arg("tsteps"),
     py::arg("trace") = py::none(), py::arg("version") = 1);
  m.def("relay_flags", [](int64_t host_flags, int n_layers, torch::Tensor seq, torch::Tensor ready,
                          std::optional<torch::Tensor> trace) {
    relay_flags_gpu((const volatile uint32_t*)host_flags, n_layers, (const uint32_t*)seq.data_ptr(), (uint32_t*)ready.data_ptr(), cur(),
                    ptr_or_null<unsigned long long>(trace));
  }, py::arg("host_flags"), py::arg("n_layers"), py::arg("seq"), py::arg("ready"), py::arg("trace") = py::none());
  m.def("set_flag_seq", [](int64_t flags_addr, int layer, torch::Tensor seq) {
    set_flag_seq_gpu((volatile uint32_t*)flags_addr, layer, (const uint32_t*)seq.data_ptr(), cur());
  });
  m.def("wait_flags_seq",
        [](int64_t flags_addr, int layer, torch::Tensor seq, std::optional<torch::Tensor> stamp) {
          wait_flags_seq_gpu((const volatile uint32_t*)flags_addr, layer, (const uint32_t*)seq.data_ptr(),
                             ptr_or_null<uint64_t>(stamp), cur());
        },
        py::arg("flags_addr"), py::arg("layer"), py::arg("seq"), py::arg("stamp") = py::none());
  m.def("spin", [](int64_t ns) { spin_gpu(ns, cur()); });
  m.def("hog", [](int64_t ns, int blocks, int threads) { hog_gpu(ns, blocks, threads, cur()); },
        py::arg("ns"), py::arg("blocks"), py::arg("threads") = 128);
  m.def("green_streams", [](int n_sms) {
    uint64_t a = 0, b = 0;
    int na = 0, nb = 0;
    green_streams(n_sms, &a, &b, &na, &nb);
    return py::make_tuple(a, b, na, nb);
  });
  m.def("stamp", [](torch::Tensor dst) { stamp_gpu((uint64_t*)dst.data_ptr(), cur()); });
  m.def("wait_flag",
        [](int64_t flag_addr, uint32_t value, std::optional<torch::Tensor> stamp) {
          wait_flag_gpu((const volatile uint32_t*)flag_addr, value, ptr_or_null<uint64_t>(stamp), cur());
        },
        py::arg("flag_addr"), py::arg("value"), py::arg("stamp") = py::none());
}
