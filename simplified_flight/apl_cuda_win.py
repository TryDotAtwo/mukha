"""Load the resident APL routing and cable kernels on Windows."""

import ctypes as ct
from pathlib import Path

from .dnovs2_cuda import NvrtcModule, _check


def _forest_segments(forest):
    """Group the prepared Hines forest into dependency layers of paths."""
    import numpy as np

    parent = forest["parent"]
    child_ptr = forest["child_ptr"].tolist()
    children = forest["child_ids"].tolist()
    # Continuing through the highest-ranked child minimizes the maximum number
    # of segment boundaries absent a chain cap. Use subtree size to break ties.
    rank, size, preferred = [0] * len(parent), [1] * len(parent), [-1] * len(parent)
    for node in reversed(forest["level_nodes"].tolist()):
        descendants = children[child_ptr[node]:child_ptr[node + 1]]
        if not descendants:
            continue
        desc = sorted(descendants, key=lambda child: (rank[child], size[child]), reverse=True)
        preferred[node] = desc[0]
        rank[node] = rank[desc[0]]
        if len(desc) > 1:
            rank[node] = max(rank[node], rank[desc[1]] + 1)
        size[node] += sum(size[child] for child in desc)

    max_path = 64
    frontier = list(map(int, np.flatnonzero(parent < 0)))
    segment_ptr, segment_nodes, levels = [0], [], []
    while frontier:
        start = len(segment_ptr) - 1
        following = []
        can_eliminate = False
        for node in frontier:
            while True:
                segment_nodes.append(node)
                length = len(segment_nodes) - segment_ptr[-1]
                next_node = preferred[node] if length < max_path else -1
                descendants = children[child_ptr[node]:child_ptr[node + 1]]
                following.extend(child for child in descendants if child != next_node)
                can_eliminate |= bool(descendants)
                if next_node < 0:
                    segment_ptr.append(len(segment_nodes))
                    break
                node = next_node
        levels.append((start, len(frontier), can_eliminate))
        frontier = following
    if len(segment_nodes) != len(parent):
        raise ValueError("Hines segments do not cover the prepared forest")
    eliminate = [(start, size) for start, size, needed in reversed(levels) if needed]
    substitute = [(start, size) for start, size, _ in levels]
    return np.asarray(segment_ptr, np.int32), np.asarray(segment_nodes, np.int32), eliminate, substitute


class ResidentAplCudaWin(NvrtcModule):
    def __init__(self, stream, toolkit_bin, source_dir):
        names = ("contributions_resident", "reduce_graph", "reduce_forest",
                 "make_rhs_resident", "eliminate", "substitute_resident",
                 "eliminate_segments", "substitute_segments")
        route = (source_dir / "apl_cuda_contact_route_resident.cu").read_bytes()
        forest = (source_dir / "apl_cuda_forest_resident.cu").read_bytes()
        route = route[route.index(b"__global__ void contributions_resident"):route.index(b"void check_groups(")]
        forest = forest[forest.index(b"__global__ void make_rhs_resident"):forest.index(b"__global__ void increment")]
        segments = Path(__file__).with_name("hines_segments_cuda.cu").read_bytes()
        source = b"typedef int int32_t; typedef long long int64_t;\n" + route + forest + segments
        super().__init__(stream, toolkit_bin, source.replace(b"__global__ void", b'extern "C" __global__ void'),
                         "apl_resident_device.cu")
        try:
            self.kernels = {name: self.function(name) for name in names}
        except Exception:
            self.close()
            raise

    def enqueue(self, name, count, *inputs):
        import torch

        if not self.module or count < 0:
            raise ValueError("invalid resident APL launch")
        kernel = self.kernels[name]
        if count == 0:
            return
        values = []
        for value in inputs:
            if type(value) is int and -(2**31) <= value < 2**31:
                values.append(ct.c_int32(value))
            elif (isinstance(value, torch.Tensor) and value.device == self.stream.device
                  and value.is_contiguous()):
                values.append(ct.c_void_p(value.data_ptr()))
            else:
                raise ValueError("expected an int32 or contiguous CUDA buffer on the owning device")
        args = (ct.c_void_p * len(values))(*(ct.addressof(value) for value in values))
        with torch.cuda.device(self.stream.device):
            _check(self.driver.cuLaunchKernel(kernel, (count + 127) // 128, 1, 1, 128, 1, 1, 0,
                                             ct.c_void_p(self.stream.cuda_stream), args, None), name)

    def bind_tick(self, timed, buffers, *, route, forest, eliminate_levels, substitute_levels,
                  capture_route=False, forest_segments=None, sparse_ordinary=None):
        """Bind validated device arrays for prepare → route → Hines → finish.

        The owning runtime supplies the same maps and workspace for each tick.
        Hooks enqueue local plasticity or the eye update on the same stream.
        """
        if timed.stream != self.stream:
            raise ValueError("the timed phases and APL must share one CUDA stream")
        n, f = buffers.n, buffers.forest_n
        source, weight, point, local, contribution, graph_ptr, graph_rows, graph, \
            parent_ptr, parent_rows, child_ptr, child_rows, fraction, membrane = route
        old, current, cdt, leak, rest, rhs, nodes, children_ptr, children, parent, axial, diag, output = forest
        for field, tensor in (("arrived_point", point), ("arrived_local", local), ("graph", graph),
                              ("membrane", membrane), ("apl_v", old), ("forest_input", current),
                              ("forest_output", output)):
            if getattr(buffers, field) != tensor.data_ptr():
                raise ValueError(f"APL tick buffer mismatch for {field}")
        count = source.numel()
        phases = [
            ("contributions_resident", count, count, source, weight, point, local, contribution),
            ("reduce_graph", n, n, graph_ptr, graph_rows, contribution, graph),
            ("reduce_forest", f, f, parent_ptr, parent_rows, child_ptr, child_rows, fraction, contribution, membrane),
            ("make_rhs_resident", f, f, old, current, cdt, leak, rest, rhs),
        ]
        if forest_segments is None:
            phases.extend(("eliminate", size, start, size, nodes, children_ptr, children, axial, diag, rhs)
                          for start, size in eliminate_levels)
            phases.extend(("substitute_resident", size, start, size, nodes, parent, axial, diag, rhs, output)
                          for start, size in substitute_levels)
        else:
            ptr, path = forest_segments
            phases.extend(("eliminate_segments", size, start, size, ptr, path, children_ptr, children,
                           axial, diag, rhs) for start, size in eliminate_levels)
            phases.extend(("substitute_segments", size, start, size, ptr, path, parent, axial, diag,
                           rhs, output) for start, size in substitute_levels)

        def enqueue_route():
            for name, count, *inputs in phases:
                self.enqueue(name, count, *inputs)

        if capture_route:
            import torch

            # All route and cable parameters are resident and independent of the tick index.
            execution = torch.cuda.CUDAGraph()
            with torch.cuda.graph(execution, stream=self.stream, capture_error_mode="thread_local"):
                enqueue_route()
            enqueue_route = execution.replay

        def advance(tick, point_drive, forest_drive, *, before_route=None, after_route=None,
                    before_point_reset=None, after_finish=None, finish_phase="finish"):
            timed.enqueue("prepare", buffers, tick, forest_drive)
            if before_route is not None:
                before_route(tick)
            enqueue_route()
            if after_route is not None:
                after_route(tick)
            if sparse_ordinary is not None and finish_phase == "finish":
                sparse_ordinary(finish_phase, tick, point_drive)
            else:
                timed.enqueue(finish_phase, buffers, tick, point_drive)
            if before_point_reset is not None:
                before_point_reset(tick)
                timed.enqueue("finish_after_graded", buffers, tick, point_drive)
            if after_finish is not None:
                after_finish(tick)

        # Drivers only see raw pointers, so the closure must own the arrays
        # even when replay replaces the Python launch loop.
        advance.route_buffers = phases
        return advance

    def bind_prepared_tick(self, timed, config, workspace, route_maps, forest_maps, *, capture_route=False,
                           segment_forest=False, sparse_ordinary=None):
        """Upload the existing router and Hines preparers' arrays once per owner."""
        import torch

        n, f = config.n, config.forest_n
        level_ptr = forest_maps["level_ptr"]
        if (len(level_ptr) < 2 or level_ptr[0] != 0 or level_ptr[-1] != f
                or any(right <= left for left, right in zip(level_ptr, level_ptr[1:]))
                or len(route_maps["graph_ptr"]) != n + 1
                or len(route_maps["parent_ptr"]) != f + 1 or len(route_maps["child_ptr"]) != f + 1):
            raise ValueError("prepared route/forest maps do not fit the timed owner")
        levels = [(int(left), int(right - left)) for left, right in zip(level_ptr, level_ptr[1:])]
        eliminate_levels, substitute_levels = levels[-2::-1], levels
        segments = None
        if segment_forest:
            ptr, path, eliminate_levels, substitute_levels = _forest_segments(forest_maps)
        with torch.cuda.stream(self.stream):
            route, forest = [
                {name: torch.as_tensor(value, device=self.stream.device) for name, value in maps.items()
                 if name != "level_ptr"}
                for maps in (route_maps, forest_maps)
            ]
            contribution = torch.empty_like(route["weight"])
            rhs = torch.empty_like(workspace["apl_v"])
            if segment_forest:
                segments = tuple(torch.as_tensor(array, device=self.stream.device) for array in (ptr, path))
        return self.bind_tick(
            timed, config,
            route=(route["source"], route["weight"], workspace["arrived_point"], workspace["arrived_local"],
                   contribution, route["graph_ptr"], route["graph_rows"], workspace["graph"],
                   route["parent_ptr"], route["parent_rows"], route["child_ptr"], route["child_rows"],
                   route["fraction"], workspace["membrane"]),
            forest=(workspace["apl_v"], workspace["forest_input"], forest["cdt"], forest["leak"], forest["rest"],
                    rhs, forest["level_nodes"], forest["child_ptr"], forest["child_ids"], forest["parent"],
                    forest["axial"], forest["diag"], workspace["forest_output"]),
            eliminate_levels=eliminate_levels, substitute_levels=substitute_levels, capture_route=capture_route,
            forest_segments=segments, sparse_ordinary=sparse_ordinary,
        )
