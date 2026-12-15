"""What a step costs, as counts of primitive work: the machine-independent half of the cost model.

`terms(step, library)` maps a `Step` to {term: amount}. A calibration (`qctn.cost.calibration`) gives each term a
price in seconds on one machine (one for the host, one for the device), and a step's time is the sum of
amount x price.

A step takes one *route* through the library (`path`), found by reading the libraries (NumPy 2.5
`numpy/_core/numeric.py` `tensordot`, `einsum.c.src`, `nditer_constr.c`; CuPy 14 `cupy/linalg/_product.py`
`tensordot`, `cupy/linalg/_einsum.py` `reduced_binary_einsum`):

- `td.gemm`    `tensordot`: transpose each operand to (kept, contracted) groups, reshape to a matrix, one GEMM.
- `td.inner`   `tensordot` with nothing kept (the result is 0-d): a dot product.
- `td.scalar`  `tensordot` with a 0-d operand: an element-wise product.
- `es.nditer`  `numpy.einsum`: one C loop nest over all labels.
- `es.scalar`  `cupy.einsum` with a 0-d operand: an element-wise product.
- `es.mul`     `cupy.einsum` with no contracted label (outer product, or shared labels all kept): one
               element-wise product of broadcast views.
- `es.matmul`  `cupy.einsum` with contracted labels and no kept shared label: transpose to (kept, contracted),
               reshape, `matmul`, and a transposed view of the result.
- `es.bmatmul` the same with kept shared labels (hyperindex groups that survive): a batched `matmul`.

Route terms, `<route>:<term>` (the route's fixed costs):

- `call`  1 per step.
- `axes`  number of axes handled (both operands and the result): per-axis bookkeeping.
- `copy`  operands copied before the product (0, 1 or 2): the reshape to a matrix needs each group of axes to be
          adjacent and in order in memory; otherwise the library gathers the operand into a new array.
- `swap`  (`cupy.einsum`) operands whose groups are each adjacent in memory but not in the order `matmul` wants:
          no gather at the reshape, but `matmul` copies them.
- `after_blas`  (CuPy, routes made of element-wise kernels only) 1 when the step before ended with a cuBLAS
          product; the only term that depends on the step's place in the plan (`ends_with_blas`).

Work terms, shared by the routes that do that work. A *traversal* is an element-wise pass (a copy, or a product
of broadcast operands); `traversal` gives its number of axes d after merging axes that are adjacent in memory in
every array involved, as NumPy's iterators and CuPy's kernels do, and the length of its innermost merged axis.

- `copy:el`, `mul:el`            elements traversed by the copies / by the element-wise product.
- `copy:iters`, `mul:iters`      (NumPy) inner-loop invocations of that traversal: elements / inner length.
- `copy:el_wide`, `mul:el_wide`  (CuPy) elements x d for traversals with d = 18 or d >= 20. A CuPy kernel
                                 computes each element's address from d indices; measured on a V100 (CuPy 14.2,
                                 CUDA 12.9), it costs about 0.05 ns per element and axis for these d: 35 to 64
                                 times the price per element at d <= 17 and d = 19 (at d = 18 and 20; more
                                 with more axes), whatever the array's size
                                 (`src/notes/ext-cost-model.md`).
- `gemm:flops`, `gemm:in_el`, `gemm:out_el`   multiply-adds of the matrix product, elements of its operands and
                                 of its result. `gemm:thin_el`: operand and result elements when the result has
                                 at most 2 rows or columns (matrix-vector-like shapes, slower per element).
                                 `gemm:flops_1t` (NumPy) replaces `gemm:flops` for products of at most 2^18
                                 multiply-adds, which OpenBLAS runs on one thread.
- `bgemm:*`                      the same for `cupy.matmul` (batched GEMM), with `bgemm:batch` the number of
                                 matrices and `bgemm:dot_el` the operand elements when each product is an inner
                                 product (1 x K times K x 1).
- `dot:el`                       elements of `tensordot`'s inner product.
- `nditer:*`                     `numpy.einsum` (see `nditer_shape`): `flops_w` / `flops_s`, the multiply-adds
                                 when the inner loop writes a row of the result / accumulates into one element;
                                 `rows`, inner-loop invocations when einsum runs its own nested loops (at most
                                 3 merged axes); with more axes it drives the buffered iterator: `rows_buf`,
                                 the rows it gathers into its buffers, `fills`, its buffer refills, and
                                 `fills_nd`, refills x axes (each refill recomputes the iterator's
                                 coordinates). A summed label in the middle of the iteration order makes the
                                 refills as small as 4 elements, and the step some 20 times slower per
                                 multiply-add.
"""
from __future__ import annotations

from qctn.cost.steps import LIBRARIES, Step, by_letter, nditer_order, strides

GEMM_ONE_THREAD = 1 << 18  # OpenBLAS: GEMM with M*N*K up to 65536 * GEMM_MULTITHREAD_THRESHOLD (4) is not threaded
NDITER_BUFFER = 8192  # numpy.nditer's default buffer size, in elements


def _is_run(memory, group) -> bool:
    """`group`'s labels are adjacent and in this order in `memory`."""
    if len(group) <= 1:
        return True
    i = memory.index(group[0])
    return tuple(memory[i:i + len(group)]) == tuple(group)


def _layout(memory, groups) -> str:
    """How an array laid out as `memory` becomes one axis per group: 'ok' (a view, C-contiguous), 'swap' (a view,
    groups not in this order in memory) or 'copy' (a gather)."""
    if not all(_is_run(memory, g) for g in groups):
        return "copy"
    pos = [memory.index(g[0]) for g in groups if g]
    return "ok" if pos == sorted(pos) else "swap"


def traversal(order, arrays, dims) -> tuple[int, int]:
    """An element-wise pass over axes `order` (outermost first) reading or writing `arrays`, each a
    {label: stride} with 0 for a label the array is broadcast along. Returns (d, inner): the number of axes left
    after merging neighbours that are adjacent in memory in every array (stride of the outer one = dimension x
    stride of the inner one), and the length of the innermost merged axis."""
    if not order:
        return 1, 1
    d, inner, tail = 1, dims[order[-1]], True
    for outer, nxt in zip(reversed(order[:-1]), reversed(order[1:])):
        if all(a.get(outer, 0) == dims[nxt] * a.get(nxt, 0) for a in arrays):
            if tail:
                inner *= dims[outer]
        else:
            d += 1
            tail = False
    return d, inner


def wide(d: int) -> bool:
    """CuPy element-wise kernels with this many axes take the slow path (see the module's notes)."""
    return d == 18 or d >= 20


def _traverse(t: dict, name: str, n: int, order, arrays, dims, library: str) -> None:
    """Add the terms of an element-wise pass over `n` elements."""
    d, inner = traversal(order, arrays, dims)
    t[f"{name}:el"] = t.get(f"{name}:el", 0.0) + n
    if library == "cupy":
        if wide(d):
            t[f"{name}:el_wide"] = t.get(f"{name}:el_wide", 0.0) + n * d
    else:
        t[f"{name}:iters"] = t.get(f"{name}:iters", 0.0) + n / inner


def nditer_shape(step: Step) -> dict:
    """How `numpy.einsum` loops over the step (NumPy 2.5, `einsum.c.src` and the buffered `nditer`):

    - `d`      the iterator's axes after merging neighbours that are adjacent in memory in both operands and in
               the result (which is allocated in iteration order);
    - `inner`  the length of the innermost merged axis;
    - `summed` whether that axis is summed over (the inner loop accumulates into one element) or an axis of
               the result (it writes a row);
    - `fill`   for d >= 4, where einsum drives the buffered iterator: the elements it handles per refill. With
               no summed label, a full buffer (8192). With one, the block the iterator can do as a double loop:
               the innermost axes that are all summed or all kept (the core), times the next axis out.

    With d <= 3 einsum runs its own nested loops over the merged axes, without the iterator."""
    order = nditer_order(step)  # innermost first
    dims, sc = step.dims, set(step.c)
    out = strides(None, [x for x in reversed(order) if x in sc], dims)
    arrays = [strides(step.a, step.a_mem, dims), strides(step.b, step.b_mem, dims), out]
    merged: list[list] = []  # [size, summed], innermost first
    for i, x in enumerate(order):
        if i and all(a.get(order[i - 1], 0) * dims[order[i - 1]] == a.get(x, 0) for a in arrays):
            merged[-1][0] *= dims[x]
        else:
            merged.append([dims[x], x not in sc])
    if not merged:
        return dict(d=1, inner=1, summed=False, fill=1)
    if not step.contracted:
        fill = min(NDITER_BUFFER, step.flops)
    else:
        core, j = 1, 0
        while j < len(merged) and merged[j][1] == merged[0][1]:
            core *= merged[j][0]
            j += 1
        fill = min(NDITER_BUFFER, core * (merged[j][0] if j < len(merged) else 1))
    return dict(d=len(merged), inner=merged[0][0], summed=merged[0][1], fill=fill)


def path(step: Step, library: str) -> str:
    if library not in LIBRARIES:
        raise ValueError(f"library must be one of {LIBRARIES}, not {library!r}")
    if step.kind == "tensordot":
        if not step.a or not step.b:
            return "td.scalar"
        return "td.gemm" if (step.keep_a or step.keep_b) else "td.inner"
    if library == "numpy":
        return "es.nditer"
    if not step.a or not step.b:
        return "es.scalar"
    if not step.contracted:
        return "es.mul"
    return "es.bmatmul" if step.batch else "es.matmul"


def ends_with_blas(step: Step, library: str) -> bool:
    """The step's last device call is a cuBLAS product. On CuPy the first element-wise kernel launched after a
    cuBLAS call takes longer to issue (about 9 microseconds on the V100), so a step that is only element-wise
    kernels (`es.mul`, `es.scalar`, `td.scalar`, `td.inner`) costs `<route>:after_blas` more when the step before
    it ended with one. Steps that end with a product pay this inside every call, so their own prices hold it."""
    return library == "cupy" and path(step, library) in ("td.gemm", "es.matmul", "es.bmatmul")


def terms(step: Step, library: str) -> dict[str, float]:
    """Amounts of primitive work in `step` when `library` runs it (without `after_blas`, which depends on the
    step before: see `ends_with_blas` and `CostModel.sequence`)."""
    p = path(step, library)
    dims = step.dims
    na, nb, nc = step.size(step.a), step.size(step.b), step.size(step.c)
    am, bm = step.a_mem or step.a, step.b_mem or step.b
    t: dict[str, float] = {f"{p}:call": 1.0, f"{p}:axes": float(len(step.a) + len(step.b) + len(step.c))}
    if p == "es.nditer":
        it = nditer_shape(step)
        t["nditer:flops_s" if it["summed"] else "nditer:flops_w"] = float(step.flops)
        rows = step.flops / it["inner"]
        if it["d"] <= 3:
            t["nditer:rows"] = rows
        else:
            t["nditer:rows_buf"] = rows
            t["nditer:fills"] = step.flops / it["fill"]
            t["nditer:fills_nd"] = step.flops / it["fill"] * it["d"]
    elif p in ("td.scalar", "es.scalar", "es.mul"):
        # one element-wise product written in the result's order
        arrays = [strides(None, am, dims), strides(None, bm, dims), strides(None, step.c, dims)]
        _traverse(t, "mul", nc, step.c, arrays, dims, library)
    else:
        if step.kind == "tensordot":
            # contracted axes in A's order on both operands, each operand's kept axes in its own order; NumPy
            # puts A's kept axes first, CuPy the contracted ones; GEMM takes either order of the two groups
            ga = [step.keep_a, step.contracted] if library == "numpy" else [step.contracted, step.keep_a]
            gb = [step.contracted, step.keep_b]
            la, lb = _layout(am, ga), _layout(bm, gb)
            la, lb = ("copy" if la == "copy" else "ok"), ("copy" if lb == "copy" else "ok")
            work = "gemm" if p == "td.gemm" else "dot"
        else:
            # cupy.einsum pops the pair as (B, A) and sorts each group by label
            bt, ct = by_letter(step.batch), by_letter(step.contracted)
            ga, gb = [bt, ct, by_letter(step.keep_a)], [bt, by_letter(step.keep_b), ct]
            la, lb = _layout(am, ga), _layout(bm, gb)
            t[f"{p}:swap"] = float((la == "swap") + (lb == "swap"))
            work = "bgemm"
        t[f"{p}:copy"] = float((la == "copy") + (lb == "copy"))
        for lay, n, mem, groups in ((la, na, am, ga), (lb, nb, bm, gb)):
            if lay != "ok":
                order = [x for g in groups for x in g]
                _traverse(t, "copy", n, order, [strides(None, mem, dims), strides(None, order, dims)], dims, library)
        m, n = step.size(step.keep_a), step.size(step.keep_b)
        if work == "dot":
            t["dot:el"] = float(na)
        else:
            flops = "flops_1t" if library == "numpy" and step.flops <= GEMM_ONE_THREAD else "flops"
            t[f"{work}:{flops}"] = float(step.flops)
            t[f"{work}:in_el"] = float(na + nb)
            t[f"{work}:out_el"] = float(nc)
            if work == "bgemm":
                t["bgemm:batch"] = float(step.size(step.batch))
                if m * n == 1:
                    t["bgemm:dot_el"] = float(na + nb)
            if min(m, n) <= 2 and m * n > 1:
                t[f"{work}:thin_el"] = float(na + nb + nc)
    return t
