"""Machine-independent description of the steps of a compiled plan.

A `Step` is one pairwise contraction as the executor issues it (`qctn.execute.executor.run`): the call
(`tensordot` in dense mode, `einsum` in hyperindex mode), the labels of A's, B's and C's axes with their
dimensions, and the order in which each operand's axes lie in memory. Labels are numbered by first appearance in
A, then B, so two steps with the same shapes and the same pattern of shared axes are equal and hash alike; a plan
is then a multiset of steps (`Counter(program_steps(...))`).

The memory order is the only part that depends on the array library, through one rule: where a call puts its
result's axes in memory (`output_memory`). NumPy's `einsum` and both libraries' `tensordot` return a C-contiguous
array in the order asked for. CuPy's `einsum` (`cupy/linalg/_einsum.py`, `reduced_binary_einsum`) contracts as
`matmul` over (batch, kept, contracted) groups and returns a transposed view of that result, so the next step that
uses it may have to copy it first. Tracking the order lets the cost model charge for that copy.

`instantiate` and `call` turn a step back into arrays and the executor's call, for the calibration.
"""
from __future__ import annotations

import math
import string
from dataclasses import dataclass
from functools import cached_property

LETTERS = string.ascii_letters
KINDS = ("tensordot", "einsum")
LIBRARIES = ("numpy", "cupy")


@dataclass(frozen=True)
class Step:
    kind: str  # "tensordot" | "einsum"
    a: tuple[int, ...]  # label of each axis of A, in the order the call sees them
    b: tuple[int, ...]
    c: tuple[int, ...]  # the result's axes
    dims: tuple[int, ...]  # dimension of label 0, 1, ...
    a_mem: tuple[int, ...] | None = None  # A's labels in memory order (None: same as `a`, C-contiguous)
    b_mem: tuple[int, ...] | None = None

    def __post_init__(self):
        if self.kind not in KINDS:
            raise ValueError(f"kind must be one of {KINDS}, not {self.kind!r}")
        for name in ("a_mem", "b_mem"):
            mem, log = getattr(self, name), getattr(self, name[0])
            if mem is not None and tuple(mem) == tuple(log):
                object.__setattr__(self, name, None)
            elif mem is not None and sorted(mem) != sorted(log):
                raise ValueError(f"{name} {mem} is not a permutation of {log}")

    # ---- label groups -------------------------------------------------------------------------------------
    @cached_property
    def batch(self) -> tuple[int, ...]:
        """Labels on A, B and C (hyperindex groups that survive the step); empty for tensordot."""
        sb, sc = set(self.b), set(self.c)
        return tuple(x for x in self.a if x in sb and x in sc)

    @cached_property
    def contracted(self) -> tuple[int, ...]:
        sb, sc = set(self.b), set(self.c)
        return tuple(x for x in self.a if x in sb and x not in sc)

    @cached_property
    def keep_a(self) -> tuple[int, ...]:
        sb = set(self.b)
        return tuple(x for x in self.a if x not in sb)

    @cached_property
    def keep_b(self) -> tuple[int, ...]:
        sa = set(self.a)
        return tuple(x for x in self.b if x not in sa)

    def size(self, labels) -> int:
        return math.prod(self.dims[x] for x in labels)

    @property
    def a_shape(self) -> tuple[int, ...]:
        return tuple(self.dims[x] for x in self.a)

    @property
    def b_shape(self) -> tuple[int, ...]:
        return tuple(self.dims[x] for x in self.b)

    @property
    def c_shape(self) -> tuple[int, ...]:
        return tuple(self.dims[x] for x in self.c)

    @property
    def flops(self) -> int:
        """Product of the dimensions of all labels: `Program.flops` summed over steps."""
        return math.prod(self.dims)

    # ---- the call -----------------------------------------------------------------------------------------
    @property
    def equation(self) -> str:
        """The einsum equation, with the letters the executor would use."""
        s = lambda labels: "".join(LETTERS[x] for x in labels)
        return f"{s(self.a)},{s(self.b)}->{s(self.c)}"

    @property
    def axes(self) -> tuple[tuple[int, ...], tuple[int, ...]]:
        """`tensordot` axes: positions in A and in B of the contracted labels, in A's order."""
        return (tuple(self.a.index(x) for x in self.contracted), tuple(self.b.index(x) for x in self.contracted))


def make_step(kind: str, a, b, dims: dict, a_mem=None, b_mem=None, c=None) -> Step:
    """A `Step` from any hashable labels: relabels by first appearance in A then B. `c` defaults to A's labels
    that B lacks, then B's that A lacks (the executor's order)."""
    num: dict = {}
    for x in list(a) + list(b):
        num.setdefault(x, len(num))
    if c is None:
        sa, sb = set(a), set(b)
        c = [x for x in a if x not in sb] + [x for x in b if x not in sa]
    r = lambda labels: None if labels is None else tuple(num[x] for x in labels)
    return Step(kind, r(a), r(b), r(c), tuple(dims[x] for x in num), r(a_mem), r(b_mem))


def by_letter(labels) -> tuple[int, ...]:
    """`labels` in the order both libraries' `einsum` sort subscripts: by character code. The executor writes
    label i as `string.ascii_letters[i]`, so labels 26 and up (upper case) come before labels 0-25."""
    return tuple(sorted(labels, key=lambda x: ord(LETTERS[x]) if x < len(LETTERS) else x + 256))


def strides(labels, memory, dims) -> dict[int, int]:
    """Stride (in elements) of each label's axis for an array with `labels` laid out in `memory` order."""
    out, s = {}, 1
    for x in reversed(labels if memory is None else memory):
        out[x] = s
        s *= dims[x]
    return out


def nditer_order(step: Step) -> list[int]:
    """The order, innermost first, in which `numpy.einsum` iterates the step's labels.

    `c_einsum` builds an `nditer` over the output's labels followed by the summed ones (ascending), with order
    'K': the iterator sorts its axes by the operands' strides (`npyiter_find_best_axis_ordering`,
    `numpy/_core/src/multiarray/nditer_constr.c`: an insertion sort from the innermost axis, comparing two axes
    on every operand that has both; if operands disagree, the C order wins). The output is allocated in that
    order, so it isn't always C-contiguous in the order asked for."""
    ax = (list(step.c) + list(by_letter(step.contracted)))[::-1]  # innermost first
    sa, sb = strides(step.a, step.a_mem, step.dims), strides(step.b, step.b_mem, step.dims)
    st = {x: (sa.get(x, 0), sb.get(x, 0)) for x in ax}
    perm = list(range(len(ax)))
    for i0 in range(1, len(ax)):
        s0 = st[ax[perm[i0]]]
        ipos = i0
        for i1 in range(i0 - 1, -1, -1):
            s1 = st[ax[perm[i1]]]
            ambig, swap = True, False
            for u0, u1 in zip(s0, s1):
                if u0 and u1:
                    if u1 <= u0:
                        swap = False
                    elif ambig:
                        swap = True
                    ambig = False
            if not ambig:
                if swap:
                    ipos = i1
                else:
                    break
        if ipos != i0:
            perm.insert(ipos, perm.pop(i0))
    return [ax[j] for j in perm]


def output_memory(step: Step, library: str) -> tuple[int, ...]:
    """The result's labels in memory order, for the library's implementation of the step's call."""
    if library not in LIBRARIES:
        raise ValueError(f"library must be one of {LIBRARIES}, not {library!r}")
    if step.kind == "tensordot":
        return step.c
    if library == "numpy":
        sc = set(step.c)
        return tuple(x for x in reversed(nditer_order(step)) if x in sc)
    # cupy.einsum, two operands, no optimisation: the pair is popped as (B, A)
    if not step.a or not step.b or not step.contracted:
        return step.c  # a product by a 0-d array, or an element-wise product: C-contiguous as asked
    # matmul over (batch, B's kept, contracted) x (batch, contracted, A's kept), each group sorted by letter
    return by_letter(step.batch) + by_letter(step.keep_b) + by_letter(step.keep_a)


def program_steps(program, library: str = "numpy") -> list[Step]:
    """One `Step` per op of a `qctn.execute.Program`, in execution order, with the memory order each operand has
    when `library` runs the plan."""
    shape = dict(enumerate(program.leaf_shapes))
    mem: dict[int, tuple[int, ...] | None] = {}  # slot -> axis positions in memory order (None: contiguous)
    kind = "einsum" if program.hyper else "tensordot"
    out = []
    for op in program.ops:
        sa, sb = shape[op.a], shape[op.b]
        if program.hyper:
            lhs, sc = op.eq.split("->")
            la, lb = lhs.split(",")
            dims = {**dict(zip(lb, sb)), **dict(zip(la, sa))}
        else:
            ia, ib = op.axes
            la = [("a", i) for i in range(len(sa))]
            pair = dict(zip(ib, ia))
            lb = [("a", pair[j]) if j in pair else ("b", j) for j in range(len(sb))]
            dims = {**dict(zip(lb, sb)), **dict(zip(la, sa))}
            sc = None
        am = None if mem.get(op.a) is None else [la[i] for i in mem[op.a]]
        bm = None if mem.get(op.b) is None else [lb[i] for i in mem[op.b]]
        st = make_step(kind, la, lb, dims, am, bm, sc)
        if st.c_shape != tuple(op.out_shape):
            raise AssertionError(f"step {len(out)}: shape {st.c_shape} vs the program's {tuple(op.out_shape)}")
        om = output_memory(st, library)
        mem[op.c] = None if om == st.c else tuple(st.c.index(x) for x in om)
        shape[op.c] = st.c_shape
        out.append(st)
    return out


def instantiate(step: Step, xp, dtype="complex64", seed: int = 0, random_below: int = 1 << 16):
    """Operands (A, B) for `step` on `xp`, with the step's shapes and memory layout. Arrays under `random_below`
    elements get random values; larger ones a constant (timing doesn't depend on the values, and filling a large
    array with random numbers on the host takes longer than the step)."""
    import numpy as np

    rng = np.random.default_rng(seed)

    def one(labels, memory):
        memory = labels if memory is None else memory
        shp = tuple(step.dims[x] for x in memory)
        if math.prod(shp) < random_below:
            v = rng.standard_normal(shp, dtype=np.float32) + 1j * rng.standard_normal(shp, dtype=np.float32)
            arr = xp.asarray(np.asarray(v, dtype=dtype).reshape(shp))  # (ascontiguousarray makes 0-d 1-d)
        else:
            arr = xp.full(shp, 0.5 + 0.25j, dtype=dtype)
        if memory != labels:
            arr = arr.transpose([memory.index(x) for x in labels])
        return arr

    return one(step.a, step.a_mem), one(step.b, step.b_mem)


def call(step: Step, xp):
    """The function of (A, B) the executor would call for `step`."""
    if step.kind == "einsum":
        eq, einsum = step.equation, xp.einsum
        return lambda a, b: einsum(eq, a, b)
    axes, tensordot = step.axes, xp.tensordot
    return lambda a, b: tensordot(a, b, axes=axes)


def memory_order(arr, labels) -> tuple:
    """`labels` (one per axis of `arr`) in the order of `arr`'s axes in memory, from its strides. For checks."""
    order = sorted(range(arr.ndim), key=lambda i: -abs(arr.strides[i]))
    return tuple(labels[i] for i in order)
