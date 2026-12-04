"""Attention-native compositional sequence benchmarks for DA-CST.

Three benchmark suites:
  - Suite A (Continual Compositional Sequence Programs):
      8 sequential tasks composed from relational (attention-native) and
      nonlinear token-wise (FFN-native) primitives, with zero data replay.
      T0-T3 establish base primitives, T4-T5 recompose known primitives in
      unseen orders (forward transfer), T6 introduces a novel primitive,
      and T7 reuses that newly acquired primitive in a new composition.
  - Suite B (Low-Data Deep Repeated Composition):
      Single deep multi-step sequence task with repeated latent primitives
      across varying training set sizes to measure early sample efficiency
      and resistance to local overfitting.
  - Suite C (Unstructured IID Control):
      Position- and context-specific irregular sequence mapping without
      clean cross-layer primitive reuse, verifying minimal cost when the
      compositional inductive bias is absent.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Dict, List, Tuple

import numpy as np
import torch
from torch.utils.data import TensorDataset


VOCAB_SIZE = 16
SEQ_LEN = 16


# ---------------------------------------------------------------------------
# Sequence-level primitives (input: int64 array [N, T] in [0, V-1])
# ---------------------------------------------------------------------------

def prim_shift_right(x: np.ndarray, v: int = VOCAB_SIZE) -> np.ndarray:
    """Circular right shift by 1 position (relational / attention)."""
    return np.roll(x, shift=1, axis=1)


def prim_swap_pairs(x: np.ndarray, v: int = VOCAB_SIZE) -> np.ndarray:
    """Swap adjacent pairs (2k, 2k+1) (relational / attention)."""
    n, t = x.shape
    return x.reshape(n, t // 2, 2)[:, :, ::-1].reshape(n, t)


def prim_reverse_halves(x: np.ndarray, v: int = VOCAB_SIZE) -> np.ndarray:
    """Reverse each half of the sequence independently (global attention)."""
    half = x.shape[1] // 2
    return np.concatenate([x[:, half - 1 :: -1], x[:, : half - 1 : -1]], axis=1)


def prim_gather_ptr(x: np.ndarray, v: int = VOCAB_SIZE) -> np.ndarray:
    """Content-addressed pointer gather: y[i] = x[x[i] % T] (attention-native)."""
    n, t = x.shape
    idx = x % t
    rows = np.arange(n)[:, None]
    return x[rows, idx]


def prim_neighbor_sum(x: np.ndarray, v: int = VOCAB_SIZE) -> np.ndarray:
    """Local relational aggregation: y[i] = (x[i] + x[(i+1)%T]) % V."""
    return (x + np.roll(x, shift=-1, axis=1)) % v


def prim_affine_a(x: np.ndarray, v: int = VOCAB_SIZE) -> np.ndarray:
    """Token-wise modular affine map (FFN)."""
    return (3 * x + 7) % v


def prim_quad_mod(x: np.ndarray, v: int = VOCAB_SIZE) -> np.ndarray:
    """Token-wise nonlinear quadratic map (FFN)."""
    return (x * x + 5 * x + 1) % v


def prim_bit_xor_rot(x: np.ndarray, v: int = VOCAB_SIZE) -> np.ndarray:
    """Token-wise nonlinear bitwise mix (FFN)."""
    return ((x ^ 13) + (x >> 2)) % v


def prim_cubic_mix(x: np.ndarray, v: int = VOCAB_SIZE) -> np.ndarray:
    """Held-out novel nonlinear primitive introduced in late continual tasks."""
    return (x * x * x + 2 * x + 9) % v


def prim_cond_swap(x: np.ndarray, v: int = VOCAB_SIZE) -> np.ndarray:
    """Content-conditioned directional routing: even tokens attend right, odd tokens attend left."""
    right = np.roll(x, shift=-1, axis=1)
    left = np.roll(x, shift=1, axis=1)
    return np.where((x % 2) == 0, right, left)


def prim_gather_rev_ptr(x: np.ndarray, v: int = VOCAB_SIZE) -> np.ndarray:
    """Inverted content-addressed pointer gather: y[i] = x[(T - 1 - x[i]) % T]."""
    n, t = x.shape
    idx = (t - 1 - x) % t
    rows = np.arange(n)[:, None]
    return x[rows, idx]


def prim_gather_ptr_plus1(x: np.ndarray, v: int = VOCAB_SIZE) -> np.ndarray:
    """Offset content-addressed pointer gather: y[i] = x[(x[i] + 1) % T]."""
    n, t = x.shape
    idx = (x + 1) % t
    rows = np.arange(n)[:, None]
    return x[rows, idx]


PRIMITIVES: Dict[str, Callable[[np.ndarray, int], np.ndarray]] = {
    "shift_right": prim_shift_right,
    "swap_pairs": prim_swap_pairs,
    "reverse_halves": prim_reverse_halves,
    "gather_ptr": prim_gather_ptr,
    "gather_rev_ptr": prim_gather_rev_ptr,
    "gather_ptr_plus1": prim_gather_ptr_plus1,
    "cond_swap": prim_cond_swap,
    "neighbor_sum": prim_neighbor_sum,
    "affine_a": prim_affine_a,
    "quad_mod": prim_quad_mod,
    "bit_xor_rot": prim_bit_xor_rot,
    "cubic_mix": prim_cubic_mix,
}


@dataclass(frozen=True)
class TaskSpec:
    task_id: int
    name: str
    pipeline: Tuple[str, ...]
    category: str  # "foundation", "recomposition", "novel", "deep_reuse", "control"


# Suite A: 8-Task Zero-Replay Continual Compositional Curriculum
SUITE_A_TASKS: List[TaskSpec] = [
    # Foundation tasks introducing base relational + nonlinear primitives
    TaskSpec(0, "T0_shift_aff_swap", ("shift_right", "affine_a", "swap_pairs"), "foundation"),
    TaskSpec(1, "T1_rev_quad_shift", ("reverse_halves", "quad_mod", "shift_right"), "foundation"),
    TaskSpec(2, "T2_ptr_xor_nsum", ("gather_ptr", "bit_xor_rot", "neighbor_sum"), "foundation"),
    TaskSpec(3, "T3_swap_quad_ptr", ("swap_pairs", "quad_mod", "gather_ptr"), "foundation"),
    # Pure compositional recombination (unseen orderings of T0-T3 primitives)
    TaskSpec(4, "T4_rev_xor_swap", ("reverse_halves", "bit_xor_rot", "swap_pairs"), "recomposition"),
    TaskSpec(5, "T5_ptr_aff_rev", ("gather_ptr", "affine_a", "reverse_halves"), "recomposition"),
    # Novel primitive introduced (cubic_mix) + reused in T7
    TaskSpec(6, "T6_shift_cubic_rev", ("shift_right", "cubic_mix", "reverse_halves"), "novel"),
    TaskSpec(7, "T7_ptr_cubic_nsum", ("gather_ptr", "cubic_mix", "neighbor_sum"), "novel"),
]

# Suite B: Deep repeated compositional task (low-data sample efficiency)
SUITE_B_TASK = TaskSpec(
    0,
    "DeepRepeat_6step",
    ("shift_right", "bit_xor_rot", "neighbor_sum", "bit_xor_rot", "shift_right", "bit_xor_rot"),
    "deep_reuse",
)

# Suite D: Hardened All-Dynamic Content-Addressed Attention Continual Suite (6 tasks)
# Every task is calibrated to ~99-100% on StandardTransformer and 7-20% on RandomFrozenCore.
SUITE_D_TASKS: List[TaskSpec] = [
    TaskSpec(0, "D0_ptr_xor_nsum", ("gather_ptr", "bit_xor_rot", "neighbor_sum"), "foundation"),
    TaskSpec(1, "D1_cswap_xor_nsum", ("cond_swap", "bit_xor_rot", "neighbor_sum"), "foundation"),
    TaskSpec(2, "D2_ptr_xor_cswap", ("gather_ptr", "bit_xor_rot", "cond_swap"), "recomposition"),
    TaskSpec(3, "D3_ptr_quad_cswap", ("gather_ptr", "quad_mod", "cond_swap"), "recomposition_ffn"),
    TaskSpec(4, "D4_revptr_aff_shift", ("gather_rev_ptr", "affine_a", "shift_right"), "novel_attn"),
    TaskSpec(5, "D5_revptr_xor_cswap", ("gather_rev_ptr", "bit_xor_rot", "cond_swap"), "novel_reuse"),
]

# Suite E: 16-Task Long-Horizon All-Dynamic Attention Continual Scaling Suite (E0 -> E15)
# Every task starts with a content-addressed dynamic attention primitive so RandomCore stays ~14%.
SUITE_E_TASKS: List[TaskSpec] = [
    TaskSpec(0, "E00_ptr_xor_nsum", ("gather_ptr", "bit_xor_rot", "neighbor_sum"), "foundation"),
    TaskSpec(1, "E01_cswap_xor_nsum", ("cond_swap", "bit_xor_rot", "neighbor_sum"), "foundation"),
    TaskSpec(2, "E02_ptr_xor_cswap", ("gather_ptr", "bit_xor_rot", "cond_swap"), "recomposition"),
    TaskSpec(3, "E03_ptr_quad_cswap", ("gather_ptr", "quad_mod", "cond_swap"), "recomposition"),
    TaskSpec(4, "E04_revptr_aff_shift", ("gather_rev_ptr", "affine_a", "shift_right"), "novel"),
    TaskSpec(5, "E05_revptr_xor_cswap", ("gather_rev_ptr", "bit_xor_rot", "cond_swap"), "recomposition"),
    TaskSpec(6, "E06_ptr_aff_rev", ("gather_ptr", "affine_a", "reverse_halves"), "recomposition"),
    TaskSpec(7, "E07_ptr_cubic_nsum", ("gather_ptr", "cubic_mix", "neighbor_sum"), "novel"),
    TaskSpec(8, "E08_revptr_cubic_swap", ("gather_rev_ptr", "cubic_mix", "swap_pairs"), "recomposition"),
    TaskSpec(9, "E09_ptr1_aff_swap", ("gather_ptr_plus1", "affine_a", "swap_pairs"), "novel"),
    TaskSpec(10, "E10_ptr1_xor_cswap", ("gather_ptr_plus1", "bit_xor_rot", "cond_swap"), "recomposition"),
    TaskSpec(11, "E11_ptr1_quad_rev", ("gather_ptr_plus1", "quad_mod", "reverse_halves"), "recomposition"),
    TaskSpec(12, "E12_cswap_cubic_shift", ("cond_swap", "cubic_mix", "shift_right"), "recomposition"),
    TaskSpec(13, "E13_revptr_quad_nsum", ("gather_rev_ptr", "quad_mod", "neighbor_sum"), "recomposition"),
    TaskSpec(14, "E14_ptr1_cubic_nsum", ("gather_ptr_plus1", "cubic_mix", "neighbor_sum"), "recomposition"),
    TaskSpec(15, "E15_ptr_cubic_cswap", ("gather_ptr", "cubic_mix", "cond_swap"), "recomposition"),
]


def apply_pipeline(x: np.ndarray, pipeline: Tuple[str, ...], vocab_size: int = VOCAB_SIZE) -> np.ndarray:
    y = x.copy()
    for step_name in pipeline:
        y = PRIMITIVES[step_name](y, vocab_size)
    return y


def make_program_dataset(
    pipeline: Tuple[str, ...],
    n_samples: int,
    seed: int,
    seq_len: int = SEQ_LEN,
    vocab_size: int = VOCAB_SIZE,
) -> TensorDataset:
    rng = np.random.default_rng(seed)
    x = rng.integers(0, vocab_size, size=(n_samples, seq_len), dtype=np.int64)
    y = apply_pipeline(x, pipeline, vocab_size=vocab_size)
    return TensorDataset(torch.from_numpy(x), torch.from_numpy(y))


def make_suite_a_datasets(
    n_train: int = 4096,
    n_val: int = 1024,
    base_seed: int = 1000,
    seq_len: int = SEQ_LEN,
    vocab_size: int = VOCAB_SIZE,
) -> Dict[int, Tuple[TensorDataset, TensorDataset, TaskSpec]]:
    """Build train/val splits for all 8 Suite A tasks with disjoint seeds."""
    out: Dict[int, Tuple[TensorDataset, TensorDataset, TaskSpec]] = {}
    for spec in SUITE_A_TASKS:
        tr = make_program_dataset(
            spec.pipeline, n_train, seed=base_seed + spec.task_id * 100 + 1,
            seq_len=seq_len, vocab_size=vocab_size,
        )
        va = make_program_dataset(
            spec.pipeline, n_val, seed=base_seed + spec.task_id * 100 + 2,
            seq_len=seq_len, vocab_size=vocab_size,
        )
        out[spec.task_id] = (tr, va, spec)
    return out


def make_suite_d_datasets(
    n_train: int = 4096,
    n_val: int = 512,
    base_seed: int = 4000,
    seq_len: int = SEQ_LEN,
    vocab_size: int = VOCAB_SIZE,
) -> Dict[int, Tuple[TensorDataset, TensorDataset, TaskSpec]]:
    """Build train/val splits for all 6 hardened dynamic-attention Suite D tasks."""
    out: Dict[int, Tuple[TensorDataset, TensorDataset, TaskSpec]] = {}
    for spec in SUITE_D_TASKS:
        tr = make_program_dataset(
            spec.pipeline, n_train, seed=base_seed + spec.task_id * 100 + 1,
            seq_len=seq_len, vocab_size=vocab_size,
        )
        va = make_program_dataset(
            spec.pipeline, n_val, seed=base_seed + spec.task_id * 100 + 2,
            seq_len=seq_len, vocab_size=vocab_size,
        )
        out[spec.task_id] = (tr, va, spec)
    return out


def make_suite_e_datasets(
    n_train: int = 4096,
    n_val: int = 512,
    base_seed: int = 7000,
    seq_len: int = SEQ_LEN,
    vocab_size: int = VOCAB_SIZE,
) -> Dict[int, Tuple[TensorDataset, TensorDataset, TaskSpec]]:
    """Build train/val splits for all 16 long-horizon Suite E tasks."""
    out: Dict[int, Tuple[TensorDataset, TensorDataset, TaskSpec]] = {}
    for spec in SUITE_E_TASKS:
        tr = make_program_dataset(
            spec.pipeline, n_train, seed=base_seed + spec.task_id * 100 + 1,
            seq_len=seq_len, vocab_size=vocab_size,
        )
        va = make_program_dataset(
            spec.pipeline, n_val, seed=base_seed + spec.task_id * 100 + 2,
            seq_len=seq_len, vocab_size=vocab_size,
        )
        out[spec.task_id] = (tr, va, spec)
    return out


def make_suite_c_control_dataset(
    n_train: int = 4096,
    n_val: int = 1024,
    seed: int = 9001,
    seq_len: int = SEQ_LEN,
    vocab_size: int = VOCAB_SIZE,
) -> Tuple[TensorDataset, TensorDataset]:
    """Unstructured IID control task: position-specific irregular nonlinear sequence map.

    Each output position i depends on a random pair of input positions (p1[i], p2[i])
    combined via position-specific modular quadratic lookup tables—so there is NO
    shared uniform primitive across layers or positions.
    """
    rng = np.random.default_rng(seed)
    p1 = rng.integers(0, seq_len, size=seq_len)
    p2 = (p1 + rng.integers(1, seq_len, size=seq_len)) % seq_len
    a = rng.integers(1, vocab_size, size=seq_len)
    b = rng.integers(1, vocab_size, size=seq_len)
    c = rng.integers(0, vocab_size, size=seq_len)

    def _gen(n: int, s: int) -> TensorDataset:
        r = np.random.default_rng(s)
        x = r.integers(0, vocab_size, size=(n, seq_len), dtype=np.int64)
        u = x[:, p1]
        w = x[:, p2]
        y = (a[None, :] * u * u + b[None, :] * (u ^ w) + c[None, :]) % vocab_size
        return TensorDataset(torch.from_numpy(x), torch.from_numpy(y))

    return _gen(n_train, seed + 1), _gen(n_val, seed + 2)
