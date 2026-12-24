"""NumPy backend for AKANE inference and shared constrained ranking.

The NumPy bundle contains manifest.json, backbone.npz and memory-mapped
ep_table_s*.npy files. Loading this format does not require PyTorch.
"""
from __future__ import annotations

import ctypes
import gc
import json
import math
import mmap
import os
from pathlib import Path
import sys
from typing import Any

import numpy as np

from .catalog_store import (
    ALL_DOMAIN_IDS,
    BoundGraph,
    Catalog,
    CatalogStore,
    DOMAINS,
    infer_through,
    normalize_catalog_from_bundle,
)

_NON_BACKBONE_PREFIXES = ("ids.", "bias.", "prior.", "bge_adapter.")
_NON_BACKBONE_EXACT = frozenset({"missing_vector"})
_NP_MANIFEST_NAME = "manifest.json"
_NP_BACKBONE_NAME = "backbone.npz"


def is_backbone_key(key: str) -> bool:
    if key in _NON_BACKBONE_EXACT:
        return False
    return not any(key.startswith(pref) for pref in _NON_BACKBONE_PREFIXES)


def is_numpy_bundle_path(bundle: object) -> bool:
    """Return True if `bundle` points to a NumPy bundle directory, manifest, or `.npz`."""
    if not isinstance(bundle, (str, Path)):
        return False
    p = Path(bundle)
    if p.is_dir():
        return (p / _NP_MANIFEST_NAME).is_file() and (p / _NP_BACKBONE_NAME).is_file()
    if p.is_file():
        if p.suffix.lower() == ".npz":
            return True
        if p.name == _NP_MANIFEST_NAME and (p.parent / _NP_BACKBONE_NAME).is_file():
            return True
    return False


def _torch_is_available() -> bool:
    if "torch" in sys.modules:
        return sys.modules["torch"] is not None
    import importlib.util

    try:
        return importlib.util.find_spec("torch") is not None
    except (ImportError, ValueError):
        return False


def get_process_memory_mb() -> dict[str, float]:
    """Return `{"rss_mb": ..., "peak_rss_mb": ...}` without requiring `psutil` or `torch`."""
    if sys.platform == "win32":
        class _PROCESS_MEMORY_COUNTERS(ctypes.Structure):
            _fields_ = [
                ("cb", ctypes.c_ulong),
                ("PageFaultCount", ctypes.c_ulong),
                ("PeakWorkingSetSize", ctypes.c_size_t),
                ("WorkingSetSize", ctypes.c_size_t),
                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                ("PagefileUsage", ctypes.c_size_t),
                ("PeakPagefileUsage", ctypes.c_size_t),
            ]

        pmc = _PROCESS_MEMORY_COUNTERS()
        pmc.cb = ctypes.sizeof(_PROCESS_MEMORY_COUNTERS)
        k32 = ctypes.windll.kernel32
        k32.GetCurrentProcess.restype = ctypes.c_void_p
        proc = k32.GetCurrentProcess()
        fn = getattr(k32, "K32GetProcessMemoryInfo", None) or ctypes.windll.psapi.GetProcessMemoryInfo
        if fn(ctypes.c_void_p(proc), ctypes.byref(pmc), pmc.cb):
            mib = 1024.0 * 1024.0
            return {
                "rss_mb": round(pmc.WorkingSetSize / mib, 2),
                "peak_rss_mb": round(pmc.PeakWorkingSetSize / mib, 2),
            }
    else:
        status_path = Path("/proc/self/status")
        if status_path.is_file():
            rss_kb = 0.0
            hwm_kb = 0.0
            for line in status_path.read_text(encoding="utf-8", errors="ignore").splitlines():
                if line.startswith("VmRSS:"):
                    rss_kb = float(line.split()[1])
                elif line.startswith("VmHWM:"):
                    hwm_kb = float(line.split()[1])
            return {
                "rss_mb": round(rss_kb / 1024.0, 2),
                "peak_rss_mb": round(max(hwm_kb, rss_kb) / 1024.0, 2),
            }
        try:
            import resource

            ru = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
            scale = (1024.0 * 1024.0) if sys.platform == "darwin" else 1024.0
            val = round(float(ru) / scale, 2)
            return {"rss_mb": val, "peak_rss_mb": val}
        except Exception:
            pass
    return {"rss_mb": 0.0, "peak_rss_mb": 0.0}


def exact_constrained_dp(
    d_items: list[tuple[float, int]],
    o_items: list[tuple[float, int]],
    n_items: list[tuple[float, int]],
    k: int = 10,
    min_novel: int = 0,
    max_direct: int = 10,
) -> list[int]:
    """Maximize discounted gain for three lists of (score, ID), sorted best first.

    The novel floor is clipped to availability. If there are too few candidates
    under the direct cap, return the longest feasible list.
    """
    d_len, o_len, n_len = len(d_items), len(o_items), len(n_items)
    total_avail = d_len + o_len + n_len
    k_eff = min(k, total_avail, max(0, max_direct) + o_len + n_len)
    if k_eff <= 0:
        return []
    req_novel = min(min_novel, n_len, k_eff)
    cap_direct = min(max(0, max_direct), d_len, k_eff)
    weights = [1.0 / math.log2(2.0 + j) for j in range(k_eff)]

    layer: dict[tuple[int, int, int], float] = {(0, 0, 0): 0.0}
    parents: list[dict[tuple[int, int, int], int]] = []
    for step in range(k_eff):
        w = weights[step]
        rem_inc = k_eff - step
        rem_after = rem_inc - 1
        nxt: dict[tuple[int, int, int], float] = {}
        back: dict[tuple[int, int, int], int] = {}
        for (cd, co, cn), val in layer.items():
            if cn + min(rem_inc, n_len - cn) < req_novel:
                continue
            if cn < n_len:
                cand_v = val + w * n_items[cn][0]
                st = (cd, co, cn + 1)
                if cand_v > nxt.get(st, -1.0):
                    nxt[st] = cand_v
                    back[st] = 2
            if co < o_len and cn + rem_after >= req_novel:
                cand_v = val + w * o_items[co][0]
                st = (cd, co + 1, cn)
                if cand_v > nxt.get(st, -1.0):
                    nxt[st] = cand_v
                    back[st] = 1
            if cd < cap_direct and cn + rem_after >= req_novel:
                cand_v = val + w * d_items[cd][0]
                st = (cd + 1, co, cn)
                if cand_v > nxt.get(st, -1.0):
                    nxt[st] = cand_v
                    back[st] = 0
        parents.append(back)
        layer = nxt

    best_state = max(layer, key=lambda st: (layer[st], st[2], -st[0]))
    chosen: list[int] = []
    st = best_state
    for step in range(k_eff - 1, -1, -1):
        g = parents[step][st]
        if g == 0:
            st = (st[0] - 1, st[1], st[2])
            chosen.append(d_items[st[0]][1])
        elif g == 1:
            st = (st[0], st[1] - 1, st[2])
            chosen.append(o_items[st[1]][1])
        else:
            st = (st[0], st[1], st[2] - 1)
            chosen.append(n_items[st[2]][1])
    chosen.reverse()
    return chosen


# --------------------------------------------------------------------------- #
# Exact Float32 Math Primitives (Zero SciPy / PyTorch Dependency)             #
# --------------------------------------------------------------------------- #
def _to_np(x: Any, dtype=None) -> np.ndarray:
    if hasattr(x, "detach"):
        x = x.detach().cpu().numpy()
    elif hasattr(x, "numpy") and callable(x.numpy):
        x = x.numpy()
    return np.asarray(x, dtype=dtype)


def _layer_norm(x: np.ndarray, weight: np.ndarray, bias: np.ndarray) -> np.ndarray:
    mean = x.mean(axis=-1, keepdims=True)
    diff = x - mean
    var = (diff * diff).mean(axis=-1, keepdims=True)
    inv_std = np.float32(1.0) / np.sqrt(var + np.float32(1e-5))
    return diff * inv_std * weight + bias


def _silu(x: np.ndarray) -> np.ndarray:
    xd = x.astype(np.float64)
    return (xd / (1.0 + np.exp(-np.clip(xd, -500.0, 500.0)))).astype(np.float32)


def _gelu(x: np.ndarray) -> np.ndarray:
    """Exact Gaussian-erf GELU matching `torch.nn.functional.gelu(..., approximate='none')` to < 5e-7."""
    xd = x.astype(np.float64)
    z = np.abs(xd) * 0.70710678118654752440
    t = 1.0 / (1.0 + 0.3275911 * z)
    poly = (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t
    erf_z = np.sign(xd) * (1.0 - poly * np.exp(-z * z))
    return (0.5 * xd * (1.0 + erf_z)).astype(np.float32)


def _softplus(x: np.ndarray) -> np.ndarray:
    xd = x.astype(np.float64)
    return (np.log1p(np.exp(-np.abs(xd))) + np.maximum(xd, 0.0)).astype(np.float32)


def _logsigmoid_scalar(eta: float) -> float:
    return -math.log1p(math.exp(-abs(eta))) + min(eta, 0.0)


def _softmax_last_axis(logits: np.ndarray) -> np.ndarray:
    mx = np.max(logits, axis=-1, keepdims=True)
    # Guard against all -inf rows (should not occur due to diagonal unblocking, but safe)
    mx_safe = np.where(np.isfinite(mx), mx, np.float32(0.0))
    ex = np.exp(logits - mx_safe)
    denom = ex.sum(axis=-1, keepdims=True)
    return ex / np.maximum(denom, np.float32(1e-38))


def _logsumexp_1d(arr: np.ndarray) -> tuple[float, float]:
    """Return `(logsumexp, max_val)` for 1D float32 array containing at least one finite entry."""
    mx = float(arr.max())
    if not math.isfinite(mx):
        return -math.inf, -math.inf
    s = float(np.exp((arr - np.float32(mx)).astype(np.float64)).sum())
    return mx + math.log(s), mx


def _log_softmax_1d(arr: np.ndarray) -> np.ndarray:
    lse, _ = _logsumexp_1d(arr)
    if not math.isfinite(lse):
        return np.full_like(arr, -np.inf, dtype=np.float32)
    return arr - np.float32(lse)


def _topk_1d(arr: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
    """Exact O(N) top-k matching `torch.topk` descending order (breaking exact ties by smaller index)."""
    n = arr.shape[0]
    if k <= 0 or n == 0:
        return np.empty((0,), dtype=np.float32), np.empty((0,), dtype=np.int64)
    if k >= n:
        order = np.lexsort((np.arange(n, dtype=np.int64), -arr))
        return arr[order], order
    # Over-select slightly around the kth boundary so exact float32 ties break by smaller index
    k_pad = min(n, k + 16)
    part_idx = np.argpartition(-arr, k_pad - 1)[:k_pad]
    part_vals = arr[part_idx]
    kth_val = float(np.partition(-part_vals, k - 1)[k - 1])  # == -threshold
    thresh = np.float32(-kth_val)
    # Only scan full array for ties if all 16 boundary slots tied with thresh
    if int((part_vals >= thresh).sum()) >= k_pad and k_pad < n:
        cand_idx = np.flatnonzero(arr >= thresh)
        cand_vals = arr[cand_idx]
        order = np.lexsort((cand_idx, -cand_vals))[:k]
        top_idx = cand_idx[order]
        return arr[top_idx], top_idx
    order = np.lexsort((part_idx, -part_vals))[:k]
    top_idx = part_idx[order]
    return arr[top_idx], top_idx


def _release_mmap_pages(arr: np.ndarray) -> None:
    """Advise OS kernel to drop clean file-backed mmap pages from RSS after pool slicing."""
    base = arr
    while getattr(base, "base", None) is not None:
        if isinstance(base.base, mmap.mmap):
            mm = base.base
            madv_dontneed = getattr(mmap, "MADV_DONTNEED", None)
            if madv_dontneed is not None and hasattr(mm, "madvise"):
                try:
                    mm.madvise(madv_dontneed)
                except Exception:
                    pass
            return
        base = base.base


def _trim_libc_heap() -> None:
    """Return freed startup glibc heap arenas to the OS on Linux (`malloc_trim(0)`)."""
    if sys.platform.startswith("linux"):
        try:
            ctypes.CDLL("libc.so.6").malloc_trim(0)
        except Exception:
            pass


def build_domain_pop_penalty(freq_arr: np.ndarray, pop_arr: np.ndarray) -> np.ndarray:
    """Precompute hinged excess-log-popularity vector for `pop_debias` in `(0, 1]`.

    Uses each domain's interaction-weighted mainstream center (`main_pop`, `main_freq`)
    with a 20% niche knee so mega-hits (`pop >> knee`) are suppressed while obscure
    `pop <= knee` stubs receive zero extra tail noise boost.
    """
    n = int(len(freq_arr))
    if n == 0:
        return np.empty((0,), dtype=np.float32)
    fd = np.maximum(np.asarray(freq_arr, dtype=np.float64), 1.0)
    pd = np.maximum(np.asarray(pop_arr, dtype=np.float64), 1.0)
    ord_p = np.argsort(pd)
    cw_p = np.cumsum(pd[ord_p])
    main_pop = float(pd[ord_p[min(int(np.searchsorted(cw_p, 0.5 * cw_p[-1])), n - 1)]])
    ord_f = np.argsort(fd)
    cw_f = np.cumsum(fd[ord_f])
    main_freq = float(fd[ord_f[min(int(np.searchsorted(cw_f, 0.5 * cw_f[-1])), n - 1)]])
    knee_p = max(0.20 * main_pop, 500.0)
    knee_f = max(0.20 * main_freq, 50.0)
    excess = 2.0 * (
        0.65 * np.log(np.maximum(pd, knee_p) / knee_p)
        + 0.55 * np.log(np.maximum(fd, knee_f) / knee_f)
    )
    return np.ascontiguousarray(excess, dtype=np.float32)


# --------------------------------------------------------------------------- #
# Pure-NumPy AKANE-v2 Seed Model                                              #
# --------------------------------------------------------------------------- #
class _NumpyDIFSRBlock:
    def __init__(
        self,
        prefix: str,
        state: dict[str, np.ndarray],
        *,
        width: int,
        n_heads: int,
        ffn_dim: int,
        d_side: int,
        use_difsr: bool,
    ) -> None:
        self.width = width
        self.n_heads = n_heads
        self.d_head = width // n_heads
        self.side_head_dim = d_side // n_heads
        self.use_difsr = use_difsr
        self.inv_sqrt_dh = np.float32(1.0 / math.sqrt(self.d_head))
        self.inv_sqrt_sh = np.float32(1.0 / math.sqrt(max(self.side_head_dim, 1)))

        self.ln1_w = np.ascontiguousarray(state[f"{prefix}.ln1.weight"], dtype=np.float32)
        self.ln1_b = np.ascontiguousarray(state[f"{prefix}.ln1.bias"], dtype=np.float32)
        self.qkv_w_T = np.ascontiguousarray(state[f"{prefix}.qkv.weight"].T, dtype=np.float32)
        self.o_proj_w_T = np.ascontiguousarray(state[f"{prefix}.o_proj.weight"].T, dtype=np.float32)

        if use_difsr:
            self.side_q_w_T = np.ascontiguousarray(state[f"{prefix}.side_q.weight"].T, dtype=np.float32)
            self.side_k_w_T = np.ascontiguousarray(state[f"{prefix}.side_k.weight"].T, dtype=np.float32)
        else:
            self.side_q_w_T = None
            self.side_k_w_T = None

        self.ln2_w = np.ascontiguousarray(state[f"{prefix}.ln2.weight"], dtype=np.float32)
        self.ln2_b = np.ascontiguousarray(state[f"{prefix}.ln2.bias"], dtype=np.float32)
        # Concatenate w1 and w3 into a single [width, 2 * ffn_dim] GEMM for SwiGLU
        w1_T = np.ascontiguousarray(state[f"{prefix}.w1.weight"].T, dtype=np.float32)
        w3_T = np.ascontiguousarray(state[f"{prefix}.w3.weight"].T, dtype=np.float32)
        self.ffn_dim = ffn_dim
        self.w13_w_T = np.ascontiguousarray(np.concatenate([w1_T, w3_T], axis=1), dtype=np.float32)
        self.w2_w_T = np.ascontiguousarray(state[f"{prefix}.w2.weight"].T, dtype=np.float32)

    def forward(self, x: np.ndarray, side: np.ndarray | None, block_mask: np.ndarray) -> np.ndarray:
        t = x.shape[0]
        h = _layer_norm(x, self.ln1_w, self.ln1_b)
        qkv = (h @ self.qkv_w_T).reshape(t, 3, self.n_heads, self.d_head)
        q = np.ascontiguousarray(qkv[:, 0].transpose(1, 0, 2))  # [H, T, Dh]
        k_t = np.ascontiguousarray(qkv[:, 1].transpose(1, 2, 0))  # [H, Dh, T]
        v = np.ascontiguousarray(qkv[:, 2].transpose(1, 0, 2))  # [H, T, Dh]

        scores = (q @ k_t) * self.inv_sqrt_dh
        if self.use_difsr and side is not None and self.side_q_w_T is not None and self.side_k_w_T is not None:
            sq = (side @ self.side_q_w_T).reshape(t, self.n_heads, self.side_head_dim).transpose(1, 0, 2)
            sk_t = (side @ self.side_k_w_T).reshape(t, self.n_heads, self.side_head_dim).transpose(1, 2, 0)
            side_bias = np.clip((sq @ sk_t) * self.inv_sqrt_sh, np.float32(-15.0), np.float32(15.0))
            scores = scores + side_bias

        scores = np.where(block_mask[None, :, :], np.float32(-np.inf), scores)
        probs = _softmax_last_axis(scores)
        attn_out = (probs @ v).transpose(1, 0, 2).reshape(t, self.width)
        x = x + attn_out @ self.o_proj_w_T

        h2 = _layer_norm(x, self.ln2_w, self.ln2_b)
        gate_up = h2 @ self.w13_w_T
        g1 = gate_up[:, : self.ffn_dim]
        g3 = gate_up[:, self.ffn_dim :]
        return x + (_silu(g1) * g3) @ self.w2_w_T


class _NumpyServingV2Model:
    """Pure-NumPy AKANE-v2 inference seed backed by `ep_table` (`mmap` or array) + `item_bias`."""

    def __init__(
        self,
        cfg: dict,
        domains: np.ndarray,
        ep_table: np.ndarray,
        item_bias: np.ndarray,
        backbone_state: dict[str, np.ndarray],
        gate_temp: float | None = None,
    ) -> None:
        self.width = int(cfg.get("width", 256))
        self.maxlen = int(cfg.get("length", 200))
        self.n_layers = int(cfg.get("n_layers", 4))
        self.n_heads = int(cfg.get("n_heads", 8))
        self.ffn_dim = int(cfg.get("ffn_dim", 1024))
        self.d_side = int(cfg.get("d_side", 64))
        self.lora_rank = int(cfg.get("lora_rank", 32))
        self.ep_heads = int(cfg.get("ep_heads", 4))
        self.ep_head_dim = int(cfg.get("ep_head_dim", 16))
        self.n_features = int(cfg.get("n_features", 13))
        self.n_domains = int(cfg.get("n_domains", 5))
        self.use_episodic = bool(cfg.get("episodic", True))
        self.shortlist_k = int(cfg.get("shortlist_k", 512))
        self.use_abxi = bool(cfg.get("use_abxi", True))
        self.use_difsr = bool(cfg.get("use_difsr", True))
        self.use_status_score = bool(cfg.get("use_status_score", False))

        self.domains = np.asarray(domains, dtype=np.int64)
        self.ep_table = ep_table  # kept as mmap (usually float16) without copying!
        self.item_bias = np.ascontiguousarray(item_bias, dtype=np.float32)

        self.causal_full = np.triu(np.ones((self.maxlen, self.maxlen), dtype=bool), k=1)
        self.not_eye_full = ~np.eye(self.maxlen, dtype=bool)
        lag = np.maximum(self.maxlen - 1 - np.arange(self.maxlen, dtype=np.float32), 0.0)
        self.log1p_lag = np.log1p(lag).astype(np.float32)

        st = {k: _to_np(v, dtype=np.float32) for k, v in backbone_state.items() if is_backbone_key(k)}
        self.pos_emb_w = np.ascontiguousarray(st["pos_emb.weight"], dtype=np.float32)

        if self.use_difsr:
            self.media_side_w = np.ascontiguousarray(st["media_side.weight"], dtype=np.float32)
            self.tie_emb_0 = np.ascontiguousarray(st["tie_emb.weight"][0], dtype=np.float32)
        else:
            self.media_side_w = None
            self.tie_emb_0 = None

        if self.use_status_score:
            self.status_emb_0 = np.ascontiguousarray(st["status_emb.weight"][0], dtype=np.float32)
        else:
            self.status_emb_0 = None

        self.blocks = [
            _NumpyDIFSRBlock(
                f"blocks.{i}",
                st,
                width=self.width,
                n_heads=self.n_heads,
                ffn_dim=self.ffn_dim,
                d_side=self.d_side,
                use_difsr=self.use_difsr,
            )
            for i in range(self.n_layers)
        ]
        self.norm_w = np.ascontiguousarray(st["norm.weight"], dtype=np.float32)
        self.norm_b = np.ascontiguousarray(st["norm.bias"], dtype=np.float32)

        if self.use_abxi:
            self.abxi_inv_a_T = np.ascontiguousarray(st["abxi.inv_a.weight"].T, dtype=np.float32)
            self.abxi_inv_dom = np.ascontiguousarray(st["abxi.inv_dom.weight"], dtype=np.float32)
            self.abxi_inv_b_T = np.ascontiguousarray(st["abxi.inv_b.weight"].T, dtype=np.float32)
            self.abxi_spec_a = np.ascontiguousarray(st["abxi.spec_a"], dtype=np.float32)
            self.abxi_spec_b = np.ascontiguousarray(st["abxi.spec_b"], dtype=np.float32)
            self.abxi_e_out_d = np.ascontiguousarray(st["abxi.e_out_d.weight"], dtype=np.float32)

        if self.use_episodic:
            self.ep_val_head_dim = self.width // self.ep_heads
            self.ep_inv_sqrt_dh = np.float32(1.0 / math.sqrt(self.ep_head_dim))
            self.ep_key_item_T = np.ascontiguousarray(st["episodic_head.key_item.weight"].T, dtype=np.float32)
            self.ep_key_state_T = np.ascontiguousarray(st["episodic_head.key_state.weight"].T, dtype=np.float32)
            self.ep_val_item_T = np.ascontiguousarray(st["episodic_head.val_item.weight"].T, dtype=np.float32)
            self.ep_val_state_T = np.ascontiguousarray(st["episodic_head.val_state.weight"].T, dtype=np.float32)
            self.ep_query_cand_T = np.ascontiguousarray(st["episodic_head.query_cand.weight"].T, dtype=np.float32)
            self.ep_out_proj_T = np.ascontiguousarray(st["episodic_head.out_proj.weight"].T, dtype=np.float32)
            self.ep_pair_bias = np.ascontiguousarray(st["episodic_head.pair_bias"], dtype=np.float32)
            self.ep_softplus_lag_decay = _softplus(st["episodic_head.lag_decay"])
            self.ep_w_d = np.ascontiguousarray(st["episodic_head.w_d"], dtype=np.float32)

        # FamiliarMLP
        self.fam_W_T = np.ascontiguousarray(st["familiar_mlp.W_fam.weight"].T, dtype=np.float32)
        self.fam_e_d_fam = np.ascontiguousarray(st["familiar_mlp.e_d_fam.weight"], dtype=np.float32)
        self.fam_e_d = np.ascontiguousarray(st["familiar_mlp.e_d.weight"], dtype=np.float32)
        self.fam_g0_w_T = np.ascontiguousarray(st["familiar_mlp.g_phi.0.weight"].T, dtype=np.float32)
        self.fam_g0_b = np.ascontiguousarray(st["familiar_mlp.g_phi.0.bias"], dtype=np.float32)
        self.fam_g2_w_T = np.ascontiguousarray(st["familiar_mlp.g_phi.2.weight"].T, dtype=np.float32)
        self.fam_g2_b = np.ascontiguousarray(st["familiar_mlp.g_phi.2.bias"], dtype=np.float32)

        # Gate
        self.gate_e_d = np.ascontiguousarray(st["gate.e_d_gate.weight"], dtype=np.float32)
        self.gate_0_w_T = np.ascontiguousarray(st["gate.gate_mlp.0.weight"].T, dtype=np.float32)
        self.gate_0_b = np.ascontiguousarray(st["gate.gate_mlp.0.bias"], dtype=np.float32)
        self.gate_2_w_T = np.ascontiguousarray(st["gate.gate_mlp.2.weight"].T, dtype=np.float32)
        self.gate_2_b = np.ascontiguousarray(st["gate.gate_mlp.2.bias"], dtype=np.float32)
        raw_gt = float(gate_temp) if gate_temp is not None else float(np.asarray(st["gate.gate_temp"]).reshape(()))
        self.gate_temp = max(raw_gt, 1e-3)

    def encode_active_suffix(
        self, seq_act: np.ndarray, start_pos: int
    ) -> tuple[np.ndarray, np.ndarray | None, np.ndarray | None, bool, np.ndarray, np.ndarray, np.ndarray]:
        """Exact active-suffix encoder on 1D `seq_act` (`[L]` at positions `[start_pos : maxlen]`)."""
        t_act = int(seq_act.shape[0])
        pad = seq_act == 0
        ep_vecs = np.asarray(self.ep_table[seq_act], dtype=np.float32)
        if pad.any():
            ep_vecs = ep_vecs.copy()
            ep_vecs[pad] = 0.0

        x = ep_vecs + self.pos_emb_w[start_pos : start_pos + t_act]

        dom_act = self.domains[seq_act]
        side: np.ndarray | None = None
        if self.use_difsr and self.media_side_w is not None and self.tie_emb_0 is not None:
            side = self.media_side_w[dom_act] + self.tie_emb_0
        if self.use_status_score and self.status_emb_0 is not None:
            action_side = np.broadcast_to(self.status_emb_0, (t_act, self.d_side))
            side = action_side.copy() if side is None else (side + action_side)
        if side is not None and pad.any():
            side = side.copy()
            side[pad] = 0.0

        block = (
            self.causal_full[start_pos : start_pos + t_act, start_pos : start_pos + t_act] | pad[None, :]
        ) & self.not_eye_full[start_pos : start_pos + t_act, start_pos : start_pos + t_act]

        for blk in self.blocks:
            x = blk.forward(x, side, block)

        states = _layer_norm(x, self.norm_w, self.norm_b)
        if pad.any():
            states = states.copy()
            states[pad] = 0.0
        h = np.ascontiguousarray(states[-1], dtype=np.float32)

        valid = ~pad
        has_hist = bool(valid.any())
        safe_valid = valid.copy()
        safe_valid[-1] = safe_valid[-1] or (not has_hist)

        if self.use_episodic:
            k_ep = (
                (ep_vecs @ self.ep_key_item_T + states @ self.ep_key_state_T)
                .reshape(t_act, self.ep_heads, self.ep_head_dim)
                .transpose(1, 2, 0)
            )  # pre-transposed to [H_ep, D_ep, t_act] for direct matmul!
            z_ep = (
                (ep_vecs @ self.ep_val_item_T + states @ self.ep_val_state_T)
                .reshape(t_act, self.ep_heads, self.ep_val_head_dim)
                .transpose(1, 0, 2)
            )  # [H_ep, t_act, D_val]
            k_ep = np.ascontiguousarray(k_ep, dtype=np.float32)
            z_ep = np.ascontiguousarray(z_ep, dtype=np.float32)
        else:
            k_ep = None
            z_ep = None

        lag_slice = self.log1p_lag[start_pos : start_pos + t_act]
        return h, k_ep, z_ep, has_hist, safe_valid, dom_act, lag_slice

    def _abxi_query(self, h: np.ndarray, d: int) -> np.ndarray:
        if not self.use_abxi:
            return h
        q_inv = h + _gelu((h @ self.abxi_inv_a_T) * self.abxi_inv_dom[d]) @ self.abxi_inv_b_T
        q_spec = _gelu(h @ self.abxi_spec_a[d]) @ self.abxi_spec_b[d]
        return np.ascontiguousarray(q_inv + q_spec + self.abxi_e_out_d[d], dtype=np.float32)

    def score_nov(
        self,
        h: np.ndarray,
        k_ep: np.ndarray | None,
        z_ep: np.ndarray | None,
        has_hist: bool,
        safe_valid: np.ndarray,
        dom_act: np.ndarray,
        lag_slice: np.ndarray,
        d: int,
        pool_vecs: np.ndarray,
        pool_bias: np.ndarray,
        n_mask_1d: np.ndarray,
    ) -> tuple[np.ndarray, float, float, bool]:
        """Score Novel partition `N` in float32 via BLAS `sgemv`."""
        q_nov = self._abxi_query(h, d)
        s_nov_base = pool_vecs @ q_nov + pool_bias  # [n_pool], float32

        n_empty = not bool(n_mask_1d.any())
        safe_n = np.ones_like(n_mask_1d) if n_empty else n_mask_1d
        s_gate_n = np.where(safe_n, s_nov_base, np.float32(-np.inf))
        log_z_n, max_n = _logsumexp_1d(s_gate_n)

        if self.use_episodic and k_ep is not None and z_ep is not None:
            k = min(self.shortlist_k, pool_vecs.shape[0])
            _, top_idx_1d = _topk_1d(s_gate_n, k)
            top_valid = n_mask_1d[top_idx_1d]

            cand_vecs = pool_vecs[top_idx_1d]  # [r, width]
            r = cand_vecs.shape[0]
            # prior: [H_ep, t_act]
            prior = (
                self.ep_pair_bias[dom_act, d].T
                - self.ep_softplus_lag_decay[d][:, None] * lag_slice[None, :]
            )
            u_c = (
                (cand_vecs @ self.ep_query_cand_T)
                .reshape(r, self.ep_heads, self.ep_head_dim)
                .transpose(1, 0, 2)
            )  # [H_ep, r, D_ep]
            dots = (u_c @ k_ep) * self.ep_inv_sqrt_dh  # [H_ep, r, t_act]
            attn_logits = np.where(
                safe_valid[None, None, :],
                dots + prior[:, None, :],
                np.float32(-np.inf),
            )
            alpha = _softmax_last_axis(attn_logits)
            if not has_hist:
                alpha = np.zeros_like(alpha)
            read = (alpha @ z_ep).transpose(1, 0, 2).reshape(r, self.width)
            proj = read @ self.ep_out_proj_T
            ep_delta = (self.ep_w_d[d] * (cand_vecs * proj).sum(axis=-1)) * top_valid.astype(np.float32)

            s_nov_masked = s_gate_n.copy()
            np.add.at(s_nov_masked, top_idx_1d, ep_delta)
            if n_empty:
                s_nov_masked = np.where(safe_n, s_nov_masked, np.float32(-np.inf))
            lp_n = _log_softmax_1d(s_nov_masked)
        else:
            # Fast exact reuse: when episodic is disabled, s_nov_masked == s_gate_n,
            # so log_softmax(s_gate_n) == s_gate_n - log_z_n!
            lp_n = s_gate_n - np.float32(log_z_n) if math.isfinite(log_z_n) else np.full_like(s_gate_n, -np.inf)

        return lp_n, log_z_n, max_n, n_empty

    def combine_sparse_kf(
        self,
        h: np.ndarray,
        d: int,
        pool_vecs: np.ndarray,
        pool_bias: np.ndarray,
        lp_n: np.ndarray,
        log_z_n: float,
        max_n: float,
        n_empty: bool,
        n_mask_1d: np.ndarray,
        c_mask_1d: np.ndarray,
        fc_arr: np.ndarray,
        fv_arr: np.ndarray,
    ) -> np.ndarray:
        """Combine N-partition log-probs with sparse K_f FamiliarMLP + Gate on C_d."""
        if fc_arr.size == 0:
            return np.where(n_mask_1d, lp_n, np.float32(-np.inf))
        keep = c_mask_1d[fc_arr]
        if not bool(keep.any()):
            return np.where(n_mask_1d, lp_n, np.float32(-np.inf))

        fc_k = fc_arr if bool(keep.all()) else fc_arr[keep]
        fv_k = fv_arr if bool(keep.all()) else fv_arr[keep]
        v_kf = pool_vecs[fc_k]  # [M_kf, width]
        b_kf = pool_bias[fc_k]  # [M_kf]

        q_fam = h @ self.fam_W_T + self.fam_e_d_fam[d]
        dot_hv = (v_kf @ h)[:, None]
        e_d = np.broadcast_to(self.fam_e_d[d], (fc_k.shape[0], 16))
        g_inp = np.concatenate([fv_k, e_d, dot_hv], axis=-1)
        delta = (_gelu(g_inp @ self.fam_g0_w_T + self.fam_g0_b) @ self.fam_g2_w_T + self.fam_g2_b).squeeze(-1)
        s_kf = (v_kf @ q_fam) + b_kf + delta

        log_z_kf, max_kf = _logsumexp_1d(s_kf)
        is_dir = fv_k[:, 0] > 0.0
        n_d = float(is_dir.sum())
        n_o = float((~is_dir).sum())

        lzk_safe = log_z_kf
        lzn_safe = 0.0 if n_empty else log_z_n
        mk_safe = max_kf
        mn_safe = 0.0 if n_empty else max_n
        stats = np.array(
            [lzk_safe, lzn_safe, mk_safe, mn_safe, math.log1p(n_d), math.log1p(n_o)],
            dtype=np.float32,
        )
        gate_inp = np.concatenate([h, self.gate_e_d[d], stats], axis=-1)
        eta_raw = float((_gelu(gate_inp @ self.gate_0_w_T + self.gate_0_b) @ self.gate_2_w_T + self.gate_2_b)[0])
        eta = eta_raw / self.gate_temp

        log_p_kf = 0.0 if n_empty else _logsigmoid_scalar(eta)
        log_p_n = _logsigmoid_scalar(-eta)

        out = np.where(n_mask_1d, lp_n + np.float32(log_p_n), np.float32(-np.inf))
        out[fc_k] = (s_kf - np.float32(log_z_kf)) + np.float32(log_p_kf)
        return out


# --------------------------------------------------------------------------- #
# Unified Base / Dispatcher (`AkaneEngine`) & Pure-NumPy `AkaneNumpyEngine`   #
# --------------------------------------------------------------------------- #
class BaseAkaneEngine:
    """Common base class for `AkaneNumpyEngine` and PyTorch `TorchAkaneEngine`.

    Calling `AkaneEngine(bundle, catalog_store, ..., backend="auto")` dispatches
    without importing `torch` whenever `backend == "numpy"`, `bundle` is a NumPy
    bundle directory/npz, or `torch` is not installed in the Python environment.
    """

    def __new__(cls, *args, **kwargs):
        if cls is BaseAkaneEngine:
            if not args:
                raise TypeError("AkaneEngine requires `bundle` and `catalog_store` positional arguments")
            bundle = args[0]
            backend = str(kwargs.get("backend") or os.environ.get("AKANE_BACKEND", "auto")).strip().lower()
            if backend not in ("auto", "numpy", "torch"):
                raise ValueError(f"Unsupported backend {backend!r}; expected 'auto', 'numpy', or 'torch'")
            if backend == "numpy" or (
                backend == "auto" and (is_numpy_bundle_path(bundle) or not _torch_is_available())
            ):
                return object.__new__(AkaneNumpyEngine)
            from .engine import TorchAkaneEngine

            return object.__new__(TorchAkaneEngine)
        return super().__new__(cls)


class AkaneNumpyEngine(BaseAkaneEngine):
    """Self-contained thread-safe Pure-NumPy + `mmap` AKANE-v2 recommendation engine."""

    def __init__(
        self,
        bundle: str | Path | dict,
        catalog_store: CatalogStore,
        *,
        backend: str | None = None,
        device: str = "cpu",
        max_seeds: int | None = None,
        cpu_threads: int | None = None,
        through: int | None = None,
        dp_min_novel: int = 0,
        dp_max_direct: int | None = None,
        active_id_whitelist: set[int] | None = None,
        use_mmap: bool = True,
    ) -> None:
        self.store = catalog_store
        self.dp_min_novel = int(dp_min_novel)
        self.dp_max_direct = int(dp_max_direct) if dp_max_direct is not None else None
        self.backend = "numpy"
        self.device = "cpu"
        self._cpu_threads = cpu_threads
        self._uses_mmap = False

        self.bundle_path: Path | None = None
        self.bundle_bytes: int = 0
        cat_dict, model_specs = self._load_bundle_payload(bundle, max_seeds=max_seeds, use_mmap=use_mmap)

        self.cat: Catalog = normalize_catalog_from_bundle(cat_dict)
        self.through: int = infer_through(self.cat, through, cat_dict.get("through"))
        self.bound: BoundGraph = self.store.bind_bundle(self.cat, self.through)

        meta_keys = self.store.meta_compact.keys()
        if active_id_whitelist is not None:
            in_allowed_vocab = np.fromiter(
                (int(i) in meta_keys and int(i) in active_id_whitelist for i in self.cat.ids.tolist()),
                dtype=bool,
                count=len(self.cat.ids),
            )
            self._resolvable_aids = set(active_id_whitelist) & set(meta_keys)
        else:
            in_allowed_vocab = np.fromiter(
                (int(i) in meta_keys for i in self.cat.ids.tolist()),
                dtype=bool,
                count=len(self.cat.ids),
            )
            self._resolvable_aids = self.bound.resolvable_aids

        self.pools: dict[int, np.ndarray] = {
            d: np.flatnonzero((self.cat.domain == d) & (self.cat.train_id > 1) & in_allowed_vocab)
            for d in ALL_DOMAIN_IDS
        }
        self.columns: dict[int, dict[int, int]] = {
            d: {int(ext): idx for idx, ext in enumerate(self.cat.ids[p].tolist())}
            for d, p in self.pools.items()
        }
        self._pool_ext: dict[int, np.ndarray] = {d: self.cat.ids[p] for d, p in self.pools.items()}

        self.prior: dict[int, float] = {}
        self._pop_debias_pen: dict[int, np.ndarray] = {}
        self._unreleased_mask: dict[int, np.ndarray] = {}
        self._junk_mask: dict[int, np.ndarray] = {}
        self._has_unreleased: dict[int, bool] = {}
        self._has_junk: dict[int, bool] = {}
        meta_mc = self.store.meta_compact
        unrel_set = self.store.unreleased_aids
        junk_set = self.store.junk_aids
        for d, p in self.pools.items():
            fsum = float(self.cat.frequency[self.cat.domain == d].sum())
            self.prior[d] = fsum if fsum > 0.0 else max(float(len(p)), 1.0)
            ext_list = self._pool_ext[d].tolist()
            pop_arr = np.fromiter(
                ((meta_mc[int(a)][6] if int(a) in meta_mc else 0) for a in ext_list),
                dtype=np.int64,
                count=len(p),
            )
            self._pop_debias_pen[d] = build_domain_pop_penalty(self.cat.frequency[p], pop_arr)
            um_np = np.fromiter((int(a) in unrel_set for a in ext_list), dtype=bool, count=len(p))
            jm_np = np.fromiter((int(a) in junk_set for a in ext_list), dtype=bool, count=len(p))
            self._has_unreleased[d] = bool(um_np.any())
            self._has_junk[d] = bool(jm_np.any())
            self._unreleased_mask[d] = um_np
            self._junk_mask[d] = jm_np

        self._valid_genres: set[str] = set()
        self._genre_masks: dict[int, dict[str, np.ndarray]] = {d: {} for d in ALL_DOMAIN_IDS}
        self._by_genre_seed: dict[str, list[int]] = {}
        pool_aid_union = {int(a) for d in ALL_DOMAIN_IDS for a in self._pool_ext[d].tolist()}
        for genre, aid_list in self.bound.by_genre_active.items():
            g_aids = [a for a in aid_list if a in pool_aid_union]
            if not g_aids:
                continue
            self._by_genre_seed[genre] = g_aids
            self._valid_genres.add(genre)
            for d in ALL_DOMAIN_IDS:
                cols = [self.columns[d][a] for a in g_aids if a in self.columns[d]]
                if cols:
                    gm = np.zeros(len(self.pools[d]), dtype=bool)
                    gm[np.asarray(cols, dtype=np.int64)] = True
                    self._genre_masks[d][genre] = gm

        self.models: list[_NumpyServingV2Model] = []
        self._pool_vecs: list[dict[int, np.ndarray]] = []
        self._pool_bias: list[dict[int, np.ndarray]] = []
        dom_arr = np.asarray(self.cat.domain, dtype=np.int64)

        for ms in model_specs:
            cal = ms.get("calibration") or {}
            gate_temp = float(cal["gate_temp"]) if cal.get("gate_temp") is not None else None
            srv_m = _NumpyServingV2Model(
                ms["config"],
                dom_arr,
                ms["ep_table"],
                ms["item_bias"],
                ms["backbone_state"],
                gate_temp=gate_temp,
            )
            self.models.append(srv_m)

            pv: dict[int, np.ndarray] = {}
            pb: dict[int, np.ndarray] = {}
            for d in ALL_DOMAIN_IDS:
                rows = self.pools[d]
                pv[d] = np.ascontiguousarray(srv_m.ep_table[rows], dtype=np.float32)
                pb[d] = np.ascontiguousarray(srv_m.item_bias[rows], dtype=np.float32)
            self._pool_vecs.append(pv)
            self._pool_bias.append(pb)

            if self._uses_mmap:
                _release_mmap_pages(srv_m.ep_table)

        del cat_dict, model_specs
        gc.collect()
        _trim_libc_heap()

        self.maxlen: int = int(self.models[0].maxlen)
        self.n_features: int = int(self.models[0].n_features)
        self.n_seeds: int = len(self.models)
        self.model_name: str = f"AKANE-v2 ({self.n_seeds}-seed)"
        self.spec_id: str = f"akane_v2_{self.n_seeds}s"
        self.n_items: int = sum(len(p) for p in self.pools.values())

    def _load_bundle_payload(
        self,
        bundle: str | Path | dict,
        *,
        max_seeds: int | None,
        use_mmap: bool,
    ) -> tuple[dict[str, Any], list[dict[str, Any]]]:
        if isinstance(bundle, dict):
            return self._unpack_dict_bundle(bundle, max_seeds=max_seeds)

        if not isinstance(bundle, (str, Path)):
            raise TypeError("bundle must be a directory/file path or akane_v2_serving dict")

        p = Path(bundle)
        if p.is_file() and p.name in (_NP_MANIFEST_NAME, _NP_BACKBONE_NAME):
            p = p.parent

        if p.is_dir() and (p / _NP_MANIFEST_NAME).is_file() and (p / _NP_BACKBONE_NAME).is_file():
            self.bundle_path = p
            manifest = json.loads((p / _NP_MANIFEST_NAME).read_text(encoding="utf-8"))
            seeds_meta = list(manifest["seeds"])
            if max_seeds is not None and max_seeds > 0:
                seeds_meta = seeds_meta[: int(max_seeds)]
            if not seeds_meta:
                raise ValueError("NumPy bundle contains zero model seeds.")

            bb_path = p / _NP_BACKBONE_NAME
            used_files = [p / _NP_MANIFEST_NAME, bb_path]
            with np.load(bb_path, allow_pickle=False) as z:
                cat_dict: dict[str, Any] = {
                    "through": manifest.get("through"),
                    "catalog_ids": z["catalog_ids"],
                    "domains": z["domains"],
                    "release_latest": z["release_latest"],
                    "frequency": z["frequency"],
                    "train_id_array": z["train_id_array"],
                }
                model_specs: list[dict[str, Any]] = []
                for sm in seeds_meta:
                    si = int(sm["index"])
                    ep_file = p / str(sm["ep_table_file"])
                    used_files.append(ep_file)
                    ep_arr = np.load(ep_file, mmap_mode="r" if use_mmap else None, allow_pickle=False)
                    if use_mmap:
                        self._uses_mmap = True
                    state_pref = f"s{si}__state__"
                    b_state = {
                        k[len(state_pref) :]: z[k]
                        for k in z.files
                        if k.startswith(state_pref)
                    }
                    model_specs.append(
                        {
                            "config": sm["config"],
                            "calibration": sm.get("calibration") or {},
                            "ep_table": ep_arr,
                            "item_bias": z[f"s{si}__item_bias"],
                            "backbone_state": b_state,
                        }
                    )
            self.bundle_bytes = sum(f.stat().st_size for f in used_files if f.is_file())
            return cat_dict, model_specs

        if p.is_file() and p.suffix.lower() == ".npz":
            self.bundle_path = p
            self.bundle_bytes = p.stat().st_size
            with np.load(p, allow_pickle=False) as z:
                manifest = json.loads(str(z["manifest_json"].item()))
                seeds_meta = list(manifest["seeds"])
                if max_seeds is not None and max_seeds > 0:
                    seeds_meta = seeds_meta[: int(max_seeds)]
                if not seeds_meta:
                    raise ValueError("NumPy .npz bundle contains zero model seeds.")
                cat_dict = {
                    "through": manifest.get("through"),
                    "catalog_ids": z["catalog_ids"],
                    "domains": z["domains"],
                    "release_latest": z["release_latest"],
                    "frequency": z["frequency"],
                    "train_id_array": z["train_id_array"],
                }
                model_specs = []
                for sm in seeds_meta:
                    si = int(sm["index"])
                    state_pref = f"s{si}__state__"
                    b_state = {
                        k[len(state_pref) :]: z[k]
                        for k in z.files
                        if k.startswith(state_pref)
                    }
                    model_specs.append(
                        {
                            "config": sm["config"],
                            "calibration": sm.get("calibration") or {},
                            "ep_table": z[f"s{si}__ep_table"],
                            "item_bias": z[f"s{si}__item_bias"],
                            "backbone_state": b_state,
                        }
                    )
                return cat_dict, model_specs

        if p.is_file() and p.suffix.lower() in (".pt", ".pth"):
            if not _torch_is_available():
                raise RuntimeError(
                    f"Cannot load PyTorch `.pt` bundle ({p}) without `torch` installed. "
                    "Export a Pure-NumPy bundle directory via `python -m akane_server.export_numpy_bundle`."
                )
            import torch

            self.bundle_path = p
            self.bundle_bytes = p.stat().st_size
            raw_pack = torch.load(p, map_location="cpu", weights_only=False)
            return self._unpack_dict_bundle(raw_pack, max_seeds=max_seeds)

        raise FileNotFoundError(f"Unsupported or missing AKANE bundle path: {p}")

    @staticmethod
    def _unpack_dict_bundle(
        pack: dict[str, Any], *, max_seeds: int | None
    ) -> tuple[dict[str, Any], list[dict[str, Any]]]:
        if not isinstance(pack, dict) or (not pack.get("v2_serving") and "models" not in pack):
            raise ValueError("Expected an `akane_v2_serving` bundle containing `models`.")
        raw_models = list(pack["models"])
        if max_seeds is not None and max_seeds > 0:
            raw_models = raw_models[: int(max_seeds)]
        if not raw_models:
            raise ValueError("Bundle contains zero model seeds.")

        cat_dict: dict[str, Any] = {"through": pack.get("through")}
        for k in ("catalog_ids", "domains", "release_latest", "frequency", "train_id_array", "id_map"):
            if k in pack:
                val = pack[k]
                cat_dict[k] = val if isinstance(val, dict) else _to_np(val)

        model_specs: list[dict[str, Any]] = []
        for ms in raw_models:
            model_specs.append(
                {
                    "config": dict(ms["config"]),
                    "calibration": dict(ms.get("calibration") or {}),
                    "ep_table": _to_np(ms["ep_table"], dtype=np.float16),
                    "item_bias": _to_np(ms["item_bias"], dtype=np.float32),
                    "backbone_state": {
                        k: _to_np(v, dtype=np.float32)
                        for k, v in ms["backbone_state"].items()
                        if is_backbone_key(k)
                    },
                }
            )
        return cat_dict, model_specs

    def close(self) -> None:
        """Close any underlying `mmap` file handles (useful for Windows temp-file cleanup)."""
        for m in getattr(self, "models", ()):
            arr = getattr(m, "ep_table", None)
            base = arr
            while getattr(base, "base", None) is not None:
                if isinstance(base.base, mmap.mmap):
                    try:
                        base.base.close()
                    except Exception:
                        pass
                    break
                base = base.base
            m.ep_table = np.empty((0, 0), dtype=np.float16)
        self.models = []
        gc.collect()

    def model_info(self) -> dict:
        mem = get_process_memory_mb()
        return {
            "name": self.model_name,
            "spec_id": self.spec_id,
            "n_items": self.n_items,
            "device": str(self.device),
            "backend": self.backend,
            "mmap": self._uses_mmap,
            "seeds": self.n_seeds,
            "through": self.through,
            "bundle_mb": round(self.bundle_bytes / (1024.0 * 1024.0), 2) if self.bundle_bytes else None,
            "rss_mb": mem["rss_mb"],
            "peak_rss_mb": mem["peak_rss_mb"],
            "catalog_cached": self.store.loaded_from_cache,
        }

    def _seed_from_genres(
        self,
        genres: list[str],
        seen_aids: set[int],
        aids: list[int],
        per: int = 5,
        *,
        exclude_unreleased: bool = True,
        exclude_junk: bool = True,
    ) -> None:
        unrel = self.store.unreleased_aids
        junk = self.store.junk_aids
        for g in genres:
            picked = 0
            for aid in self._by_genre_seed.get(g, ()):
                if exclude_unreleased and aid in unrel:
                    continue
                if exclude_junk and aid in junk:
                    continue
                if aid not in seen_aids:
                    seen_aids.add(aid)
                    aids.append(aid)
                    picked += 1
                    if picked >= per:
                        break

    def score_domain_distribution(
        self,
        aids: list[int],
        d: int,
        *,
        dedup_franchise: bool = True,
        strict: bool = False,
        genres: list[str] | None = None,
        pop_debias: float = 0.0,
        exclude_unreleased: bool = True,
        exclude_junk: bool = True,
    ) -> tuple[np.ndarray, np.ndarray, dict[int, tuple[float, ...]]]:
        """Return `(lp_cond, post_mask, features)` as NumPy arrays for domain `d`."""
        if isinstance(pop_debias, bool):
            raise TypeError("pop_debias must be a number")
        eff_pop_debias = min(max(float(0.0 if pop_debias is None else pop_debias), 0.0), 1.0)
        b_scale = np.float32(1.0 - eff_pop_debias)
        n_pool = len(self.pools[d])
        col_map = self.columns[d]
        features = self.store.describe_domain(
            aids, d, self.through, self.bound, crowd=(self.n_features == 13)
        )
        if n_pool == 0:
            return np.empty((0,), dtype=np.float32), np.empty((0,), dtype=bool), features

        sentinel = len(self.cat.ids) - 1
        encoded_seq = [self.cat.row.get(item, sentinel) for item in aids]
        known_seq = [r for r in encoded_seq if self.cat.train_id[r] > 1]
        seq_slice = (known_seq or encoded_seq[-1:])[-self.maxlen :]
        start_pos = self.maxlen - len(seq_slice)
        seq_act = np.asarray(seq_slice, dtype=np.int64)

        seen_cols = [col_map[a] for a in aids if a in col_map]
        feat_cols: list[int] = []
        feat_vals: list[tuple[float, ...]] = []
        for a, f in features.items():
            col = col_map.get(a)
            if col is not None:
                feat_cols.append(col)
                feat_vals.append(f[: self.n_features])

        req_genres = [str(g) for g in (genres or ())]
        use_genre_filter = any(g in self._valid_genres for g in req_genres)

        c_mask = np.ones(n_pool, dtype=bool)
        if seen_cols:
            c_mask[np.asarray(seen_cols, dtype=np.int64)] = False

        enc_outs = [m.encode_active_suffix(seq_act, start_pos) for m in self.models]

        if strict:
            strict_mask = c_mask.copy()
            if feat_cols:
                strict_mask[np.asarray(feat_cols, dtype=np.int64)] = False
            if exclude_unreleased and self._has_unreleased[d]:
                strict_mask &= ~self._unreleased_mask[d]
            if exclude_junk and self._has_junk[d]:
                strict_mask &= ~self._junk_mask[d]
            if use_genre_filter:
                g_union = np.zeros(n_pool, dtype=bool)
                for g in req_genres:
                    gm = self._genre_masks[d].get(g)
                    if gm is not None:
                        g_union |= gm
                strict_mask &= g_union
            if not bool(strict_mask.any()):
                return np.full((n_pool,), -np.inf, dtype=np.float32), strict_mask, features

            pen_d = self._pop_debias_pen[d]
            lp_list = [
                np.where(
                    strict_mask,
                    m.score_nov(
                        *enc_outs[mi],
                        d,
                        self._pool_vecs[mi][d],
                        self._pool_bias[mi][d]
                        if eff_pop_debias == 0.0
                        else (self._pool_bias[mi][d] * b_scale - np.float32(eff_pop_debias) * pen_d),
                        strict_mask,
                    )[0],
                    np.float32(-np.inf),
                )
                for mi, m in enumerate(self.models)
            ]
            lp_ens = lp_list[0]
            for lp in lp_list[1:]:
                lp_ens = np.logaddexp(lp_ens, lp)
            if len(lp_list) > 1:
                lp_ens = lp_ens - np.float32(math.log(len(lp_list)))
            return lp_ens, strict_mask, features

        # Conditioning (`strict=False`): score FULL C_d = pool_d \ seen first!
        n_base_mask = c_mask.copy()
        if feat_cols:
            fc_arr = np.asarray(feat_cols, dtype=np.int64)
            fv_arr = np.asarray(feat_vals, dtype=np.float32)
            n_base_mask[fc_arr] = False
        else:
            fc_arr = None
            fv_arr = None

        pen_d = self._pop_debias_pen[d]
        lp_list = []
        for mi, m in enumerate(self.models):
            b_nov = (
                self._pool_bias[mi][d]
                if eff_pop_debias == 0.0
                else (self._pool_bias[mi][d] * b_scale - np.float32(eff_pop_debias) * pen_d)
            )
            lp_n, log_z_n, max_n, n_empty = m.score_nov(
                *enc_outs[mi], d, self._pool_vecs[mi][d], b_nov, n_base_mask
            )
            if fc_arr is None or fv_arr is None:
                lp_seed = np.where(n_base_mask, lp_n, np.float32(-np.inf))
            else:
                lp_seed = m.combine_sparse_kf(
                    enc_outs[mi][0],
                    d,
                    self._pool_vecs[mi][d],
                    self._pool_bias[mi][d],
                    lp_n,
                    log_z_n,
                    max_n,
                    n_empty,
                    n_base_mask,
                    c_mask,
                    fc_arr,
                    fv_arr,
                )
            lp_list.append(lp_seed)

        lp_base = lp_list[0]
        for lp in lp_list[1:]:
            lp_base = np.logaddexp(lp_base, lp)
        if len(lp_list) > 1:
            lp_base = lp_base - np.float32(math.log(len(lp_list)))

        post_mask = c_mask.copy()
        need_renorm = False
        if exclude_unreleased and self._has_unreleased[d]:
            post_mask &= ~self._unreleased_mask[d]
            need_renorm = True
        if exclude_junk and self._has_junk[d]:
            post_mask &= ~self._junk_mask[d]
            need_renorm = True
        if dedup_franchise:
            fran_cols = [
                col_map[j]
                for a in aids
                for j in self.bound.franchise.get(a, ())
                if j in col_map
            ]
            if fran_cols:
                post_mask[np.asarray(fran_cols, dtype=np.int64)] = False
                need_renorm = True

        if use_genre_filter:
            g_union = np.zeros(n_pool, dtype=bool)
            for g in req_genres:
                gm = self._genre_masks[d].get(g)
                if gm is not None:
                    g_union |= gm
            post_mask &= g_union
            need_renorm = True

        if not bool(post_mask.any()):
            return np.full((n_pool,), -np.inf, dtype=np.float32), post_mask, features

        lp_masked = np.where(post_mask, lp_base, np.float32(-np.inf))
        lp_cond = _log_softmax_1d(lp_masked) if need_renorm else lp_masked
        return lp_cond, post_mask, features

    def recommend(
        self,
        history,
        media_types=None,
        top_k: int = 12,
        genres=None,
        dedup_franchise: bool = True,
        strict: bool = False,
        dp_min_novel: int | None = None,
        dp_max_direct: int | None = None,
        pop_debias: float = 0.0,
        exclude_unreleased: bool = True,
        exclude_junk: bool = True,
    ) -> dict:
        if not isinstance(history, (list, tuple)):
            raise TypeError("history must be a list or tuple")
        if media_types is not None and not isinstance(media_types, (list, tuple)):
            raise TypeError("media_types must be a list, tuple, or None")
        if genres is not None and not isinstance(genres, (list, tuple)):
            raise TypeError("genres must be a list, tuple, or None")
        if isinstance(top_k, bool):
            raise TypeError("top_k must be an integer")
        if isinstance(pop_debias, bool):
            raise TypeError("pop_debias must be a number")
        top_k = int(top_k)
        eff_pop_debias = min(max(float(0.0 if pop_debias is None else pop_debias), 0.0), 1.0)
        b_scale = np.float32(1.0 - eff_pop_debias)

        seen_aids: set[int] = set()
        aids: list[int] = []
        unresolved: list = []
        for query in history:
            aid = self.store.resolve(query)
            if aid is None or aid not in self._resolvable_aids:
                unresolved.append(query)
            elif aid not in seen_aids:
                seen_aids.add(aid)
                aids.append(aid)

        req_genres = [str(g).strip() for g in (genres or ()) if str(g).strip()]
        seeded = False
        if not aids and req_genres:
            self._seed_from_genres(
                req_genres,
                seen_aids,
                aids,
                exclude_unreleased=bool(exclude_unreleased),
                exclude_junk=bool(exclude_junk),
            )
            seeded = bool(aids)

        history_titles = [list(self.store.history_entry(a)) for a in aids]
        response = {
            "recs": [],
            "history": history_titles,
            "unresolved": unresolved,
            "seeded": seeded,
        }
        if not aids or top_k <= 0:
            return response

        if media_types:
            try:
                formats = sorted({DOMAINS.index(str(d)) for d in media_types})
            except ValueError as exc:
                raise ValueError(f"Unsupported media type in {media_types!r}") from exc
        else:
            formats = list(ALL_DOMAIN_IDS)
        if any(d < 1 or d > 4 or d not in self.pools for d in formats):
            raise ValueError("Unsupported media type")

        use_genre_filter = any(g in self._valid_genres for g in req_genres)
        eff_dp_min_nov = max(0, self.dp_min_novel if dp_min_novel is None else int(dp_min_novel))
        raw_dp_max = self.dp_max_direct if dp_max_direct is None else int(dp_max_direct)
        eff_dp_max_dir = None if raw_dp_max is None else max(0, raw_dp_max)
        use_dp = (eff_dp_min_nov > 0 or eff_dp_max_dir is not None) and not strict

        sentinel = len(self.cat.ids) - 1
        encoded_seq = [self.cat.row.get(item, sentinel) for item in aids]
        known_seq = [r for r in encoded_seq if self.cat.train_id[r] > 1]
        seq_slice = (known_seq or encoded_seq[-1:])[-self.maxlen :]
        start_pos = self.maxlen - len(seq_slice)
        seq_act = np.asarray(seq_slice, dtype=np.int64)

        fran_union: set[int] = set()
        if dedup_franchise and not strict:
            for a in aids:
                fran_union.update(self.bound.franchise.get(a, ()))

        prepared_jobs = []
        item_groups: dict[int, str] = {}
        for d in formats:
            n_pool = len(self.pools[d])
            if n_pool == 0:
                continue
            col_map = self.columns[d]
            feats = self.store.describe_domain(
                aids, d, self.through, self.bound, crowd=(self.n_features == 13)
            )
            seen_cols = [col_map[a] for a in aids if a in col_map]
            fran_cols = [col_map[j] for j in fran_union if j in col_map] if fran_union else []
            feat_cols: list[int] = []
            feat_vals: list[tuple[float, ...]] = []
            feat_is_dir: list[bool] = []
            for a, f in feats.items():
                is_dir = bool(f[0] > 0.0)
                item_groups[a] = "direct" if is_dir else "other"
                col = col_map.get(a)
                if col is not None:
                    feat_cols.append(col)
                    feat_vals.append(f[: self.n_features])
                    feat_is_dir.append(is_dir)
            prepared_jobs.append((d, n_pool, seen_cols, fran_cols, feat_cols, feat_vals, feat_is_dir))

        if not prepared_jobs:
            return response

        multi_domain = len(formats) > 1
        available_prior = 0.0
        ranked_ids: list[np.ndarray] = []
        ranked_scores: list[np.ndarray] = []

        # Encode user history ONCE across all target domains!
        enc_outs = [m.encode_active_suffix(seq_act, start_pos) for m in self.models]

        for d, n_pool, seen_cols, fran_cols, feat_cols, feat_vals, feat_is_dir in prepared_jobs:
            c_mask = np.ones(n_pool, dtype=bool)
            if seen_cols:
                c_mask[np.asarray(seen_cols, dtype=np.int64)] = False

            g_union: np.ndarray | None = None
            if use_genre_filter:
                g_union = np.zeros(n_pool, dtype=bool)
                d_gmasks = self._genre_masks[d]
                for g in req_genres:
                    gm = d_gmasks.get(g)
                    if gm is not None:
                        g_union |= gm
                if not bool(g_union.any()):
                    continue

            if strict:
                post_mask = c_mask.copy()
                if feat_cols:
                    post_mask[np.asarray(feat_cols, dtype=np.int64)] = False
                if exclude_unreleased and self._has_unreleased[d]:
                    post_mask &= ~self._unreleased_mask[d]
                if exclude_junk and self._has_junk[d]:
                    post_mask &= ~self._junk_mask[d]
                if g_union is not None:
                    post_mask &= g_union
                if not bool(post_mask.any()):
                    continue
                n_eval_mask = post_mask

                pen_d = self._pop_debias_pen[d]
                lp_list = [
                    np.where(
                        post_mask,
                        m.score_nov(
                            *enc_outs[mi],
                            d,
                            self._pool_vecs[mi][d],
                            self._pool_bias[mi][d]
                            if eff_pop_debias == 0.0
                            else (self._pool_bias[mi][d] * b_scale - np.float32(eff_pop_debias) * pen_d),
                            post_mask,
                        )[0],
                        np.float32(-np.inf),
                    )
                    for mi, m in enumerate(self.models)
                ]
                lp_cond = lp_list[0]
                for lp in lp_list[1:]:
                    lp_cond = np.logaddexp(lp_cond, lp)
                if len(lp_list) > 1:
                    lp_cond = lp_cond - np.float32(math.log(len(lp_list)))
            else:
                post_mask = c_mask.copy()
                need_renorm = False
                if exclude_unreleased and self._has_unreleased[d]:
                    post_mask &= ~self._unreleased_mask[d]
                    need_renorm = True
                if exclude_junk and self._has_junk[d]:
                    post_mask &= ~self._junk_mask[d]
                    need_renorm = True
                if fran_cols:
                    post_mask[np.asarray(fran_cols, dtype=np.int64)] = False
                    need_renorm = True
                if g_union is not None:
                    post_mask &= g_union
                    need_renorm = True
                if not bool(post_mask.any()):
                    continue

                n_base_mask = c_mask.copy()
                if feat_cols:
                    fc_arr = np.asarray(feat_cols, dtype=np.int64)
                    fv_arr = np.asarray(feat_vals, dtype=np.float32)
                    n_base_mask[fc_arr] = False
                else:
                    fc_arr = None
                    fv_arr = None

                pen_d = self._pop_debias_pen[d]
                lp_list = []
                for mi, m in enumerate(self.models):
                    b_nov = (
                        self._pool_bias[mi][d]
                        if eff_pop_debias == 0.0
                        else (self._pool_bias[mi][d] * b_scale - np.float32(eff_pop_debias) * pen_d)
                    )
                    lp_n, log_z_n, max_n, n_empty = m.score_nov(
                        *enc_outs[mi], d, self._pool_vecs[mi][d], b_nov, n_base_mask
                    )
                    if fc_arr is None or fv_arr is None:
                        lp_seed = np.where(n_base_mask, lp_n, np.float32(-np.inf))
                    else:
                        lp_seed = m.combine_sparse_kf(
                            enc_outs[mi][0],
                            d,
                            self._pool_vecs[mi][d],
                            self._pool_bias[mi][d],
                            lp_n,
                            log_z_n,
                            max_n,
                            n_empty,
                            n_base_mask,
                            c_mask,
                            fc_arr,
                            fv_arr,
                        )
                    lp_list.append(lp_seed)

                lp_base = lp_list[0]
                for lp in lp_list[1:]:
                    lp_base = np.logaddexp(lp_base, lp)
                if len(lp_list) > 1:
                    lp_base = lp_base - np.float32(math.log(len(lp_list)))

                lp_masked = np.where(post_mask, lp_base, np.float32(-np.inf))
                if need_renorm or multi_domain:
                    lp_cond = _log_softmax_1d(lp_masked)
                else:
                    lp_cond = lp_masked
                n_eval_mask = n_base_mask & post_mask

            if multi_domain:
                if strict:
                    lp_cond = _log_softmax_1d(lp_cond)
                lp_cond = lp_cond + np.float32(math.log(self.prior[d]))
                available_prior += self.prior[d]

            ext_arr = self._pool_ext[d]
            if not use_dp:
                k_take = min(top_k, n_pool)
                vals_np, cols_np = _topk_1d(lp_cond, k_take)
                fin = np.isfinite(vals_np)
                if not bool(fin.all()):
                    cols_np = cols_np[fin]
                    vals_np = vals_np[fin]
                if len(cols_np) > 0:
                    ranked_ids.append(ext_arr[cols_np])
                    ranked_scores.append(vals_np.astype(np.float32, copy=False))
            else:
                n_avail = int(post_mask.sum())
                if n_avail <= 2048:
                    cols_np = np.flatnonzero(post_mask)
                    vals_np = lp_cond[cols_np].astype(np.float32, copy=False)
                else:
                    k_part = min(max(top_k, 20), n_avail)
                    keep_parts: list[np.ndarray] = []
                    _, all_top = _topk_1d(lp_cond, min(top_k, n_avail))
                    keep_parts.append(all_top)
                    if bool(n_eval_mask.any()):
                        kn = min(k_part, int(n_eval_mask.sum()))
                        _, n_top = _topk_1d(np.where(n_eval_mask, lp_cond, np.float32(-np.inf)), kn)
                        keep_parts.append(n_top)
                    if feat_cols:
                        d_cols = [c for c, is_d in zip(feat_cols, feat_is_dir) if is_d]
                        o_cols = [c for c, is_d in zip(feat_cols, feat_is_dir) if not is_d]
                        for sub_cols in (d_cols, o_cols):
                            if sub_cols:
                                sub_arr = np.asarray(sub_cols, dtype=np.int64)
                                sub_arr = sub_arr[post_mask[sub_arr]]
                                if sub_arr.size:
                                    ks = min(k_part, int(sub_arr.size))
                                    _, loc = _topk_1d(lp_cond[sub_arr], ks)
                                    keep_parts.append(sub_arr[loc])
                    cols_np = np.unique(np.concatenate(keep_parts))
                    vals_np = lp_cond[cols_np].astype(np.float32, copy=False)
                if len(cols_np) > 0:
                    ranked_ids.append(ext_arr[cols_np])
                    ranked_scores.append(vals_np)

        if not ranked_ids:
            return response

        ids = np.concatenate(ranked_ids)
        values = np.concatenate(ranked_scores)
        if multi_domain and available_prior > 0.0:
            values = values - np.float32(math.log(available_prior))

        if use_dp:
            score_by_id = {int(eid): float(sc) for eid, sc in zip(ids.tolist(), values.tolist())}
            k_total = min(top_k, len(score_by_id))
            k_dp = min(k_total, 32)
            d_all = sorted(
                ((math.exp(sc), eid) for eid, sc in score_by_id.items() if item_groups.get(eid, "novel") == "direct"),
                key=lambda x: (-x[0], x[1]),
            )
            o_all = sorted(
                ((math.exp(sc), eid) for eid, sc in score_by_id.items() if item_groups.get(eid, "novel") == "other"),
                key=lambda x: (-x[0], x[1]),
            )
            n_all = sorted(
                ((math.exp(sc), eid) for eid, sc in score_by_id.items() if item_groups.get(eid, "novel") == "novel"),
                key=lambda x: (-x[0], x[1]),
            )

            max_dir_total = k_total if eff_dp_max_dir is None else max(0, int(eff_dp_max_dir))
            d_items = [] if max_dir_total == 0 else d_all[:k_dp]
            o_items = o_all[:k_dp]
            n_items = n_all[:k_dp]

            k_eff = min(k_dp, len(d_items) + len(o_items) + len(n_items))
            chosen_ids: list[int] = []
            if k_eff > 0:
                if max_dir_total == 0:
                    max_dir_dp = 0
                else:
                    max_dir_dp = min(max_dir_total, k_eff)
                    cap_d = min(max_dir_dp, len(d_items), k_eff)
                    if len(o_items) + len(n_items) + cap_d < k_eff:
                        max_dir_dp = k_eff
                        max_dir_total = k_total
                chosen_ids = exact_constrained_dp(
                    d_items,
                    o_items,
                    n_items,
                    k=k_eff,
                    min_novel=eff_dp_min_nov,
                    max_direct=max_dir_dp,
                )

            if len(chosen_ids) < k_total:
                chosen_set = set(chosen_ids)
                nov_count = sum(1 for eid in chosen_ids if item_groups.get(eid, "novel") == "novel")
                dir_count = sum(1 for eid in chosen_ids if item_groups.get(eid, "novel") == "direct")
                req_total_nov = min(eff_dp_min_nov, len(n_all), k_total)
                if max_dir_total > 0 and len(o_all) + len(n_all) + min(max_dir_total, len(d_all)) < k_total:
                    max_dir_total = k_total
                target_total = min(k_total, len(o_all) + len(n_all) + min(max_dir_total, len(d_all)))

                for idx_o in np.lexsort((ids, -values)):
                    eid = int(ids[idx_o])
                    if eid in chosen_set:
                        continue
                    grp = item_groups.get(eid, "novel")
                    slots_left = target_total - len(chosen_ids)
                    if slots_left <= 0:
                        break
                    nov_needed = max(0, req_total_nov - nov_count)
                    if grp != "novel" and nov_needed >= slots_left:
                        continue
                    if grp == "direct" and dir_count >= max_dir_total:
                        continue
                    chosen_ids.append(eid)
                    chosen_set.add(eid)
                    if grp == "novel":
                        nov_count += 1
                    elif grp == "direct":
                        dir_count += 1
                    if len(chosen_ids) >= target_total:
                        break

            for aid in chosen_ids[:top_k]:
                aid_i = int(aid)
                response["recs"].append(
                    self.store.format_rec(aid_i, score_by_id[aid_i], group=item_groups.get(aid_i, "novel"))
                )
        else:
            for i in np.lexsort((ids, -values))[:top_k]:
                aid_i = int(ids[i])
                response["recs"].append(
                    self.store.format_rec(aid_i, float(values[i]), group=item_groups.get(aid_i, "novel"))
                )

        return response


AkaneEngine = BaseAkaneEngine
