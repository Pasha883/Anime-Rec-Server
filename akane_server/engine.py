"""Standalone AKANE-v2 serving engine with conditional group probabilities.

Features:
  - Zero imports from `akane_d` or `recsys`; loads ONLY an `akane_v2_serving` `.pt`
    bundle + `CatalogStore`.
  - conditional group probabilities for `dedup_franchise=True, strict=False`:
    evaluates full per-domain log-probabilities log P(i | C_d) on C_d = pool_d \\ seen
    (preserving all unconsumed K_f items in FamiliarMLP + Gate with zero IIA bias),
    then masks 1-hop `franchise` + non-matching `genres` to -inf and renormalizes via
    `log_softmax` before cross-domain `prior[d]` weighting or constrained-DP selection.
  - Fast active-suffix CPU execution (avoids running Transformer & EpisodicHead over
    leading padding positions when |H| < maxlen) + optional FP16 CUDA Graphs on GPU.
"""
from __future__ import annotations

from contextlib import nullcontext
import ctypes
import gc
import math
import os
from pathlib import Path
import sys
import threading

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

from .catalog_store import (
    ALL_DOMAIN_IDS,
    BoundGraph,
    Catalog,
    CatalogStore,
    DOMAINS,
    infer_through,
    normalize_catalog_from_bundle,
)
from .numpy_engine import BaseAkaneEngine, build_domain_pop_penalty, exact_constrained_dp

_NON_BACKBONE_PREFIXES = ("ids.", "bias.", "prior.", "bge_adapter.")
_NON_BACKBONE_EXACT = frozenset({"missing_vector"})
_MAX_STATIC_KF = 512


def _is_backbone_key(key: str) -> bool:
    if key in _NON_BACKBONE_EXACT:
        return False
    return not any(key.startswith(pref) for pref in _NON_BACKBONE_PREFIXES)


def get_process_memory_mb() -> dict[str, float]:
    """Return `{"rss_mb": ..., "peak_rss_mb": ...}` without requiring `psutil`."""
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


# --------------------------------------------------------------------------- #
# Standalone AKANE-v2 Neural Submodules                                       #
# --------------------------------------------------------------------------- #
class _DIFSRBlock(nn.Module):
    def __init__(
        self,
        width: int = 256,
        n_heads: int = 8,
        ffn_dim: int = 1024,
        d_side: int = 64,
        use_difsr: bool = True,
    ) -> None:
        super().__init__()
        self.width = width
        self.n_heads = n_heads
        self.d_head = width // n_heads
        self.side_head_dim = d_side // n_heads
        self.use_difsr = use_difsr

        self.ln1 = nn.LayerNorm(width)
        self.qkv = nn.Linear(width, 3 * width, bias=False)
        self.o_proj = nn.Linear(width, width, bias=False)
        if use_difsr:
            self.side_q = nn.Linear(d_side, d_side, bias=False)
            self.side_k = nn.Linear(d_side, d_side, bias=False)
        else:
            self.side_q = None
            self.side_k = None

        self.ln2 = nn.LayerNorm(width)
        self.w1 = nn.Linear(width, ffn_dim, bias=False)
        self.w3 = nn.Linear(width, ffn_dim, bias=False)
        self.w2 = nn.Linear(ffn_dim, width, bias=False)

    def forward(self, x: torch.Tensor, side: torch.Tensor | None, block_mask: torch.Tensor) -> torch.Tensor:
        b, t, d = x.shape
        h = self.ln1(x)
        qkv = self.qkv(h).view(b, t, 3, self.n_heads, self.d_head).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]

        if self.use_difsr and side is not None and self.side_q is not None and self.side_k is not None:
            sq = self.side_q(side).view(b, t, self.n_heads, self.side_head_dim).transpose(1, 2)
            sk = self.side_k(side).view(b, t, self.n_heads, self.side_head_dim).transpose(1, 2)
            side_bias = ((sq @ sk.transpose(-2, -1)) / math.sqrt(self.side_head_dim)).clamp(-15.0, 15.0)
            attn_mask = side_bias.masked_fill(block_mask[:, None, :, :], float("-inf")).to(q.dtype)
        else:
            attn_mask = torch.zeros((b, 1, t, t), dtype=q.dtype, device=q.device).masked_fill(
                block_mask[:, None, :, :], float("-inf")
            )

        backend = SDPBackend.EFFICIENT_ATTENTION if q.is_cuda else SDPBackend.MATH
        with sdpa_kernel(backend):
            attn_out = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask, dropout_p=0.0)
        attn_out = attn_out.transpose(1, 2).contiguous().view(b, t, d)
        x = x + self.o_proj(attn_out)
        h2 = self.ln2(x)
        return x + self.w2(F.silu(self.w1(h2)) * self.w3(h2))


class _ABXIHead(nn.Module):
    def __init__(self, width: int = 256, rank: int = 32, n_domains: int = 5) -> None:
        super().__init__()
        self.inv_a = nn.Linear(width, rank, bias=False)
        self.inv_dom = nn.Embedding(n_domains, rank)
        self.inv_b = nn.Linear(rank, width, bias=False)
        self.spec_a = nn.Parameter(torch.zeros(n_domains, width, rank))
        self.spec_b = nn.Parameter(torch.zeros(n_domains, rank, width))
        self.e_out_d = nn.Embedding(n_domains, width)

    def forward(self, h: torch.Tensor, dom: torch.Tensor) -> torch.Tensor:
        q_inv = h + self.inv_b(F.gelu(self.inv_a(h) * self.inv_dom(dom)))
        spec_h = torch.einsum("bd,bdr->br", h, self.spec_a[dom])
        q_spec = torch.einsum("br,brd->bd", F.gelu(spec_h), self.spec_b[dom])
        return q_inv + q_spec + self.e_out_d(dom)


class _EpisodicHead(nn.Module):
    def __init__(self, width: int = 256, n_heads: int = 4, head_dim: int = 16, n_domains: int = 5) -> None:
        super().__init__()
        self.width = width
        self.n_heads = n_heads
        self.d_head = head_dim
        self.rank = n_heads * head_dim
        self.val_head_dim = width // n_heads

        self.key_item = nn.Linear(width, self.rank, bias=False)
        self.key_state = nn.Linear(width, self.rank, bias=False)
        self.val_item = nn.Linear(width, width, bias=False)
        self.val_state = nn.Linear(width, width, bias=False)
        self.query_cand = nn.Linear(width, self.rank, bias=False)
        self.out_proj = nn.Linear(width, width, bias=False)

        self.pair_bias = nn.Parameter(torch.zeros(n_domains, n_domains, n_heads))
        self.lag_decay = nn.Parameter(torch.zeros(n_domains, n_heads))
        self.w_d = nn.Parameter(torch.zeros(n_domains))


class _FamiliarMLP(nn.Module):
    def __init__(self, width: int = 256, n_features: int = 13, n_domains: int = 5) -> None:
        super().__init__()
        self.W_fam = nn.Linear(width, width, bias=False)
        self.e_d_fam = nn.Embedding(n_domains, width)
        self.e_d = nn.Embedding(n_domains, 16)
        self.g_phi = nn.Sequential(
            nn.Linear(n_features + 16 + 1, 64),
            nn.GELU(),
            nn.Linear(64, 1),
        )


class _Gate(nn.Module):
    def __init__(self, width: int = 256, n_domains: int = 5) -> None:
        super().__init__()
        self.e_d_gate = nn.Embedding(n_domains, 16)
        self.gate_mlp = nn.Sequential(
            nn.Linear(width + 16 + 6, 64),
            nn.GELU(),
            nn.Linear(64, 1),
        )
        self.gate_temp = nn.Parameter(torch.ones(()), requires_grad=False)

    def forward(
        self,
        h: torch.Tensor,
        dom: torch.Tensor,
        log_z_kf: torch.Tensor,
        log_z_n: torch.Tensor,
        max_kf: torch.Tensor,
        max_n: torch.Tensor,
        n_d: torch.Tensor,
        n_o: torch.Tensor,
        kf_empty: torch.Tensor,
        n_empty: torch.Tensor,
    ) -> torch.Tensor:
        h_det = h.float()
        lzk_safe = torch.where(kf_empty, torch.zeros_like(log_z_kf), log_z_kf)
        lzn_safe = torch.where(n_empty, torch.zeros_like(log_z_n), log_z_n)
        mk_safe = torch.where(kf_empty, torch.zeros_like(max_kf), max_kf)
        mn_safe = torch.where(n_empty, torch.zeros_like(max_n), max_n)
        stats = torch.stack(
            [lzk_safe, lzn_safe, mk_safe, mn_safe, torch.log1p(n_d.float()), torch.log1p(n_o.float())],
            dim=-1,
        )
        inp = torch.cat([h_det, self.e_d_gate(dom), stats], dim=-1)
        return self.gate_mlp(inp).squeeze(-1) / self.gate_temp.clamp_min(1e-3)


class _ServingV2Model(nn.Module):
    """Lightweight AKANE-v2 inference module backed by precomputed `ep_table` + `item_bias`."""

    def __init__(
        self,
        cfg: dict,
        domains: torch.Tensor,
        ep_table: torch.Tensor,
        item_bias: torch.Tensor,
        backbone_state: dict[str, torch.Tensor],
        gate_temp: float | None = None,
    ) -> None:
        super().__init__()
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

        dev = ep_table.device
        self.register_buffer("domains", domains.to(device=dev, dtype=torch.long), persistent=False)
        self.register_buffer("ep_table", ep_table, persistent=False)
        self.register_buffer("item_bias", item_bias.to(device=dev, dtype=torch.float32), persistent=False)
        self.register_buffer("pos_arange", torch.arange(self.maxlen, dtype=torch.long, device=dev).unsqueeze(0), persistent=False)
        self.register_buffer(
            "causal_full",
            torch.triu(torch.ones((self.maxlen, self.maxlen), dtype=torch.bool, device=dev), diagonal=1).unsqueeze(0),
            persistent=False,
        )
        self.register_buffer(
            "not_eye_full",
            (~torch.eye(self.maxlen, dtype=torch.bool, device=dev)).unsqueeze(0),
            persistent=False,
        )
        self.register_buffer("zero_tie", torch.zeros((1, self.maxlen), dtype=torch.long, device=dev), persistent=False)
        self.register_buffer("false_1", torch.zeros((1,), dtype=torch.bool, device=dev), persistent=False)
        self.register_buffer("zero_1", torch.zeros((1,), dtype=torch.float32, device=dev), persistent=False)
        self.register_buffer("neginf_1", torch.full((1,), -torch.inf, dtype=torch.float32, device=dev), persistent=False)
        lag = (self.maxlen - 1 - torch.arange(self.maxlen, device=dev)).clamp_min(0).float()
        self.register_buffer("log1p_lag", torch.log1p(lag).view(1, 1, self.maxlen), persistent=False)

        self.pos_emb = nn.Embedding(self.maxlen, self.width)
        self.drop = nn.Dropout(0.0)
        if self.use_difsr:
            self.media_side = nn.Embedding(self.n_domains, self.d_side, padding_idx=0)
            self.tie_emb = nn.Embedding(2, self.d_side, padding_idx=0)
        else:
            self.media_side = None
            self.tie_emb = None

        if self.use_status_score:
            self.status_emb = nn.Embedding(6, self.d_side, padding_idx=0)
            self.score_proj = nn.Linear(2, self.d_side, bias=False)
        else:
            self.status_emb = None
            self.score_proj = None

        self.blocks = nn.ModuleList([
            _DIFSRBlock(self.width, self.n_heads, self.ffn_dim, self.d_side, use_difsr=self.use_difsr)
            for _ in range(self.n_layers)
        ])
        self.norm = nn.LayerNorm(self.width)
        self.abxi = _ABXIHead(width=self.width, rank=self.lora_rank, n_domains=self.n_domains) if self.use_abxi else None
        self.episodic_head = (
            _EpisodicHead(width=self.width, n_heads=self.ep_heads, head_dim=self.ep_head_dim, n_domains=self.n_domains)
            if self.use_episodic
            else None
        )
        self.familiar_mlp = _FamiliarMLP(width=self.width, n_features=self.n_features, n_domains=self.n_domains)
        self.gate = _Gate(width=self.width, n_domains=self.n_domains)

        filtered = {k: v for k, v in backbone_state.items() if _is_backbone_key(k)}
        self.load_state_dict(filtered, strict=True)
        if gate_temp is not None:
            with torch.no_grad():
                self.gate.gate_temp.fill_(float(gate_temp))
        self.eval().requires_grad_(False)

    def encode_left_aligned(
        self, left_seq: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None, torch.Tensor, torch.Tensor]:
        """Static-shape [1, maxlen] encoder for CUDA Graph capture."""
        pad = left_seq == 0
        raw_vecs = self.ep_table[left_seq]
        ep_vecs = torch.where(pad.unsqueeze(-1), torch.zeros_like(raw_vecs), raw_vecs)
        x = ep_vecs + self.pos_emb(self.pos_arange).to(ep_vecs.dtype)

        side: torch.Tensor | None = None
        if self.use_difsr and self.media_side is not None and self.tie_emb is not None:
            side = self.media_side(self.domains[left_seq]) + self.tie_emb(self.zero_tie)
        if self.use_status_score and self.status_emb is not None and self.score_proj is not None:
            score_feat = torch.zeros((1, self.maxlen, 2), dtype=self.score_proj.weight.dtype, device=left_seq.device)
            action_side = self.status_emb(self.zero_tie).to(score_feat.dtype) + self.score_proj(score_feat) * 0.0
            side = action_side if side is None else (side.to(action_side.dtype) + action_side)

        if side is not None:
            side = side.masked_fill(pad.unsqueeze(-1), 0.0).to(x.dtype)

        block = (self.causal_full | pad.unsqueeze(1)) & self.not_eye_full
        for blk in self.blocks:
            x = blk(x, side, block)

        states = self.norm(x).masked_fill(pad.unsqueeze(-1), 0.0)
        h = states[:, -1]

        valid = ~pad
        has_hist = valid.any(1)
        safe_valid = valid.clone()
        safe_valid[:, -1] = safe_valid[:, -1] | ~has_hist
        if self.episodic_head is not None:
            ep_h = self.episodic_head
            k_ep = (ep_h.key_item(ep_vecs) + ep_h.key_state(states)).view(
                1, self.maxlen, ep_h.n_heads, ep_h.d_head
            ).transpose(1, 2)
            z_ep = (ep_h.val_item(ep_vecs) + ep_h.val_state(states)).view(
                1, self.maxlen, ep_h.n_heads, ep_h.val_head_dim
            ).transpose(1, 2)
        else:
            k_ep = None
            z_ep = None
        return h, k_ep, z_ep, has_hist, safe_valid

    def encode_active_suffix_cpu(
        self, seq_act: torch.Tensor, start_pos: int
    ) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Exact CPU active-suffix encoder on `seq_act` (`[1, L]` at positions `[start_pos : maxlen]`).

        Because causal attention blocks all positions `< start_pos` (`pad == True`), evaluating
        ONLY `[start_pos : maxlen]` produces bit-identical `h`, `k_ep`, and `z_ep` while skipping
        all wasted FLOPs on leading padding tokens!
        """
        t_act = seq_act.shape[1]
        pad = seq_act == 0
        raw_vecs = self.ep_table[seq_act].float()
        if pad.any():
            ep_vecs = torch.where(pad.unsqueeze(-1), torch.zeros_like(raw_vecs), raw_vecs)
        else:
            ep_vecs = raw_vecs

        pos_slice = self.pos_emb.weight[start_pos : start_pos + t_act].unsqueeze(0)
        x = ep_vecs + pos_slice.float()

        side: torch.Tensor | None = None
        dom_act = self.domains[seq_act]
        if self.use_difsr and self.media_side is not None and self.tie_emb is not None:
            side = self.media_side(dom_act) + self.tie_emb.weight[0]
        if self.use_status_score and self.status_emb is not None and self.score_proj is not None:
            action_side = self.status_emb.weight[0].view(1, 1, -1).expand(1, t_act, -1)
            side = action_side if side is None else (side + action_side)
        if side is not None:
            if pad.any():
                side = side.masked_fill(pad.unsqueeze(-1), 0.0)
            side = side.to(x.dtype)

        block = (
            self.causal_full[:, start_pos : start_pos + t_act, start_pos : start_pos + t_act] | pad.unsqueeze(1)
        ) & self.not_eye_full[:, start_pos : start_pos + t_act, start_pos : start_pos + t_act]
        for blk in self.blocks:
            x = blk(x, side, block)

        states = self.norm(x)
        if pad.any():
            states = states.masked_fill(pad.unsqueeze(-1), 0.0)
        h = states[:, -1]

        valid = ~pad
        has_hist = valid.any(1)
        safe_valid = valid.clone()
        safe_valid[:, -1] = safe_valid[:, -1] | ~has_hist
        if self.episodic_head is not None:
            ep_h = self.episodic_head
            k_ep = (ep_h.key_item(ep_vecs) + ep_h.key_state(states)).view(
                1, t_act, ep_h.n_heads, ep_h.d_head
            ).transpose(1, 2)
            z_ep = (ep_h.val_item(ep_vecs) + ep_h.val_state(states)).view(
                1, t_act, ep_h.n_heads, ep_h.val_head_dim
            ).transpose(1, 2)
        else:
            k_ep = None
            z_ep = None
        lag_slice = self.log1p_lag[:, :, start_pos : start_pos + t_act]
        return h, k_ep, z_ep, has_hist, safe_valid, dom_act, lag_slice

    def score_nov_cpu(
        self,
        h: torch.Tensor,
        k_ep: torch.Tensor | None,
        z_ep: torch.Tensor | None,
        has_hist: torch.Tensor,
        safe_valid: torch.Tensor,
        dom_act: torch.Tensor,
        lag_slice: torch.Tensor,
        dom: torch.Tensor,
        pool_vecs: torch.Tensor,
        pool_bias: torch.Tensor,
        n_mask_1d: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Fused CPU N-partition scorer operating on active-suffix episodic K/V."""
        q_nov = self.abxi(h, dom) if self.abxi is not None else h
        s_nov_base = F.linear(q_nov.float(), pool_vecs, pool_bias)  # [1, n_pool]

        n_mask = n_mask_1d.unsqueeze(0)
        n_empty = ~n_mask.any(dim=1)
        safe_n = n_mask | n_empty[:, None]

        s_gate_n = s_nov_base.masked_fill(~safe_n, -torch.inf)
        log_z_n = s_gate_n.logsumexp(dim=1)
        max_n = s_gate_n.max(dim=1).values

        if self.episodic_head is not None and k_ep is not None and z_ep is not None:
            ep_h = self.episodic_head
            k = min(self.shortlist_k, pool_vecs.shape[0])
            _, top_idx = s_gate_n.topk(k, dim=1)
            top_idx_1d = top_idx[0]
            top_valid = n_mask_1d[top_idx_1d]

            cand_vecs = pool_vecs[top_idx_1d]  # [r, width]
            r = cand_vecs.shape[0]
            prior = (
                ep_h.pair_bias[dom_act, dom[:, None]].permute(0, 2, 1)
                - F.softplus(ep_h.lag_decay[dom])[:, :, None] * lag_slice
            )
            u_c = ep_h.query_cand(cand_vecs).view(1, r, ep_h.n_heads, ep_h.d_head).permute(0, 2, 1, 3)
            dots = torch.matmul(u_c, k_ep.transpose(-2, -1)) * (1.0 / math.sqrt(ep_h.d_head))
            attn_logits = (dots + prior[:, :, None, :]).masked_fill(~safe_valid[:, None, None, :], -torch.inf)
            alpha = attn_logits.softmax(dim=-1) * has_hist[:, None, None, None]
            read = torch.matmul(alpha, z_ep).permute(0, 2, 1, 3).reshape(r, self.width)
            proj = ep_h.out_proj(read)
            ep_delta = (ep_h.w_d[dom[0]] * (cand_vecs * proj).sum(-1)) * top_valid.float()

            s_nov_masked = s_gate_n.clone()
            s_nov_masked[0].scatter_add_(0, top_idx_1d, ep_delta)
            if bool(n_empty[0]):
                s_nov_masked = s_nov_masked.masked_fill(~safe_n, -torch.inf)
        else:
            s_nov_masked = s_gate_n

        lp_n = s_nov_masked.log_softmax(dim=1)
        return lp_n, log_z_n, max_n, n_empty

    def score_nov_static(
        self,
        left_seq: torch.Tensor,
        h: torch.Tensor,
        k_ep: torch.Tensor | None,
        z_ep: torch.Tensor | None,
        has_hist: torch.Tensor,
        safe_valid: torch.Tensor,
        dom: torch.Tensor,
        pool_vecs: torch.Tensor,
        pool_bias: torch.Tensor,
        n_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Static-shape CUDA-graph safe N-partition scorer."""
        q_nov = self.abxi(h.to(self.abxi.inv_a.weight.dtype), dom) if self.abxi is not None else h
        if pool_vecs.dtype == torch.float16 and q_nov.is_cuda:
            s_nov_base = F.linear(q_nov.to(pool_vecs.dtype), pool_vecs).float() + pool_bias.float()
        else:
            s_nov_base = q_nov.float() @ pool_vecs.float().T + pool_bias.float()

        n_empty = ~n_mask.any(dim=1)
        safe_n = n_mask | n_empty[:, None]

        s_nov = s_nov_base
        if self.episodic_head is not None and k_ep is not None and z_ep is not None:
            ep_h = self.episodic_head
            masked_base = s_nov_base.masked_fill(~safe_n, -torch.inf)
            k = min(self.shortlist_k, pool_vecs.shape[0])
            _, top_idx = masked_base.topk(k, dim=1)
            top_valid = n_mask.gather(1, top_idx)

            cand_vecs = pool_vecs[top_idx]
            r = cand_vecs.shape[1]
            prior = (
                ep_h.pair_bias[self.domains[left_seq], dom[:, None]].permute(0, 2, 1)
                - F.softplus(ep_h.lag_decay[dom])[:, :, None] * self.log1p_lag
            )
            u_c = ep_h.query_cand(cand_vecs).view(1, r, ep_h.n_heads, ep_h.d_head).permute(0, 2, 1, 3)
            dots = torch.matmul(u_c.float(), k_ep.float().transpose(-2, -1)) / math.sqrt(ep_h.d_head)
            attn_logits = (dots + prior.float()[:, :, None, :]).masked_fill(~safe_valid[:, None, None, :], -torch.inf)
            alpha = attn_logits.softmax(dim=-1) * has_hist[:, None, None, None]
            read = torch.matmul(alpha, z_ep.float()).permute(0, 2, 1, 3).reshape(1, r, self.width)
            proj = ep_h.out_proj(read.to(ep_h.out_proj.weight.dtype)).float()
            ep_delta = ep_h.w_d[dom][:, None].float() * (cand_vecs.float() * proj).sum(-1)
            s_nov = s_nov_base + torch.zeros_like(s_nov_base).scatter_add(1, top_idx, ep_delta * top_valid.float())

        s_nov_masked = s_nov.masked_fill(~safe_n, -torch.inf)
        s_gate_n = s_nov_base.masked_fill(~safe_n, -torch.inf)
        lp_n = s_nov_masked.log_softmax(dim=1)
        log_z_n = s_gate_n.logsumexp(dim=1)
        max_n = s_gate_n.max(dim=1).values
        return lp_n, log_z_n, max_n, n_empty

    def score_domain_full_static(
        self,
        left_seq: torch.Tensor,
        h: torch.Tensor,
        k_ep: torch.Tensor | None,
        z_ep: torch.Tensor | None,
        has_hist: torch.Tensor,
        safe_valid: torch.Tensor,
        dom: torch.Tensor,
        pool_vecs: torch.Tensor,
        pool_bias: torch.Tensor,
        n_mask: torch.Tensor,
        kf_cols_buf: torch.Tensor,
        kf_vals_buf: torch.Tensor,
        kf_mask_buf: torch.Tensor,
        sink_col: torch.Tensor,
    ) -> torch.Tensor:
        """Compute full log P(i | C_d) inside a single static CUDA graph."""
        lp_n, log_z_n, max_n, n_empty = self.score_nov_static(
            left_seq, h, k_ep, z_ep, has_hist, safe_valid, dom, pool_vecs, pool_bias, n_mask
        )
        n_pool = pool_vecs.shape[0]
        kf_empty = ~kf_mask_buf.any().unsqueeze(0)
        safe_kf = kf_mask_buf | kf_empty

        h_det = h.float()
        v_kf = pool_vecs[kf_cols_buf].float()
        b_kf = pool_bias[kf_cols_buf].float()

        fam = self.familiar_mlp
        q_fam = fam.W_fam(h_det) + fam.e_d_fam(dom)
        dot_hv = (h_det * v_kf).sum(-1, keepdim=True)
        e_d = fam.e_d(dom).expand(kf_cols_buf.shape[0], -1)
        delta = fam.g_phi(torch.cat([kf_vals_buf.float(), e_d, dot_hv], dim=-1)).squeeze(-1)
        s_kf = ((q_fam @ v_kf.T).squeeze(0) + b_kf + delta).masked_fill(~safe_kf, -torch.inf)

        log_z_kf = s_kf.logsumexp(0, keepdim=True)
        max_kf = s_kf.max(0, keepdim=True).values
        is_dir = (kf_vals_buf[:, 0] > 0) & kf_mask_buf
        is_oth = (~(kf_vals_buf[:, 0] > 0)) & kf_mask_buf
        n_d = is_dir.sum().float().unsqueeze(0)
        n_o = is_oth.sum().float().unsqueeze(0)

        eta = self.gate(h_det, dom, log_z_kf, log_z_n, max_kf, max_n, n_d, n_o, kf_empty, n_empty)
        log_p_kf = torch.where(n_empty, self.zero_1, F.logsigmoid(eta))
        log_p_n = torch.where(kf_empty, self.zero_1, F.logsigmoid(-eta))

        lp_kf = s_kf.log_softmax(0) + log_p_kf
        lp_base = (lp_n[0] + log_p_n).masked_fill(~n_mask[0], -torch.inf)
        lp_ext = torch.cat((lp_base, self.neginf_1), dim=0)
        idx_safe = torch.where(kf_mask_buf, kf_cols_buf, sink_col)
        lp_ext.scatter_(0, idx_safe, lp_kf)
        both_empty = kf_empty & n_empty
        return lp_ext[:n_pool].masked_fill(both_empty, -torch.inf)

    def combine_sparse_kf(
        self,
        h: torch.Tensor,
        dom: torch.Tensor,
        pool_vecs: torch.Tensor,
        pool_bias: torch.Tensor,
        lp_n: torch.Tensor,
        log_z_n: torch.Tensor,
        max_n: torch.Tensor,
        n_empty: torch.Tensor,
        n_mask_1d: torch.Tensor,
        c_mask_1d: torch.Tensor,
        fc_t: torch.Tensor,
        fv_t: torch.Tensor,
    ) -> torch.Tensor:
        """Combine N-partition log-probs with sparse K_f FamiliarMLP + Gate on C_d."""
        if fc_t.numel() == 0:
            return lp_n[0].masked_fill(~n_mask_1d, -torch.inf)
        keep = c_mask_1d[fc_t]
        if not keep.any():
            return lp_n[0].masked_fill(~n_mask_1d, -torch.inf)

        fc_k = fc_t if keep.all() else fc_t[keep]
        fv_k = fv_t.float() if keep.all() else fv_t[keep].float()
        h_det = h.float()
        v_kf = pool_vecs[fc_k].float()
        b_kf = pool_bias[fc_k].float()

        fam = self.familiar_mlp
        q_fam = fam.W_fam(h_det) + fam.e_d_fam(dom)
        dot_hv = (h_det * v_kf).sum(-1, keepdim=True)
        e_d = fam.e_d(dom).expand(fc_k.shape[0], -1)
        delta = fam.g_phi(torch.cat([fv_k, e_d, dot_hv], dim=-1)).squeeze(-1)
        s_kf = (q_fam @ v_kf.T).squeeze(0) + b_kf + delta

        log_z_kf = s_kf.logsumexp(0, keepdim=True)
        max_kf = s_kf.max(0, keepdim=True).values
        is_dir = fv_k[:, 0] > 0
        n_d = is_dir.sum().float().unsqueeze(0)
        n_o = (~is_dir).sum().float().unsqueeze(0)

        eta = self.gate(h_det, dom, log_z_kf, log_z_n, max_kf, max_n, n_d, n_o, self.false_1, n_empty)
        log_p_kf = torch.where(n_empty, torch.zeros_like(eta), F.logsigmoid(eta))
        log_p_n = F.logsigmoid(-eta)

        out = (lp_n[0] + log_p_n).masked_fill(~n_mask_1d, -torch.inf)
        out[fc_k] = s_kf.log_softmax(0) + log_p_kf
        return out


# --------------------------------------------------------------------------- #
# Standalone Production Engine (`TorchAkaneEngine` / `AkaneEngine`)           #
# --------------------------------------------------------------------------- #
class TorchAkaneEngine(BaseAkaneEngine):
    """Self-contained thread-safe PyTorch AKANE-v2 recommendation engine."""

    def __init__(
        self,
        bundle: str | Path | dict,
        catalog_store: CatalogStore,
        *,
        backend: str | None = None,
        device: str | torch.device = "auto",
        max_seeds: int | None = None,
        cpu_threads: int | None = 4,
        through: int | None = None,
        dp_min_novel: int = 0,
        dp_max_direct: int | None = None,
        active_id_whitelist: set[int] | None = None,
    ) -> None:
        self.store = catalog_store
        self.backend = "torch"
        self.dp_min_novel = int(dp_min_novel)
        self.dp_max_direct = int(dp_max_direct) if dp_max_direct is not None else None
        self._gpu_lock = threading.Lock()
        self._use_cuda_graphs = False

        req_dev = str(device).strip().lower()
        if req_dev == "auto":
            env_dev = os.environ.get("AKANE_DEVICE", "").strip().lower()
            if env_dev and env_dev != "auto":
                req_dev = env_dev
            else:
                req_dev = "cuda" if torch.cuda.is_available() else "cpu"
        elif req_dev.startswith("cuda") and not torch.cuda.is_available():
            req_dev = "cpu"
        self.device = torch.device(req_dev)

        if self.device.type == "cpu" and cpu_threads is not None and cpu_threads > 0:
            try:
                torch.set_num_threads(int(cpu_threads))
            except Exception:
                pass

        self.bundle_path: Path | None = None
        self.bundle_bytes: int = 0
        if isinstance(bundle, (str, Path)):
            self.bundle_path = Path(bundle)
            self.bundle_bytes = self.bundle_path.stat().st_size
            pack = torch.load(self.bundle_path, map_location="cpu", weights_only=False)
        elif isinstance(bundle, dict):
            pack = bundle
        else:
            raise TypeError("bundle must be a file path or akane_v2_serving dict")

        if not isinstance(pack, dict) or (not pack.get("v2_serving") and "models" not in pack):
            raise ValueError("Expected an `akane_v2_serving` bundle containing `models`.")

        self.cat: Catalog = normalize_catalog_from_bundle(pack)
        self.through: int = infer_through(self.cat, through, pack.get("through"))
        self.bound: BoundGraph = self.store.bind_bundle(self.cat, self.through)

        model_specs = list(pack["models"])
        if max_seeds is not None and max_seeds > 0:
            model_specs = model_specs[: int(max_seeds)]
        if not model_specs:
            raise ValueError("Bundle contains zero model seeds.")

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
        self._pool_rows_t: dict[int, torch.Tensor] = {
            d: torch.as_tensor(p, dtype=torch.long, device=self.device)
            for d, p in self.pools.items()
        }

        self.prior: dict[int, float] = {}
        self._pop_debias_pen: dict[int, torch.Tensor] = {}
        self._unreleased_mask: dict[int, torch.Tensor] = {}
        self._junk_mask: dict[int, torch.Tensor] = {}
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
            pen_np = build_domain_pop_penalty(self.cat.frequency[p], pop_arr)
            self._pop_debias_pen[d] = torch.from_numpy(pen_np).to(device=self.device, dtype=torch.float32)
            um_np = np.fromiter((int(a) in unrel_set for a in ext_list), dtype=bool, count=len(p))
            jm_np = np.fromiter((int(a) in junk_set for a in ext_list), dtype=bool, count=len(p))
            self._has_unreleased[d] = bool(um_np.any())
            self._has_junk[d] = bool(jm_np.any())
            self._unreleased_mask[d] = torch.from_numpy(um_np).to(device=self.device, dtype=torch.bool)
            self._junk_mask[d] = torch.from_numpy(jm_np).to(device=self.device, dtype=torch.bool)

        self._valid_genres: set[str] = set()
        self._genre_masks: dict[int, dict[str, torch.Tensor]] = {d: {} for d in ALL_DOMAIN_IDS}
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
                    gm = torch.zeros(len(self.pools[d]), dtype=torch.bool, device=self.device)
                    gm[torch.as_tensor(cols, dtype=torch.long, device=self.device)] = True
                    self._genre_masks[d][genre] = gm

        self.models: list[_ServingV2Model] = []
        self._pool_vecs: list[dict[int, torch.Tensor]] = []
        self._pool_bias: list[dict[int, torch.Tensor]] = []
        dom_t_buf = torch.as_tensor(self.cat.domain, dtype=torch.long, device=self.device)
        pool_dtype = torch.float16 if self.device.type == "cuda" else torch.float32

        for ms in model_specs:
            # Keep full 145k `ep_table` in compact FP16 (~71 MB instead of ~142 MB);
            # CPU suffix encoder upcasts only the <=200 history tokens, while `_pool_vecs`
            # holds pre-sliced FP32 active pools for fast MKL `F.linear` GEMV!
            ep_t = ms["ep_table"].to(device=self.device, dtype=torch.float16).contiguous()
            bias_t = ms["item_bias"].to(device=self.device, dtype=torch.float32).contiguous()
            cal = ms.get("calibration") or {}
            gate_temp = float(cal["gate_temp"]) if cal.get("gate_temp") is not None else None
            srv_m = _ServingV2Model(
                ms["config"],
                dom_t_buf,
                ep_t,
                bias_t,
                ms["backbone_state"],
                gate_temp=gate_temp,
            ).to(self.device)
            self.models.append(srv_m)

            pv: dict[int, torch.Tensor] = {}
            pb: dict[int, torch.Tensor] = {}
            for d in ALL_DOMAIN_IDS:
                rows_t = self._pool_rows_t[d]
                pv[d] = srv_m.ep_table[rows_t].to(dtype=pool_dtype).contiguous()
                pb[d] = srv_m.item_bias[rows_t].contiguous()
            self._pool_vecs.append(pv)
            self._pool_bias.append(pb)

        # Release temporary raw pack references promptly
        del pack, model_specs
        gc.collect()

        self.maxlen: int = int(self.models[0].maxlen)
        self.n_features: int = int(self.models[0].n_features)
        self.n_seeds: int = len(self.models)
        self.model_name: str = f"AKANE-v2 ({self.n_seeds}-seed)"
        self.spec_id: str = f"akane_v2_{self.n_seeds}s"
        self.n_items: int = sum(len(p) for p in self.pools.values())
        self._dom_tensors: dict[int, torch.Tensor] = {
            d: torch.tensor([d], dtype=torch.long, device=self.device) for d in ALL_DOMAIN_IDS
        }

        if self.device.type == "cuda":
            self._init_cuda_graphs()

    def _init_cuda_graphs(self) -> None:
        """Capture static-shape CUDA graphs for encoder and full C_d per-domain scoring."""
        dev = self.device
        self._static_seq = torch.zeros((1, self.maxlen), dtype=torch.long, device=dev)
        self._static_seq[0, -1] = 1
        self._n_mask_bufs: dict[int, torch.Tensor] = {}
        self._kf_cols_bufs: dict[int, torch.Tensor] = {}
        self._kf_vals_bufs: dict[int, torch.Tensor] = {}
        self._kf_mask_bufs: dict[int, torch.Tensor] = {}
        self._sink_cols: dict[int, torch.Tensor] = {}
        self._score_graphs: dict[int, torch.cuda.CUDAGraph] = {}
        self._lp_ens_outs: dict[int, torch.Tensor] = {}

        stream = torch.cuda.Stream(device=dev)
        stream.wait_stream(torch.cuda.current_stream(device=dev))
        with torch.cuda.stream(stream), torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.float16):
            for _ in range(3):
                self._enc_outs = [m.encode_left_aligned(self._static_seq) for m in self.models]
        torch.cuda.current_stream(device=dev).wait_stream(stream)

        self._encode_graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self._encode_graph), torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.float16):
            self._enc_outs = [m.encode_left_aligned(self._static_seq) for m in self.models]

        log_n_seeds = math.log(len(self.models))
        for d in ALL_DOMAIN_IDS:
            n_pool = len(self.pools[d])
            if n_pool == 0:
                continue
            n_mask_buf = torch.ones((1, n_pool), dtype=torch.bool, device=dev)
            kf_cols_buf = torch.zeros((_MAX_STATIC_KF,), dtype=torch.long, device=dev)
            kf_vals_buf = torch.zeros((_MAX_STATIC_KF, self.n_features), dtype=torch.float32, device=dev)
            kf_mask_buf = torch.zeros((_MAX_STATIC_KF,), dtype=torch.bool, device=dev)
            sink_col = torch.full((_MAX_STATIC_KF,), n_pool, dtype=torch.long, device=dev)

            self._n_mask_bufs[d] = n_mask_buf
            self._kf_cols_bufs[d] = kf_cols_buf
            self._kf_vals_bufs[d] = kf_vals_buf
            self._kf_mask_bufs[d] = kf_mask_buf
            self._sink_cols[d] = sink_col
            dom_t = self._dom_tensors[d]

            def _run_domain(
                _dom_t=dom_t,
                _n_mask=n_mask_buf,
                _kfc=kf_cols_buf,
                _kfv=kf_vals_buf,
                _kfm=kf_mask_buf,
                _sink=sink_col,
                _d=d,
            ) -> torch.Tensor:
                lps = [
                    m.score_domain_full_static(
                        self._static_seq,
                        *self._enc_outs[mi],
                        _dom_t,
                        self._pool_vecs[mi][_d],
                        self._pool_bias[mi][_d],
                        _n_mask,
                        _kfc,
                        _kfv,
                        _kfm,
                        _sink,
                    )
                    for mi, m in enumerate(self.models)
                ]
                if len(lps) == 1:
                    return lps[0]
                ens = lps[0]
                for lp in lps[1:]:
                    ens = torch.logaddexp(ens, lp)
                return ens - log_n_seeds

            stream.wait_stream(torch.cuda.current_stream(device=dev))
            with torch.cuda.stream(stream), torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.float16):
                for _ in range(3):
                    _ = _run_domain()
            torch.cuda.current_stream(device=dev).wait_stream(stream)

            dg = torch.cuda.CUDAGraph()
            with torch.cuda.graph(dg), torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.float16):
                lp_ens = _run_domain()
            self._score_graphs[d] = dg
            self._lp_ens_outs[d] = lp_ens

        torch.cuda.synchronize(dev)
        self._use_cuda_graphs = True

    def model_info(self) -> dict:
        mem = get_process_memory_mb()
        return {
            "name": self.model_name,
            "spec_id": self.spec_id,
            "n_items": self.n_items,
            "device": str(self.device),
            "backend": self.backend,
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

    @torch.inference_mode()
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
    ) -> tuple[torch.Tensor, torch.Tensor, dict[int, tuple[float, ...]]]:
        """Return `(lp_cond, post_mask, features)` for domain `d` (used by `recommend` & Prop. 6 tests)."""
        if isinstance(pop_debias, bool):
            raise TypeError("pop_debias must be a number")
        eff_pop_debias = min(max(float(0.0 if pop_debias is None else pop_debias), 0.0), 1.0)
        b_scale = 1.0 - eff_pop_debias
        n_pool = len(self.pools[d])
        col_map = self.columns[d]
        features = self.store.describe_domain(
            aids, d, self.through, self.bound, crowd=(self.n_features == 13)
        )
        if n_pool == 0:
            empty = torch.empty((0,), dtype=torch.float32, device=self.device)
            return empty, empty.bool(), features

        sentinel = len(self.cat.ids) - 1
        encoded_seq = [self.cat.row.get(item, sentinel) for item in aids]
        known_seq = [r for r in encoded_seq if self.cat.train_id[r] > 1]
        seq_slice = (known_seq or encoded_seq[-1:])[-self.maxlen :]
        start_pos = self.maxlen - len(seq_slice)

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

        c_mask = torch.ones(n_pool, dtype=torch.bool, device=self.device)
        if seen_cols:
            c_mask[torch.as_tensor(seen_cols, dtype=torch.long, device=self.device)] = False

        if self.device.type == "cpu":
            seq_act = torch.as_tensor([seq_slice], dtype=torch.long, device=self.device)
            enc_cpu = [m.encode_active_suffix_cpu(seq_act, start_pos) for m in self.models]
        else:
            left_np = np.zeros((1, self.maxlen), dtype=np.int64)
            left_np[0, start_pos:] = seq_slice
            left_seq_dev = torch.from_numpy(left_np).to(self.device)
            use_amp = self.device.type == "cuda"
            with torch.amp.autocast("cuda", dtype=torch.float16) if use_amp else nullcontext():
                enc_gpu = [m.encode_left_aligned(left_seq_dev) for m in self.models]

        dom_t = self._dom_tensors[d]

        if strict:
            strict_mask = c_mask.clone()
            if feat_cols:
                strict_mask[torch.as_tensor(feat_cols, dtype=torch.long, device=self.device)] = False
            if exclude_unreleased and self._has_unreleased[d]:
                strict_mask &= ~self._unreleased_mask[d]
            if exclude_junk and self._has_junk[d]:
                strict_mask &= ~self._junk_mask[d]
            if use_genre_filter:
                g_union = torch.zeros(n_pool, dtype=torch.bool, device=self.device)
                for g in req_genres:
                    gm = self._genre_masks[d].get(g)
                    if gm is not None:
                        g_union |= gm
                strict_mask &= g_union
            if not strict_mask.any():
                return torch.full((n_pool,), -torch.inf, device=self.device), strict_mask, features

            pen_t = self._pop_debias_pen[d]
            if self.device.type == "cpu":
                lp_list = [
                    m.score_nov_cpu(
                        *enc_cpu[mi],
                        dom_t,
                        self._pool_vecs[mi][d],
                        self._pool_bias[mi][d]
                        if eff_pop_debias == 0.0
                        else (self._pool_bias[mi][d] * b_scale - eff_pop_debias * pen_t),
                        strict_mask,
                    )[0][0].masked_fill(~strict_mask, -torch.inf)
                    for mi, m in enumerate(self.models)
                ]
            else:
                n_mask_2d = strict_mask.unsqueeze(0)
                with torch.amp.autocast("cuda", dtype=torch.float16):
                    lp_list = [
                        m.score_nov_static(
                            left_seq_dev,
                            *enc_gpu[mi],
                            dom_t,
                            self._pool_vecs[mi][d],
                            self._pool_bias[mi][d]
                            if eff_pop_debias == 0.0
                            else (self._pool_bias[mi][d] * b_scale - eff_pop_debias * pen_t),
                            n_mask_2d,
                        )[0][0].masked_fill(~strict_mask, -torch.inf)
                        for mi, m in enumerate(self.models)
                    ]
            lp_ens = lp_list[0]
            for lp in lp_list[1:]:
                lp_ens = torch.logaddexp(lp_ens, lp)
            if len(lp_list) > 1:
                lp_ens = lp_ens - math.log(len(lp_list))
            return lp_ens, strict_mask, features

        # Conditioning (`strict=False`): score FULL C_d = pool_d \ seen first!
        n_base_mask = c_mask.clone()
        if feat_cols:
            fc_t = torch.as_tensor(feat_cols, dtype=torch.long, device=self.device)
            fv_t = torch.as_tensor(feat_vals, dtype=torch.float32, device=self.device)
            n_base_mask[fc_t] = False
        else:
            fc_t = None
            fv_t = None

        pen_t = self._pop_debias_pen[d]
        if self.device.type == "cpu":
            lp_list = []
            for mi, m in enumerate(self.models):
                b_nov = (
                    self._pool_bias[mi][d]
                    if eff_pop_debias == 0.0
                    else (self._pool_bias[mi][d] * b_scale - eff_pop_debias * pen_t)
                )
                lp_n, log_z_n, max_n, n_empty = m.score_nov_cpu(
                    *enc_cpu[mi], dom_t, self._pool_vecs[mi][d], b_nov, n_base_mask
                )
                if fc_t is None or fv_t is None:
                    lp_seed = lp_n[0].masked_fill(~n_base_mask, -torch.inf)
                else:
                    lp_seed = m.combine_sparse_kf(
                        enc_cpu[mi][0],
                        dom_t,
                        self._pool_vecs[mi][d],
                        self._pool_bias[mi][d],
                        lp_n,
                        log_z_n,
                        max_n,
                        n_empty,
                        n_base_mask,
                        c_mask,
                        fc_t,
                        fv_t,
                    )
                lp_list.append(lp_seed)
        else:
            n_mask_2d = n_base_mask.unsqueeze(0)
            with torch.amp.autocast("cuda", dtype=torch.float16):
                lp_list = []
                for mi, m in enumerate(self.models):
                    b_nov = (
                        self._pool_bias[mi][d]
                        if eff_pop_debias == 0.0
                        else (self._pool_bias[mi][d] * b_scale - eff_pop_debias * pen_t)
                    )
                    lp_n, log_z_n, max_n, n_empty = m.score_nov_static(
                        left_seq_dev, *enc_gpu[mi], dom_t, self._pool_vecs[mi][d], b_nov, n_mask_2d
                    )
                    if fc_t is None or fv_t is None:
                        lp_seed = lp_n[0].masked_fill(~n_base_mask, -torch.inf)
                    else:
                        lp_seed = m.combine_sparse_kf(
                            enc_gpu[mi][0],
                            dom_t,
                            self._pool_vecs[mi][d],
                            self._pool_bias[mi][d],
                            lp_n,
                            log_z_n,
                            max_n,
                            n_empty,
                            n_base_mask,
                            c_mask,
                            fc_t,
                            fv_t,
                        )
                    lp_list.append(lp_seed)

        lp_base = lp_list[0]
        for lp in lp_list[1:]:
            lp_base = torch.logaddexp(lp_base, lp)
        if len(lp_list) > 1:
            lp_base = lp_base - math.log(len(lp_list))

        # Apply post-conditioning admissibility A_d \subseteq C_d + exact Bayes renormalization
        post_mask = c_mask.clone()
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
                post_mask[torch.as_tensor(fran_cols, dtype=torch.long, device=self.device)] = False
                need_renorm = True

        if use_genre_filter:
            g_union = torch.zeros(n_pool, dtype=torch.bool, device=self.device)
            for g in req_genres:
                gm = self._genre_masks[d].get(g)
                if gm is not None:
                    g_union |= gm
            post_mask &= g_union
            need_renorm = True

        if not post_mask.any():
            return torch.full((n_pool,), -torch.inf, device=self.device), post_mask, features

        if need_renorm:
            lp_cond = lp_base.masked_fill(~post_mask, -torch.inf).log_softmax(dim=0)
        else:
            lp_cond = lp_base.masked_fill(~post_mask, -torch.inf)
        return lp_cond, post_mask, features

    @torch.inference_mode()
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
        b_scale = 1.0 - eff_pop_debias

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

        # Precompute K_f features and per-domain col masks outside GPU lock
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

        def _score_all() -> None:
            nonlocal available_prior
            is_cpu = self.device.type == "cpu"
            use_cg = self._use_cuda_graphs and eff_pop_debias == 0.0

            # Encode user history ONCE across all target domains!
            if is_cpu:
                seq_act = torch.as_tensor([seq_slice], dtype=torch.long, device=self.device)
                enc_cpu = [m.encode_active_suffix_cpu(seq_act, start_pos) for m in self.models]
            elif use_cg:
                left_np = np.zeros((1, self.maxlen), dtype=np.int64)
                left_np[0, start_pos:] = seq_slice
                self._static_seq.copy_(torch.from_numpy(left_np))
                self._encode_graph.replay()
            else:
                left_np = np.zeros((1, self.maxlen), dtype=np.int64)
                left_np[0, start_pos:] = seq_slice
                left_seq_dev = torch.from_numpy(left_np).to(self.device)
                with torch.amp.autocast("cuda", dtype=torch.float16):
                    enc_gpu = [m.encode_left_aligned(left_seq_dev) for m in self.models]

            for d, n_pool, seen_cols, fran_cols, feat_cols, feat_vals, feat_is_dir in prepared_jobs:
                dom_t = self._dom_tensors[d]
                c_mask = torch.ones(n_pool, dtype=torch.bool, device=self.device)
                if seen_cols:
                    c_mask[torch.as_tensor(seen_cols, dtype=torch.long, device=self.device)] = False

                g_union: torch.Tensor | None = None
                if use_genre_filter:
                    g_union = torch.zeros(n_pool, dtype=torch.bool, device=self.device)
                    d_gmasks = self._genre_masks[d]
                    for g in req_genres:
                        gm = d_gmasks.get(g)
                        if gm is not None:
                            g_union |= gm
                    if not g_union.any():
                        continue

                pen_t = self._pop_debias_pen[d]
                if strict:
                    post_mask = c_mask.clone()
                    if feat_cols:
                        post_mask[torch.as_tensor(feat_cols, dtype=torch.long, device=self.device)] = False
                    if exclude_unreleased and self._has_unreleased[d]:
                        post_mask &= ~self._unreleased_mask[d]
                    if exclude_junk and self._has_junk[d]:
                        post_mask &= ~self._junk_mask[d]
                    if g_union is not None:
                        post_mask &= g_union
                    if not post_mask.any():
                        continue
                    n_eval_mask = post_mask

                    if is_cpu:
                        lp_list = [
                            m.score_nov_cpu(
                                *enc_cpu[mi],
                                dom_t,
                                self._pool_vecs[mi][d],
                                self._pool_bias[mi][d]
                                if eff_pop_debias == 0.0
                                else (self._pool_bias[mi][d] * b_scale - eff_pop_debias * pen_t),
                                post_mask,
                            )[0][0].masked_fill(~post_mask, -torch.inf)
                            for mi, m in enumerate(self.models)
                        ]
                        lp_cond = lp_list[0]
                        for lp in lp_list[1:]:
                            lp_cond = torch.logaddexp(lp_cond, lp)
                        if len(lp_list) > 1:
                            lp_cond = lp_cond - math.log(len(lp_list))
                    elif use_cg:
                        self._n_mask_bufs[d][0].copy_(post_mask)
                        self._kf_mask_bufs[d].zero_()
                        self._score_graphs[d].replay()
                        lp_cond = self._lp_ens_outs[d]
                    else:
                        n_mask_2d = post_mask.unsqueeze(0)
                        with torch.amp.autocast("cuda", dtype=torch.float16):
                            lp_list = [
                                m.score_nov_static(
                                    left_seq_dev,
                                    *enc_gpu[mi],
                                    dom_t,
                                    self._pool_vecs[mi][d],
                                    self._pool_bias[mi][d]
                                    if eff_pop_debias == 0.0
                                    else (self._pool_bias[mi][d] * b_scale - eff_pop_debias * pen_t),
                                    n_mask_2d,
                                )[0][0].masked_fill(~post_mask, -torch.inf)
                                for mi, m in enumerate(self.models)
                            ]
                        lp_cond = lp_list[0]
                        for lp in lp_list[1:]:
                            lp_cond = torch.logaddexp(lp_cond, lp)
                        if len(lp_list) > 1:
                            lp_cond = lp_cond - math.log(len(lp_list))
                    fc_t = None
                else:
                    # Proposition 6: build post_mask first to skip empty domains cheaply,
                    # then evaluate FULL C_d = pool_d \ seen before Bayes conditioning on post_mask!
                    post_mask = c_mask.clone()
                    need_renorm = False
                    if exclude_unreleased and self._has_unreleased[d]:
                        post_mask &= ~self._unreleased_mask[d]
                        need_renorm = True
                    if exclude_junk and self._has_junk[d]:
                        post_mask &= ~self._junk_mask[d]
                        need_renorm = True
                    if fran_cols:
                        post_mask[torch.as_tensor(fran_cols, dtype=torch.long, device=self.device)] = False
                        need_renorm = True
                    if g_union is not None:
                        post_mask &= g_union
                        need_renorm = True
                    if not post_mask.any():
                        continue

                    n_base_mask = c_mask.clone()
                    if feat_cols:
                        fc_t = torch.as_tensor(feat_cols, dtype=torch.long, device=self.device)
                        fv_t = torch.as_tensor(feat_vals, dtype=torch.float32, device=self.device)
                        n_base_mask[fc_t] = False
                    else:
                        fc_t = None
                        fv_t = None

                    if is_cpu:
                        lp_list = []
                        for mi, m in enumerate(self.models):
                            b_nov = (
                                self._pool_bias[mi][d]
                                if eff_pop_debias == 0.0
                                else (self._pool_bias[mi][d] * b_scale - eff_pop_debias * pen_t)
                            )
                            lp_n, log_z_n, max_n, n_empty = m.score_nov_cpu(
                                *enc_cpu[mi], dom_t, self._pool_vecs[mi][d], b_nov, n_base_mask
                            )
                            if fc_t is None or fv_t is None:
                                lp_seed = lp_n[0].masked_fill(~n_base_mask, -torch.inf)
                            else:
                                lp_seed = m.combine_sparse_kf(
                                    enc_cpu[mi][0],
                                    dom_t,
                                    self._pool_vecs[mi][d],
                                    self._pool_bias[mi][d],
                                    lp_n,
                                    log_z_n,
                                    max_n,
                                    n_empty,
                                    n_base_mask,
                                    c_mask,
                                    fc_t,
                                    fv_t,
                                )
                            lp_list.append(lp_seed)
                        lp_base = lp_list[0]
                        for lp in lp_list[1:]:
                            lp_base = torch.logaddexp(lp_base, lp)
                        if len(lp_list) > 1:
                            lp_base = lp_base - math.log(len(lp_list))
                    elif use_cg and (fc_t is None or len(feat_cols) <= _MAX_STATIC_KF):
                        self._n_mask_bufs[d][0].copy_(n_base_mask)
                        kf_mask_buf = self._kf_mask_bufs[d]
                        if fc_t is None or fv_t is None:
                            kf_mask_buf.zero_()
                        else:
                            m_kf = len(feat_cols)
                            self._kf_cols_bufs[d][:m_kf].copy_(fc_t)
                            self._kf_vals_bufs[d][:m_kf].copy_(fv_t)
                            kf_mask_buf[:m_kf].copy_(c_mask[fc_t])
                            if m_kf < _MAX_STATIC_KF:
                                kf_mask_buf[m_kf:].zero_()
                        self._score_graphs[d].replay()
                        lp_base = self._lp_ens_outs[d]
                    else:
                        n_mask_2d = n_base_mask.unsqueeze(0)
                        with torch.amp.autocast("cuda", dtype=torch.float16):
                            lp_list = []
                            for mi, m in enumerate(self.models):
                                b_nov = (
                                    self._pool_bias[mi][d]
                                    if eff_pop_debias == 0.0
                                    else (self._pool_bias[mi][d] * b_scale - eff_pop_debias * pen_t)
                                )
                                lp_n, log_z_n, max_n, n_empty = m.score_nov_static(
                                    left_seq_dev, *enc_gpu[mi], dom_t, self._pool_vecs[mi][d], b_nov, n_mask_2d
                                )
                                if fc_t is None or fv_t is None:
                                    lp_seed = lp_n[0].masked_fill(~n_base_mask, -torch.inf)
                                else:
                                    lp_seed = m.combine_sparse_kf(
                                        enc_gpu[mi][0],
                                        dom_t,
                                        self._pool_vecs[mi][d],
                                        self._pool_bias[mi][d],
                                        lp_n,
                                        log_z_n,
                                        max_n,
                                        n_empty,
                                        n_base_mask,
                                        c_mask,
                                        fc_t,
                                        fv_t,
                                    )
                                lp_list.append(lp_seed)
                        lp_base = lp_list[0]
                        for lp in lp_list[1:]:
                            lp_base = torch.logaddexp(lp_base, lp)
                        if len(lp_list) > 1:
                            lp_base = lp_base - math.log(len(lp_list))

                    # Exact Proposition 6 renormalization over post_mask
                    if need_renorm or multi_domain:
                        lp_cond = lp_base.masked_fill(~post_mask, -torch.inf).log_softmax(dim=0)
                    else:
                        lp_cond = lp_base.masked_fill(~post_mask, -torch.inf)
                    n_eval_mask = n_base_mask & post_mask

                if multi_domain:
                    if strict:
                        lp_cond = lp_cond.log_softmax(dim=0)
                    lp_cond = lp_cond + math.log(self.prior[d])
                    available_prior += self.prior[d]

                ext_arr = self._pool_ext[d]
                if not use_dp:
                    k_take = min(top_k, n_pool)
                    vals_t, cols_t = torch.topk(lp_cond, k_take)
                    cols_np = cols_t.cpu().numpy()
                    vals_np = vals_t.float().cpu().numpy()
                    fin = np.isfinite(vals_np)
                    if not fin.all():
                        cols_np = cols_np[fin]
                        vals_np = vals_np[fin]
                    if len(cols_np) > 0:
                        ranked_ids.append(ext_arr[cols_np])
                        ranked_scores.append(vals_np)
                else:
                    n_avail = int(post_mask.sum().item())
                    if n_avail <= 2048:
                        cols_t = torch.nonzero(post_mask, as_tuple=False).squeeze(-1)
                        vals_t = lp_cond[cols_t]
                        cols_np = cols_t.cpu().numpy()
                        vals_np = vals_t.float().cpu().numpy()
                    else:
                        k_part = min(max(top_k, 20), n_avail)
                        keep_parts: list[torch.Tensor] = []
                        _, all_top = torch.topk(lp_cond, min(top_k, n_avail))
                        keep_parts.append(all_top)
                        if n_eval_mask.any():
                            kn = min(k_part, int(n_eval_mask.sum().item()))
                            _, n_top = torch.topk(lp_cond.masked_fill(~n_eval_mask, -torch.inf), kn)
                            keep_parts.append(n_top)
                        if feat_cols:
                            d_cols = [c for c, is_d in zip(feat_cols, feat_is_dir) if is_d]
                            o_cols = [c for c, is_d in zip(feat_cols, feat_is_dir) if not is_d]
                            for sub_cols in (d_cols, o_cols):
                                if sub_cols:
                                    sub_t = torch.as_tensor(sub_cols, dtype=torch.long, device=self.device)
                                    sub_t = sub_t[post_mask[sub_t]]
                                    if sub_t.numel():
                                        ks = min(k_part, int(sub_t.numel()))
                                        _, loc = torch.topk(lp_cond[sub_t], ks)
                                        keep_parts.append(sub_t[loc])
                        cols_t = torch.unique(torch.cat(keep_parts))
                        cols_np = cols_t.cpu().numpy()
                        vals_np = lp_cond[cols_t].float().cpu().numpy()
                    if len(cols_np) > 0:
                        ranked_ids.append(ext_arr[cols_np])
                        ranked_scores.append(vals_np)

        if self.device.type == "cuda":
            with self._gpu_lock:
                _score_all()
        else:
            _score_all()

        if not ranked_ids:
            return response

        ids = np.concatenate(ranked_ids)
        values = np.concatenate(ranked_scores)
        if multi_domain and available_prior > 0.0:
            values = values - math.log(available_prior)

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


AkaneEngine = TorchAkaneEngine
