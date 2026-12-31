"""Self-contained Hugging Face causal LM architecture for Unamuno (CERVANTES-APEX).

Designed for CervantesLabs parametro-golfo Minigolfo (<= 3.00e17 FLOPs, 2.000B tokens):
- Backbone: 16L x d=256, GQA 4/2 (attn_dim=256, head_dim=64, split Q/K/V/O), RoPE,
  QK-RMSNorm with learned gain, full-d head gate, learned per-head XSA alpha,
  ValueResidual v0, intra-doc <eos>-reset Canon-A/C (k=8), per-channel U-Net skips,
  and 16-layer ReadoutSkip.
- Fine-grained MoE (16/16 layers): gated shared expert (h_sh=512, 2*sigmoid gate) +
  E=64 routed experts (h_exp=256, top-3) with contiguous 3D weights [E, d, h] / [E, h, d],
  shared per-layer 7-knot C1 Spline-KAN7 (evaluated in FP32 for FP16 safety), sigmoid
  normalized top-k weights, and dual load balancing (bias gamma + Switch aux loss).
  Dispatches via F.grouped_mm on CUDA SM80+ (BF16) and via single-sync sorted-token
  sliced torch.mm on Turing SM75 and CPU.
- Two-stage Iberian/Basque morphological memory (0 matmul lookup FLOPs):
  * Stage 1 (L0 lex_v6 + PLE r=64 across L1..L-1): 10 coprime prime buckets (< 262,144;
    8x96 + 2x128, cat=1024), strict UTF-8 ByteLevel canonicalization, boundary-preserving
    prefix/suffix tables, vectorized causal <eos>-reset cummax cross-word anchor tracking,
    and canon 5-gram / intra-word root-suffix chain.
  * Stage 2 (Post-Engram pre-head): 8 coprime prime buckets (< 131,072 x 32, cat=256),
    context dot-product gate, and intra-doc <eos>-reset k=4 depthwise Conv1d.
- Retrieval & 12-branch FP32 output head:
  * 2-depth ROSA (L0 raw up to 8-gram + L_mid canonical+raw up to 6-gram injecting h_{j+1}).
  * Untied lm_head with affine log-sigmoid calibration.
  * 4-head multi-layer pointer (4x32=128, strict <eos>-masked): 2 final copy heads,
    1 cross-layer copy head (Q_L x K_{L/2}), and 1 dedicated causal neural induction head
    (j < t, scattering onto cont_toks[j] = ids[j+1] within the same document).
  * 7 smoothed suffix branches: 1g..4g with learned Kneser-Ney absolute discounts D_1..D_4,
    continuation diversity U_k/C_k and empirical entropy H_k, plus 5-6g+1skip, 7-8g long
    subword chain, and UTF-8 ByteLevel canonical 1..4g.
  * CopyAbstain corroboration signal from generator log-prob at ROSA prediction fed with
    suffix statistics (18 stats -> 12 branches) into suf_v6_gate.

Author: Ricardo Heredia Alessandrello
License: Apache-2.0
"""
from __future__ import annotations

import json
import math
import unicodedata
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import PretrainedConfig, PreTrainedModel
from transformers.modeling_outputs import CausalLMOutputWithPast


# ---------------------------------------------------------------------------
# Pure helpers: GPT-2 ByteLevel UTF-8 vocab tables & primes
# ---------------------------------------------------------------------------

def _gpt2_unicode_to_bytes() -> dict[str, int]:
    bs = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("\xa1"), ord("\xac") + 1))
        + list(range(ord("\xae"), ord("\xff") + 1))
    )
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {chr(c): b for b, c in zip(bs, cs)}


def build_unamuno_vocab_tables(
    tokenizer_json_path: str | Path,
) -> dict[str, torch.Tensor]:
    """Build deterministic vocab tables from a GPT-2 ByteLevel tokenizer.json.

    Uses strict UTF-8 decoding so accented Iberian case pairs (e.g. 'ción' / 'CIÓN')
    collapse to the same canonical ID, while preserving the leading-space word boundary
    in suffix/prefix tables so word-internal suffixes ('eko') stay distinct from
    space-prefixed word starts (' eko').

    Returns dict of tensors sized [vocab_size]:
      - canon_table: long
      - suf_bound_table: long
      - pref_bound_table: long
      - is_word_start: bool (uint8/bool)
      - tok_bytes: float32 (UTF-8 byte length; 0.0 for special tokens <= 1)
    """
    raw = json.loads(Path(tokenizer_json_path).read_text(encoding="utf-8"))
    vocab: dict[str, int] = raw["model"]["vocab"]
    vocab_size = max(vocab.values()) + 1
    u2b = _gpt2_unicode_to_bytes()

    canon_map: dict[str, int] = {}
    suf_map: dict[str, int] = {}
    pref_map: dict[str, int] = {}
    nxt_c, nxt_s, nxt_p = 2, 2, 2

    canon_tbl = [0] * vocab_size
    suf_tbl = [0] * vocab_size
    pref_tbl = [0] * vocab_size
    ws_tbl = [False] * vocab_size
    blen_tbl = [0.0] * vocab_size

    for tok_s, tid in sorted(vocab.items(), key=lambda kv: kv[1]):
        if tid <= 1:
            canon_tbl[tid] = tid
            suf_tbl[tid] = tid
            pref_tbl[tid] = tid
            ws_tbl[tid] = False
            blen_tbl[tid] = 0.0
            continue

        try:
            raw_b = bytes(u2b[ch] for ch in tok_s)
            blen_tbl[tid] = float(len(raw_b))
            decoded = raw_b.decode("utf-8", errors="strict")
            starts_word = decoded.startswith((" ", "\t", "\n", "\r"))
            norm = unicodedata.normalize("NFKC", decoded).casefold()
            stripped = norm.lstrip(" \t\n\r").strip()
            c_key = stripped if stripped else norm
            # Boundary-preserving tag: 'B:' for word-start vs 'I:' for intra-word continuation
            btag = "B:" if starts_word else "I:"
            sf_core = c_key[-3:] if len(c_key) >= 3 else c_key
            pf_core = c_key[:3] if len(c_key) >= 3 else c_key
            sf_key = btag + sf_core
            pf_key = btag + pf_core
            ws_tbl[tid] = starts_word
        except (KeyError, UnicodeDecodeError):
            # Incomplete UTF-8 byte fragment: keep unique identity to prevent false collisions
            blen_tbl[tid] = float(len(tok_s))
            c_key = f"__frag_{tid}"
            sf_key = c_key
            pf_key = c_key
            ws_tbl[tid] = tok_s.startswith("\u0120")

        if c_key not in canon_map:
            canon_map[c_key] = nxt_c
            nxt_c += 1
        if sf_key not in suf_map:
            suf_map[sf_key] = nxt_s
            nxt_s += 1
        if pf_key not in pref_map:
            pref_map[pf_key] = nxt_p
            nxt_p += 1

        canon_tbl[tid] = canon_map[c_key]
        suf_tbl[tid] = suf_map[sf_key]
        pref_tbl[tid] = pref_map[pf_key]

    return {
        "canon_table": torch.tensor(canon_tbl, dtype=torch.long),
        "suf_bound_table": torch.tensor(suf_tbl, dtype=torch.long),
        "pref_bound_table": torch.tensor(pref_tbl, dtype=torch.long),
        "is_word_start": torch.tensor(ws_tbl, dtype=torch.bool),
        "tok_bytes": torch.tensor(blen_tbl, dtype=torch.float32),
    }


def _top_primes_below(limit: int, k: int) -> list[int]:
    primes: list[int] = []
    n = max(3, int(limit) - 1)
    if n % 2 == 0:
        n -= 1
    while len(primes) < k and n >= 3:
        is_p = True
        d = 3
        while d * d <= n:
            if n % d == 0:
                is_p = False
                break
            d += 2
        if is_p:
            primes.append(n)
        n -= 2
    while len(primes) < k:
        primes.append(max(2, limit))
    return primes


def _build_log_dist_buckets(max_len: int, num_buckets: int) -> torch.Tensor:
    pos = torch.arange(max_len, dtype=torch.long)
    dist = (pos[:, None] - pos[None, :]).clamp_min(0)
    exact = min(8, num_buckets)
    if num_buckets <= exact:
        return dist.clamp(max=num_buckets - 1)
    log_buckets = num_buckets - exact
    max_d = max(exact + 1, max_len - 1)
    ratio = torch.log(dist.clamp_min(exact).float() / float(exact)) / math.log(
        float(max_d) / float(exact)
    )
    bucket_far = exact + (ratio * (log_buckets - 1)).long()
    return torch.where(dist < exact, dist, bucket_far.clamp(max=num_buckets - 1))


def rms_norm(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    out = F.rms_norm(x.float(), (x.size(-1),), eps=eps)
    return out.to(x.dtype)


def rotate(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    a, b = rms_norm(x, eps=eps).chunk(2, -1)
    return torch.cat((a * cos - b * sin, b * cos + a * sin), -1)


def doc_ids_from_eos(ids: torch.Tensor, eos_id: int) -> torch.Tensor:
    return ids.eq(eos_id).to(torch.int64).cumsum(dim=-1)


def causal_doc_dwconv(x: torch.Tensor, weight: torch.Tensor, doc_id: torch.Tensor) -> torch.Tensor:
    """Causal depthwise short-conv with strict <eos> document boundary reset."""
    t = x.size(1)
    k = weight.size(0)
    w = weight.to(x.dtype)
    out = x * w[0]
    for off in range(1, min(k, t)):
        shifted = F.pad(x[:, :-off, :], (0, 0, off, 0))
        same_doc = F.pad(doc_id[:, off:] == doc_id[:, :-off], (off, 0), value=False)
        out = out + (shifted * same_doc.unsqueeze(-1).to(x.dtype)) * w[off]
    return out


def apply_spline_kan7(x: torch.Tensor, coeff: torch.Tensor) -> torch.Tensor:
    """7-knot C1 quadratic spline per channel, always evaluated in FP32 for FP16 safety.

    Knots at 0, +-0.75, +-1.75, +-3.0. Exact ReLU^2 at init (coeff[1]=1, rest=0).
    """
    z = x.float()
    a, b, c, d1, d2, d3, e1, e2, e3 = coeff.float().unbind(dim=0)
    zp = z.relu()
    zn = (-z).relu()
    out = a * z + b * zp.square() - c * zn.square()
    out = (
        out
        + d1 * (z - 0.75).relu().square()
        + d2 * (z - 1.75).relu().square()
        + d3 * (z - 3.0).relu().square()
        - e1 * (-z - 0.75).relu().square()
        - e2 * (-z - 1.75).relu().square()
        - e3 * (-z - 3.0).relu().square()
    )
    return out.to(x.dtype)


def _init_spline7_param(h: int) -> nn.Parameter:
    init = torch.zeros((9, h), dtype=torch.float32)
    init[1] = 1.0
    return nn.Parameter(init)


def _shift_diag(m: torch.Tensor) -> torch.Tensor:
    t = m.size(1)
    out = torch.zeros_like(m)
    if t > 1:
        out[:, 1:, 1:] = m[:, :-1, :-1]
    return out


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

class UnamunoConfig(PretrainedConfig):
    model_type = "unamuno"

    def __init__(
        self,
        vocab_size: int = 16384,
        hidden_size: int = 256,
        num_hidden_layers: int = 16,
        attn_dim: int = 256,
        head_dim: int = 64,
        num_kv_heads: int = 2,
        # MoE (contiguous 3D, all layers)
        moe_experts: int = 64,
        moe_expert_dim: int = 256,
        moe_shared_dim: int = 512,
        moe_topk: int = 3,
        moe_aux_weight: float = 0.005,
        # Attention / residual
        canon_kernel_size: int = 8,
        xsa_init: float = 1.0,
        value_residual: bool = True,
        unet_skips: bool = True,
        readout_skip: bool = True,
        rms_norm_eps: float = 1e-6,
        rope_theta: float = 10000.0,
        # Two-stage morphological memory
        lex_v6_tables: int = 10,
        lex_v6_buckets: int = 262144,
        lex_v6_base_dim: int = 96,
        lex_v6_anchor_dim: int = 128,
        lex_ple_rank: int = 64,
        use_lex_v6_anchors: bool = True,
        use_post_engram: bool = True,
        post_engram_tables: int = 8,
        post_engram_buckets: int = 131072,
        post_engram_dim: int = 32,
        post_engram_conv_kernel: int = 4,
        # ROSA
        rosa_layer0: bool = True,
        rosa_max_order: int = 8,
        rosa_mid_canon: bool = True,
        rosa_mid_max_order: int = 6,
        # Output head & pointers
        pointer_dim: int = 128,
        pointer_heads: int = 4,
        pointer_scale: float = 1.65,
        pointer_null_key: bool = True,
        pointer_dist_buckets: int = 32,
        pointer_freq_bias: bool = True,
        use_12branch_head: bool = True,
        use_induction_head: bool = True,
        use_copy_abstain: bool = True,
        suffix_recency_decay: float = 0.5,
        z_loss_weight: float = 1e-4,
        logit_calib: bool = True,
        # Loss
        use_byte_norm_loss: bool = True,
        eos_target_weight: float = 0.10,
        # Standard HF fields
        max_position_embeddings: int = 1000,
        bos_token_id: int = 0,
        eos_token_id: int = 1,
        use_cache: bool = False,
        tie_word_embeddings: bool = False,
        gradient_checkpointing: bool = False,
        **kwargs: Any,
    ) -> None:
        super().__init__(
            vocab_size=vocab_size,
            bos_token_id=bos_token_id,
            eos_token_id=eos_token_id,
            use_cache=use_cache,
            tie_word_embeddings=tie_word_embeddings,
            **kwargs,
        )
        self.hidden_size = int(hidden_size)
        self.num_hidden_layers = int(num_hidden_layers)
        self.attn_dim = int(attn_dim) if int(attn_dim) > 0 else int(hidden_size)
        self.head_dim = int(head_dim)
        assert self.attn_dim % self.head_dim == 0, "attn_dim must be divisible by head_dim"
        self.num_heads = self.attn_dim // self.head_dim
        self.num_attention_heads = self.num_heads
        self.num_kv_heads = int(num_kv_heads)
        self.num_key_value_heads = self.num_kv_heads
        assert self.num_heads % self.num_kv_heads == 0, "num_heads must be divisible by num_kv_heads"

        self.moe_experts = int(moe_experts)
        self.moe_expert_dim = int(moe_expert_dim)
        self.moe_shared_dim = int(moe_shared_dim)
        self.moe_topk = int(moe_topk)
        self.moe_aux_weight = float(moe_aux_weight)

        self.canon_kernel_size = int(canon_kernel_size)
        self.xsa_init = float(xsa_init)
        self.value_residual = bool(value_residual)
        self.unet_skips = bool(unet_skips)
        self.readout_skip = bool(readout_skip)
        self.rms_norm_eps = float(rms_norm_eps)
        self.rope_theta = float(rope_theta)

        self.lex_v6_tables = int(lex_v6_tables)
        self.lex_v6_buckets = int(lex_v6_buckets)
        self.lex_v6_base_dim = int(lex_v6_base_dim)
        self.lex_v6_anchor_dim = int(lex_v6_anchor_dim)
        self.lex_ple_rank = int(lex_ple_rank)
        self.use_lex_v6_anchors = bool(use_lex_v6_anchors)
        self.use_post_engram = bool(use_post_engram)
        self.post_engram_tables = int(post_engram_tables)
        self.post_engram_buckets = int(post_engram_buckets)
        self.post_engram_dim = int(post_engram_dim)
        self.post_engram_conv_kernel = int(post_engram_conv_kernel)

        self.rosa_layer0 = bool(rosa_layer0)
        self.rosa_max_order = int(rosa_max_order)
        self.rosa_mid_canon = bool(rosa_mid_canon)
        self.rosa_mid_max_order = int(rosa_mid_max_order)

        self.pointer_dim = int(pointer_dim)
        self.pointer_heads = int(pointer_heads)
        assert self.pointer_dim % self.pointer_heads == 0, "pointer_dim must be divisible by pointer_heads"
        self.pointer_scale = float(pointer_scale)
        self.pointer_null_key = bool(pointer_null_key)
        self.pointer_dist_buckets = int(pointer_dist_buckets)
        self.pointer_freq_bias = bool(pointer_freq_bias)
        self.use_12branch_head = bool(use_12branch_head)
        self.use_induction_head = bool(use_induction_head)
        self.use_copy_abstain = bool(use_copy_abstain)
        self.suffix_recency_decay = float(suffix_recency_decay)
        self.z_loss_weight = float(z_loss_weight)
        self.logit_calib = bool(logit_calib)

        self.use_byte_norm_loss = bool(use_byte_norm_loss)
        self.eos_target_weight = float(eos_target_weight)
        self.max_position_embeddings = int(max_position_embeddings)
        self.gradient_checkpointing = bool(gradient_checkpointing)


def make_unamuno_config(arm: str = "unamuno", **overrides: Any) -> UnamunoConfig:
    """Factory for ablation ladder arms A0, A1, A2, A3, and full unamuno."""
    key = arm.lower()
    if key == "a0":
        # Width anchor: 14L d=320 (machado-like) with contiguous 3D MoE + <eos> pointer fix
        cfg_kwargs = dict(
            hidden_size=320,
            num_hidden_layers=14,
            attn_dim=256,
            head_dim=64,
            num_kv_heads=2,
            moe_experts=48,
            moe_expert_dim=256,
            moe_shared_dim=448,
            moe_topk=3,
            canon_kernel_size=4,
            lex_v6_tables=8,
            lex_ple_rank=32,
            use_lex_v6_anchors=False,
            use_post_engram=False,
            rosa_max_order=6,
            rosa_mid_max_order=4,
            use_12branch_head=False,
            use_induction_head=False,
            use_copy_abstain=False,
            use_byte_norm_loss=False,
            eos_target_weight=1.0,
        )
    elif key == "a1":
        # Native 16L d=256 (TQ2_0-native) with MoE-64 top-3, shared=512
        cfg_kwargs = dict(
            hidden_size=256,
            num_hidden_layers=16,
            attn_dim=256,
            head_dim=64,
            num_kv_heads=2,
            moe_experts=64,
            moe_expert_dim=256,
            moe_shared_dim=512,
            moe_topk=3,
            canon_kernel_size=4,
            lex_v6_tables=8,
            lex_ple_rank=32,
            use_lex_v6_anchors=False,
            use_post_engram=False,
            rosa_max_order=6,
            rosa_mid_max_order=4,
            use_12branch_head=False,
            use_induction_head=False,
            use_copy_abstain=False,
            use_byte_norm_loss=False,
            eos_target_weight=1.0,
        )
    elif key == "a2":
        # A1 + two-stage Basque/Iberian morph memory (lex_v6 anchors + PLE r=64 + Canon k=8 + Post-Engram)
        cfg_kwargs = dict(
            hidden_size=256,
            num_hidden_layers=16,
            attn_dim=256,
            head_dim=64,
            num_kv_heads=2,
            moe_experts=64,
            moe_expert_dim=256,
            moe_shared_dim=512,
            moe_topk=3,
            canon_kernel_size=8,
            lex_v6_tables=10,
            lex_ple_rank=64,
            use_lex_v6_anchors=True,
            use_post_engram=True,
            rosa_max_order=8,
            rosa_mid_max_order=6,
            use_12branch_head=False,
            use_induction_head=False,
            use_copy_abstain=False,
            use_byte_norm_loss=False,
            eos_target_weight=1.0,
        )
    elif key in ("a3", "unamuno"):
        # Full Unamuno (CERVANTES-APEX)
        cfg_kwargs = dict()
    else:
        raise ValueError(f"Unknown ablation arm: {arm!r}. Expected one of A0, A1, A2, A3, unamuno.")
    cfg_kwargs.update(overrides)
    return UnamunoConfig(**cfg_kwargs)


# ---------------------------------------------------------------------------
# Modules
# ---------------------------------------------------------------------------

class CausalCanonConv(nn.Module):
    """Causal depthwise short-conv (identity-init) with strict <eos> reset."""

    def __init__(self, d: int, k: int = 8) -> None:
        super().__init__()
        self.k = int(k)
        w = torch.zeros(self.k, d, dtype=torch.float32)
        w[0] = 1.0
        self.weight = nn.Parameter(w)

    def forward(self, x: torch.Tensor, doc_id: torch.Tensor) -> torch.Tensor:
        return causal_doc_dwconv(x, self.weight, doc_id)


class SharedSplineFFN(nn.Module):
    """Gated shared expert FFN with 7-knot C1 Spline-KAN7."""

    def __init__(self, d: int, h: int) -> None:
        super().__init__()
        self.up = nn.Linear(d, h, bias=False)
        self.down = nn.Linear(h, d, bias=False)
        self.spline_coeff = _init_spline7_param(h)
        self.gate = nn.Linear(d, 1, bias=False)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        h = apply_spline_kan7(self.up(z), self.spline_coeff)
        out = self.down(h)
        g = 2.0 * torch.sigmoid(self.gate(z).float()).to(out.dtype)
        return out * g


class ContiguousMoEUnamuno(nn.Module):
    """Fine-grained MoE with contiguous 3D expert tensors [E, d, h] / [E, h, d].

    Dual hardware dispatch:
    - CUDA SM80+ (BF16 / BF16 autocast) with torch.nn.functional.grouped_mm.
    - Turing SM75 (FP16 + GradScaler) and CPU: single-sync sorted-token sliced torch.mm.
    """

    def __init__(
        self,
        d: int,
        num_experts: int,
        top_k: int,
        expert_dim: int,
        shared_dim: int,
    ) -> None:
        super().__init__()
        self.d = int(d)
        self.num_experts = int(num_experts)
        self.top_k = int(top_k)
        self.expert_dim = int(expert_dim)
        self.shared_dim = int(shared_dim)

        self.shared_ffn = SharedSplineFFN(self.d, self.shared_dim) if self.shared_dim > 0 else None
        self.router = nn.Linear(self.d, self.num_experts, bias=False)
        self.register_buffer("router_bias", torch.zeros(self.num_experts, dtype=torch.float32))
        self.register_buffer(
            "last_load",
            torch.full((self.num_experts,), 1.0 / max(1, self.num_experts), dtype=torch.float32),
        )
        # Contiguous 3D weights for zero-copy grouped_mm & sliced torch.mm
        self.w_up = nn.Parameter(torch.empty(self.num_experts, self.d, self.expert_dim))
        self.w_down = nn.Parameter(torch.empty(self.num_experts, self.expert_dim, self.d))
        self.moe_spline_coeff = _init_spline7_param(self.expert_dim)
        # Optional override used by equivalence tests: None | "grouped_mm" | "sliced_mm" | "naive"
        self._dispatch_override: str | None = None

    def _can_use_grouped_mm(self, x_flat: torch.Tensor) -> bool:
        if not (x_flat.is_cuda and hasattr(F, "grouped_mm")):
            return False
        cap = torch.cuda.get_device_capability(x_flat.device)
        if cap[0] < 8:
            return False
        if torch.is_autocast_enabled("cuda"):
            return torch.get_autocast_dtype("cuda") == torch.bfloat16
        return x_flat.dtype == torch.bfloat16

    def _dispatch_grouped_mm(
        self,
        x_flat: torch.Tensor,
        flat_exp: torch.Tensor,
        flat_w: torch.Tensor,
        counts: torch.Tensor,
    ) -> torch.Tensor:
        n_tok = x_flat.size(0)
        tok_ids = (
            torch.arange(n_tok, device=x_flat.device)
            .unsqueeze(1)
            .expand(n_tok, self.top_k)
            .reshape(-1)
        )
        order = torch.argsort(flat_exp, stable=False)
        sorted_tok = tok_ids.index_select(0, order)
        sorted_w = flat_w.index_select(0, order).unsqueeze(-1)
        offs = counts.cumsum(0, dtype=torch.int32)
        w_dtype = (
            torch.get_autocast_dtype("cuda")
            if torch.is_autocast_enabled("cuda")
            else x_flat.dtype
        )
        inp = x_flat.index_select(0, sorted_tok).to(w_dtype)
        h = F.grouped_mm(inp, self.w_up.to(w_dtype), offs=offs, out_dtype=w_dtype)
        h = apply_spline_kan7(h, self.moe_spline_coeff).to(w_dtype)
        y = F.grouped_mm(h, self.w_down.to(w_dtype), offs=offs, out_dtype=w_dtype)
        y = (y.float() * sorted_w.float()).to(x_flat.dtype)
        out = x_flat.new_zeros((n_tok, self.d))
        out.index_add_(0, sorted_tok, y)
        return out

    def _dispatch_sliced_mm(
        self,
        x_flat: torch.Tensor,
        flat_exp: torch.Tensor,
        flat_w: torch.Tensor,
        counts: torch.Tensor,
    ) -> torch.Tensor:
        """Zero-extra-sync sorted-token sliced torch.mm (single bincount().tolist())."""
        n_tok = x_flat.size(0)
        tok_ids = (
            torch.arange(n_tok, device=x_flat.device)
            .unsqueeze(1)
            .expand(n_tok, self.top_k)
            .reshape(-1)
        )
        order = torch.argsort(flat_exp, stable=False)
        sorted_tok = tok_ids.index_select(0, order)
        sorted_w = flat_w.index_select(0, order).unsqueeze(-1)
        sorted_x = x_flat.index_select(0, sorted_tok)

        # Single device->host transfer for all experts
        counts_list = counts.tolist()
        mm_dtype = (
            torch.get_autocast_dtype("cuda")
            if (x_flat.is_cuda and torch.is_autocast_enabled("cuda"))
            else x_flat.dtype
        )
        sx = sorted_x.to(mm_dtype)
        # unbind: one stacked grad in backward instead of a full-size zero tensor per indexed expert
        w_up = self.w_up.to(mm_dtype).unbind(0)
        w_dn = self.w_down.to(mm_dtype).unbind(0)

        h_chunks: list[torch.Tensor] = []
        active: list[tuple[int, int]] = []
        # split (not per-expert slicing): backward is one cat instead of a full-size zero tensor per slice
        for e_id, (cnt, x_e) in enumerate(zip(counts_list, sx.split(counts_list, dim=0))):
            if cnt == 0:
                continue
            h_chunks.append(torch.mm(x_e, w_up[e_id]))
            active.append((e_id, cnt))

        if not h_chunks:
            return x_flat.new_zeros((n_tok, self.d))
        # Spline coefficients are shared by all experts: one elementwise pass instead of one per expert
        h_all = apply_spline_kan7(torch.cat(h_chunks, dim=0), self.moe_spline_coeff).to(mm_dtype)
        h_split = h_all.split([cnt for _, cnt in active], dim=0)
        chunks_out = [torch.mm(h_e, w_dn[e_id]) for (e_id, _), h_e in zip(active, h_split)]
        sorted_y = torch.cat(chunks_out, dim=0)
        sorted_y = (sorted_y.float() * sorted_w.float()).to(x_flat.dtype)
        out = x_flat.new_zeros((n_tok, self.d))
        out.index_add_(0, sorted_tok, sorted_y)
        return out

    def _dispatch_naive_ref(
        self,
        x_flat: torch.Tensor,
        top_idx: torch.Tensor,
        top_w: torch.Tensor,
    ) -> torch.Tensor:
        """Reference per-expert loop used for mathematical equivalence tests."""
        n_tok = x_flat.size(0)
        out = x_flat.new_zeros((n_tok, self.d))
        for e_id in range(self.num_experts):
            mask = top_idx == e_id
            if not mask.any():
                continue
            tok_pos, k_pos = mask.nonzero(as_tuple=True)
            inp_e = x_flat[tok_pos]
            h_e = apply_spline_kan7(inp_e @ self.w_up[e_id].to(inp_e.dtype), self.moe_spline_coeff)
            y_e = h_e @ self.w_down[e_id].to(h_e.dtype)
            y_e = (y_e.float() * top_w[tok_pos, k_pos].float().unsqueeze(-1)).to(x_flat.dtype)
            out.index_add_(0, tok_pos, y_e)
        return out

    def forward(self, z: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        b, t, d = z.shape
        out_shared = self.shared_ffn(z) if self.shared_ffn is not None else torch.zeros_like(z)

        x_flat = z.reshape(-1, d)
        n_tok = x_flat.size(0)
        raw_scores = self.router(x_flat).float()
        sel_scores = raw_scores + self.router_bias.float()

        k = min(self.top_k, self.num_experts)
        _, top_idx = torch.topk(sel_scores, k=k, dim=-1)
        raw_top = torch.gather(raw_scores, dim=-1, index=top_idx)
        # Sigmoid-normalized top-k gating
        raw_sig = torch.sigmoid(raw_top)
        top_w = raw_sig / raw_sig.sum(dim=-1, keepdim=True).clamp_min(1e-6)

        flat_exp = top_idx.reshape(-1)
        flat_w = top_w.reshape(-1)
        counts = torch.bincount(flat_exp, minlength=self.num_experts)
        load_frac = counts.float() / max(1, flat_exp.numel())
        if self.training:
            with torch.no_grad():
                self.last_load.copy_(load_frac)

        aux_bal = (F.softmax(raw_scores, dim=-1).mean(dim=0) * (self.num_experts * load_frac)).sum()

        mode = self._dispatch_override
        if mode == "naive":
            routed_flat = self._dispatch_naive_ref(x_flat, top_idx, top_w)
        elif mode == "grouped_mm":
            routed_flat = self._dispatch_grouped_mm(x_flat, flat_exp, flat_w, counts)
        elif mode == "sliced_mm":
            routed_flat = self._dispatch_sliced_mm(x_flat, flat_exp, flat_w, counts)
        elif self._can_use_grouped_mm(x_flat):
            routed_flat = self._dispatch_grouped_mm(x_flat, flat_exp, flat_w, counts)
        else:
            routed_flat = self._dispatch_sliced_mm(x_flat, flat_exp, flat_w, counts)

        return out_shared + routed_flat.view(b, t, d), aux_bal

    @torch.no_grad()
    def update_router_bias(self, gamma: float) -> None:
        if gamma <= 0.0:
            return
        target = 1.0 / max(1, self.num_experts)
        delta = torch.sign(target - self.last_load)
        self.router_bias.add_(delta, alpha=gamma).clamp_(-4.0, 4.0)


# Avoid torch.compile graph breaks around dynamic Python list slicing
if hasattr(torch, "compiler") and hasattr(torch.compiler, "disable"):
    ContiguousMoEUnamuno._dispatch_sliced_mm = torch.compiler.disable(
        ContiguousMoEUnamuno._dispatch_sliced_mm
    )


class PostEngramModule(nn.Module):
    """Stage-2 Post-Backbone Pre-Head Engram: 8 coprime tables (<131,072 x 32, cat=256).

    Context dot-product gate: sigmoid(norm(h) . norm(W_k e) / sqrt(d) + b) * (W_v e),
    followed by intra-doc <eos>-reset k=4 depthwise Conv1d residual.
    """

    def __init__(self, c: UnamunoConfig) -> None:
        super().__init__()
        self.d = c.hidden_size
        self.eos_id = c.eos_token_id
        self.n_tables = c.post_engram_tables
        self.edim = c.post_engram_dim
        self.mods = _top_primes_below(c.post_engram_buckets, self.n_tables)
        self.embs = nn.ModuleList(nn.Embedding(m, self.edim) for m in self.mods)
        cat_dim = self.n_tables * self.edim
        self.w_k = nn.Linear(cat_dim, self.d, bias=False)
        self.w_v = nn.Linear(cat_dim, self.d, bias=False)
        self.gate_bias = nn.Parameter(torch.tensor(-1.5, dtype=torch.float32))
        self.conv_k = c.post_engram_conv_kernel
        self.dw_weight = (
            nn.Parameter(torch.zeros(self.conv_k, self.d, dtype=torch.float32))
            if self.conv_k > 1
            else None
        )

    def forward(
        self,
        h: torch.Tensor,
        ids: torch.Tensor,
        canon_ids: torch.Tensor,
        suf_bound_id: torch.Tensor,
        prev_word_root: torch.Tensor,
        prev_word_end_suf: torch.Tensor,
        cur_word_root: torch.Tensor,
        doc_id: torch.Tensor,
        use_anchors: bool,
    ) -> torch.Tensor:
        eos = self.eos_id
        t = ids.size(1)
        not_eos = ids.ne(eos)

        r0 = ids.to(torch.int64)
        c0 = canon_ids.to(torch.int64)

        if t > 1:
            same1 = F.pad(doc_id[:, 1:] == doc_id[:, :-1], (1, 0), value=False)
            prev_ne1 = F.pad(not_eos[:, :-1], (1, 0), value=False)
            v1 = not_eos & same1 & prev_ne1
            r1 = F.pad(r0[:, :-1], (1, 0), value=eos).masked_fill(~v1, eos)
            c1 = F.pad(c0[:, :-1], (1, 0), value=eos).masked_fill(~v1, eos)
        else:
            v1 = torch.zeros_like(not_eos)
            r1 = torch.full_like(r0, eos)
            c1 = torch.full_like(c0, eos)

        if t > 2:
            same2 = F.pad(doc_id[:, 2:] == doc_id[:, :-2], (2, 0), value=False)
            prev_ne2 = F.pad(not_eos[:, :-2], (2, 0), value=False)
            v2 = v1 & same2 & prev_ne2
            r2 = F.pad(r0[:, :-2], (2, 0), value=eos).masked_fill(~v2, eos)
            c2 = F.pad(c0[:, :-2], (2, 0), value=eos).masked_fill(~v2, eos)
        else:
            v2 = torch.zeros_like(not_eos)
            r2 = torch.full_like(r0, eos)
            c2 = torch.full_like(c0, eos)

        if t > 3:
            same3 = F.pad(doc_id[:, 3:] == doc_id[:, :-3], (3, 0), value=False)
            prev_ne3 = F.pad(not_eos[:, :-3], (3, 0), value=False)
            v3 = v2 & same3 & prev_ne3
            c3 = F.pad(c0[:, :-3], (3, 0), value=eos).masked_fill(~v3, eos)
        else:
            v3 = torch.zeros_like(not_eos)
            c3 = torch.full_like(c0, eos)

        m1 = v1.unsqueeze(-1).to(h.dtype)
        m2 = v2.unsqueeze(-1).to(h.dtype)
        m3 = v3.unsqueeze(-1).to(h.dtype)

        # Deterministic strictly-causal hashes (all masked by doc boundary)
        h_specs: list[tuple[torch.Tensor, torch.Tensor]] = [
            (((c1 * 1_000_003) ^ (c0 * 92_821 + 17)) % self.mods[0], m1),
            (((c2 * 1_000_033) ^ (c1 * 19_349_663) ^ (c0 * 83_492_791)) % self.mods[1 % self.n_tables], m2),
            (((c3 * 49_979_687) ^ (c2 * 15_485_863) ^ (c1 * 1_299_709) ^ (c0 * 92_821 + 53)) % self.mods[2 % self.n_tables], m3),
            (((c2 * 73_856_093) ^ (c0 * 19_349_663 + 997)) % self.mods[3 % self.n_tables], m2),
            (((r1 * 2_654_435_761) ^ (r0 * 1_000_003 + 131)) % self.mods[4 % self.n_tables], m1),
            (((r2 * 73_856_093) ^ (r1 * 19_349_663) ^ (r0 * 83_492_791 + 97)) % self.mods[5 % self.n_tables], m2),
        ]
        if use_anchors:
            sb = suf_bound_id.to(torch.int64)
            pwr = prev_word_root.to(torch.int64)
            pws = prev_word_end_suf.to(torch.int64)
            cwr = cur_word_root.to(torch.int64)
            h_specs.append((((c1 * 65_599) ^ (sb * 31_337 + 19)) % self.mods[6 % self.n_tables], m1))
            h_specs.append((((pwr * 83_492_791) ^ (pws * 1_299_709) ^ (cwr * 92_821 + 7919)) % self.mods[7 % self.n_tables], m1))
        else:
            h_specs.append((((c1 * 2_654_435_761) ^ (c0 * 64_513 + 31337)) % self.mods[6 % self.n_tables], m1))
            h_specs.append((((c2 * 32_452_843) ^ (c1 * 49_979_687) ^ (c0 * 15_485_863)) % self.mods[7 % self.n_tables], m2))

        feats = [
            self.embs[k](idx_k).to(h.dtype) * mask_k
            for k, (idx_k, mask_k) in enumerate(h_specs[: self.n_tables])
        ]
        e_cat = rms_norm(torch.cat(feats, dim=-1))
        k_t = self.w_k(e_cat)
        v_t = self.w_v(e_cat)

        dot = (rms_norm(h).float() * rms_norm(k_t).float()).sum(dim=-1, keepdim=True) / math.sqrt(self.d)
        alpha = torch.sigmoid(dot + self.gate_bias.float()).to(h.dtype)
        gv = alpha * v_t
        if self.dw_weight is not None:
            gv = gv + F.silu(causal_doc_dwconv(gv, self.dw_weight, doc_id))
        return h + gv * m1


class UnamunoBlock(nn.Module):
    def __init__(self, c: UnamunoConfig, layer_idx: int) -> None:
        super().__init__()
        d = c.hidden_size
        self.d = d
        self.attn_dim = c.attn_dim
        self.head_dim = c.head_dim
        self.heads = c.num_heads
        self.kv_heads = c.num_kv_heads
        self.kv_dim = self.kv_heads * self.head_dim
        self.eps = c.rms_norm_eps
        self.use_vres = c.value_residual and (layer_idx > 0)

        self.mix = nn.Parameter(torch.zeros(d))
        self.canon_a = CausalCanonConv(d, c.canon_kernel_size) if c.canon_kernel_size > 1 else None
        self.canon_c = CausalCanonConv(d, c.canon_kernel_size) if c.canon_kernel_size > 1 else None

        # Split Q/K/V/O projections (all in_features = d or attn_dim, % 256 == 0 in default spec)
        self.q_proj = nn.Linear(d, self.attn_dim, bias=False)
        self.k_proj = nn.Linear(d, self.kv_dim, bias=False)
        self.v_proj = nn.Linear(d, self.kv_dim, bias=False)
        self.o_proj = nn.Linear(self.attn_dim, d, bias=False)

        self.gain = nn.Parameter(torch.full((self.heads, 1, 1), 1.5, dtype=torch.float32))
        # Full-d head gate (replaces z[..., :4] slice!)
        self.gate_proj = nn.Linear(d, self.heads, bias=False)
        # Learned per-head XSA coefficient
        self.alpha_xsa = nn.Parameter(torch.full((self.heads, 1, 1), c.xsa_init, dtype=torch.float32))
        self.v_lambda = (
            nn.Parameter(torch.full((1, self.kv_heads, 1, 1), 0.15, dtype=torch.float32))
            if self.use_vres
            else None
        )

        self.moe = ContiguousMoEUnamuno(
            d=d,
            num_experts=c.moe_experts,
            top_k=c.moe_topk,
            expert_dim=c.moe_expert_dim,
            shared_dim=c.moe_shared_dim,
        )

    def _attention(
        self,
        z: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        v0: torch.Tensor | None,
        attn_mask: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        b, t, _ = z.shape
        q = self.q_proj(z).view(b, t, self.heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(z).view(b, t, self.kv_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(z).view(b, t, self.kv_heads, self.head_dim).transpose(1, 2)

        v0_out = v if v0 is None else v0
        if v0 is not None and self.v_lambda is not None:
            lam = self.v_lambda.to(v.dtype)
            v = (1.0 - lam) * v + lam * v0

        q = rotate(q, cos, sin, self.eps) * self.gain.to(q.dtype)
        k = rotate(k, cos, sin, self.eps)

        if self.kv_heads != self.heads:
            rep = self.heads // self.kv_heads
            k_full = k.repeat_interleave(rep, dim=1)
            v_full = v.repeat_interleave(rep, dim=1)
        else:
            k_full, v_full = k, v

        if attn_mask is not None:
            a = F.scaled_dot_product_attention(q, k_full, v_full, attn_mask=attn_mask, is_causal=False)
        else:
            a = F.scaled_dot_product_attention(q, k_full, v_full, is_causal=True)

        # Learned per-head XSA
        u = F.normalize(v_full.float(), dim=-1, eps=1e-6).to(a.dtype)
        proj_u = (a * u).sum(dim=-1, keepdim=True) * u
        a = a - self.alpha_xsa.to(a.dtype) * proj_u

        # Full-d head gate: [B, T, H] -> [B, T, H, 1]
        g = 2.0 * torch.sigmoid(self.gate_proj(z).float()).to(a.dtype)
        a = a.transpose(1, 2) * g.unsqueeze(-1)
        return self.o_proj(a.reshape(b, t, self.attn_dim)), v0_out

    def forward(
        self,
        x: torch.Tensor,
        start: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        v0: torch.Tensor | None,
        attn_mask: torch.Tensor | None,
        doc_id: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        x = x + self.mix.to(x.dtype) * start
        z = rms_norm(x, self.eps)
        if self.canon_a is not None:
            z = self.canon_a(z, doc_id)
        a_out, v0_out = self._attention(z, cos, sin, v0, attn_mask)
        x = x + a_out

        zn = rms_norm(x, self.eps)
        if self.canon_c is not None:
            zn = self.canon_c(zn, doc_id)
        m_out, aux_bal = self.moe(zn)
        return x + m_out, v0_out, aux_bal


# ---------------------------------------------------------------------------
# Full Model
# ---------------------------------------------------------------------------

class UnamunoForCausalLM(PreTrainedModel):
    config_class = UnamunoConfig
    _supports_sdpa = True
    supports_gradient_checkpointing = True

    def __init__(self, config: UnamunoConfig) -> None:
        super().__init__(config)
        c = config
        d = c.hidden_size
        self.d = d
        self.eps = c.rms_norm_eps

        self.tokens = nn.Embedding(c.vocab_size, d)
        self.lag = nn.Parameter(torch.zeros(d))
        self.lag2 = nn.Parameter(torch.zeros(d))

        # Persistent tokenizer lookup buffers (< 0.02% of N_tot, standalone for verificar.py)
        self.register_buffer("canon_table", torch.arange(c.vocab_size, dtype=torch.long), persistent=True)
        self.register_buffer("suf_bound_table", torch.arange(c.vocab_size, dtype=torch.long), persistent=True)
        self.register_buffer("pref_bound_table", torch.arange(c.vocab_size, dtype=torch.long), persistent=True)
        self.register_buffer("is_word_start", torch.zeros(c.vocab_size, dtype=torch.bool), persistent=True)
        tok_bytes_init = torch.ones(c.vocab_size, dtype=torch.float32)
        if c.vocab_size > 0:
            tok_bytes_init[0] = 0.0
        if c.vocab_size > 1:
            tok_bytes_init[1] = 0.0
        self.register_buffer("tok_bytes", tok_bytes_init, persistent=True)

        # Stage-1 lexical memory: lex_v6 (8x96 + 2x128 = 1024 for 10 tables; 8x96 = 768 for 8 tables)
        self.lex_v6_mods = _top_primes_below(c.lex_v6_buckets, c.lex_v6_tables)
        self.lex_v6_dims = [
            c.lex_v6_base_dim if i < 8 else c.lex_v6_anchor_dim
            for i in range(c.lex_v6_tables)
        ]
        self.lex_cat_dim = sum(self.lex_v6_dims)
        self.lex_v6_embs = nn.ModuleList(
            nn.Embedding(m, dim_k) for m, dim_k in zip(self.lex_v6_mods, self.lex_v6_dims)
        )
        self.lex_v6_proj = nn.Linear(self.lex_cat_dim, d, bias=False)
        self.lex_v6_gates = nn.Linear(d, c.lex_v6_tables, bias=False)

        if c.lex_ple_rank > 0:
            self.lex_ple_down = nn.Linear(self.lex_cat_dim, c.lex_ple_rank, bias=False)
            self.lex_ple_gates = nn.ModuleList(
                nn.Linear(d, c.lex_ple_rank, bias=False)
                for _ in range(max(0, c.num_hidden_layers - 1))
            )
            self.lex_ple_ups = nn.ModuleList(
                nn.Linear(c.lex_ple_rank, d, bias=False)
                for _ in range(max(0, c.num_hidden_layers - 1))
            )
        else:
            self.lex_ple_down = None
            self.lex_ple_gates = None
            self.lex_ple_ups = None

        # 2-depth ROSA
        if c.rosa_layer0:
            self.rosa_scale = nn.Parameter(torch.zeros(d))
            self.rosa_gate = nn.Linear(d, 1, bias=False)
        else:
            self.rosa_scale = None
            self.rosa_gate = None

        if c.rosa_mid_canon:
            self.rosa_mid_scale = nn.Parameter(torch.zeros(d))
            self.rosa_mid_gate = nn.Linear(d, 1, bias=False)
        else:
            self.rosa_mid_scale = None
            self.rosa_mid_gate = None

        self.layers = nn.ModuleList(UnamunoBlock(c, i) for i in range(c.num_hidden_layers))
        self.half_l = c.num_hidden_layers // 2
        self.unet_scales = (
            nn.Parameter(torch.zeros(self.half_l, d))
            if (c.unet_skips and self.half_l > 0)
            else None
        )
        self.readout_weights = (
            nn.Parameter(torch.zeros(c.num_hidden_layers)) if c.readout_skip else None
        )

        # Stage-2 Post-Engram pre-head
        self.post_engram = PostEngramModule(c) if c.use_post_engram else None

        # Untied LM head + calibration
        self.head = nn.Linear(d, c.vocab_size, bias=False)
        if c.logit_calib:
            self.calib_a = nn.Parameter(torch.zeros(()))
            self.calib_b = nn.Parameter(torch.zeros(()))
        else:
            self.calib_a = None
            self.calib_b = None

        # 4-head multi-layer pointer (2 final copy + 1 cross-layer copy + 1 induction)
        self.ptr_heads = c.pointer_heads
        self.ptr_head_dim = c.pointer_dim // c.pointer_heads
        self.pointer = nn.Linear(d, 3 * c.pointer_dim, bias=False)
        # Cross-layer K_{L/2} projection for head 2 (k_before_mid, k_curr_mid)
        self.pointer_mid = nn.Linear(d, 2 * self.ptr_head_dim, bias=False)
        self.ptr_log_temp = nn.Parameter(torch.zeros(self.ptr_heads, dtype=torch.float32))
        self.ptr_dist_bias = (
            nn.Parameter(torch.zeros(self.ptr_heads, c.pointer_dist_buckets, dtype=torch.float32))
            if c.pointer_dist_buckets > 0
            else None
        )
        self.ptr_freq_scale = (
            nn.Parameter(torch.zeros(self.ptr_heads, dtype=torch.float32))
            if c.pointer_freq_bias
            else None
        )
        self.ptr_lex_bias_h = nn.Parameter(torch.zeros(self.ptr_heads, 3, dtype=torch.float32))

        # Output branches:
        # 12-branch: [gen, ptr0, ptr1, ptr2, ind3, 1g, 2g, 3g, 4g, 5-6g+skip, 7-8g, canon_1..4g]
        # 10-branch (ablation A0/A1/A2): [gen, ptr0..3, 1g, 2g, 3g, 4g, 5-6g+skip]
        self.n_suf_branches = 7 if c.use_12branch_head else 5
        self.n_branches = 1 + self.ptr_heads + self.n_suf_branches
        self.n_stats = 18 if c.use_12branch_head else 14

        self.out_gate = nn.Linear(d, self.n_branches, bias=False)
        self.suf_v6_gate = nn.Linear(self.n_stats, self.n_branches, bias=False)
        self.suf_discount_raw = nn.Parameter(torch.full((4,), -1.0, dtype=torch.float32))
        self.suf56_log_w = nn.Parameter(torch.tensor([2.0, 4.0, 0.0], dtype=torch.float32))
        self.suf78_log_w = (
            nn.Parameter(torch.tensor([2.0, 4.0], dtype=torch.float32))
            if c.use_12branch_head
            else None
        )
        self.suf_canon_log_w = (
            nn.Parameter(torch.tensor([0.0, 1.5, 3.0, 4.5], dtype=torch.float32))
            if c.use_12branch_head
            else None
        )
        if c.suffix_recency_decay > 0.0:
            init_dec = math.log(math.expm1(c.suffix_recency_decay))
            self.suf_recency = nn.Parameter(torch.full((self.n_suf_branches,), init_dec, dtype=torch.float32))
        else:
            self.suf_recency = None

        init_b = [0.0] + [-2.0] * self.ptr_heads + [-3.2, -2.6, -2.2, -1.8, -1.6]
        if c.use_12branch_head:
            init_b += [-1.8, -2.6]
        self._init_router_bias_list = init_b

        # Lazy runtime buffer cache (safe with meta device & dynamic seq_len)
        self._buf_device: torch.device | None = None
        self._buf_len: int = 0
        self._cos: torch.Tensor | None = None
        self._sin: torch.Tensor | None = None
        self._tri: torch.Tensor | None = None
        self._dist_mat: torch.Tensor | None = None
        self._dist_buckets: torch.Tensor | None = None
        self._router_bias_init: torch.Tensor | None = None

        self.gradient_checkpointing = bool(c.gradient_checkpointing)
        self.post_init()
        self._apply_custom_init()

    def _ensure_buffers(self, seq_len: int, device: torch.device) -> None:
        if self._cos is not None and self._buf_device == device and seq_len <= self._buf_len:
            return
        max_len = max(seq_len, self.config.max_position_embeddings)
        pos = torch.arange(max_len, device=device, dtype=torch.float32)
        half = self.config.head_dim // 2
        phase = pos[:, None] * (
            self.config.rope_theta ** (-torch.arange(half, device=device, dtype=torch.float32) / half)
        )
        self._cos = phase.cos()[None, None]
        self._sin = phase.sin()[None, None]
        self._tri = torch.ones(max_len, max_len, device=device, dtype=torch.bool).tril()
        self._dist_mat = (pos[:, None] - pos[None, :]).clamp_min(0.0)
        if self.config.pointer_dist_buckets > 0:
            self._dist_buckets = _build_log_dist_buckets(
                max_len, self.config.pointer_dist_buckets
            ).to(device)
        else:
            self._dist_buckets = None
        self._router_bias_init = torch.tensor(
            self._init_router_bias_list, device=device, dtype=torch.float32
        )
        self._buf_device = device
        self._buf_len = max_len

    def _apply_custom_init(self) -> None:
        c = self.config
        res_std = 0.02 / math.sqrt(2.0 * max(1, c.num_hidden_layers))
        for m in self.modules():
            if isinstance(m, (nn.Linear, nn.Embedding)):
                nn.init.normal_(m.weight, 0.0, 0.02)
            elif isinstance(m, ContiguousMoEUnamuno):
                nn.init.normal_(m.w_up, 0.0, 0.02)
                nn.init.normal_(m.w_down, 0.0, res_std)
                nn.init.normal_(m.router.weight, 0.0, 0.01)

        nn.init.normal_(self.head.weight, 0.0, 0.007)
        nn.init.zeros_(self.out_gate.weight)
        nn.init.zeros_(self.suf_v6_gate.weight)
        nn.init.zeros_(self.ptr_lex_bias_h)
        nn.init.zeros_(self.lag)
        nn.init.zeros_(self.lag2)

        for tbl in self.lex_v6_embs:
            nn.init.normal_(tbl.weight, 0.0, 0.01)
        nn.init.zeros_(self.lex_v6_gates.weight)
        if self.lex_ple_gates is not None and self.lex_ple_ups is not None:
            for gm, um in zip(self.lex_ple_gates, self.lex_ple_ups):
                nn.init.zeros_(gm.weight)
                nn.init.normal_(um.weight, 0.0, res_std)

        if self.post_engram is not None:
            for tbl in self.post_engram.embs:
                nn.init.normal_(tbl.weight, 0.0, 0.01)
            nn.init.normal_(self.post_engram.w_v.weight, 0.0, res_std)

        if self.rosa_scale is not None and self.rosa_gate is not None:
            nn.init.zeros_(self.rosa_scale)
            nn.init.zeros_(self.rosa_gate.weight)
        if self.rosa_mid_scale is not None and self.rosa_mid_gate is not None:
            nn.init.zeros_(self.rosa_mid_scale)
            nn.init.zeros_(self.rosa_mid_gate.weight)

        for layer in self.layers:
            nn.init.normal_(layer.o_proj.weight, 0.0, res_std)
            nn.init.zeros_(layer.gate_proj.weight)
            if layer.moe.shared_ffn is not None:
                nn.init.normal_(layer.moe.shared_ffn.down.weight, 0.0, res_std)
                nn.init.zeros_(layer.moe.shared_ffn.gate.weight)

    @torch.no_grad()
    def set_vocab_tables(self, tables: dict[str, torch.Tensor]) -> None:
        self.canon_table.copy_(tables["canon_table"].to(self.canon_table.device, dtype=torch.long))
        self.suf_bound_table.copy_(tables["suf_bound_table"].to(self.suf_bound_table.device, dtype=torch.long))
        self.pref_bound_table.copy_(tables["pref_bound_table"].to(self.pref_bound_table.device, dtype=torch.long))
        self.is_word_start.copy_(tables["is_word_start"].to(self.is_word_start.device, dtype=torch.bool))
        if "tok_bytes" in tables:
            self.tok_bytes.copy_(tables["tok_bytes"].to(self.tok_bytes.device, dtype=torch.float32))

    def load_vocab_tables_from_tokenizer(self, tokenizer_json_path: str | Path) -> None:
        self.set_vocab_tables(build_unamuno_vocab_tables(tokenizer_json_path))

    def get_input_embeddings(self) -> nn.Embedding:
        return self.tokens

    def set_input_embeddings(self, value: nn.Embedding) -> None:
        self.tokens = value

    def get_output_embeddings(self) -> nn.Linear:
        return self.head

    def _set_gradient_checkpointing(self, enable: bool = True, gradient_checkpointing_func=None) -> None:
        self.gradient_checkpointing = enable

    @torch.no_grad()
    def update_router_biases(self, gamma: float = 0.005) -> None:
        for layer in self.layers:
            layer.moe.update_router_bias(gamma)

    # ------------------------------------------------------------------
    # Vectorized causal <eos>-reset cross-word anchor tracker (O(B*T))
    # ------------------------------------------------------------------
    def _track_word_anchors(
        self,
        ids: torch.Tensor,
        canon_ids: torch.Tensor,
        suf_bound_id: torch.Tensor,
        doc_id: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Track (cur_word_root, prev_word_root, prev_word_end_suf, is_cont) causally.

        Uses cummax over token positions with strict <eos> document boundary resets.
        Zero Python loops, O(B*T), strictly causal (depends only on 0..t).
        """
        eos = self.config.eos_token_id
        b, t = ids.shape
        not_eos = ids.ne(eos)
        ws = self.is_word_start[ids]
        pos = torch.arange(t, device=ids.device, dtype=torch.long).unsqueeze(0).expand(b, t)
        if t > 1:
            prev_was_eos = F.pad(ids[:, :-1].eq(eos), (1, 0), value=True)
        else:
            prev_was_eos = torch.ones_like(not_eos)

        is_new_word = not_eos & (ws | prev_was_eos | (pos == 0))
        is_cont = not_eos & ~is_new_word

        # Word start position for every token in the sequence
        word_start_pos = torch.where(is_new_word, pos, torch.zeros_like(pos)).cummax(dim=-1).values
        eos_fill = torch.full_like(ids, eos)
        cur_word_root = torch.where(not_eos, canon_ids.gather(-1, word_start_pos), eos_fill)

        # Previous word ends strictly at word_start_pos - 1 (must be same doc & non-eos)
        prev_end_pos = (word_start_pos - 1).clamp_min(0)
        has_prev_word = (
            not_eos
            & (word_start_pos > 0)
            & (doc_id.gather(-1, prev_end_pos) == doc_id)
            & not_eos.gather(-1, prev_end_pos)
        )
        prev_word_end_suf = torch.where(has_prev_word, suf_bound_id.gather(-1, prev_end_pos), eos_fill)
        prev_word_root_pos = word_start_pos.gather(-1, prev_end_pos)
        prev_word_root = torch.where(has_prev_word, canon_ids.gather(-1, prev_word_root_pos), eos_fill)
        return cur_word_root, prev_word_root, prev_word_end_suf, is_cont.to(torch.long)

    # ------------------------------------------------------------------
    # Causal suffix masks & 2-depth ROSA
    # ------------------------------------------------------------------
    def _causal_suffix_masks(self, ids: torch.Tensor, allowed_ptr: torch.Tensor):
        t = ids.size(1)
        assert self._tri is not None
        strict_prev = allowed_ptr & self._tri[:t, :t].tril(diagonal=-1)
        m1 = (ids[:, :, None] == ids[:, None, :]) & strict_prev
        same_prev_doc = strict_prev & _shift_diag(allowed_ptr)
        m2 = m1 & _shift_diag(m1) & same_prev_doc
        m3 = m2 & _shift_diag(m2) & same_prev_doc
        m4 = m3 & _shift_diag(m3) & same_prev_doc
        m5 = m4 & _shift_diag(m4) & same_prev_doc
        m6 = m5 & _shift_diag(m5) & same_prev_doc
        m7 = m6 & _shift_diag(m6) & same_prev_doc
        m8 = m7 & _shift_diag(m7) & same_prev_doc
        same_prev2_doc = same_prev_doc & _shift_diag(same_prev_doc)
        m_skip = m1 & _shift_diag(_shift_diag(m1)) & same_prev2_doc
        cont_toks = F.pad(ids[:, 1:], (0, 1), value=0)
        return (m1, m2, m3, m4, m5, m6, m7, m8, m_skip), same_prev_doc, cont_toks

    def _rosa_layer0_inject(
        self,
        ids: torch.Tensor,
        x_emb: torch.Tensor,
        ms: tuple[torch.Tensor, ...],
        cont_toks: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """L0 causal ROSA reader up to 8-gram. Returns (x_out, pred_tok, has_rosa)."""
        _, m2, m3, m4, m5, m6, m7, m8, _ = ms
        t = ids.size(1)
        pos_idx = torch.arange(1, t + 1, device=ids.device, dtype=torch.long)[None, None, :]
        stride = t + 2
        order_cap = self.config.rosa_max_order
        prio = m2.long() * pos_idx
        prio = prio + m3.long() * (stride + pos_idx)
        if order_cap >= 4:
            prio = prio + m4.long() * (2 * stride + pos_idx)
        if order_cap >= 5:
            prio = prio + m5.long() * (3 * stride + pos_idx)
        if order_cap >= 6:
            prio = prio + m6.long() * (4 * stride + pos_idx)
        if order_cap >= 7:
            prio = prio + m7.long() * (5 * stride + pos_idx)
        if order_cap >= 8:
            prio = prio + m8.long() * (6 * stride + pos_idx)

        best_val, best_j = prio.max(dim=-1)
        has_rosa = best_val > 0
        pred_tok = cont_toks.gather(-1, best_j)
        if self.rosa_scale is not None and self.rosa_gate is not None:
            rosa_emb = rms_norm(self.tokens(pred_tok).to(x_emb.dtype), self.eps)
            gate = torch.sigmoid(self.rosa_gate(x_emb).float() - 1.5).to(x_emb.dtype)
            x_out = x_emb + (self.rosa_scale.to(x_emb.dtype) * gate * has_rosa.unsqueeze(-1).to(x_emb.dtype)) * rosa_emb
        else:
            x_out = x_emb
        return x_out, pred_tok, has_rosa

    def _rosa_mid_canon_inject(
        self,
        h: torch.Tensor,
        cid: torch.Tensor,
        allowed_ptr: torch.Tensor,
        same_prev_doc: torch.Tensor,
        ms: tuple[torch.Tensor, ...],
    ) -> torch.Tensor:
        """2nd-depth causal canonical+raw ROSA up to 6-gram at layer L//2 injecting h_{j+1}."""
        assert self.rosa_mid_scale is not None and self.rosa_mid_gate is not None
        assert self._tri is not None
        _, _, m3, m4, m5, m6, _, _, _ = ms
        t = cid.size(1)
        with torch.no_grad():
            strict_prev = allowed_ptr & self._tri[:t, :t].tril(diagonal=-1)
            cm1 = (cid[:, :, None] == cid[:, None, :]) & strict_prev
            cm2 = cm1 & _shift_diag(cm1) & same_prev_doc
            cm3 = cm2 & _shift_diag(cm2) & same_prev_doc
            cm4 = cm3 & _shift_diag(cm3) & same_prev_doc
            cm5 = cm4 & _shift_diag(cm4) & same_prev_doc
            cm6 = cm5 & _shift_diag(cm5) & same_prev_doc

            pos_idx = torch.arange(1, t + 1, device=cid.device, dtype=torch.long)[None, None, :]
            stride = t + 2
            cap = self.config.rosa_mid_max_order
            prio = cm2.long() * pos_idx
            prio = prio + cm3.long() * (stride + pos_idx) + m3.long() * (2 * stride + pos_idx)
            if cap >= 4:
                prio = prio + cm4.long() * (3 * stride + pos_idx) + m4.long() * (4 * stride + pos_idx)
            if cap >= 5:
                prio = prio + cm5.long() * (5 * stride + pos_idx) + m5.long() * (6 * stride + pos_idx)
            if cap >= 6:
                prio = prio + cm6.long() * (7 * stride + pos_idx) + m6.long() * (8 * stride + pos_idx)
            best_val, best_j = prio.max(dim=-1)
            has_mid = (best_val > 0).unsqueeze(-1).to(h.dtype)

        h_cont = F.pad(h[:, 1:, :], (0, 0, 0, 1))
        idx_exp = best_j.unsqueeze(-1).expand(-1, -1, h.size(-1))
        gathered = rms_norm(h_cont.gather(1, idx_exp), self.eps)
        gate = torch.sigmoid(self.rosa_mid_gate(rms_norm(h, self.eps)).float() - 2.0).to(h.dtype)
        return h + (self.rosa_mid_scale.to(h.dtype) * gate * has_mid) * gathered

    # ------------------------------------------------------------------
    # Suffix branches (learned Kneser-Ney discounts + diversity/entropy + 7-8g + canon 1..4g)
    # ------------------------------------------------------------------
    def _compute_suffix_branches(
        self,
        cid: torch.Tensor,
        allowed_ptr: torch.Tensor,
        same_prev_doc: torch.Tensor,
        ms: tuple[torch.Tensor, ...],
        cont_not_eos: torch.Tensor,
        copy_abstain_logp: torch.Tensor,
        has_rosa: torch.Tensor,
    ) -> tuple[list[torch.Tensor], list[torch.Tensor], torch.Tensor]:
        c = self.config
        m1, m2, m3, m4, m5, m6, m7, m8, m_skip = ms
        t = cid.size(1)
        assert self._tri is not None

        # Ensure continuation token cont_toks[j] = ids[j+1] is strictly non-eos
        c_ok = cont_not_eos[:, None, :]
        m1 = m1 & c_ok
        m2 = m2 & c_ok
        m3 = m3 & c_ok
        m4 = m4 & c_ok
        m5 = m5 & c_ok
        m6 = m6 & c_ok
        m7 = m7 & c_ok
        m8 = m8 & c_ok
        m_skip = m_skip & c_ok

        discounts = torch.sigmoid(self.suf_discount_raw.float())
        div_list: list[torch.Tensor] = []
        ent_list: list[torch.Tensor] = []
        raw_masks: list[torch.Tensor] = []

        for idx_k, (mk, mk1) in enumerate(((m1, m2), (m2, m3), (m3, m4), (m4, m5))):
            with torch.no_grad():
                ordinal = 1 + mk1.sum(dim=-1)
                first_j = F.pad(ordinal[:, 1:] == 1, (0, 1), value=False)
                ord_j = F.pad(ordinal[:, 1:], (0, 1), value=1).float()
                cnt_k = mk.float().sum(dim=-1)
                uniq_k = (mk & first_j[:, None, :]).float().sum(dim=-1)
                div_k = uniq_k / cnt_k.clamp_min(1.0)
                om1 = (ord_j - 1.0).clamp_min(1.0)
                inc_j = ord_j * torch.log(ord_j.clamp_min(1.0)) - (ord_j - 1.0) * torch.log(om1)
                sum_clogc = (mk.float() * inc_j[:, None, :]).sum(dim=-1)
                h_k = (torch.log(cnt_k.clamp_min(1.0)) - sum_clogc / cnt_k.clamp_min(1.0)).clamp_min(0.0)
                div_list.append(div_k)
                ent_list.append(h_k)
            raw_masks.append(mk.float() * (1.0 - discounts[idx_k] * first_j[:, None, :].float()))

        ow56 = F.softplus(self.suf56_log_w.float())
        if c.use_12branch_head:
            raw_masks.append(
                ow56[0] * (m5 & ~m6).float()
                + ow56[1] * (m6 & ~m7).float()
                + ow56[2] * (m_skip & ~m3).float()
            )
            ow78 = F.softplus(self.suf78_log_w.float())
            raw_masks.append(ow78[0] * (m7 & ~m8).float() + ow78[1] * m8.float())

            # Canonical UTF-8 ByteLevel 1..4g branch (non-redundant vs exact raw matches)
            strict_prev = allowed_ptr & self._tri[:t, :t].tril(diagonal=-1)
            ceq0 = (cid[:, :, None] == cid[:, None, :]) & strict_prev
            cm2_raw = ceq0 & _shift_diag(ceq0) & same_prev_doc
            cm3_raw = cm2_raw & _shift_diag(cm2_raw) & same_prev_doc
            cm4_raw = cm3_raw & _shift_diag(cm3_raw) & same_prev_doc
            cm1 = ceq0 & ~m1 & c_ok
            cm2 = cm2_raw & ~m2 & c_ok
            cm3 = cm3_raw & ~m3 & c_ok
            cm4 = cm4_raw & ~m4 & c_ok
            cw = F.softplus(self.suf_canon_log_w.float())
            raw_masks.append(
                cw[0] * cm1.float()
                + cw[1] * cm2.float()
                + cw[2] * cm3.float()
                + cw[3] * cm4.float()
            )
        else:
            raw_masks.append(
                ow56[0] * (m5 & ~m6).float()
                + ow56[1] * m6.float()
                + ow56[2] * (m_skip & ~m3).float()
            )
            cm1 = cm2 = cm3 = cm4 = None

        if self.suf_recency is not None and self._dist_mat is not None:
            dist = self._dist_mat[:t, :t] / float(max(1, c.max_position_embeddings))
            decays = F.softplus(self.suf_recency.float())
        else:
            dist = None
            decays = None

        w_list: list[torch.Tensor] = []
        has_list: list[torch.Tensor] = []
        for idx_k, wk in enumerate(raw_masks):
            if decays is not None and dist is not None:
                wk = wk * torch.exp(-decays[idx_k] * dist)
            denom = wk.sum(dim=-1, keepdim=True)
            has_k = denom.squeeze(-1) > 0.0
            wk = torch.where(denom > 0.0, wk / denom.clamp_min(1e-12), torch.zeros_like(wk))
            w_list.append(wk)
            has_list.append(has_k)

        with torch.no_grad():
            c1 = torch.log1p(m1.float().sum(dim=-1))
            c2 = torch.log1p(m2.float().sum(dim=-1))
            c3 = torch.log1p(m3.float().sum(dim=-1))
            c4 = torch.log1p(m4.float().sum(dim=-1))
            c56 = torch.log1p((m5 | m6 | m_skip).float().sum(dim=-1))
            max_ord = (
                m1.any(-1).float()
                + m2.any(-1).float()
                + m3.any(-1).float()
                + m4.any(-1).float()
                + m5.any(-1).float()
                + m6.any(-1).float()
                + m7.any(-1).float()
                + m8.any(-1).float()
            ) / 8.0
            feats: list[torch.Tensor] = [c1, c2, c3, c4, c56, max_ord]
            if c.use_12branch_head:
                c78 = torch.log1p((m7 | m8).float().sum(dim=-1))
                c_can = torch.log1p((cm1 | cm2 | cm3 | cm4).float().sum(dim=-1))
                feats.extend([c78, c_can])
            feats.extend(div_list)
            feats.extend(ent_list)
            if c.use_12branch_head:
                if c.use_copy_abstain:
                    feats.append(copy_abstain_logp.detach())
                    feats.append(has_rosa.float())
                else:
                    feats.append(torch.zeros_like(c1))
                    feats.append(torch.zeros_like(c1))
            suf_feats = torch.stack(feats, dim=-1)  # [B, T, 18 or 14]

        return w_list, has_list, suf_feats

    # ------------------------------------------------------------------
    # Distributions (FP32 fusion & log-probs)
    # ------------------------------------------------------------------
    def distributions(
        self,
        ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        aux: bool = False,
    ):
        c = self.config
        b, t = ids.shape
        eos = c.eos_token_id
        self._ensure_buffers(t, ids.device)
        assert self._tri is not None and self._cos is not None and self._sin is not None
        assert self._router_bias_init is not None

        doc_id = doc_ids_from_eos(ids, eos)
        not_eos = ids.ne(eos)
        allowed = (doc_id[:, :, None] == doc_id[:, None, :]) & self._tri[:t, :t]
        if attention_mask is not None and not torch.all(attention_mask == 1):
            pad_keep = attention_mask[:, :t].bool()
            allowed_sdpa = allowed & pad_keep[:, None, :]
            all_false = ~allowed_sdpa.any(dim=-1, keepdim=True)
            allowed_sdpa = allowed_sdpa | (all_false & self._tri[:t, :t].unsqueeze(0))
            allowed_ptr = allowed & pad_keep[:, None, :] & not_eos[:, None, :]
        else:
            allowed_sdpa = allowed
            # STRICT <eos> mask: token eos (id=1, incl. lm-eval prefix_token_id=1) gets 0 copy mass
            allowed_ptr = allowed & not_eos[:, None, :]

        ms, same_prev_doc, cont_toks = self._causal_suffix_masks(ids, allowed_ptr)
        cont_not_eos = cont_toks.ne(eos) & (
            F.pad(doc_id[:, 1:] == doc_id[:, :-1], (0, 1), value=False) if t > 1 else torch.zeros_like(not_eos)
        )
        # Strict causal induction mask: j < t, ids[j] != eos, doc[j] == doc[t], doc[j+1] == doc[j], cont_toks[j] != eos
        strict_prev = allowed_ptr & self._tri[:t, :t].tril(diagonal=-1)
        allowed_ind = strict_prev & cont_not_eos[:, None, :]

        # Token embeddings + lag + lag2
        x = self.tokens(ids)
        if x.device.type == "cuda" and torch.is_autocast_enabled("cuda"):
            x = x.to(torch.get_autocast_dtype("cuda"))
        x = rms_norm(x, self.eps)

        if t > 1:
            prev_x = F.pad(x[:, :-1], (0, 0, 1, 0))
            x = x + self.lag.to(x.dtype) * prev_x * not_eos.unsqueeze(-1).to(x.dtype)
        if t > 2:
            prev1_id = F.pad(ids[:, :-1], (1, 0), value=eos)
            prev2_x = F.pad(x[:, :-2], (0, 0, 2, 0))
            valid2 = not_eos & prev1_id.ne(eos)
            x = x + self.lag2.to(x.dtype) * prev2_x * valid2.unsqueeze(-1).to(x.dtype)

        # Vocabulary table lookups & vectorized cross-word anchors
        cid = self.canon_table[ids]
        suf_bound = self.suf_bound_table[ids]
        pref_bound = self.pref_bound_table[ids]
        cur_wr, prev_wr, prev_ws, is_cont = self._track_word_anchors(ids, cid, suf_bound, doc_id)

        # Stage-1 lex_v6 (strictly causal, <eos>-reset)
        ids64 = ids.to(torch.int64)
        cid64 = cid.to(torch.int64)
        if t > 1:
            s1 = F.pad(doc_id[:, 1:] == doc_id[:, :-1], (1, 0), value=False) & not_eos & F.pad(not_eos[:, :-1], (1, 0), value=False)
            prev1 = F.pad(ids64[:, :-1], (1, 0), value=eos).masked_fill(~s1, eos)
            cprev1 = F.pad(cid64[:, :-1], (1, 0), value=eos).masked_fill(~s1, eos)
        else:
            s1 = torch.zeros_like(not_eos)
            prev1 = torch.full_like(ids64, eos)
            cprev1 = torch.full_like(cid64, eos)
        if t > 2:
            s2 = s1 & F.pad(doc_id[:, 2:] == doc_id[:, :-2], (2, 0), value=False) & F.pad(not_eos[:, :-2], (2, 0), value=False)
            prev2 = F.pad(ids64[:, :-2], (2, 0), value=eos).masked_fill(~s2, eos)
            cprev2 = F.pad(cid64[:, :-2], (2, 0), value=eos).masked_fill(~s2, eos)
        else:
            s2 = torch.zeros_like(not_eos)
            prev2 = torch.full_like(ids64, eos)
            cprev2 = torch.full_like(cid64, eos)
        if t > 3:
            s3 = s2 & F.pad(doc_id[:, 3:] == doc_id[:, :-3], (3, 0), value=False) & F.pad(not_eos[:, :-3], (3, 0), value=False)
            cprev3 = F.pad(cid64[:, :-3], (3, 0), value=eos).masked_fill(~s3, eos)
        else:
            s3 = torch.zeros_like(not_eos)
            cprev3 = torch.full_like(cid64, eos)
        if t > 4:
            s4 = s3 & F.pad(doc_id[:, 4:] == doc_id[:, :-4], (4, 0), value=False) & F.pad(not_eos[:, :-4], (4, 0), value=False)
            cprev4 = F.pad(cid64[:, :-4], (4, 0), value=eos).masked_fill(~s4, eos)
        else:
            cprev4 = torch.full_like(cid64, eos)

        sb64 = suf_bound.to(torch.int64)
        pb64 = pref_bound.to(torch.int64)
        mods = self.lex_v6_mods
        n_tbl = c.lex_v6_tables
        all_idxs = [
            (prev1 * 40503 + ids64) % mods[0],                                                          # 0: raw 2g
            (prev2 * 104729 + prev1 * 40503 + ids64) % mods[1 % n_tbl],                                 # 1: raw 3g
            (cid64 * 32771 + cprev1) % mods[2 % n_tbl],                                                 # 2: canon 2g
            (cprev2 * 68917 + cprev1 * 31337 + cid64) % mods[3 % n_tbl],                                # 3: canon 3g
            (cprev3 * 131071 + cprev2 * 68917 + cprev1 * 31337 + cid64) % mods[4 % n_tbl],              # 4: canon 4g
            (cprev2 * 92821 + cid64) % mods[5 % n_tbl],                                                 # 5: canon skip-2g
            (cprev1 * 65599 + sb64) % mods[6 % n_tbl],                                                  # 6: morph suf-bound 2g
            (cprev1 * 92821 + pb64 * 31337 + sb64) % mods[7 % n_tbl],                                   # 7: morph pref+suf-bound 2g
        ]
        if n_tbl >= 9:
            if c.use_lex_v6_anchors:
                # 8: cross-word anchor morph agreement
                all_idxs.append(
                    (prev_wr.to(torch.int64) * 83492791 + prev_ws.to(torch.int64) * 1299709 + cur_wr.to(torch.int64) * 65599 + is_cont)
                    % mods[8]
                )
            else:
                all_idxs.append((cprev3 * 65599 + sb64) % mods[8])
        if n_tbl >= 10:
            if c.use_lex_v6_anchors:
                # 9: canon 5-gram / intra-word root-suffix chain
                all_idxs.append(
                    (cprev4 * 49979687 + cprev3 * 15485863 + cprev2 * 68917 + cprev1 * 31337 + cid64 * 92821 + cur_wr.to(torch.int64) * 131 + sb64)
                    % mods[9]
                )
            else:
                all_idxs.append((cprev4 * 49979687 + cprev3 * 15485863 + cprev2 * 68917 + cprev1 * 31337 + cid64) % mods[9])

        lex_raw_parts = [
            rms_norm(tbl(ix).to(x.dtype), self.eps)
            for tbl, ix in zip(self.lex_v6_embs, all_idxs[:n_tbl])
        ]
        g_lex = torch.sigmoid(self.lex_v6_gates(x).float() - 1.5).to(x.dtype)
        gated_lex = [p_k * g_lex[..., k : k + 1] for k, p_k in enumerate(lex_raw_parts)]
        x = x + self.lex_v6_proj(torch.cat(gated_lex, dim=-1))
        u_ple = (
            rms_norm(self.lex_ple_down(torch.cat(lex_raw_parts, dim=-1)), self.eps)
            if self.lex_ple_down is not None
            else None
        )

        # L0 ROSA (up to 8-gram)
        if c.rosa_layer0:
            x, rosa_pred_tok, has_rosa = self._rosa_layer0_inject(ids, x, ms, cont_toks)
        else:
            rosa_pred_tok = torch.zeros_like(ids)
            has_rosa = torch.zeros_like(ids, dtype=torch.bool)

        start = x
        attn_mask = allowed_sdpa.unsqueeze(1)
        cos = self._cos[:, :, :t].to(x.dtype)
        sin = self._sin[:, :, :t].to(x.dtype)

        h = x
        v0: torch.Tensor | None = None
        balance = x.new_zeros((), dtype=torch.float32)
        enc_skips: list[torch.Tensor] = []
        readout_acc: torch.Tensor | None = None
        x_mid: torch.Tensor = rms_norm(h, self.eps)

        for idx_l, layer in enumerate(self.layers):
            if idx_l >= 1 and u_ple is not None and self.lex_ple_gates is not None and self.lex_ple_ups is not None:
                g_ple = torch.sigmoid(self.lex_ple_gates[idx_l - 1](rms_norm(h, self.eps)).float() - 2.0).to(h.dtype)
                h = h + self.lex_ple_ups[idx_l - 1](u_ple * g_ple)
            if idx_l == self.half_l:
                if self.rosa_mid_scale is not None:
                    h = self._rosa_mid_canon_inject(h, cid, allowed_ptr, same_prev_doc, ms)
                x_mid = rms_norm(h, self.eps)
            if self.unet_scales is not None and idx_l >= c.num_hidden_layers - self.half_l:
                skip_idx = c.num_hidden_layers - 1 - idx_l
                h = h + self.unet_scales[skip_idx].to(h.dtype) * enc_skips[skip_idx]

            if self.gradient_checkpointing and self.training and torch.is_grad_enabled():
                h, v0, bl = torch.utils.checkpoint.checkpoint(
                    layer, h, start, cos, sin, v0, attn_mask, doc_id, use_reentrant=False
                )
            else:
                h, v0, bl = layer(h, start, cos, sin, v0, attn_mask, doc_id)

            if self.unet_scales is not None and idx_l < self.half_l:
                enc_skips.append(h)
            if self.readout_weights is not None:
                rc = self.readout_weights[idx_l].to(h.dtype) * rms_norm(h, self.eps)
                readout_acc = rc if readout_acc is None else (readout_acc + rc)
            balance = balance + bl

        if readout_acc is not None:
            h = h + readout_acc

        # Stage-2 Post-Engram pre-head
        if self.post_engram is not None:
            h = self.post_engram(
                h, ids, cid, suf_bound, prev_wr, prev_ws, cur_wr, doc_id,
                use_anchors=c.use_lex_v6_anchors,
            )

        x_final = rms_norm(h, self.eps)

        # Untied LM head (FP32 logits + affine log-sigmoid calibration)
        logits = self.head(x_final).float()
        if self.calib_a is not None and self.calib_b is not None:
            logits = logits + F.logsigmoid(self.calib_a.float() * logits + self.calib_b.float())

        # CopyAbstain corroboration signal (log_softmax(logits) at ROSA prediction)
        if c.use_copy_abstain and c.use_12branch_head:
            with torch.no_grad():
                gen_logp = F.log_softmax(logits.detach(), dim=-1)
                copy_abstain_logp = gen_logp.gather(-1, rosa_pred_tok.unsqueeze(-1)).squeeze(-1)
                copy_abstain_logp = torch.where(has_rosa, copy_abstain_logp, torch.zeros_like(copy_abstain_logp))
        else:
            copy_abstain_logp = logits.new_zeros((b, t))

        # 4-head multi-layer copy + induction pointer (ALL strictly in FP32, <eos>-masked)
        pq, pbefore, pcurr = self.pointer(x_final).chunk(3, -1)
        if t > 1:
            same_prev1 = F.pad(doc_id[:, 1:] == doc_id[:, :-1], (1, 0), value=False) & not_eos
            pbefore_s = F.pad(pbefore[:, :-1], (0, 0, 1, 0)) * same_prev1.unsqueeze(-1).to(pbefore.dtype)
        else:
            same_prev1 = torch.zeros_like(not_eos)
            pbefore_s = torch.zeros_like(pbefore)
        pkey = pcurr + pbefore_s

        pq_h = pq.view(b, t, self.ptr_heads, self.ptr_head_dim).transpose(1, 2)
        pk_h = pkey.view(b, t, self.ptr_heads, self.ptr_head_dim).transpose(1, 2)

        # Head 2: cross-layer copy Q_L[2] x K_{L/2}
        pb_m, pc_m = self.pointer_mid(x_mid).chunk(2, -1)
        if t > 1:
            pb_ms = F.pad(pb_m[:, :-1], (0, 0, 1, 0)) * same_prev1.unsqueeze(-1).to(pb_m.dtype)
        else:
            pb_ms = torch.zeros_like(pb_m)
        pk_mid = pc_m + pb_ms
        pk_h = torch.cat((pk_h[:, 0:2], pk_mid.unsqueeze(1), pk_h[:, 3:4]), dim=1)

        temps = (c.pointer_scale / math.sqrt(self.ptr_head_dim)) * torch.exp(
            self.ptr_log_temp.float().clamp(-2.0, 2.0)
        )
        scores_h = torch.matmul(
            rms_norm(pq_h, self.eps).float(),
            rms_norm(pk_h, self.eps).float().transpose(-1, -2),
        ) * temps[None, :, None, None]

        if self.ptr_dist_bias is not None and self._dist_buckets is not None:
            scores_h = scores_h + self.ptr_dist_bias[:, self._dist_buckets[:t, :t]].float().unsqueeze(0)

        if self.ptr_freq_scale is not None:
            same_tok_causal = (ids[:, :, None] == ids[:, None, :]) & allowed_ptr
            tok_freq = torch.log1p(same_tok_causal.sum(dim=-1).float())
            scores_h = scores_h + self.ptr_freq_scale.float()[None, :, None, None] * tok_freq[:, None, None, :]

        # Per-head 1..3g lexical bonus (shifted for copy heads 0..2; unshifted for induction head 3)
        lb = self.ptr_lex_bias_h.float()
        m1, m2, m3 = ms[0], ms[1], ms[2]
        if t > 1:
            m1_s = F.pad(m1[:, :, :-1], (1, 0), value=False) & allowed_ptr
            m2_s = F.pad(m2[:, :, :-1], (1, 0), value=False) & allowed_ptr
            m3_s = F.pad(m3[:, :, :-1], (1, 0), value=False) & allowed_ptr
        else:
            m1_s = m2_s = m3_s = torch.zeros_like(allowed_ptr)

        copy_bonus = (
            lb[:3, 0][None, :, None, None] * m1_s[:, None].float()
            + lb[:3, 1][None, :, None, None] * m2_s[:, None].float()
            + lb[:3, 2][None, :, None, None] * m3_s[:, None].float()
        )
        if c.use_induction_head:
            ind_bonus = (
                lb[3:4, 0][None, :, None, None] * (m1 & allowed_ind)[:, None].float()
                + lb[3:4, 1][None, :, None, None] * (m2 & allowed_ind)[:, None].float()
                + lb[3:4, 2][None, :, None, None] * (m3 & allowed_ind)[:, None].float()
            )
            mask_h = torch.cat((allowed_ptr.unsqueeze(1).expand(-1, 3, -1, -1), allowed_ind.unsqueeze(1)), dim=1)
        else:
            ind_bonus = (
                lb[3:4, 0][None, :, None, None] * m1_s[:, None].float()
                + lb[3:4, 1][None, :, None, None] * m2_s[:, None].float()
                + lb[3:4, 2][None, :, None, None] * m3_s[:, None].float()
            )
            mask_h = allowed_ptr.unsqueeze(1).expand(-1, 4, -1, -1)

        scores_h = scores_h + torch.cat((copy_bonus, ind_bonus), dim=1)
        scores_h = scores_h.masked_fill(~mask_h, -1e9)

        copy_list: list[torch.Tensor] = []
        null_list: list[torch.Tensor | None] = []
        for hi in range(self.ptr_heads):
            sc = scores_h[:, hi]
            mh = mask_h[:, hi]
            if c.pointer_null_key:
                null_col = torch.zeros((b, t, 1), device=sc.device, dtype=torch.float32)
                fc = F.softmax(torch.cat((sc, null_col), dim=-1), dim=-1)
                copy_list.append(fc[..., :-1] * mh.float())
                null_list.append(fc[..., -1])
            else:
                has_any = mh.any(dim=-1, keepdim=True)
                probs_hi = torch.where(has_any, F.softmax(sc, dim=-1) * mh.float(), torch.zeros_like(sc))
                copy_list.append(probs_hi)
                null_list.append(None)

        # Suffix branches
        w_list, has_suf_list, suf_feats = self._compute_suffix_branches(
            cid, allowed_ptr, same_prev_doc, ms, cont_not_eos, copy_abstain_logp, has_rosa
        )

        # Branch router (FP32)
        r_logits = self.out_gate(x_final).float() + self._router_bias_init.float()
        r_logits = r_logits + self.suf_v6_gate(suf_feats.to(self.suf_v6_gate.weight.dtype)).float()

        no_mask = torch.zeros((b, t), device=ids.device, dtype=torch.bool)
        ptr_masks = [~mask_h[:, hi].any(dim=-1) for hi in range(self.ptr_heads)]
        branch_mask = torch.stack([no_mask] + ptr_masks + [~hk for hk in has_suf_list], dim=-1)
        r_logits = r_logits.masked_fill(branch_mask, -1e9)
        mix_probs = F.softmax(r_logits, dim=-1)

        if aux:
            return logits, copy_list, mix_probs, null_list, (w_list, cont_toks), balance / max(1, len(self.layers))
        return logits, copy_list, mix_probs, null_list, (w_list, cont_toks)

    # ------------------------------------------------------------------
    # Loss & HF forward
    # ------------------------------------------------------------------
    def objective(
        self,
        ids: torch.Tensor,
        y: torch.Tensor,
        row_weights: torch.Tensor | None = None,
        global_rw_norm: bool = False,
        z_loss_scale: float = 1.0,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        c = self.config
        eos = c.eos_token_id
        logits, copy_list, mix_probs, null_list, (w_list, cont_toks), balance = self.distributions(ids, aux=True)
        log_z = logits.logsumexp(dim=-1)
        ce = log_z - logits.gather(-1, y.unsqueeze(-1)).squeeze(-1)

        id_eq = (ids[:, None, :] == y[:, :, None]).float()
        cont_eq = (cont_toks[:, None, :] == y[:, :, None]).float()

        w_gen = mix_probs[..., 0]
        p_non_gen = torch.zeros_like(w_gen)
        for hi, (cpy, nm) in enumerate(zip(copy_list, null_list)):
            w_h = mix_probs[..., 1 + hi]
            if nm is not None:
                w_gen = w_gen + w_h * nm
            eq_mat = cont_eq if (c.use_induction_head and hi == 3) else id_eq
            p_non_gen = p_non_gen + w_h * (cpy * eq_mat).sum(dim=-1)

        suf_off = 1 + self.ptr_heads
        for idx_k, wk in enumerate(w_list):
            p_non_gen = p_non_gen + mix_probs[..., suf_off + idx_k] * (wk * cont_eq).sum(dim=-1)

        log_p_gen = w_gen.clamp_min(1e-30).log() - ce
        log_p_cpy = p_non_gen.clamp_min(1e-30).log()
        tok_nll = -torch.logaddexp(log_p_gen, log_p_cpy)

        if c.use_byte_norm_loss:
            tok_w = torch.where(
                y.eq(eos),
                torch.full_like(tok_nll, c.eos_target_weight),
                y.ne(c.bos_token_id).float(),
            )
            row_bytes = (self.tok_bytes[y].float() * y.gt(1).float()).sum(dim=-1).clamp_min(1.0)
            # Scale by nominal 4.0 bytes/token so main_loss (~3.0) stays aligned with aux_loss / z_loss / grad clipping
            row_loss = 4.0 * (tok_nll * tok_w).sum(dim=-1) / row_bytes
        else:
            if c.eos_target_weight != 1.0:
                tok_w = torch.where(
                    y.eq(eos),
                    torch.full_like(tok_nll, c.eos_target_weight),
                    torch.ones_like(tok_nll),
                )
                row_loss = (tok_nll * tok_w).sum(dim=-1) / tok_w.sum(dim=-1).clamp_min(1.0)
            else:
                row_loss = tok_nll.mean(dim=-1)

        if row_weights is not None:
            rw = row_weights.float()
            if global_rw_norm:
                main_loss = (row_loss * rw).mean()
            else:
                main_loss = (row_loss * rw).sum() / rw.sum().clamp_min(1e-12)
        else:
            main_loss = row_loss.mean()

        loss = main_loss
        self._last_aux_loss = balance.detach()  # tensor: the trainer syncs only when it logs
        if c.moe_aux_weight > 0.0:
            loss = loss + c.moe_aux_weight * balance
        if c.z_loss_weight > 0.0:
            loss = loss + (c.z_loss_weight * z_loss_scale) * log_z.square().mean()
        return loss, tok_nll.detach()

    def forward(
        self,
        input_ids: torch.LongTensor,
        attention_mask: torch.Tensor | None = None,
        labels: torch.LongTensor | None = None,
        **_: Any,
    ) -> CausalLMOutputWithPast:
        if attention_mask is not None and not attention_mask[:, 0].all():
            raise ValueError("Right padding is required for UnamunoForCausalLM")
        c = self.config
        logits, copy_list, mix_probs, null_list, (w_list, cont_toks) = self.distributions(
            input_ids, attention_mask=attention_mask, aux=False
        )
        t = input_ids.size(1)

        # Strictly FP32 mixture probability fusion
        w_gen = mix_probs[..., 0:1]
        cpy_w_total: torch.Tensor | None = None
        ind_w_total: torch.Tensor | None = None

        for hi, (cpy, nm) in enumerate(zip(copy_list, null_list)):
            w_h = mix_probs[..., 1 + hi : 2 + hi]
            if nm is not None:
                w_gen = w_gen + w_h * nm.unsqueeze(-1)
            term = w_h * cpy
            if c.use_induction_head and hi == 3:
                ind_w_total = term if ind_w_total is None else (ind_w_total + term)
            else:
                cpy_w_total = term if cpy_w_total is None else (cpy_w_total + term)

        probs = w_gen * F.softmax(logits, dim=-1)
        if cpy_w_total is not None:
            probs.scatter_add_(-1, input_ids.unsqueeze(1).expand(-1, t, -1), cpy_w_total)

        suf_off = 1 + self.ptr_heads
        suf_w_total = mix_probs[..., suf_off : suf_off + 1] * w_list[0]
        for idx_k in range(1, len(w_list)):
            suf_w_total = suf_w_total + mix_probs[..., suf_off + idx_k : suf_off + idx_k + 1] * w_list[idx_k]
        if ind_w_total is not None:
            suf_w_total = suf_w_total + ind_w_total
        probs.scatter_add_(-1, cont_toks.unsqueeze(1).expand(-1, t, -1), suf_w_total)

        log_probs = probs.clamp_min(1e-30).log()
        loss = None
        if labels is not None:
            if t > 1:
                loss = F.nll_loss(
                    log_probs[:, :-1].reshape(-1, log_probs.size(-1)),
                    labels[:, 1:].reshape(-1),
                    ignore_index=-100,
                )
            else:
                loss = log_probs.new_zeros(())
        return CausalLMOutputWithPast(loss=loss, logits=log_probs)


UnamunoConfig.register_for_auto_class()
UnamunoForCausalLM.register_for_auto_class("AutoModelForCausalLM")
