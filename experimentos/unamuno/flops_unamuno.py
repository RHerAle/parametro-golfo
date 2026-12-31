"""Strict dual FLOPs, parameter, and TQ2_0 alignment auditor for Unamuno.

Reports:
1. Exact integer N_tot, N_act_true (zero-matmul lookup tables excluded),
   and N_act_with_wte (conservative convention including full token embedding
   plus 1 active row per lexical/engram table).
2. Exact PyTorch FlopCounterMode causal forward+backward FLOPs at T=1000
   (subtracting ONLY the strictly unexecuted upper triangle of causal SDPA),
   plus Canon/dwconv 6N, NorMuon NS5/NS3, ROSA reserve, EMA, and hash ops.
3. TQ2_0 alignment audit (ne[0] % 256 == 0) across core backbone/MoE/head/lexical
   projections and across all linear/3D-MoE matrices.

Author: Ricardo Heredia Alessandrello
License: Apache-2.0
"""
from __future__ import annotations

import argparse
import json
from typing import Any

import torch
from torch.nn.attention import SDPBackend, sdpa_kernel
from torch.utils.flop_counter import FlopCounterMode

from modeling_unamuno import UnamunoForCausalLM, make_unamuno_config
from optim_unamuno import NorMuonUnamuno

MINIGOLFO_CAP = 300_000_000_000_000_000
UNAMUNO_TARGET_CAP = 295_000_000_000_000_000


def count_unamuno_params(net: UnamunoForCausalLM) -> dict[str, int]:
    """Exact integer parameter breakdown matching both accounting conventions."""
    n_tot = sum(p.numel() for p in net.parameters())
    tokens_params = net.tokens.weight.numel()

    lex_table_params = sum(tbl.weight.numel() for tbl in net.lex_v6_embs)
    lex_one_row = sum(tbl.embedding_dim for tbl in net.lex_v6_embs)

    post_table_params = 0
    post_one_row = 0
    if net.post_engram is not None:
        post_table_params = sum(tbl.weight.numel() for tbl in net.post_engram.embs)
        post_one_row = sum(tbl.embedding_dim for tbl in net.post_engram.embs)

    moe_inact = 0
    canon_params = 0
    for name, p in net.named_parameters():
        if ".canon_" in name or name.endswith(".dw_weight"):
            canon_params += p.numel()

    for layer in net.layers:
        m = layer.moe
        k = min(m.top_k, m.num_experts)
        n_inact = m.num_experts - k
        per_exp = 2 * m.d * m.expert_dim
        moe_inact += n_inact * per_exp

    total_lookup_all = tokens_params + lex_table_params + post_table_params
    n_act_true = n_tot - moe_inact - total_lookup_all
    # Conservative convention: includes full wte (tokens) + 1 active row per lex/engram table
    n_act_with_wte = n_act_true + tokens_params + lex_one_row + post_one_row

    # Component breakdown of N_act_true
    head_params = net.head.weight.numel()
    attn_params = 0
    shared_params = 0
    router_params = 0
    moe_act_routed_params = 0
    for layer in net.layers:
        attn_params += (
            layer.q_proj.weight.numel()
            + layer.k_proj.weight.numel()
            + layer.v_proj.weight.numel()
            + layer.o_proj.weight.numel()
            + layer.mix.numel()
            + layer.gain.numel()
            + layer.gate_proj.weight.numel()
            + layer.alpha_xsa.numel()
            + (layer.v_lambda.numel() if layer.v_lambda is not None else 0)
        )
        m = layer.moe
        if m.shared_ffn is not None:
            shared_params += (
                m.shared_ffn.up.weight.numel()
                + m.shared_ffn.down.weight.numel()
                + m.shared_ffn.spline_coeff.numel()
                + m.shared_ffn.gate.weight.numel()
            )
        router_params += m.router.weight.numel()
        moe_act_routed_params += min(m.top_k, m.num_experts) * (2 * m.d * m.expert_dim) + m.moe_spline_coeff.numel()

    lex_act_params = net.lex_v6_proj.weight.numel() + net.lex_v6_gates.weight.numel()
    if net.lex_ple_down is not None and net.lex_ple_gates is not None and net.lex_ple_ups is not None:
        lex_act_params += net.lex_ple_down.weight.numel()
        lex_act_params += sum(g.weight.numel() + u.weight.numel() for g, u in zip(net.lex_ple_gates, net.lex_ple_ups))

    post_act_params = 0
    if net.post_engram is not None:
        post_act_params = (
            net.post_engram.w_k.weight.numel()
            + net.post_engram.w_v.weight.numel()
            + net.post_engram.gate_bias.numel()
            + (net.post_engram.dw_weight.numel() if net.post_engram.dw_weight is not None else 0)
        )

    buf_elements = sum(b.numel() for b in net.buffers() if b.numel() > 0)
    persistent_buf_elements = sum(
        v.numel() for k, v in net.state_dict().items() if k not in dict(net.named_parameters())
    )

    return {
        "N_tot": int(n_tot),
        "N_act_true": int(n_act_true),
        "N_act_with_wte": int(n_act_with_wte),
        "tokens_lookup": int(tokens_params),
        "lex_v6_lookup": int(lex_table_params),
        "post_engram_lookup": int(post_table_params),
        "moe_inactive": int(moe_inact),
        "canon_and_dwconv": int(canon_params),
        "head": int(head_params),
        "attn": int(attn_params),
        "moe_shared": int(shared_params),
        "moe_router": int(router_params),
        "moe_active_routed": int(moe_act_routed_params),
        "lex_v6_ple_act": int(lex_act_params),
        "post_engram_act": int(post_act_params),
        "persistent_buffers": int(persistent_buf_elements),
        "all_buffers": int(buf_elements),
    }


def audit_tq2_alignment(net: UnamunoForCausalLM, align: int = 256) -> dict[str, Any]:
    """Check ne[0] % 256 == 0 (GGML in_features alignment for llama.cpp TQ2_0)."""
    core_suffixes = (
        ".q_proj.weight",
        ".k_proj.weight",
        ".v_proj.weight",
        ".o_proj.weight",
        ".shared_ffn.up.weight",
        ".shared_ffn.down.weight",
        ".moe.w_up",
        ".moe.w_down",
        "head.weight",
        "lex_v6_proj.weight",
        "lex_ple_down.weight",
        "post_engram.w_k.weight",
        "post_engram.w_v.weight",
    )
    core_aligned, core_total, core_elems_ok, core_elems_tot = 0, 0, 0, 0
    core_bad: list[str] = []
    all_aligned, all_total, all_elems_ok, all_elems_tot = 0, 0, 0, 0
    all_bad: list[str] = []

    for name, p in net.named_parameters():
        if p.ndim == 2:
            # nn.Linear [out, in] -> GGML ne[0] = in_features = p.shape[1]
            # Exclude embeddings
            if "tokens.weight" in name or "lex_v6_embs." in name or "post_engram.embs." in name:
                continue
            in_feat = p.shape[1]
        elif p.ndim == 3 and (name.endswith(".w_up") or name.endswith(".w_down")):
            # Contiguous [E, in_dim, out_dim] -> ne[0] = in_dim = p.shape[1]
            in_feat = p.shape[1]
        else:
            continue

        ok = (in_feat % align) == 0
        all_total += 1
        all_elems_tot += p.numel()
        if ok:
            all_aligned += 1
            all_elems_ok += p.numel()
        else:
            all_bad.append(f"{name} (in={in_feat})")

        is_core = any(name.endswith(s) or name == s for s in core_suffixes)
        if is_core:
            core_total += 1
            core_elems_tot += p.numel()
            if ok:
                core_aligned += 1
                core_elems_ok += p.numel()
            else:
                core_bad.append(f"{name} (in={in_feat})")

    return {
        "align": align,
        "core_layers_aligned": core_aligned,
        "core_layers_total": core_total,
        "core_layer_pct": round(100.0 * core_aligned / max(1, core_total), 2),
        "core_elem_pct": round(100.0 * core_elems_ok / max(1, core_elems_tot), 2),
        "core_misaligned": core_bad,
        "all_layers_aligned": all_aligned,
        "all_layers_total": all_total,
        "all_layer_pct": round(100.0 * all_aligned / max(1, all_total), 2),
        "all_elem_pct": round(100.0 * all_elems_ok / max(1, all_elems_tot), 2),
        "all_misaligned": all_bad,
    }


def _analytic_muon_step_flops(net: UnamunoForCausalLM, ns_trunk: int = 5, ns_experts: int = 3) -> int:
    tot = 0
    for name, p in net.named_parameters():
        if p.ndim == 3 and (name.endswith(".w_up") or name.endswith(".w_down")):
            e, m, n = p.shape
            a, b = min(m, n), max(m, n)
            tot += 2 * ns_experts * e * (a * a) * (2 * b + a)
        elif p.ndim == 2 and name.startswith("layers.") and any(
            name.endswith(s)
            for s in (
                ".q_proj.weight",
                ".k_proj.weight",
                ".v_proj.weight",
                ".o_proj.weight",
                ".shared_ffn.up.weight",
                ".shared_ffn.down.weight",
            )
        ):
            m, n = p.shape
            a, b = min(m, n), max(m, n)
            tot += 2 * ns_trunk * (a * a) * (2 * b + a)
    return tot


def audit_flops_unamuno(
    net: UnamunoForCausalLM,
    batch: int = 160,
    steps: int = 12500,
    seq_len: int = 1000,
    opt: NorMuonUnamuno | None = None,
    device: str = "cpu",
    use_ema: bool = True,
    run_flop_counter: bool = True,
) -> dict[str, Any]:
    c = net.config
    p_info = count_unamuno_params(net)
    n_tot = p_info["N_tot"]
    n_act_true = p_info["N_act_true"]
    n_act_wte = p_info["N_act_with_wte"]
    tokens = batch * seq_len * steps

    # Analytic causal breakdown
    sdpa_causal = 6 * c.num_hidden_layers * c.attn_dim * seq_len * tokens
    n_suf = 7 if c.use_12branch_head else 5
    ptr_full = 6 * (c.pointer_heads * (c.pointer_dim // c.pointer_heads) + n_suf) * seq_len * tokens
    flops_6nd_true = 6 * n_act_true * tokens
    flops_6nd_with_wte = 6 * n_act_wte * tokens

    row_flops_math = None
    row_flops_causal = None
    if run_flop_counter:
        was_training = net.training
        net.train()
        ids = torch.randint(2, c.vocab_size, (1, seq_len), device=device)
        y = torch.randint(2, c.vocab_size, (1, seq_len), device=device)
        net.zero_grad(set_to_none=True)
        with sdpa_kernel(SDPBackend.MATH):
            with FlopCounterMode(display=False) as fc:
                loss, _ = net.objective(ids, y)
                loss.backward()
        net.zero_grad(set_to_none=True)
        if not was_training:
            net.eval()
        row_flops_math = int(fc.get_total_flops())
        upper_tri_sdpa = 6 * c.num_hidden_layers * c.attn_dim * seq_len * (seq_len - 1)
        row_flops_causal = max(0, row_flops_math - upper_tri_sdpa)
        model_and_attn_flops = row_flops_causal * batch * steps
        mode = "FlopCounterMode"
    else:
        model_and_attn_flops = flops_6nd_true + sdpa_causal + ptr_full
        mode = "analytic"

    canon_flops = 6 * p_info["canon_and_dwconv"] * tokens
    if opt is not None:
        opt_flops = int(opt.total_flops(steps))
    else:
        opt_flops = int(_analytic_muon_step_flops(net)) * steps
    ema_flops = (3 * n_tot * steps) if use_ema else 0
    n_lex_idx = c.lex_v6_tables + (c.post_engram_tables if c.use_post_engram else 0)
    idx_flops = 16 * tokens * n_lex_idx
    rosa_mult = (2 if c.rosa_mid_canon else 1) if c.rosa_layer0 else 0
    rosa_flops = rosa_mult * 64 * seq_len * tokens

    flops_extended = model_and_attn_flops + canon_flops + opt_flops + ema_flops + idx_flops + rosa_flops
    tq2 = audit_tq2_alignment(net, align=256)

    return {
        "mode": mode,
        "params": p_info,
        "tokens": tokens,
        "batch": batch,
        "steps": steps,
        "seq_len": seq_len,
        "flops_6nd_true": flops_6nd_true,
        "flops_6nd_with_wte": flops_6nd_with_wte,
        "flops_extended": flops_extended,
        "within_target_295": (flops_extended <= UNAMUNO_TARGET_CAP) and (flops_6nd_with_wte <= UNAMUNO_TARGET_CAP),
        "within_minigolfo_300": (flops_extended <= MINIGOLFO_CAP) and (flops_6nd_with_wte <= MINIGOLFO_CAP),
        "margin_vs_300_pct": round(100.0 * (1.0 - max(flops_extended, flops_6nd_with_wte) / MINIGOLFO_CAP), 3),
        "breakdown": {
            "row_flops_math": row_flops_math,
            "row_flops_causal": row_flops_causal,
            "model_and_attn": model_and_attn_flops,
            "sdpa_causal_analytic": sdpa_causal,
            "ptr_full_analytic": ptr_full,
            "canon_and_dwconv_6n": canon_flops,
            "normuon_ns": opt_flops,
            "ema": ema_flops,
            "rosa_reserve": rosa_flops,
            "lexical_indices": idx_flops,
        },
        "tq2_alignment": tq2,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Audit Unamuno FLOPs, params, and TQ2_0 alignment")
    ap.add_argument("--arm", default="unamuno", choices=("A0", "A1", "A2", "A3", "unamuno"))
    ap.add_argument("--tokens", type=int, default=2_000_000_000)
    ap.add_argument("--batch", type=int, default=160)
    ap.add_argument("--seq-len", type=int, default=1000)
    ap.add_argument("--skip-counter", action="store_true")
    args = ap.parse_args()

    steps = args.tokens // (args.batch * args.seq_len)
    cfg = make_unamuno_config(args.arm, max_position_embeddings=args.seq_len)
    net = UnamunoForCausalLM(cfg)
    rep = audit_flops_unamuno(
        net,
        batch=args.batch,
        steps=steps,
        seq_len=args.seq_len,
        device="cpu",
        use_ema=True,
        run_flop_counter=not args.skip_counter,
    )
    print(json.dumps(rep, indent=2))
    if not rep["within_target_295"]:
        raise SystemExit(
            f"Budget exceeded target 2.95e17: ext={rep['flops_extended']:.4e}, "
            f"6nd_wte={rep['flops_6nd_with_wte']:.4e}"
        )


if __name__ == "__main__":
    main()
