"""Comprehensive verification suite for Unamuno (CERVANTES-APEX).

Tests strict causality, <eos> cross-doc isolation, induction-head safety,
MoE dispatch equivalence, UTF-8 ByteLevel & Basque word-anchor tables,
exact full-scale parameter/FLOPs/TQ2_0 audit, standalone HF safetensors
roundtrip, and NorMuon+EMA resume determinism.

Author: Ricardo Heredia Alessandrello
License: Apache-2.0
"""
from __future__ import annotations

import copy
import json
import os
import shutil
import sys
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

UNAMUNO_DIR = Path(__file__).resolve().parent.parent
if str(UNAMUNO_DIR) not in sys.path:
    sys.path.insert(0, str(UNAMUNO_DIR))

from flops_unamuno import (
    UNAMUNO_TARGET_CAP,
    audit_flops_unamuno,
    audit_tq2_alignment,
    count_unamuno_params,
)
from modeling_unamuno import (
    ContiguousMoEUnamuno,
    UnamunoConfig,
    UnamunoForCausalLM,
    build_unamuno_vocab_tables,
    doc_ids_from_eos,
    make_unamuno_config,
)
from optim_unamuno import NorMuonUnamuno, WeightEMA

# Official tokenizer relative path (skip gracefully if absent)
OFFICIAL_TOK_PATH = Path(os.environ["UNAMUNO_TOKENIZER"]) if os.environ.get("UNAMUNO_TOKENIZER") else (
    UNAMUNO_DIR.parent.parent
    / "tokenizer"
    / "spanislm-16k-baseline"
    / "tokenizer.json"
)


def _mini_config(**overrides) -> UnamunoConfig:
    kw = dict(
        vocab_size=256,
        hidden_size=64,
        num_hidden_layers=4,
        attn_dim=64,
        head_dim=32,
        num_kv_heads=1,
        moe_experts=8,
        moe_expert_dim=32,
        moe_shared_dim=64,
        moe_topk=2,
        canon_kernel_size=8,
        lex_v6_tables=10,
        lex_v6_buckets=256,
        lex_v6_base_dim=16,
        lex_v6_anchor_dim=16,
        lex_ple_rank=16,
        use_lex_v6_anchors=True,
        use_post_engram=True,
        post_engram_tables=8,
        post_engram_buckets=256,
        post_engram_dim=8,
        post_engram_conv_kernel=4,
        rosa_layer0=True,
        rosa_max_order=8,
        rosa_mid_canon=True,
        rosa_mid_max_order=6,
        pointer_dim=32,
        pointer_heads=4,
        use_12branch_head=True,
        use_induction_head=True,
        use_copy_abstain=True,
        use_byte_norm_loss=True,
        eos_target_weight=0.10,
        max_position_embeddings=64,
    )
    kw.update(overrides)
    return UnamunoConfig(**kw)


def _make_mini_model(seed: int = 42, **overrides) -> UnamunoForCausalLM:
    torch.manual_seed(seed)
    cfg = _mini_config(**overrides)
    net = UnamunoForCausalLM(cfg).eval()
    # Populate deterministic pseudo-vocab tables with varied word-start boundaries
    v = cfg.vocab_size
    ws = torch.arange(v) % 3 == 0
    ws[:2] = False
    tables = {
        "canon_table": torch.where(torch.arange(v) < 2, torch.arange(v), 2 + (torch.arange(v) % 40)),
        "suf_bound_table": torch.where(torch.arange(v) < 2, torch.arange(v), 2 + (torch.arange(v) % 30)),
        "pref_bound_table": torch.where(torch.arange(v) < 2, torch.arange(v), 2 + (torch.arange(v) % 25)),
        "is_word_start": ws,
        "tok_bytes": torch.where(torch.arange(v) <= 1, torch.zeros(v), torch.full((v,), 3.5)),
    }
    net.set_vocab_tables(tables)
    # Give non-zero random weights to gates/scales so EVERY branch participates in causality checks!
    with torch.no_grad():
        torch.manual_seed(seed + 1)
        for name, p in net.named_parameters():
            if any(
                k in name
                for k in (
                    "rosa_scale",
                    "rosa_mid_scale",
                    "rosa_gate.weight",
                    "rosa_mid_gate.weight",
                    "lex_v6_gates.weight",
                    "lex_ple_gates",
                    "unet_scales",
                    "readout_weights",
                    "out_gate.weight",
                    "suf_v6_gate.weight",
                    "ptr_lex_bias_h",
                    "ptr_dist_bias",
                    "ptr_freq_scale",
                    "gate_proj.weight",
                    "shared_ffn.gate.weight",
                    "dw_weight",
                    "lag",
                    "mix",
                )
            ):
                p.normal_(0.0, 0.25)
    return net


def test_strict_prefix_causality():
    net = _make_mini_model()
    torch.manual_seed(7)
    ids = torch.randint(2, 60, (2, 24))
    # Embed repeated n-grams and <eos> boundaries to exercise ROSA, anchors, CanonConv, pointers, suffixes
    ids[0, 10] = 1
    ids[1, 6] = 1
    ids[1, 15] = 1
    ids[0, 14:18] = ids[0, 2:6]

    with torch.no_grad():
        base_logits = net(ids).logits

    for t in (0, 3, 9, 10, 11, 17, 22):
        ids_p = ids.clone()
        ids_p[:, t + 1 :] = torch.randint(2, 60, ids_p[:, t + 1 :].shape)
        # Also inject extra <eos> tokens in future suffix
        if t + 2 < ids.size(1):
            ids_p[:, t + 2] = 1
        with torch.no_grad():
            pert_logits = net(ids_p).logits
        diff = (base_logits[:, : t + 1] - pert_logits[:, : t + 1]).abs().max().item()
        assert diff < 1e-5, f"Causality leak at t={t}: max_abs_diff={diff:.3e}"


def test_eos_cross_doc_zero_leakage():
    net = _make_mini_model()
    # Test 1: doc0 perturbations MUST NOT affect doc1 across <eos> (id=1)
    torch.manual_seed(11)
    doc0_a = torch.randint(2, 50, (2, 10))
    doc0_b = torch.randint(50, 120, (2, 10))
    doc1 = torch.randint(120, 200, (2, 10))
    eos_col = torch.ones((2, 1), dtype=torch.long)

    seq_a = torch.cat([doc0_a, eos_col, doc1], dim=1)
    seq_b = torch.cat([doc0_b, eos_col, doc1], dim=1)
    with torch.no_grad():
        out_a = net(seq_a).logits[:, 11:]
        out_b = net(seq_b).logits[:, 11:]
    diff = (out_a - out_b).abs().max().item()
    assert diff < 1e-5, f"Cross-doc leak across <eos>: max_abs_diff={diff:.3e}"

    # Test 2: prefix_token_id=1 at j=0 must receive STRICTLY 0.0 pointer & induction copy mass
    seq_pref = torch.cat([torch.ones((2, 1), dtype=torch.long), torch.randint(2, 80, (2, 16))], dim=1)
    with torch.no_grad():
        _, copy_list, _, _, (w_list, cont_toks) = net.distributions(seq_pref, aux=False)
        for hi, cpy in enumerate(copy_list):
            if hi == 3:
                # Induction head scatters onto cont_toks[j]; check no mass lands on eos
                eos_pos = cont_toks.eq(1)
                mass_eos = (cpy * eos_pos[:, None, :].float()).abs().max().item()
                assert mass_eos == 0.0, f"Induction head leaked {mass_eos} mass onto <eos>!"
            else:
                mass_j0 = cpy[:, :, 0].abs().max().item()
                assert mass_j0 == 0.0, f"Pointer head {hi} leaked {mass_j0} mass onto prefix <eos> at j=0!"
        for sk, wk in enumerate(w_list):
            eos_cont = cont_toks.eq(1)
            mass_eos_s = (wk * eos_cont[:, None, :].float()).abs().max().item()
            assert mass_eos_s == 0.0, f"Suffix branch {sk} leaked {mass_eos_s} mass onto <eos>!"


def test_induction_head_strict_causality():
    net = _make_mini_model(pointer_null_key=False)
    torch.manual_seed(99)
    # Sequence with repeated pattern: [A=5, B=17, ..., A=5, C=?]
    ids = torch.tensor([[1, 5, 17, 23, 31, 5, 42, 7, 1]], dtype=torch.long)
    with torch.no_grad():
        _, copy_list, _, _, (_, cont_toks) = net.distributions(ids, aux=False)
        ind_w = copy_list[3]  # [1, T, T]
        t = ids.size(1)
        # Strict j < t: diagonal and upper triangle MUST be exact 0.0!
        upper_diag = ind_w.triu(diagonal=0).abs().max().item()
        assert upper_diag == 0.0, f"Induction head attended to j >= t: max={upper_diag}"
        # Token 1 (<eos>) at j=0 and j=8 must have exact 0.0 weight
        assert ind_w[:, :, 0].abs().max().item() == 0.0
        assert ind_w[:, :, 8].abs().max().item() == 0.0
        # At t=5 (token 5), j=1 (token 5) is strictly < 5 and cont_toks[1]=17 (non-eos, same doc)
        assert cont_toks[0, 1].item() == 17
        assert ind_w[0, 5, 1].item() > 0.0

    # Perturb ids[:, 6] (target at t=5) and verify induction row t=5 is bit-identical
    ids_p = ids.clone()
    ids_p[0, 6] = 99
    with torch.no_grad():
        _, copy_list_p, _, _, _ = net.distributions(ids_p, aux=False)
        ind_diff = (ind_w[0, :6] - copy_list_p[3][0, :6]).abs().max().item()
        assert ind_diff == 0.0, f"Induction head leaked future token ids[t+1]: diff={ind_diff}"


def test_forward_objective_and_seq_len_1_edge_case():
    net = _make_mini_model()
    torch.manual_seed(13)
    ids = torch.randint(2, 100, (2, 16))
    ids[0, 5] = 1
    y = torch.randint(2, 100, (2, 16))
    with torch.no_grad():
        loss, tok_nll = net.objective(ids, y)
        out = net(ids)
        logp_from_fwd = out.logits
        nll_from_fwd = -logp_from_fwd.gather(-1, y.unsqueeze(-1)).squeeze(-1)
        assert torch.isfinite(loss)
        diff = (tok_nll - nll_from_fwd).abs().max().item()
        assert diff < 1e-4, f"objective() tok_nll != -forward().log_probs: max_diff={diff:.3e}"
        # Check log_probs are valid normalized log-probabilities (lm-eval contract)
        sums = logp_from_fwd.exp().sum(dim=-1)
        assert (sums - 1.0).abs().max().item() < 1e-4
        # Check log_softmax(log_probs) == log_probs (inside lm-eval)
        ls_diff = (F.log_softmax(logp_from_fwd, dim=-1) - logp_from_fwd).abs().max().item()
        assert ls_diff < 1e-4

        # Edge case: seq_len == 1
        out_1 = net(torch.tensor([[1]], dtype=torch.long), labels=torch.tensor([[1]], dtype=torch.long))
        assert out_1.logits.shape == (1, 1, net.config.vocab_size)
        assert torch.isfinite(out_1.logits).all()
        out_1b = net(torch.tensor([[42]], dtype=torch.long))
        assert torch.isfinite(out_1b.logits).all()


def test_moe_dispatch_equivalence():
    torch.manual_seed(21)
    moe = ContiguousMoEUnamuno(d=64, num_experts=12, top_k=3, expert_dim=32, shared_dim=64)
    with torch.no_grad():
        torch.nn.init.normal_(moe.w_up, 0.0, 0.05)
        torch.nn.init.normal_(moe.w_down, 0.0, 0.05)
        torch.nn.init.normal_(moe.moe_spline_coeff, 0.0, 0.1)
        moe.moe_spline_coeff[1].fill_(1.0)

    x1 = torch.randn(3, 11, 64, requires_grad=True)
    x2 = x1.detach().clone().requires_grad_(True)

    moe._dispatch_override = "sliced_mm"
    y_sliced, bal_sliced = moe(x1)
    (y_sliced.sum() + 0.1 * bal_sliced).backward()

    moe_ref = copy.deepcopy(moe)
    moe_ref._dispatch_override = "naive"
    y_naive, bal_naive = moe_ref(x2)
    (y_naive.sum() + 0.1 * bal_naive).backward()

    fwd_diff = (y_sliced - y_naive).abs().max().item()
    bal_diff = (bal_sliced - bal_naive).abs().item()
    gx_diff = (x1.grad - x2.grad).abs().max().item()
    gup_diff = (moe.w_up.grad - moe_ref.w_up.grad).abs().max().item()
    gdn_diff = (moe.w_down.grad - moe_ref.w_down.grad).abs().max().item()

    assert fwd_diff < 1e-4, f"MoE fwd mismatch: {fwd_diff:.3e}"
    assert bal_diff < 1e-6, f"MoE balance mismatch: {bal_diff:.3e}"
    assert gx_diff < 1e-4, f"MoE grad_x mismatch: {gx_diff:.3e}"
    assert gup_diff < 1e-4, f"MoE grad_w_up mismatch: {gup_diff:.3e}"
    assert gdn_diff < 1e-4, f"MoE grad_w_down mismatch: {gdn_diff:.3e}"


@pytest.mark.skipif(not OFFICIAL_TOK_PATH.is_file(), reason="official tokenizer.json not found")
def test_vocab_tables_utf8_and_basque_boundaries():
    tables = build_unamuno_vocab_tables(OFFICIAL_TOK_PATH)
    vocab = json.loads(OFFICIAL_TOK_PATH.read_text(encoding="utf-8"))["model"]["vocab"]

    # 1. Accented Iberian UTF-8 case pairs MUST share canon_id
    id_cion_lo = 408   # 'ciÃ³n' -> 'ción'
    id_cion_hi = 3892  # 'CIÃĵN' -> 'CIÓN'
    assert tables["canon_table"][id_cion_lo].item() == tables["canon_table"][id_cion_hi].item(), (
        "UTF-8 ByteLevel canonicalizer failed to merge 'ción' and 'CIÓN'!"
    )

    # 2. Boundary-preserving suffix IDs MUST keep word-internal 'eko' (#709) != word-start ' eko' (#8963)
    id_eko_in = 709    # 'eko'
    id_eko_ws = 8963   # 'Ġeko'
    assert tables["is_word_start"][id_eko_in].item() is False
    assert tables["is_word_start"][id_eko_ws].item() is True
    assert tables["suf_bound_table"][id_eko_in].item() != tables["suf_bound_table"][id_eko_ws].item(), (
        "Boundary-preserving suffix table collapsed 'eko' and ' eko'!"
    )
    assert tables["pref_bound_table"][id_eko_in].item() != tables["pref_bound_table"][id_eko_ws].item()

    # 3. Basque multi-subword sentence cummax word-anchor tracker
    # Use real token IDs from official tokenizer.json:
    # ' Agintaritzaren' -> ['ĠA', 'gin', 'tar', 'itz', 'aren']
    # ' Aldizkariak'    -> ['ĠA' or 'ĠAl', 'diz', 'k', 'ariak']
    # ' aurrekontuei'   -> ['Ġaurre', 'kon', 't', 'uei']
    seq_tokens = ["ĠA", "gin", "tar", "itz", "aren", "ĠAl", "diz", "k", "ariak", "Ġaurre", "kon", "t", "uei"]
    missing = [s for s in seq_tokens if s not in vocab]
    if missing:
        # Fallback dynamically to known subword sequences present in vocab
        seq_tokens = ["ĠA", "gin", "tar", "itz", "aren", "Ġeko", "nom", "ia", "ren", "Ġe", "usk", "ara", "ko"]
    seq_ids = [vocab[s] for s in seq_tokens if s in vocab]
    # Add <eos> + new doc to verify reset
    ids = torch.tensor([seq_ids + [1, vocab["Ġeko"], vocab["ren"]]], dtype=torch.long)

    cfg = _mini_config(vocab_size=len(vocab))
    net = UnamunoForCausalLM(cfg)
    net.set_vocab_tables(tables)
    cid = net.canon_table[ids]
    sb = net.suf_bound_table[ids]
    doc_id = doc_ids_from_eos(ids, 1)
    cur_wr, prev_wr, prev_ws, is_cont = net._track_word_anchors(ids, cid, sb, doc_id)

    # First word spans 0..4: all share cur_word_root == cid[0]
    for pos in range(5):
        assert cur_wr[0, pos].item() == cid[0, 0].item()
        assert is_cont[0, pos].item() == (0 if pos == 0 else 1)
        assert prev_wr[0, pos].item() == 1  # no previous word

    # Second word starts at pos 5: prev_word_root == cid[0], prev_word_end_suf == sb[4] ('aren')
    ws5 = tables["is_word_start"][ids[0, 5]].item()
    assert ws5 is True
    assert cur_wr[0, 5].item() == cid[0, 5].item()
    assert cur_wr[0, 5].item() != cur_wr[0, 0].item()
    assert prev_wr[0, 5].item() == cid[0, 0].item()
    assert prev_ws[0, 5].item() == sb[0, 4].item()

    # Cross-doc reset after <eos>
    eos_idx = len(seq_ids)
    assert prev_wr[0, eos_idx + 1].item() == 1
    assert prev_ws[0, eos_idx + 1].item() == 1
    assert is_cont[0, eos_idx + 1].item() == 0
    assert prev_wr[0, eos_idx + 2].item() == 1
    assert is_cont[0, eos_idx + 2].item() == 1


def test_full_scale_params_flops_and_tq2_alignment():
    cfg = UnamunoConfig()
    with torch.device("meta"):
        net = UnamunoForCausalLM(cfg)
    p = count_unamuno_params(net)
    assert 19_000_000 <= p["N_act_true"] <= 19_800_000, f"Unexpected N_act_true={p['N_act_true']}"
    assert 450_000_000 <= p["N_tot"] <= 457_000_000, f"Unexpected N_tot={p['N_tot']}"
    # Persistent buffers must stay far below verificar.py's 0.1% tolerance
    assert p["persistent_buffers"] < 0.001 * p["N_tot"]

    tq2 = audit_tq2_alignment(net, align=256)
    assert tq2["core_layer_pct"] == 100.0, f"Core TQ2_0 misaligned: {tq2['core_misaligned']}"

    # Verify analytic budget (fast, 0 MB RAM)
    rep = audit_flops_unamuno(
        net, batch=160, steps=12500, seq_len=1000, device="cpu", use_ema=True, run_flop_counter=False
    )
    assert rep["flops_extended"] <= UNAMUNO_TARGET_CAP, f"ext={rep['flops_extended']:.4e} > 2.95e17"
    assert rep["flops_6nd_with_wte"] <= UNAMUNO_TARGET_CAP, f"6nd_wte={rep['flops_6nd_with_wte']:.4e} > 2.95e17"


def test_hf_standalone_safetensors_roundtrip(tmp_path: Path):
    transformers = pytest.importorskip("transformers")
    safetensors = pytest.importorskip("safetensors")
    from safetensors import safe_open
    from transformers import AutoModelForCausalLM

    net = _make_mini_model()
    ids = torch.randint(2, 100, (2, 12))
    with torch.no_grad():
        ref_logits = net(ids).logits

    save_dir = tmp_path / "ck_010"
    net.save_pretrained(save_dir, safe_serialization=True)
    shutil.copyfile(UNAMUNO_DIR / "modeling_unamuno.py", save_dir / "modeling_unamuno.py")
    cfg_p = save_dir / "config.json"
    cfg_d = json.loads(cfg_p.read_text(encoding="utf-8"))
    cfg_d["auto_map"] = {
        "AutoConfig": "modeling_unamuno.UnamunoConfig",
        "AutoModelForCausalLM": "modeling_unamuno.UnamunoForCausalLM",
    }
    cfg_p.write_text(json.dumps(cfg_d, indent=2) + "\n", encoding="utf-8")

    # Reload via HF trust_remote_code=True
    reloaded = AutoModelForCausalLM.from_pretrained(save_dir, trust_remote_code=True).eval()
    with torch.no_grad():
        got_logits = reloaded(ids).logits
    assert (ref_logits - got_logits).abs().max().item() == 0.0

    # Check safetensors param count matches sum(p.numel()) within 0.1%
    # (for mini model, buffers are proportionally larger than full 453M model, so verify separately)
    st_total = 0
    for f in save_dir.glob("*.safetensors"):
        with safe_open(f, framework="pt") as sf:
            for k in sf.keys():
                shape = sf.get_slice(k).get_shape()
                n = 1
                for dim in shape:
                    n *= dim
                st_total += n
    p_total = sum(p.numel() for p in net.parameters())
    buf_total = sum(v.numel() for k, v in net.state_dict().items() if k not in dict(net.named_parameters()))
    assert st_total == p_total + buf_total


def test_optimizer_step_and_resume_determinism(tmp_path: Path):
    torch.manual_seed(123)
    cfg = _mini_config()
    ids = torch.randint(2, 100, (4, 16))
    y = torch.randint(2, 100, (4, 16))

    # Full 5-step reference run
    torch.manual_seed(123)
    net_ref = UnamunoForCausalLM(cfg).train()
    opt_ref = NorMuonUnamuno(net_ref, batch=4, warmup=2, ramp=10, decay_frac=0.40, floor=0.05)
    ema_ref = WeightEMA(net_ref, rate=0.1, on_cpu=True)
    losses_ref = []
    for step_idx in range(5):
        opt_ref.zero_grad(set_to_none=True)
        loss, _ = net_ref.objective(ids, y)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net_ref.parameters(), 1.0)
        opt_ref.step(step_idx, 5)
        net_ref.update_router_biases(0.005)
        ema_ref.update(net_ref, step_idx + 1)
        losses_ref.append(float(loss.item()))

    assert all(torch.isfinite(torch.tensor(losses_ref)))
    assert losses_ref[-1] < losses_ref[0], f"Loss did not decrease: {losses_ref}"

    # Split run: 3 steps -> save -> resume -> 2 steps
    torch.manual_seed(123)
    net_a = UnamunoForCausalLM(cfg).train()
    opt_a = NorMuonUnamuno(net_a, batch=4, warmup=2, ramp=10, decay_frac=0.40, floor=0.05)
    ema_a = WeightEMA(net_a, rate=0.1, on_cpu=True)
    losses_split = []
    for step_idx in range(3):
        opt_a.zero_grad(set_to_none=True)
        loss, _ = net_a.objective(ids, y)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net_a.parameters(), 1.0)
        opt_a.step(step_idx, 5)
        net_a.update_router_biases(0.005)
        ema_a.update(net_a, step_idx + 1)
        losses_split.append(float(loss.item()))

    ckpt = tmp_path / "resume.pt"
    torch.save(
        {
            "model": {k: v.detach().cpu() for k, v in net_a.state_dict().items()},
            "ema": ema_a.state_dict(),
            "opt": opt_a.state_dict(),
        },
        ckpt,
    )

    net_b = UnamunoForCausalLM(cfg).train()
    opt_b = NorMuonUnamuno(net_b, batch=4, warmup=2, ramp=10, decay_frac=0.40, floor=0.05)
    ema_b = WeightEMA(net_b, rate=0.1, on_cpu=True)
    blob = torch.load(ckpt, map_location="cpu", weights_only=False)
    net_b.load_state_dict(blob["model"], strict=True)
    ema_b.load_state_dict(blob["ema"])
    opt_b.load_state_dict(blob["opt"], device="cpu")

    for step_idx in range(3, 5):
        opt_b.zero_grad(set_to_none=True)
        loss, _ = net_b.objective(ids, y)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net_b.parameters(), 1.0)
        opt_b.step(step_idx, 5)
        net_b.update_router_biases(0.005)
        ema_b.update(net_b, step_idx + 1)
        losses_split.append(float(loss.item()))

    for k, (lr_val, ls_val) in enumerate(zip(losses_ref, losses_split)):
        assert abs(lr_val - ls_val) == 0.0 or abs(lr_val - ls_val) < 1e-6, (
            f"Resume mismatch at step {k}: ref={lr_val} split={ls_val}"
        )
    for k, v_ref in net_ref.state_dict().items():
        diff = (v_ref.float() - net_b.state_dict()[k].float()).abs().max().item()
        assert diff < 1e-6, f"Weight mismatch after resume on {k}: {diff:.3e}"
    for k, v_ref in ema_ref.shadow.items():
        diff = (v_ref.float() - ema_b.shadow[k].float()).abs().max().item()
        assert diff < 1e-6, f"EMA mismatch after resume on {k}: {diff:.3e}"


@pytest.mark.parametrize("arm", ["A0", "A1", "A2", "A3"])
def test_ablation_arms_instantiate_and_run(arm: str):
    cfg = make_unamuno_config(
        arm,
        vocab_size=128,
        num_hidden_layers=4,
        hidden_size=64,
        attn_dim=64,
        head_dim=32,
        num_kv_heads=1,
        moe_experts=4,
        moe_expert_dim=32,
        moe_shared_dim=64,
        lex_v6_buckets=128,
        lex_v6_base_dim=16,
        lex_v6_anchor_dim=16,
        lex_ple_rank=16,
        post_engram_buckets=128,
        post_engram_dim=8,
        max_position_embeddings=32,
    )
    net = UnamunoForCausalLM(cfg)
    ids = torch.randint(2, 100, (1, 12))
    y = torch.randint(2, 100, (1, 12))
    loss, _ = net.objective(ids, y)
    assert torch.isfinite(loss)
    loss.backward()
    assert net.head.weight.grad is not None and torch.isfinite(net.head.weight.grad).all()


def test_cyclic_rows_restart_at_row_zero():
    import numpy as np
    from train_unamuno import slice_cyclic_rows

    a = np.arange(6).reshape(6, 1)
    b = np.arange(6, 10).reshape(4, 1)
    segs = [(a, 0, 6), (b, 6, 3)]  # 9 distinct rows across two shards (last row of b unused)
    got = slice_cyclic_rows(segs, 9, 7, 12)[:, 0].tolist()
    assert got == [7, 8, 0, 1, 2]
    assert slice_cyclic_rows(segs, 9, 18, 21)[:, 0].tolist() == [0, 1, 2]
    assert slice_cyclic_rows(segs, 9, 2, 5)[:, 0].tolist() == [2, 3, 4]
