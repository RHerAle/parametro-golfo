"""Production trainer for Unamuno (CERVANTES-APEX) on Minigolfo (<= 3.00e17 FLOPs).

Supports both:
- Desktop Turing SM75 (RTX 2060 Super 8 GB): FP16 + GradScaler, single-sync sliced torch.mm MoE,
  gradient checkpointing, FP16 NorMuon momentum, optional bitsandbytes 8-bit AdamW for sparse
  lookup tables, and CPU-resident EMA (--low-vram).
- Ampere/Hopper/Blackwell SM80+ GPUs: native BF16 + F.grouped_mm contiguous 3D MoE + fused AdamW.

Consumes official shards train-0000{0..3}-of-00004.parquet strictly sequentially with exact
row-cursor tracking and zero shuffling. At most --distinct-rows rows are read; the stream then
restarts at row 0 and the repeated rows are declared.

Author: Ricardo Heredia Alessandrello
License: Apache-2.0
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import os
import shutil
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from flops_unamuno import MINIGOLFO_CAP, UNAMUNO_TARGET_CAP, audit_flops_unamuno
from modeling_unamuno import (
    UnamunoForCausalLM,
    build_unamuno_vocab_tables,
    make_unamuno_config,
)
from optim_unamuno import NorMuonUnamuno, WeightEMA

DATA_REPO = "rubenfb23/parametro-golfo-train"
DATA_REV = "afaac338583a34e7437504a26f2bfb12f7424285"
SEQ_LEN = 1000
ROWS_PER_SHARD = 500_000

LANG_Q = {"es": 0.40, "ca": 0.20, "gl": 0.20, "eu": 0.20}
LANG_P = {"es": 0.70, "ca": 0.10, "gl": 0.10, "eu": 0.10}
LANG_R = {"es": 4.347, "ca": 3.452, "gl": 4.014, "eu": 3.567}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def ensure_shard_cache(cache_dir: Path, shard: int) -> tuple[Path, Path, Path, int]:
    """Cache official parquet shard 0..3 as compact read-only memmap files."""
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download

    cache_dir.mkdir(parents=True, exist_ok=True)
    ready = cache_dir / f"shard_{shard}.json"
    tok_f = cache_dir / f"shard_{shard}_tokens.uint16"
    lang_f = cache_dir / f"shard_{shard}_lang.int8"
    wiki_f = cache_dir / f"shard_{shard}_wiki.uint8"
    if ready.is_file() and tok_f.is_file() and lang_f.is_file() and wiki_f.is_file():
        meta = json.loads(ready.read_text(encoding="utf-8"))
        return tok_f, lang_f, wiki_f, int(meta["num_rows"])

    # Prefer local shard file if placed in cache_dir, else fetch pinned revision
    local_pq = cache_dir / f"train-{shard:05d}-of-00004.parquet"
    if local_pq.is_file():
        pq_path = local_pq
    else:
        fname = f"data/train-{shard:05d}-of-00004.parquet"
        pq_path = Path(hf_hub_download(DATA_REPO, fname, repo_type="dataset", revision=DATA_REV))

    avail = set(pq.ParquetFile(pq_path).schema_arrow.names)
    cols = ["tokens"] + [c for c in ("lang", "source") if c in avail]
    tbl = pq.read_table(pq_path, columns=cols)
    toks = tbl.column("tokens").combine_chunks().flatten().to_numpy().reshape(-1, SEQ_LEN + 1).astype(np.uint16)
    n = int(toks.shape[0])
    lids = np.zeros(n, dtype=np.int8)
    is_w = np.zeros(n, dtype=np.uint8)
    lmap = {"es": 0, "ca": 1, "gl": 2, "eu": 3}
    if "lang" in cols:
        for idx, l in enumerate(tbl.column("lang").combine_chunks().to_pylist()):
            lids[idx] = lmap.get(str(l).lower(), 0)
    if "source" in cols:
        for idx, src in enumerate(tbl.column("source").combine_chunks().to_pylist()):
            if "wiki" in str(src).lower():
                is_w[idx] = 1

    pid = os.getpid()
    for dst, arr in ((tok_f, toks), (lang_f, lids), (wiki_f, is_w)):
        tmp = dst.with_name(f"{dst.name}.{pid}.tmp")
        arr.tofile(tmp)
        os.replace(tmp, dst)
    r_tmp = ready.with_name(f"{ready.name}.{pid}.tmp")
    r_tmp.write_text(json.dumps({"shard": shard, "num_rows": n}) + "\n", encoding="utf-8")
    os.replace(r_tmp, ready)
    return tok_f, lang_f, wiki_f, n


def open_prefix_shards(cache_dir: Path, max_rows: int):
    """Open strict sequential prefix across shards 0..3 as read-only memmaps."""
    n_shards = (max_rows + ROWS_PER_SHARD - 1) // ROWS_PER_SHARD
    segs = []
    l_parts, w_parts = [], []
    rem = max_rows
    g_off = 0
    for s in range(n_shards):
        tok_f, lang_f, wiki_f, n = ensure_shard_cache(cache_dir, shard=s)
        take = min(n, rem)
        tok_mm = np.memmap(tok_f, dtype=np.uint16, mode="r", shape=(n, SEQ_LEN + 1))
        l_mm = np.memmap(lang_f, dtype=np.int8, mode="r", shape=(n,))
        w_mm = np.memmap(wiki_f, dtype=np.uint8, mode="r", shape=(n,))
        segs.append((tok_mm, g_off, take))
        l_parts.append(np.array(l_mm[:take], dtype=np.int8))
        w_parts.append(np.array(w_mm[:take], dtype=np.uint8))
        g_off += take
        rem -= take
    if rem > 0:
        raise ValueError(f"Requested {max_rows} rows, but shards only provided {g_off} rows.")
    return segs, np.concatenate(l_parts), np.concatenate(w_parts)


def slice_prefix_rows(segs, start: int, end: int) -> np.ndarray:
    if len(segs) == 1:
        return np.asarray(segs[0][0][start:end], dtype=np.int64)
    out = []
    for mm, g0, length in segs:
        g1 = g0 + length
        a, b = max(start, g0), min(end, g1)
        if a < b:
            out.append(np.asarray(mm[a - g0 : b - g0], dtype=np.int64))
    return out[0] if len(out) == 1 else np.concatenate(out, axis=0)


def slice_cyclic_rows(segs, n_distinct: int, start: int, end: int) -> np.ndarray:
    """Rows [start, end) of the stream that restarts at row 0 after n_distinct rows (Minigolfo repetition rule)."""
    parts = []
    while start < end:
        s0 = start % n_distinct
        take = min(end - start, n_distinct - s0)
        parts.append(slice_prefix_rows(segs, s0, s0 + take))
        start += take
    return parts[0] if len(parts) == 1 else np.concatenate(parts, axis=0)


def compute_row_weights(
    lids: np.ndarray,
    is_w: np.ndarray,
    lang_alpha: float,
    byte_lang_beta: float,
    wiki_boost: float,
) -> np.ndarray:
    idx_to_lang = ("es", "ca", "gl", "eu")
    lw_arr = np.array(
        [
            ((LANG_Q[l] / LANG_P[l]) ** lang_alpha) * ((LANG_R["es"] / LANG_R[l]) ** byte_lang_beta)
            for l in idx_to_lang
        ],
        dtype=np.float32,
    )
    rw = lw_arr[lids].copy()
    if wiki_boost != 1.0:
        rw *= np.where(is_w.astype(bool), np.float32(wiki_boost), np.float32(1.0))
    rw /= max(1e-8, float(rw.mean()))
    return rw


def select_amp_mode(device: str, requested: str) -> tuple[bool, torch.dtype | None, bool]:
    """Return (use_amp, amp_dtype, use_grad_scaler)."""
    if not device.startswith("cuda"):
        return False, None, False
    if requested == "fp32":
        return False, None, False
    if requested == "bf16":
        return True, torch.bfloat16, False
    if requested == "fp16":
        return True, torch.float16, True
    cap = torch.cuda.get_device_capability(0)
    if cap[0] >= 8:
        return True, torch.bfloat16, False
    # Turing SM75 (RTX 2060 Super): FP16 + GradScaler
    return True, torch.float16, True


def moe_load_ratio(net: UnamunoForCausalLM) -> float:
    ratios = []
    for layer in net.layers:
        ld = layer.moe.last_load.float()
        mean_ld = float(ld.mean().item())
        if mean_ld > 0.0:
            ratios.append(float(ld.max().item()) / mean_ld)
    return round(float(sum(ratios) / max(1, len(ratios))), 3)


def save_hf_checkpoint(
    net: UnamunoForCausalLM,
    state_dict: dict[str, torch.Tensor],
    tokenizer_path: Path | None,
    dst: Path,
) -> None:
    tmp = dst.with_name(dst.name + ".tmp")
    if tmp.exists():
        shutil.rmtree(tmp)
    net.save_pretrained(tmp, state_dict=state_dict, safe_serialization=True)
    if tokenizer_path is not None and tokenizer_path.is_file():
        shutil.copyfile(tokenizer_path, tmp / "tokenizer.json")
        tok_cfg = {
            "tokenizer_class": "PreTrainedTokenizerFast",
            "bos_token": "<bos>",
            "eos_token": "<eos>",
            "clean_up_tokenization_spaces": False,
        }
        (tmp / "tokenizer_config.json").write_text(json.dumps(tok_cfg, indent=2) + "\n", encoding="utf-8")
    shutil.copyfile(SCRIPT_DIR / "modeling_unamuno.py", tmp / "modeling_unamuno.py")
    cfg_p = tmp / "config.json"
    cfg = json.loads(cfg_p.read_text(encoding="utf-8"))
    cfg["auto_map"] = {
        "AutoConfig": "modeling_unamuno.UnamunoConfig",
        "AutoModelForCausalLM": "modeling_unamuno.UnamunoForCausalLM",
    }
    cfg_p.write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")
    if dst.exists():
        shutil.rmtree(dst)
    tmp.rename(dst)


def save_trainer_state(
    dst_file: Path,
    step: int,
    row_cursor: int,
    elapsed_s: float,
    net: UnamunoForCausalLM,
    ema: WeightEMA | None,
    opt: NorMuonUnamuno,
    scaler: torch.amp.GradScaler | None,
) -> None:
    dst_file.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {
        "step": int(step),
        "row_cursor": int(row_cursor),
        "elapsed_s": float(elapsed_s),
        "model": {k: v.detach().cpu() for k, v in net.state_dict().items()},
        "ema": ema.state_dict() if ema is not None else None,
        "opt": opt.state_dict(),
        "scaler": scaler.state_dict() if (scaler is not None and scaler.is_enabled()) else None,
        "rng_torch": torch.get_rng_state(),
        "rng_cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
        "rng_numpy": np.random.get_state(),
    }
    tmp = dst_file.with_name(dst_file.name + ".tmp")
    torch.save(payload, tmp)
    os.replace(tmp, dst_file)


def load_trainer_state(
    src_file: Path,
    net: UnamunoForCausalLM,
    ema: WeightEMA | None,
    opt: NorMuonUnamuno,
    scaler: torch.amp.GradScaler | None,
    device: str,
) -> tuple[int, int, float]:
    payload = torch.load(src_file, map_location="cpu", weights_only=False)
    net.load_state_dict(payload["model"], strict=True)
    if ema is not None and payload.get("ema") is not None:
        ema.load_state_dict(payload["ema"])
    opt.load_state_dict(payload["opt"], device=device)
    if scaler is not None and scaler.is_enabled() and payload.get("scaler") is not None:
        scaler.load_state_dict(payload["scaler"])
    if payload.get("rng_torch") is not None:
        torch.set_rng_state(payload["rng_torch"].cpu())
    if payload.get("rng_cuda") is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all([s.cpu() for s in payload["rng_cuda"]])
    if payload.get("rng_numpy") is not None:
        np.random.set_state(payload["rng_numpy"])
    return int(payload["step"]), int(payload["row_cursor"]), float(payload.get("elapsed_s", 0.0))


def clip_grad_norm_multidevice(parameters, max_norm: float = 1.0) -> float:
    """Global L2 gradient clipping that works cleanly even when tables are CPU-offloaded."""
    grads = [p.grad for p in parameters if p.grad is not None]
    if not grads:
        return 0.0
    by_dev: dict[torch.device, list[torch.Tensor]] = {}
    for g in grads:
        by_dev.setdefault(g.device, []).append(g.detach())
    # One host sync per device (foreach norms) instead of one .item() per gradient tensor
    sq_sum = 0.0
    for gs in by_dev.values():
        norms = torch._foreach_norm([g.float() for g in gs])
        sq_sum += float(torch.stack(norms).double().pow(2).sum().item())
    total_norm = math.sqrt(sq_sum)
    if not math.isfinite(total_norm):
        return float("inf")
    if total_norm > max_norm:
        clip_coef = max_norm / (total_norm + 1e-6)
        for g in grads:
            g.mul_(clip_coef)
    return total_norm


def _move_lookup_tables_to_cpu(net: UnamunoForCausalLM) -> list[torch.nn.Embedding]:
    """Optional table-offload helper keeping large lookup tables in CPU RAM."""
    tables: list[torch.nn.Embedding] = list(net.lex_v6_embs)
    if net.post_engram is not None:
        tables.extend(net.post_engram.embs)
    for tbl in tables:
        tbl.to("cpu")
        orig_fwd = tbl.forward

        def _cpu_fwd(idx: torch.Tensor, _f=orig_fwd) -> torch.Tensor:
            dev = idx.device
            return _f(idx.cpu()).to(dev, non_blocking=True)

        tbl.forward = _cpu_fwd  # type: ignore[method-assign]
    return tables


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Train Unamuno (CERVANTES-APEX) for Minigolfo")
    ap.add_argument("--ablation-arm", choices=("A0", "A1", "A2", "A3", "unamuno"), default="unamuno")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--cache-dir", type=Path, required=True)
    ap.add_argument("--tokenizer", type=Path, required=True)
    ap.add_argument("--seed", type=int, default=101)
    ap.add_argument("--max-rows", type=int, default=2_000_000)
    ap.add_argument("--distinct-rows", type=int, default=500_000,
                    help="Minigolfo cap on distinct rows; the stream restarts at row 0 and repeats are declared")
    ap.add_argument("--max-steps", type=int, default=0, help="Optional hard cap on steps (0 = full schedule)")
    ap.add_argument("--batch", type=int, default=160)
    ap.add_argument("--micro", type=int, default=16)
    ap.add_argument("--cuts", type=str, default="10,25,50,75,100")
    ap.add_argument("--save-every", type=int, default=500)
    ap.add_argument("--save-branch-pct", type=int, default=0)
    ap.add_argument("--log-every", type=int, default=50)
    # Optimizer & schedule
    ap.add_argument("--lr-matrix", type=float, default=0.017)
    ap.add_argument("--lr-tokens", type=float, default=0.009)
    ap.add_argument("--lr-lex", type=float, default=0.008)
    ap.add_argument("--lr-head", type=float, default=0.0020)
    ap.add_argument("--lr-scalar", type=float, default=0.008)
    ap.add_argument("--lr-router", type=float, default=0.0025)
    ap.add_argument("--wd-matrix", type=float, default=0.02)
    ap.add_argument("--wd-head", type=float, default=0.02)
    ap.add_argument("--decay-frac", type=float, default=0.40)
    ap.add_argument("--lr-floor", type=float, default=0.005)
    ap.add_argument("--ema-rate", type=float, default=0.002)
    ap.add_argument("--router-gamma", type=float, default=0.005)
    ap.add_argument("--router-freeze-frac", type=float, default=0.90)
    # 2-phase Domain Annealing
    ap.add_argument("--domain-anneal", action="store_true", default=True)
    ap.add_argument("--no-domain-anneal", dest="domain_anneal", action="store_false")
    ap.add_argument("--p1-lang-alpha", type=float, default=0.60)
    ap.add_argument("--p1-byte-beta", type=float, default=0.50)
    ap.add_argument("--p1-wiki-boost", type=float, default=1.60)
    ap.add_argument("--p2-lang-alpha", type=float, default=0.85)
    ap.add_argument("--p2-byte-beta", type=float, default=0.70)
    ap.add_argument("--p2-wiki-boost", type=float, default=2.80)
    # Hardware / VRAM modes
    ap.add_argument("--amp", choices=("auto", "bf16", "fp16", "fp32"), default="auto")
    ap.add_argument("--low-vram", action="store_true", help="Enable grad_ckpt, FP16 NorMuon momentum, 8-bit tables, CPU EMA")
    ap.add_argument("--grad-ckpt", action="store_true")
    ap.add_argument("--offload-tables", action="store_true", help="Place lex_v6 + post_engram tables on CPU RAM")
    ap.add_argument("--ema-on-gpu", action="store_true")
    ap.add_argument("--compile", action="store_true")
    ap.add_argument("--compile-spline", action="store_true", help="torch.compile the spline activation (fuses ~35 elementwise kernels)")
    ap.add_argument("--skip-flops-counter", action="store_true")
    ap.add_argument("--resume", type=Path, default=None)
    return ap


def run_training(args: argparse.Namespace) -> dict[str, Any]:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    if args.compile_spline and device == "cuda":
        import modeling_unamuno as _mu

        _mu.apply_spline_kan7 = torch.compile(_mu.apply_spline_kan7)

    args.out.mkdir(parents=True, exist_ok=True)
    batch = int(args.batch)
    micro = min(int(args.micro), batch)
    while batch % micro != 0 and micro > 1:
        micro -= 1

    total_steps = args.max_rows // batch
    run_steps = min(total_steps, args.max_steps) if args.max_steps > 0 else total_steps
    use_amp, amp_dtype, use_scaler = select_amp_mode(device, args.amp)
    use_ckpt = bool(args.grad_ckpt or args.low_vram)
    ema_on_cpu = not args.ema_on_gpu

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    cfg = make_unamuno_config(args.ablation_arm, gradient_checkpointing=use_ckpt)
    net = UnamunoForCausalLM(cfg).to(device).train()
    tables = build_unamuno_vocab_tables(args.tokenizer)
    net.set_vocab_tables(tables)

    if args.offload_tables:
        _move_lookup_tables_to_cpu(net)

    opt = NorMuonUnamuno(
        net,
        batch=batch,
        lr_matrix=args.lr_matrix,
        lr_tokens=args.lr_tokens,
        lr_lex=args.lr_lex,
        lr_head=args.lr_head,
        lr_scalar=args.lr_scalar,
        lr_router=args.lr_router,
        wd_matrix=args.wd_matrix,
        wd_head=args.wd_head,
        warmup=max(1, round(30 * (25.0 / batch))),
        ramp=max(1, round(1000 * (25.0 / batch))),
        decay_frac=args.decay_frac,
        decay_shape="sqrt",
        floor=args.lr_floor,
        low_vram=args.low_vram,
        use_8bit_tables=args.low_vram and (not args.offload_tables),
    )
    ema = WeightEMA(net, rate=args.ema_rate, on_cpu=ema_on_cpu) if args.ema_rate > 0.0 else None
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler) if device == "cuda" else None

    # Dual FLOPs & TQ2_0 alignment audit for full scheduled run
    budget = audit_flops_unamuno(
        net,
        batch=batch,
        steps=total_steps,
        seq_len=SEQ_LEN,
        opt=opt,
        device=device,
        use_ema=(ema is not None),
        run_flop_counter=not args.skip_flops_counter,
    )
    print("BUDGET_AUDIT:", json.dumps(budget), flush=True)
    if not budget["within_minigolfo_300"]:
        raise ValueError(
            f"Run exceeds Minigolfo 3.00e17 cap: ext={budget['flops_extended']:.4e}, "
            f"6nd_wte={budget['flops_6nd_with_wte']:.4e}"
        )

    n_distinct = min(run_steps * batch, args.distinct_rows)
    segs, lids, is_wiki = open_prefix_shards(args.cache_dir, n_distinct)
    if args.domain_anneal:
        # Byte-density loss (1 / row_bytes) already provides exact beta=1.0 weighting; avoid double-counting.
        eff_p1_beta = 0.0 if cfg.use_byte_norm_loss else args.p1_byte_beta
        eff_p2_beta = 0.0 if cfg.use_byte_norm_loss else args.p2_byte_beta
        rw_p1 = compute_row_weights(lids, is_wiki, args.p1_lang_alpha, eff_p1_beta, args.p1_wiki_boost)
        rw_p2 = compute_row_weights(lids, is_wiki, args.p2_lang_alpha, eff_p2_beta, args.p2_wiki_boost)
        # Per-row weights follow the rows themselves, so they repeat with the data stream
        rw_p1 = np.resize(rw_p1, run_steps * batch)
        rw_p2 = np.resize(rw_p2, run_steps * batch)
    else:
        rw_p1 = np.ones((run_steps * batch,), dtype=np.float32)
        rw_p2 = None

    start_step, row_cursor, elapsed_prev = 0, 0, 0.0
    resume_path = args.resume if args.resume is not None else (args.out / "trainer_state.pt")
    if resume_path.is_file():
        start_step, row_cursor, elapsed_prev = load_trainer_state(
            resume_path, net, ema, opt, scaler, device
        )
        print(f"RESUMED step={start_step}/{total_steps} row_cursor={row_cursor}", flush=True)

    cut_pcts = [int(x) for x in args.cuts.split(",") if x.strip()]
    cuts = {max(1, total_steps * p // 100): p for p in cut_pcts}
    branch_step = max(1, total_steps * args.save_branch_pct // 100) if args.save_branch_pct > 0 else -1

    obj_fn = torch.compile(net.objective, dynamic=False) if (args.compile and device == "cuda") else net.objective
    ln2 = math.log(2.0)

    t0 = time.monotonic()
    log_path = args.out / "log.jsonl"
    mode = "a" if start_step > 0 else "w"
    with log_path.open(mode, buffering=1, encoding="utf-8") as log_f:
        for i in range(start_step, run_steps):
            step = i + 1
            opt.zero_grad(set_to_none=True)
            # Device-side accumulators: one host sync at log time instead of three per micro-batch
            loss_acc = torch.zeros((), device=device, dtype=torch.float64)
            aux_acc = torch.zeros((), device=device, dtype=torch.float64)
            bpb_acc = torch.zeros((), device=device, dtype=torch.float64)

            s_idx = row_cursor
            e_idx = s_idx + batch
            tok_np = slice_cyclic_rows(segs, n_distinct, s_idx, e_idx)
            frac_step = step / max(1.0, float(total_steps))
            if rw_p2 is not None:
                if frac_step <= 0.60:
                    p1 = frac_step / 0.60
                    rw_np = ((1.0 - p1) + p1 * rw_p1[s_idx:e_idx]).astype(np.float32)
                else:
                    p2 = min(1.0, (frac_step - 0.60) / 0.40)
                    rw_np = ((1.0 - p2) * rw_p1[s_idx:e_idx] + p2 * rw_p2[s_idx:e_idx]).astype(np.float32)
            else:
                rw_np = rw_p1[s_idx:e_idx]
            z_scale = 1.0 - 0.5 * max(0.0, (frac_step - 0.60) / 0.40)

            for m0 in range(0, batch, micro):
                m1 = m0 + micro
                b_tok = torch.from_numpy(tok_np[m0:m1]).to(device, dtype=torch.long, non_blocking=True)
                b_rw = torch.from_numpy(rw_np[m0:m1]).to(device, dtype=torch.float32, non_blocking=True)
                ids_in, y_tg = b_tok[:, :-1], b_tok[:, 1:]
                weight_scale = micro / float(batch)
                if use_amp and amp_dtype is not None:
                    with torch.autocast("cuda", dtype=amp_dtype):
                        part, tok_nll = obj_fn(
                            ids_in, y_tg, row_weights=b_rw, global_rw_norm=True, z_loss_scale=z_scale
                        )
                        scaled = part * weight_scale
                else:
                    part, tok_nll = obj_fn(
                        ids_in, y_tg, row_weights=b_rw, global_rw_norm=True, z_loss_scale=z_scale
                    )
                    scaled = part * weight_scale

                if scaler is not None and scaler.is_enabled():
                    scaler.scale(scaled).backward()
                else:
                    scaled.backward()

                loss_acc += scaled.detach().double()
                valid_m = y_tg.gt(1).float()
                row_b = (net.tok_bytes[y_tg].float() * valid_m).sum(dim=-1).clamp_min(1.0)
                bpb_micro = ((tok_nll * valid_m).sum(dim=-1) / row_b).mean().double() / ln2
                bpb_acc += bpb_micro * weight_scale
                aux_acc += torch.as_tensor(getattr(net, "_last_aux_loss", 0.0), device=device).double() * weight_scale

            if scaler is not None and scaler.is_enabled():
                prev_scale = float(scaler.get_scale())
                inv_scale = 1.0 / max(prev_scale, 1e-12)
                scaler.unscale_(opt.adam_dense)
                if opt.adam_tables is not None:
                    if args.offload_tables:
                        for pg in opt.adam_tables.param_groups:
                            for p in pg["params"]:
                                if p.grad is not None:
                                    p.grad.mul_(inv_scale)
                    else:
                        scaler.unscale_(opt.adam_tables)
                for ps in opt.groups_2d.values():
                    for p in ps:
                        if p.grad is not None:
                            p.grad.mul_(inv_scale)
                for p, _ in opt.params_3d:
                    if p.grad is not None:
                        p.grad.mul_(inv_scale)
                grad_norm = clip_grad_norm_multidevice(net.parameters(), 1.0)
                grad_scale = prev_scale
                if math.isfinite(grad_norm):
                    lr = opt.step(i, total_steps)
                    scaler.update()
                else:
                    # Skip optimizer step cleanly on FP16 overflow (incl. NorMuon grads)
                    lr = opt.lr_matrix * opt.schedule_scale(i, total_steps)
                    scaler.update(new_scale=max(1.0, prev_scale * scaler.get_backoff_factor()))
            else:
                grad_norm = clip_grad_norm_multidevice(net.parameters(), 1.0)
                grad_scale = 1.0
                lr = opt.step(i, total_steps)

            # Dual MoE bias update (decay 85% -> freeze at 90%)
            frac_i = i / max(1, total_steps - 1)
            f_end = args.router_freeze_frac
            f_start = max(0.0, f_end - 0.05)
            if frac_i < f_start:
                gamma = args.router_gamma
            elif frac_i < f_end:
                gamma = args.router_gamma * (f_end - frac_i) / max(1e-6, f_end - f_start)
            else:
                gamma = 0.0
            net.update_router_biases(gamma)

            if ema is not None:
                ema.update(net, step)

            row_cursor = e_idx

            if step <= 3 or step % args.log_every == 0 or step in cuts or step == run_steps:
                if device == "cuda":
                    torch.cuda.synchronize()
                elapsed = elapsed_prev + (time.monotonic() - t0)
                tok_done = (step - start_step) * batch * SEQ_LEN
                tok_per_s = tok_done / max(1e-6, time.monotonic() - t0)
                vram_gb = (
                    (torch.cuda.max_memory_allocated() / (1 << 30)) if device == "cuda" else 0.0
                )
                rec = {
                    "step": step,
                    "tokens": step * batch * SEQ_LEN,
                    "row_cursor": row_cursor,
                    "loss": round(float(loss_acc), 5),
                    "bpb_proxy": round(float(bpb_acc), 5),
                    "grad_norm": round(grad_norm, 4),
                    "grad_scale": round(grad_scale, 2),
                    "tok_per_s": round(tok_per_s, 1),
                    "vram_gb": round(vram_gb, 2),
                    "lr": round(lr, 7),
                    "aux_loss": round(cfg.moe_aux_weight * float(aux_acc), 6),
                    "moe_load_ratio": moe_load_ratio(net),
                    "sec": round(elapsed, 2),
                }
                line = json.dumps(rec)
                print(line, file=log_f)
                print(line, flush=True)

            if step == branch_step:
                b_file = args.out / f"branch_{args.save_branch_pct}" / "trainer_state.pt"
                save_trainer_state(
                    b_file, step, row_cursor, elapsed_prev + (time.monotonic() - t0),
                    net, ema, opt, scaler
                )

            if step % args.save_every == 0 and step < run_steps:
                save_trainer_state(
                    args.out / "trainer_state.pt",
                    step, row_cursor, elapsed_prev + (time.monotonic() - t0),
                    net, ema, opt, scaler
                )

            if step in cuts:
                ck_name = f"ck_{cuts[step]:03d}"
                export_sd = ema.export_state_dict(net) if ema is not None else {k: v.detach().cpu() for k, v in net.state_dict().items()}
                save_hf_checkpoint(net, export_sd, args.tokenizer, args.out / ck_name)
                print(f"SAVED_CHECKPOINT {ck_name}", flush=True)

    elapsed = elapsed_prev + (time.monotonic() - t0)
    gpu_name = torch.cuda.get_device_name(0) if device == "cuda" else "CPU"
    vram_max = round((torch.cuda.max_memory_allocated() / (1 << 30)) if device == "cuda" else 0.0, 2)
    parcial = run_steps < total_steps
    resumen = {
        "nombre": "unamuno",
        "arm": args.ablation_arm,
        "parcial": parcial,
        "semilla": args.seed,
        "revision": DATA_REV,
        "parametros": budget["params"]["N_tot"],
        "parametros_activos_true": budget["params"]["N_act_true"],
        "parametros_activos_with_wte": budget["params"]["N_act_with_wte"],
        "tokens": row_cursor * SEQ_LEN,
        "filas_distintas": n_distinct,
        "filas_repetidas": max(0, row_cursor - n_distinct),
        "flops_6nd": budget["flops_6nd_true"],
        "flops_6nd_with_wte": budget["flops_6nd_with_wte"],
        "flops_extended": budget["flops_extended"],
        "tq2_core_pct": budget["tq2_alignment"]["core_layer_pct"],
        "gpu": gpu_name,
        "horas_gpu": round(elapsed / 3600.0, 4),
        "tokens_por_s": round(((run_steps - start_step) * batch * SEQ_LEN) / max(1e-6, time.monotonic() - t0), 1),
        "vram_max_gb": vram_max,
        "steps_done": run_steps,
        "total_steps": total_steps,
        "row_cursor": row_cursor,
        "amp_dtype": str(amp_dtype) if use_amp else "fp32",
        "low_vram": bool(args.low_vram),
        "budget": budget,
        "config": cfg.to_dict(),
    }
    (args.out / "resumen.json").write_text(json.dumps(resumen, indent=2) + "\n", encoding="utf-8")

    # Save final resume state only if partial so completed runs stay clean
    if parcial:
        save_trainer_state(args.out / "trainer_state.pt", run_steps, row_cursor, elapsed, net, ema, opt, scaler)
    elif (args.out / "trainer_state.pt").is_file():
        (args.out / "trainer_state.pt").unlink()

    del net, ema, opt
    gc.collect()
    if device == "cuda":
        torch.cuda.empty_cache()
    return resumen


if __name__ == "__main__":
    run_training(build_parser().parse_args())
