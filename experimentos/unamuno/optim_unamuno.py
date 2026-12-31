"""NorMuon V4 + decoupled AdamW (optional 8-bit sparse tables) + CPU-pinned EMA for Unamuno.

Hardware-aware defaults:
- CUDA SM80+: BF16 Newton-Schulz (fast Tensor Cores) + fused AdamW.
- CUDA Turing SM75 (RTX 2060S 8 GB) & CPU: FP32 Newton-Schulz (zero BF16 emulation penalty).
- low_vram=True: FP16 NorMuon momentum buffers + optional bitsandbytes AdamW8bit for
  sparse lookup tables (automatic fallback to standard AdamW when unavailable) + CPU EMA.

Author: Ricardo Heredia Alessandrello
License: Apache-2.0
"""
from __future__ import annotations

import math
from typing import Any

import torch
from torch import nn


def _has_bnb_8bit() -> bool:
    try:
        import bitsandbytes as bnb  # noqa: F401
        return True
    except Exception:
        return False


class WeightEMA:
    """Exponential moving average of model weights, defaulting to CPU shadow storage."""

    def __init__(self, model: nn.Module, rate: float = 0.002, on_cpu: bool = True) -> None:
        self.rate = float(rate)
        self.on_cpu = bool(on_cpu)
        self.shadow: dict[str, torch.Tensor] = {}
        for k, v in model.state_dict().items():
            ck = k.replace("._orig_mod.", ".")
            t = v.detach().float()
            if self.on_cpu:
                self.shadow[ck] = t.cpu().clone()
            else:
                self.shadow[ck] = t.clone()

    @torch.no_grad()
    def update(self, model: nn.Module, step: int) -> None:
        alpha = max(1.0 / max(1, step), self.rate)
        one_minus = 1.0 - alpha
        for k, v in model.state_dict().items():
            ck = k.replace("._orig_mod.", ".")
            if ck not in self.shadow:
                t = v.detach().float()
                self.shadow[ck] = t.cpu().clone() if self.on_cpu else t.clone()
                continue
            dst = self.shadow[ck]
            if v.is_floating_point():
                src = v.detach().float()
                if self.on_cpu and src.is_cuda:
                    src = src.cpu()
                dst.mul_(one_minus).add_(src, alpha=alpha)
            else:
                src = v.detach().cpu() if self.on_cpu else v.detach()
                dst.copy_(src)

    def export_state_dict(self, model: nn.Module) -> dict[str, torch.Tensor]:
        out: dict[str, torch.Tensor] = {}
        for k, v in model.state_dict().items():
            ck = k.replace("._orig_mod.", ".")
            out[ck] = self.shadow[ck].detach().cpu().to(v.dtype)
        return out

    def state_dict(self) -> dict[str, Any]:
        return {
            "rate": self.rate,
            "on_cpu": self.on_cpu,
            "shadow": {k: v.detach().cpu() for k, v in self.shadow.items()},
        }

    def load_state_dict(self, sd: dict[str, Any]) -> None:
        if "shadow" in sd:
            self.rate = float(sd.get("rate", self.rate))
            data = sd["shadow"]
        else:
            data = sd
        for k, v in data.items():
            if k in self.shadow:
                self.shadow[k].copy_(v.to(self.shadow[k].device, dtype=self.shadow[k].dtype))
            else:
                self.shadow[k] = v.cpu().clone() if self.on_cpu else v.clone()


class NorMuonUnamuno:
    """NorMuon (NS=5 trunk 2D, NS=3 routed 3D experts) + decoupled AdamW + WSD 1-sqrt."""

    def __init__(
        self,
        model: nn.Module,
        batch: int = 160,
        lr_matrix: float = 0.017,
        lr_tokens: float = 0.009,
        lr_lex: float = 0.008,
        lr_head: float = 0.0020,
        lr_scalar: float = 0.008,
        lr_router: float = 0.0025,
        wd_matrix: float = 0.02,
        wd_tokens: float = 0.0,
        wd_lex: float = 0.0,
        wd_head: float = 0.02,
        normuon_beta2: float = 0.95,
        normuon_power: float = 0.25,
        cautious_wd: bool = True,
        ns_trunk: int = 5,
        ns_experts: int = 3,
        warmup: int = 30,
        ramp: int = 400,
        decay_frac: float = 0.40,
        decay_shape: str = "sqrt",
        floor: float = 0.005,
        low_vram: bool = False,
        use_8bit_tables: bool = False,
    ) -> None:
        self.batch = int(batch)
        self.lr_matrix = float(lr_matrix)
        self.wd_matrix = float(wd_matrix)
        self.normuon_beta2 = float(normuon_beta2)
        self.normuon_power = float(normuon_power)
        self.cautious_wd = bool(cautious_wd)
        self.ns_trunk = int(ns_trunk)
        self.ns_experts = int(ns_experts)
        self.warmup = int(warmup)
        self.ramp = int(ramp)
        self.decay_frac = float(decay_frac)
        self.decay_shape = str(decay_shape)
        self.floor = float(floor)
        self.low_vram = bool(low_vram)

        first_p = next(model.parameters())
        self.use_cuda = first_p.is_cuda
        if self.use_cuda:
            cap = torch.cuda.get_device_capability(first_p.device)
            self.ns_dtype = torch.bfloat16 if cap[0] >= 8 else torch.float32
        else:
            self.ns_dtype = torch.float32
        self.buf_dtype = torch.float16 if (self.low_vram and self.use_cuda) else torch.float32

        # Group 2D trunk matrices by (m, n, reduce_dim)
        self.groups_2d: dict[tuple[int, int, int], list[nn.Parameter]] = {}
        self.params_3d: list[tuple[nn.Parameter, int]] = []
        adam_dense_buckets: dict[tuple[float, float], list[nn.Parameter]] = {}
        adam_table_params: list[nn.Parameter] = []

        seen: set[int] = set()
        for raw_name, p in model.named_parameters():
            if not p.requires_grad or id(p) in seen:
                continue
            seen.add(id(p))
            name = raw_name.replace("._orig_mod.", ".")

            is_moe_3d = p.ndim == 3 and (name.endswith(".w_up") or name.endswith(".w_down"))
            is_trunk_2d = (
                p.ndim == 2
                and name.startswith("layers.")
                and any(
                    name.endswith(s)
                    for s in (
                        ".q_proj.weight",
                        ".k_proj.weight",
                        ".v_proj.weight",
                        ".o_proj.weight",
                        ".shared_ffn.up.weight",
                        ".shared_ffn.down.weight",
                    )
                )
            )

            if is_moe_3d:
                # w_up: [E, D, H] -> reduce col-out (-1); w_down: [E, H, D] -> reduce row-in (-2)
                rdim = -1 if name.endswith(".w_up") else -2
                self.params_3d.append((p, rdim))
            elif is_trunk_2d:
                rdim = -2 if name.endswith(".up.weight") else -1
                self.groups_2d.setdefault((p.shape[0], p.shape[1], rdim), []).append(p)
            elif "lex_v6_embs." in name or "post_engram.embs." in name:
                adam_table_params.append(p)
            elif name == "tokens.weight":
                adam_dense_buckets.setdefault((lr_tokens, wd_tokens), []).append(p)
            elif "router.weight" in name:
                adam_dense_buckets.setdefault((lr_router, 0.0), []).append(p)
            elif (
                p.ndim != 2
                or "canon_" in name
                or "dw_weight" in name
                or "spline_coeff" in name
                or "gate" in name
                or name in ("ptr_dist_bias", "ptr_lex_bias_h", "unet_scales")
            ):
                adam_dense_buckets.setdefault((lr_scalar, 0.0), []).append(p)
            else:
                adam_dense_buckets.setdefault((lr_head, wd_head), []).append(p)

        beta2 = 0.96 ** (batch / 100.0)
        dense_groups = [
            {"params": ps, "lr": lr, "peak": lr, "weight_decay": wd}
            for (lr, wd), ps in adam_dense_buckets.items()
        ]
        self.adam_dense = torch.optim.AdamW(
            dense_groups,
            betas=(0.9, beta2),
            eps=1e-8,
            fused=self.use_cuda,
        )

        # Sparse lookup table optimizer: optional 8-bit AdamW on CUDA
        self.adam_tables_is_8bit = False
        if adam_table_params:
            tables_on_cuda = adam_table_params[0].is_cuda
            can_8bit = use_8bit_tables and tables_on_cuda and _has_bnb_8bit()
            if can_8bit:
                import bitsandbytes as bnb

                self.adam_tables = bnb.optim.AdamW8bit(
                    [{"params": adam_table_params, "lr": lr_lex, "peak": lr_lex, "weight_decay": wd_lex}],
                    betas=(0.9, beta2),
                    eps=1e-8,
                )
                self.adam_tables_is_8bit = True
            else:
                self.adam_tables = torch.optim.AdamW(
                    [{"params": adam_table_params, "lr": lr_lex, "peak": lr_lex, "weight_decay": wd_lex}],
                    betas=(0.9, beta2),
                    eps=1e-8,
                    fused=tables_on_cuda,
                )
        else:
            self.adam_tables = None

        self.buffers_2d = [
            ps[0].new_zeros(len(ps), m, n, dtype=self.buf_dtype)
            for (m, n, _), ps in self.groups_2d.items()
        ]
        self.v_2d = [
            ps[0].new_zeros(
                len(ps),
                1 if rdim == -2 else m,
                1 if rdim == -1 else n,
                dtype=torch.float32,
            )
            for (m, n, rdim), ps in self.groups_2d.items()
        ]
        self.buffers_3d = [
            torch.zeros(p.shape, device=p.device, dtype=self.buf_dtype)
            for p, _ in self.params_3d
        ]
        self.v_3d = [
            p.new_zeros(
                p.shape[0],
                1 if rdim == -2 else p.shape[1],
                1 if rdim == -1 else p.shape[2],
                dtype=torch.float32,
            )
            for p, rdim in self.params_3d
        ]

    def step_flops(self) -> int:
        """Exact Newton-Schulz FLOPs per optimizer step (NS=5 trunk, NS=3 all 3D experts)."""
        tot = 0
        for (m, n, _), ps in self.groups_2d.items():
            a, b = min(m, n), max(m, n)
            tot += 2 * self.ns_trunk * len(ps) * (a * a) * (2 * b + a)
        for p, _ in self.params_3d:
            e, m, n = p.shape
            a, b = min(m, n), max(m, n)
            tot += 2 * self.ns_experts * e * (a * a) * (2 * b + a)
        return tot

    def total_flops(self, steps: int) -> int:
        return int(self.step_flops()) * int(steps)

    def zero_grad(self, set_to_none: bool = True) -> None:
        self.adam_dense.zero_grad(set_to_none=set_to_none)
        if self.adam_tables is not None:
            self.adam_tables.zero_grad(set_to_none=set_to_none)
        for ps in self.groups_2d.values():
            for p in ps:
                p.grad = None
        for p, _ in self.params_3d:
            p.grad = None

    def _newton_schulz(self, grad: torch.Tensor, steps: int) -> torch.Tensor:
        m, n = grad.shape[-2], grad.shape[-1]
        x = grad.float()
        x = x / (x.norm(dim=(-2, -1), keepdim=True) + 1e-7)
        x = x.to(self.ns_dtype)
        transposed = m > n
        if transposed:
            x = x.mT
        for _ in range(steps):
            a = x @ x.mT
            b = torch.baddbmm(a, a, a, beta=-4.775, alpha=2.0315)
            x = torch.baddbmm(x, b, x, beta=3.4445)
        return (x.mT if transposed else x).float()

    def _apply_normuon(self, upd: torch.Tensor, v_buf: torch.Tensor, rdim: int) -> torch.Tensor:
        orig_rms = upd.pow(2).mean(dim=(-2, -1), keepdim=True).sqrt()
        v_buf.lerp_(upd.pow(2).mean(dim=rdim, keepdim=True), 1.0 - self.normuon_beta2)
        scaled = upd * v_buf.clamp_min(1e-10).pow(-self.normuon_power)
        new_rms = scaled.pow(2).mean(dim=(-2, -1), keepdim=True).sqrt()
        return scaled * (orig_rms / (new_rms + 1e-7))

    def schedule_scale(self, step_idx: int, total_steps: int) -> float:
        warm = min((step_idx + 1) / max(1, self.warmup), 1.0)
        if step_idx < self.warmup:
            return warm
        decay_steps = max(1, int(round(total_steps * self.decay_frac)))
        decay_start = max(self.warmup, total_steps - decay_steps)
        if step_idx < decay_start:
            return 1.0
        prog = min(1.0, (step_idx - decay_start) / max(1, total_steps - 1 - decay_start))
        if self.decay_shape == "sqrt":
            rem = 1.0 - math.sqrt(prog)
        elif self.decay_shape == "cosine":
            rem = 0.5 * (1.0 + math.cos(math.pi * prog))
        else:
            rem = 1.0 - prog
        return self.floor + (1.0 - self.floor) * rem

    @torch.no_grad()
    def step(self, step_idx: int, total_steps: int) -> float:
        scale = self.schedule_scale(step_idx, total_steps)
        for pg in self.adam_dense.param_groups:
            pg["lr"] = pg["peak"] * scale
        self.adam_dense.step()

        if self.adam_tables is not None:
            for pg in self.adam_tables.param_groups:
                pg["lr"] = pg["peak"] * scale
            self.adam_tables.step()

        beta = min(0.95, 0.85 + 0.10 * (step_idx / max(1, self.ramp)))
        lr = self.lr_matrix * scale

        for buf, v_buf, ((m, n, rdim), ps) in zip(
            self.buffers_2d, self.v_2d, self.groups_2d.items(), strict=True
        ):
            grads = [p.grad.float() if p.grad is not None else torch.zeros_like(p, dtype=torch.float32) for p in ps]
            g_stack = torch.stack(grads, dim=0)
            b_fp32 = buf.float()
            b_fp32.lerp_(g_stack, 1.0 - beta)
            nesterov = g_stack.lerp(b_fp32, beta)
            buf.copy_(b_fp32.to(buf.dtype))
            upd = self._newton_schulz(nesterov, steps=self.ns_trunk)
            upd = self._apply_normuon(upd, v_buf, rdim)
            shape_scale = max(1.0, (m / n) ** 0.5)
            upd_list = upd.unbind(0)
            if self.cautious_wd and self.wd_matrix > 0.0:
                for p, u in zip(ps, upd_list, strict=True):
                    mask = ((u * p.float()) > 0).to(p.dtype)
                    p.add_(p * mask, alpha=-self.wd_matrix * lr)
                    p.add_(u.to(p.dtype), alpha=-lr * shape_scale)
            else:
                if self.wd_matrix > 0.0:
                    torch._foreach_mul_(ps, 1.0 - self.wd_matrix * lr)
                torch._foreach_add_(ps, [u.to(p.dtype) for p, u in zip(ps, upd_list)], alpha=-lr * shape_scale)

        for (p, rdim), buf, v_buf in zip(self.params_3d, self.buffers_3d, self.v_3d, strict=True):
            if p.grad is None:
                continue
            g_fp32 = p.grad.float()
            b_fp32 = buf.float()
            b_fp32.lerp_(g_fp32, 1.0 - beta)
            nesterov = g_fp32.lerp(b_fp32, beta)
            buf.copy_(b_fp32.to(buf.dtype))
            upd = self._newton_schulz(nesterov, steps=self.ns_experts)
            upd = self._apply_normuon(upd, v_buf, rdim)
            # 3D MoE weights have layout [E, in_dim, out_dim]
            shape_scale = max(1.0, (p.shape[2] / p.shape[1]) ** 0.5)
            if self.cautious_wd and self.wd_matrix > 0.0:
                mask = ((upd * p.float()) > 0).to(p.dtype)
                p.add_(p * mask, alpha=-self.wd_matrix * lr)
            elif self.wd_matrix > 0.0:
                p.mul_(1.0 - self.wd_matrix * lr)
            p.add_(upd.to(p.dtype), alpha=-lr * shape_scale)

        return lr

    def state_dict(self) -> dict[str, Any]:
        return {
            "adam_dense": self.adam_dense.state_dict(),
            "adam_tables": self.adam_tables.state_dict() if self.adam_tables is not None else None,
            "adam_tables_is_8bit": self.adam_tables_is_8bit,
            "buffers_2d": [b.detach().cpu() for b in self.buffers_2d],
            "v_2d": [v.detach().cpu() for v in self.v_2d],
            "buffers_3d": [b.detach().cpu() for b in self.buffers_3d],
            "v_3d": [v.detach().cpu() for v in self.v_3d],
        }

    def load_state_dict(self, sd: dict[str, Any], device: str | torch.device | None = None) -> None:
        self.adam_dense.load_state_dict(sd["adam_dense"])
        if self.adam_tables is not None and sd.get("adam_tables") is not None:
            self.adam_tables.load_state_dict(sd["adam_tables"])
        for dst, src in zip(self.buffers_2d, sd["buffers_2d"], strict=True):
            dst.copy_(src.to(device or dst.device, dtype=dst.dtype))
        for dst, src in zip(self.v_2d, sd["v_2d"], strict=True):
            dst.copy_(src.to(device or dst.device, dtype=dst.dtype))
        for dst, src in zip(self.buffers_3d, sd["buffers_3d"], strict=True):
            dst.copy_(src.to(device or dst.device, dtype=dst.dtype))
        for dst, src in zip(self.v_3d, sd["v_3d"], strict=True):
            dst.copy_(src.to(device or dst.device, dtype=dst.dtype))
