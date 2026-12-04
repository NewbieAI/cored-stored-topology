"""Offline Dream Operators for Dream-Aligned Cored Stored Topology (DA-CST v2).

Implements the coupled offline structural operators:
  1. Probe-Driven Procrustes Deduplication (attractive force, mature modules only, counterfactual verification).
  2. Residual-Aligned Scout Wires & Bandwidth Adaptation (non-local tunneling + paired I/O pipes + safe rank grow/pinch).
  3. Call-Site Gradient-Conflict Mitosis & Residual-Triggered Provisioning (repulsive force, fresh grace period).
  4. Counterfactual Dream Bootstrap & Offline Ablation Pruning.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .cst_model import DACSTTransformer


@dataclass
class DreamConfig:
    # Operator 1: Scout wires & bandwidth adaptation
    enable_scout: bool = True
    scout_threshold: float = 0.08
    scout_rank_init: int = 4
    scout_in_rank_init: int = 4
    scout_s_init: float = 0.15
    scout_gamma_init: float = 0.25
    max_scouts_per_dream: int = 2
    max_open_per_depth: int = 3
    enable_bandwidth_adapt: bool = True
    grow_threshold: float = 0.12
    pinch_rel_threshold: float = 0.02  # relative to edge's own total pipe output norm
    close_gamma_threshold: float = 0.02

    # Bootstrap (paired calling-convention interface for consolidated Core reuse)
    bootstrap_in_rank: int = 8
    bootstrap_out_rank: int = 8

    # Operator 2: Gradient-conflict mitosis & residual provisioning
    enable_mitosis: bool = True
    conflict_cosine_threshold: float = -0.15
    nudge_lr: float = 0.015

    # Operator 3: Probe-driven Procrustes deduplication
    enable_dedup: bool = True
    dedup_min_age: int = 1
    dedup_probe_samples: int = 64
    dedup_proc_threshold: float = 0.22
    dedup_verify_threshold: float = 0.20
    dedup_max_pipe_rank: int = 8


@dataclass
class DreamReport:
    scouts_opened: List[Tuple[str, int, int, float]] = field(default_factory=list)
    ranks_grown: int = 0
    ranks_pinched: int = 0
    edges_closed: int = 0
    mitosis_splits: List[Tuple[str, int, int, float]] = field(default_factory=list)
    provisions: List[Tuple[str, int, int]] = field(default_factory=list)
    merges: List[Tuple[str, int, int, float]] = field(default_factory=list)
    ablation_pruned: List[Tuple[str, int]] = field(default_factory=list)


def _flatten_bt(x: torch.Tensor) -> torch.Tensor:
    return x.reshape(-1, x.shape[-1])


@torch.no_grad()
def _compute_residual_alignment(
    delta: torch.Tensor, y: torch.Tensor
) -> Tuple[float, float, torch.Tensor, torch.Tensor]:
    """Compute direct and top-SVD subspace alignment between residual delta and module output y."""
    d_flat = _flatten_bt(delta).float()
    y_flat = _flatten_bt(y).float()
    d_norm = d_flat.norm() + 1e-8
    y_norm = y_flat.norm() + 1e-8
    c_dir = float((d_flat * y_flat).sum().item() / (d_norm * y_norm).item())
    cross = (d_flat.transpose(0, 1) @ y_flat) / (d_norm * y_norm)
    u, s, vh = torch.linalg.svd(cross, full_matrices=False)
    sigma1 = float(s[0].item())
    v = vh.transpose(0, 1)
    return c_dir, sigma1, u.to(delta.dtype), v.to(delta.dtype)


@torch.no_grad()
def dream_scout_and_bandwidth(
    model: DACSTTransformer,
    task_id: int,
    cfg: DreamConfig,
    report: DreamReport,
    allow_consolidated_only: bool = False,
) -> None:
    """Operator 1: Open residual-aligned scout wires & adapt open pipe bandwidth."""
    topo = model.get_topology(task_id)
    buf = model.dream_buffer

    for kind in ("attn", "ffn"):
        x_buf = buf.attn_x if kind == "attn" else buf.ffn_x
        d_buf = buf.attn_d if kind == "attn" else buf.ffn_d
        core = model.get_core(kind)
        status = model.get_status(kind)
        edges = topo.get_edges(kind)

        # 1a. Bandwidth adaptation on mature open edges (age >= 1)
        if cfg.enable_bandwidth_adapt:
            for l in range(model.n_depths):
                if l not in x_buf:
                    continue
                xl = x_buf[l]
                dl = d_buf[l]
                open_indices = [k for k, e in enumerate(edges[l]) if e.is_open]
                for k in list(open_indices):
                    edge = edges[l][k]
                    if edge.age < 1:
                        continue
                    y = core[k](edge.apply_in_pipe(xl))
                    # Pinch dead rank components relative to edge's own pipe output norm
                    if edge.active_rank > 0:
                        r = edge.active_rank
                        y_flat = _flatten_bt(y)
                        pipe_total = _flatten_bt(edge.apply_out_pipe(y)).norm() + 1e-8
                        keep = torch.ones(r, dtype=torch.bool, device=y.device)
                        for j in range(r):
                            comp = (y_flat @ edge.V[:, j : j + 1]) * edge.s[j] @ edge.U[:, j : j + 1].T
                            rel = float(comp.norm().item() / pipe_total.item())
                            if rel < cfg.pinch_rel_threshold:
                                keep[j] = False
                        removed = edge.pinch_ranks(keep)
                        report.ranks_pinched += removed

                    # Close vanished edge (never close sole active edge at depth l)
                    eff_gamma = abs(float(edge.gate_value.item() * edge.gamma.item()))
                    if (
                        len(open_indices) > 1
                        and edge.active_rank == 0
                        and eff_gamma < cfg.close_gamma_threshold
                    ):
                        edge.close()
                        open_indices.remove(k)
                        report.edges_closed += 1
                        continue

                    # Grow bandwidth if orthogonal residual still aligns with y
                    if 0 < edge.active_rank < edge.r_max:
                        cur_out = edge(y)
                        dl_flat = _flatten_bt(dl)
                        cur_flat = _flatten_bt(cur_out)
                        proj_coef = (dl_flat * cur_flat).sum() / (cur_flat.pow(2).sum() + 1e-8)
                        dl_orth = dl - proj_coef.clamp(min=0.0) * cur_out
                        _, sigma1, u, v = _compute_residual_alignment(dl_orth, y)
                        if sigma1 > cfg.grow_threshold:
                            if edge.grow_rank(u[:, 0], v[:, 0], s_init=cfg.scout_s_init * 0.5):
                                report.ranks_grown += 1

        # 1b. Non-local Scout Wire Discovery on closed edges
        if not cfg.enable_scout:
            continue

        candidates: List[Tuple[float, int, int, float, float, torch.Tensor, torch.Tensor]] = []
        for l in range(model.n_depths):
            if l not in x_buf:
                continue
            n_open = sum(1 for e in edges[l] if e.is_open)
            if n_open >= cfg.max_open_per_depth:
                continue
            xl = x_buf[l]
            dl = d_buf[l]
            for k in range(len(core)):
                if edges[l][k].is_open:
                    continue
                if allow_consolidated_only and status[k] != "consolidated":
                    continue
                if not allow_consolidated_only and status[k] == "dormant":
                    continue
                y = core[k](xl)
                if float(y.norm().item()) < 1e-6:
                    continue
                c_dir, sigma1, u, v = _compute_residual_alignment(dl, y)
                score = max(abs(c_dir), sigma1)
                if score >= cfg.scout_threshold:
                    candidates.append((score, l, k, c_dir, sigma1, u, v))

        candidates.sort(key=lambda item: item[0], reverse=True)
        opened = 0
        used_depths: set[int] = set()
        for score, l, k, c_dir, sigma1, u, v in candidates:
            if opened >= cfg.max_scouts_per_dream:
                break
            if l in used_depths:
                continue
            edge = edges[l][k]
            # Always keep healthy direct bus gain alongside SVD-aligned paired pipe
            gamma_init = (1.0 if c_dir >= 0 else -1.0) * cfg.scout_gamma_init if abs(c_dir) >= 0.02 else 0.10
            if abs(c_dir) >= 0.85 * sigma1 and abs(c_dir) >= cfg.scout_threshold:
                edge.open_direct(gamma_val=gamma_init, beta_val=1.5, inhib_val=0.0, in_rank=0)
            else:
                r0 = min(cfg.scout_rank_init, edge.r_max)
                r_in = min(cfg.scout_in_rank_init, edge.r_max) if status[k] == "consolidated" else 0
                edge.open_scout(
                    u_vecs=u[:, :r0],
                    v_vecs=v[:, :r0],
                    s_init=cfg.scout_s_init,
                    gamma_init=gamma_init,
                    in_rank=r_in,
                    beta_val=1.5,
                    inhib_val=0.0,
                )
            report.scouts_opened.append((kind, l, k, round(score, 4)))
            used_depths.add(l)
            opened += 1


def dream_conflict_mitosis(
    model: DACSTTransformer,
    task_id: int,
    cfg: DreamConfig,
    report: DreamReport,
) -> None:
    """Operator 2a: Call-site gradient-conflict mitosis for shared active Core modules."""
    if not cfg.enable_mitosis:
        return
    topo = model.get_topology(task_id)
    buf = model.dream_buffer

    for kind in ("attn", "ffn"):
        x_buf = buf.attn_x if kind == "attn" else buf.ffn_x
        d_buf = buf.attn_d if kind == "attn" else buf.ffn_d
        core = model.get_core(kind)
        status = model.get_status(kind)
        edges = topo.get_edges(kind)

        sites_by_core: Dict[int, List[int]] = {}
        for l in range(model.n_depths):
            if l not in x_buf:
                continue
            for k, e in enumerate(edges[l]):
                if e.is_open and status[k] == "active":
                    sites_by_core.setdefault(k, []).append(l)

        for k, depths in sites_by_core.items():
            if len(depths) < 2:
                continue
            module = core[k]
            params = [p for p in module.parameters() if p.requires_grad]
            if not params:
                continue

            site_grads: Dict[int, torch.Tensor] = {}
            for l in depths:
                xl = x_buf[l].detach()
                dl = d_buf[l].detach()
                edge = edges[l][k]
                out = edge.execute(module, xl)
                proxy_loss = -(dl * out).sum() / xl.shape[0]
                grads = torch.autograd.grad(proxy_loss, params, retain_graph=False, allow_unused=True)
                flat = torch.cat(
                    [
                        (g.reshape(-1) if g is not None else torch.zeros_like(p).reshape(-1))
                        for g, p in zip(grads, params)
                    ]
                )
                site_grads[l] = flat.detach()

            min_cos = 1.0
            worst_pair: Optional[Tuple[int, int]] = None
            for i in range(len(depths)):
                for j in range(i + 1, len(depths)):
                    la, lb = depths[i], depths[j]
                    ga, gb = site_grads[la], site_grads[lb]
                    na, nb = ga.norm(), gb.norm()
                    if na < 1e-8 or nb < 1e-8:
                        continue
                    cos = float((ga @ gb).item() / (na * nb).item())
                    if cos < min_cos:
                        min_cos = cos
                        worst_pair = (la, lb)

            if worst_pair is None or min_cos >= cfg.conflict_cosine_threshold:
                continue

            new_slot = model.allocate_dormant_slot(kind)
            if new_slot is None:
                continue

            la, lb = worst_pair
            ga, gb = site_grads[la], site_grads[lb]
            ga_u = ga / (ga.norm() + 1e-8)
            gb_u = gb / (gb.norm() + 1e-8)

            cluster_b: List[int] = []
            for l in depths:
                gl = site_grads[l]
                gl_u = gl / (gl.norm() + 1e-8)
                if float((gl_u @ gb_u).item()) > float((gl_u @ ga_u).item()):
                    cluster_b.append(l)

            if not cluster_b or len(cluster_b) == len(depths):
                cluster_b = [lb]

            with torch.no_grad():
                core[new_slot].load_state_dict(module.state_dict())
                offset = 0
                for p_old, p_new in zip(module.parameters(), core[new_slot].parameters()):
                    numel = p_old.numel()
                    step_a = ga_u[offset : offset + numel].view_as(p_old)
                    step_b = gb_u[offset : offset + numel].view_as(p_new)
                    p_old.add_(step_a, alpha=-cfg.nudge_lr)
                    p_new.add_(step_b, alpha=-cfg.nudge_lr)
                    offset += numel

                for l in cluster_b:
                    edges[l][new_slot].copy_from(edges[l][k])
                    edges[l][new_slot].age = 0
                    edges[l][k].close()

            # Reset parent age too so parent+child both get a full waking phase to diverge
            model.get_ages(kind)[k] = 0
            model.get_ages(kind)[new_slot] = 0
            report.mitosis_splits.append((kind, k, new_slot, round(min_cos, 4)))


@torch.no_grad()
def dream_residual_provision(
    model: DACSTTransformer,
    task_id: int,
    report: DreamReport,
    kind: str,
    prefer_early_depth: bool = False,
) -> Optional[Tuple[int, int]]:
    """Operator 2b: Provision one fresh dormant Core slot at the highest-residual depth."""
    topo = model.get_topology(task_id)
    buf = model.dream_buffer
    d_buf = buf.attn_d if kind == "attn" else buf.ffn_d
    edges = topo.get_edges(kind)
    core = model.get_core(kind)
    status = model.get_status(kind)

    best_depth = -1
    best_score = -1.0
    for l in range(model.n_depths):
        if l not in d_buf:
            continue
        has_active = any(edges[l][k].is_open and status[k] == "active" for k in range(len(core)))
        if has_active:
            continue
        energy = float(d_buf[l].float().norm().item())
        if prefer_early_depth:
            energy *= 1.0 + 0.15 * (model.n_depths - 1 - l)
        if energy > best_score:
            best_score = energy
            best_depth = l

    if best_depth < 0:
        for l in range(model.n_depths):
            if l in d_buf:
                energy = float(d_buf[l].float().norm().item())
                if energy > best_score:
                    best_score = energy
                    best_depth = l
    if best_depth < 0:
        return None

    new_slot = model.allocate_dormant_slot(kind)
    if new_slot is None:
        return None

    edges[best_depth][new_slot].open_direct(gamma_val=0.8, beta_val=2.0, inhib_val=0.0, in_rank=0)
    report.provisions.append((kind, best_depth, new_slot))
    return best_depth, new_slot


@torch.no_grad()
def dream_procrustes_dedup(
    model: DACSTTransformer,
    task_id: int,
    cfg: DreamConfig,
    report: DreamReport,
    ignore_age: bool = False,
) -> None:
    """Operator 3: Probe-driven Orthogonal Procrustes deduplication with counterfactual verification."""
    if not cfg.enable_dedup:
        return
    topo = model.get_topology(task_id)
    buf = model.dream_buffer

    for kind in ("attn", "ffn"):
        x_buf = buf.attn_x if kind == "attn" else buf.ffn_x
        if not x_buf:
            continue
        core = model.get_core(kind)
        status = model.get_status(kind)
        ages = model.get_ages(kind)
        edges = topo.get_edges(kind)

        all_x = torch.cat([v for v in x_buf.values()], dim=0)
        n_avail = all_x.shape[0]
        n_real = min(cfg.dedup_probe_samples // 2, n_avail)
        perm = torch.randperm(n_avail, device=all_x.device)[:n_real]
        real_probes = all_x[perm]
        mean = real_probes.mean(dim=(0, 1), keepdim=True)
        std = real_probes.std(dim=(0, 1), keepdim=True) + 1e-4
        synth_probes = mean + std * torch.randn_like(real_probes)
        probes = torch.cat([real_probes, synth_probes], dim=0)

        active_indices = [
            k for k, s in enumerate(status) if s == "active" and (ignore_age or ages[k] >= cfg.dedup_min_age)
        ]
        target_indices = [
            k
            for k, s in enumerate(status)
            if (s == "consolidated") or (s == "active" and (ignore_age or ages[k] >= cfg.dedup_min_age))
        ]
        if len(active_indices) == 0 or len(target_indices) < 2:
            continue

        probe_outs: Dict[int, torch.Tensor] = {}
        for k in target_indices:
            probe_outs[k] = _flatten_bt(core[k](probes)).float()

        merged_away: set[int] = set()
        for j in active_indices:
            if j in merged_away:
                continue
            yj = probe_outs[j]
            yj_norm = yj.norm() + 1e-8
            if float(yj_norm.item()) < 1e-5:
                continue

            best_i = -1
            best_err = cfg.dedup_proc_threshold
            best_is_direct = False
            best_q: Optional[torch.Tensor] = None

            for i in target_indices:
                if i == j or i in merged_away:
                    continue
                yi = probe_outs[i]
                if float(yi.norm().item()) < 1e-5:
                    continue

                e_dir = float((yj - yi).norm().item() / yj_norm.item())
                a, _, bh = torch.linalg.svd(yi.transpose(0, 1) @ yj, full_matrices=False)
                q_star = a @ bh
                e_proc = float((yj - yi @ q_star).norm().item() / yj_norm.item())

                err = min(e_dir, e_proc)
                if err < best_err:
                    best_err = err
                    best_i = i
                    best_is_direct = e_dir <= e_proc + 0.03
                    best_q = q_star

            if best_i < 0 or best_q is None:
                continue

            j_depths = [l for l in range(model.n_depths) if edges[l][j].is_open]
            if not j_depths:
                model.release_slot(kind, j)
                merged_away.add(j)
                continue

            verified = True
            r_pipe = min(cfg.dedup_max_pipe_rank, model.r_max)
            if best_is_direct:
                delta_u = delta_v = delta_s = None
            else:
                u_d, s_d, vh_d = torch.linalg.svd((best_q - torch.eye(model.d_model, device=best_q.device)).T)
                delta_u = u_d[:, :r_pipe].to(probes.dtype)
                delta_s = s_d[:r_pipe].to(probes.dtype)
                delta_v = vh_d[:r_pipe, :].T.to(probes.dtype)

            for l in j_depths:
                if l not in x_buf:
                    continue
                xl = x_buf[l]
                old_out = edges[l][j].execute(core[j], xl)
                yi_l = core[best_i](edges[l][j].apply_in_pipe(xl))
                if best_is_direct:
                    approx_yj = yi_l
                else:
                    assert delta_u is not None and delta_v is not None and delta_s is not None
                    approx_yj = yi_l + (yi_l @ delta_v * delta_s) @ delta_u.T
                new_out = edges[l][j](approx_yj)
                rel_diff = float((new_out - old_out).norm().item() / (old_out.norm().item() + 1e-8))
                if rel_diff > cfg.dedup_verify_threshold:
                    verified = False
                    break

            if not verified:
                continue

            for l in j_depths:
                src_edge = edges[l][j]
                dst_edge = edges[l][best_i]
                if not dst_edge.is_open:
                    dst_edge.copy_from(src_edge)
                    if not best_is_direct and delta_u is not None and delta_v is not None and delta_s is not None:
                        dst_edge.active_rank = r_pipe
                        dst_edge.U.zero_()
                        dst_edge.V.zero_()
                        dst_edge.s.zero_()
                        dst_edge.U[:, :r_pipe].copy_(delta_u)
                        dst_edge.V[:, :r_pipe].copy_(delta_v)
                        dst_edge.s[:r_pipe].copy_(delta_s * src_edge.gamma.detach())
                else:
                    dst_edge.gamma.add_(src_edge.gamma)
                src_edge.close()

            model.release_slot(kind, j)
            merged_away.add(j)
            report.merges.append((kind, j, best_i, round(best_err, 4)))


@torch.no_grad()
def dream_ablation_prune(
    model: DACSTTransformer,
    task_id: int,
    x_eval: torch.Tensor,
    y_eval: torch.Tensor,
    report: DreamReport,
    max_acc_drop: float = 0.005,
) -> None:
    """Offline counterfactual ablation: reclaim newly active Core modules that don't hurt accuracy when inhibited."""
    model.eval()
    topo = model.get_topology(task_id)
    base_acc = float((model(x_eval, task_id=task_id).argmax(-1) == y_eval).float().mean().item())

    for kind in ("attn", "ffn"):
        status = model.get_status(kind)
        edges = topo.get_edges(kind)
        active_slots = [k for k, s in enumerate(status) if s == "active"]
        for k in active_slots:
            open_depths = [l for l in range(model.n_depths) if edges[l][k].is_open]
            if not open_depths:
                model.release_slot(kind, k)
                continue
            # Temporarily inhibit slot k
            for l in open_depths:
                edges[l][k].is_open = False
            abl_acc = float((model(x_eval, task_id=task_id).argmax(-1) == y_eval).float().mean().item())
            if base_acc - abl_acc <= max_acc_drop:
                for l in open_depths:
                    edges[l][k].close()
                model.release_slot(kind, k)
                report.ablation_pruned.append((kind, k))
                base_acc = abl_acc
            else:
                for l in open_depths:
                    edges[l][k].is_open = True


def run_dream_cycle(
    model: DACSTTransformer,
    task_id: int,
    cfg: DreamConfig,
    allow_consolidated_only_scout: bool = False,
) -> DreamReport:
    """Execute one full offline Dream Cycle in safe order: Age -> Dedup -> Scout/Bandwidth -> Mitosis."""
    report = DreamReport()
    model.tick_ages(task_id)
    dream_procrustes_dedup(model, task_id, cfg, report, ignore_age=False)
    dream_scout_and_bandwidth(
        model, task_id, cfg, report, allow_consolidated_only=allow_consolidated_only_scout
    )
    dream_conflict_mitosis(model, task_id, cfg, report)
    model.dream_buffer.clear()
    return report


def bootstrap_topology_from_consolidated(
    model: DACSTTransformer,
    task_id: int,
    x_batch: torch.Tensor,
    y_batch: torch.Tensor,
    cfg: DreamConfig,
    top_k_per_depth: int = 2,
) -> DreamReport:
    """Offline counterfactual perturbation + residual-alignment bootstrap onto the consolidated Core.

    At each depth l, perturbs the topology with each consolidated Core module to measure BOTH
    its direct counterfactual loss drop and its SVD residual alignment, then opens the top-k
    modules with paired calling-convention pipes (direct bus gain + low-rank I/O alignment).
    """
    report = DreamReport()
    topo = model.get_topology(task_id)
    was_training = model.training
    model.train()

    for l in range(model.n_depths):
        model.dream_buffer.clear()
        model.set_capture_dream(True)
        model.zero_grad(set_to_none=True)
        logits = model(x_batch, task_id=task_id)
        base_loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), y_batch.reshape(-1))
        base_loss.backward()
        model.set_capture_dream(False)
        base_loss_val = float(base_loss.detach().item())

        with torch.no_grad():
            for kind in ("attn", "ffn"):
                x_buf = model.dream_buffer.attn_x if kind == "attn" else model.dream_buffer.ffn_x
                d_buf = model.dream_buffer.attn_d if kind == "attn" else model.dream_buffer.ffn_d
                if l not in x_buf:
                    continue
                xl, dl = x_buf[l], d_buf[l]
                core = model.get_core(kind)
                status = model.get_status(kind)
                edges = topo.get_edges(kind)

                scored: List[Tuple[float, int, float, float, torch.Tensor, torch.Tensor]] = []
                for k, st in enumerate(status):
                    if st != "consolidated":
                        continue
                    y = core[k](xl)
                    if float(y.norm().item()) < 1e-6:
                        continue
                    c_dir, sigma1, u, v = _compute_residual_alignment(dl, y)

                    # Counterfactual perturbation probe: test direct +/-0.5 injection
                    best_drop = 0.0
                    best_sign = 1.0 if c_dir >= 0 else -1.0
                    for sgn in (1.0, -1.0):
                        edges[l][k].open_direct(gamma_val=sgn * 0.5, beta_val=2.0, inhib_val=0.0)
                        test_logits = model(x_batch, task_id=task_id)
                        test_loss = float(
                            F.cross_entropy(test_logits.reshape(-1, test_logits.shape[-1]), y_batch.reshape(-1)).item()
                        )
                        edges[l][k].close()
                        drop = base_loss_val - test_loss
                        if drop > best_drop:
                            best_drop = drop
                            best_sign = sgn

                    combined = max(abs(c_dir), sigma1) + 2.0 * max(0.0, best_drop)
                    scored.append((combined, k, best_sign, sigma1, u, v))

                scored.sort(key=lambda item: item[0], reverse=True)
                for score, k, best_sign, sigma1, u, v in scored[:top_k_per_depth]:
                    edge = edges[l][k]
                    r_out = min(cfg.bootstrap_out_rank, edge.r_max)
                    r_in = min(cfg.bootstrap_in_rank, edge.r_max)
                    edge.open_scout(
                        u_vecs=u[:, :r_out],
                        v_vecs=v[:, :r_out],
                        s_init=0.15,
                        gamma_init=best_sign * 0.35,
                        in_rank=r_in,
                        beta_val=1.5,
                        inhib_val=0.0,
                    )
                    report.scouts_opened.append((kind, l, k, round(score, 4)))

    model.zero_grad(set_to_none=True)
    model.dream_buffer.clear()
    if not was_training:
        model.eval()
    return report
