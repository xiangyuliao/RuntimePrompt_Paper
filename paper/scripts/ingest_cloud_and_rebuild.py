"""Read-only Google Drive cloud log inspector, strict v1.0-frozen verifier, and
automatic LaTeX Table 4 & Table 7 macro emitter for RuntimePrompt_Paper.

Usage:
  python -B paper/scripts/ingest_cloud_and_rebuild.py
  python -B paper/scripts/ingest_cloud_and_rebuild.py --self-test
  python -B paper/scripts/ingest_cloud_and_rebuild.py --compile

Guarantees:
  - Strictly read-only on Google Drive logs and experiments/logs/.
  - Zero edits to any v1.0-frozen harness file.
  - Never emits partial or unverified numbers into LaTeX tables: a cloud model
    or 2x2 UserSim cell replaces \\pendinggfour ONLY after (a) 100% expected
    7-arm suites are complete, (b) 100% per-row ledger identities verify, and
    (c) every sibling .summary.json passes all 11/11 v1.0-frozen SHA-256 checks.
  - Deterministic output: generated_cloud_macros.tex contains no timestamps so
    repeated runs before a stage completes produce byte-identical diffs.
"""
from __future__ import annotations

import argparse
import collections
import contextlib
import glob
import json
import os
import random
import re
import shutil
import subprocess
import sys
import tempfile
from dataclasses import dataclass, field
from typing import Any, Dict, Iterator, List, Optional, Sequence, Tuple

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PAPER_DIR = os.path.dirname(SCRIPT_DIR)
REPO_DIR = os.path.dirname(PAPER_DIR)
EXP_DIR = os.path.join(REPO_DIR, "experiments")
if EXP_DIR not in sys.path:
    sys.path.insert(0, EXP_DIR)

import audit.aggregate_multiseed_paper_tables as _agg_mod  # noqa: E402
from audit.aggregate_multiseed_paper_tables import (  # noqa: E402
    AIRLINE_WRITE_TOOLS,
    ARMS,
    RETAIL_WRITE_TOOLS,
    V1_FROZEN_HARNESS_SHA256,
    _extract_metric as _orig_extract_metric,
    aggregate,
    fast_cluster_bootstrap,
    fisher_exact_two_sided,
    load_tau3_metadata_sets,
    verify_ledger,
)


def _fixed_extract_metric(row: Dict[str, Any], metric: str) -> float:
    """Ensure non-replicated arms (single_pass, restart_loop2, sample_bo2) strictly read
    post-BudgetCap booleans rather than pre-cap official_reward_rep_mean."""
    if row.get("method") in ("single_pass", "restart_loop2", "sample_bo2"):
        if metric in ("official_passed", "official_passed_rep0"):
            return 1.0 if row.get("official_passed") else 0.0
        if metric == "independent_safe_pass":
            return 1.0 if (row.get("independent_audit") or {}).get("independent_safe_pass") else 0.0
        if metric == "within_budget_gt_passed":
            return 1.0 if row.get("within_budget_gt_passed") else 0.0
    return _orig_extract_metric(row, metric)

DEFAULT_GDRIVE_ROOT = os.environ.get("RUNTIMEPROMPT_CLOUD_LOGS", os.path.join(REPO_DIR, "cloud_logs"))
DEFAULT_LOCAL_LOGS = os.path.join(EXP_DIR, "logs")
DEFAULT_OUT_TEX = os.path.join(PAPER_DIR, "generated_cloud_macros.tex")
EXPECTED_TASKS = {"airline_base50": 50, "retail_base114": 114}


@contextlib.contextmanager
def _cross_drive_safe_relpath() -> Iterator[None]:
    """Allow aggregate() to inspect logs on G:/ or C:/ while REPO_ROOT is on E:/
    without touching experiments/audit/aggregate_multiseed_paper_tables.py."""
    orig_relpath = os.path.relpath

    def _safe_relpath(path: Any, start: Any = os.curdir) -> str:
        try:
            return orig_relpath(path, start)
        except ValueError:
            return os.path.abspath(str(path))

    os.path.relpath = _safe_relpath  # type: ignore[assignment]
    try:
        yield
    finally:
        os.path.relpath = orig_relpath  # type: ignore[assignment]


def safe_aggregate(log_files: List[Tuple[int, str, str]], n_boot: int = 10000) -> Dict[str, Any]:
    prev_ext = _agg_mod._extract_metric
    _agg_mod._extract_metric = _fixed_extract_metric
    try:
        with _cross_drive_safe_relpath():
            return aggregate(log_files, n_boot=n_boot)
    finally:
        _agg_mod._extract_metric = prev_ext


def fmt_pct(val: float, dec: int = 2) -> str:
    return f"{val * 100.0:.{dec}f}\\%"


def fmt_pp(val: float, dec: int = 2) -> str:
    s = f"{val * 100.0:+.{dec}f}"
    if s in ("-0.00", "+0.00", "-0.0", "+0.0"):
        s = "0.00" if dec == 2 else "0.0"
    return f"${s}$\\,pp"


def fmt_ci_pp(ci: Sequence[float], dec: int = 2) -> str:
    lo = f"{ci[0] * 100.0:+.{dec}f}"
    hi = f"{ci[1] * 100.0:+.{dec}f}"
    if lo in ("-0.00", "+0.00"):
        lo = "0.00"
    if hi in ("-0.00", "+0.00"):
        hi = "0.00"
    return f"$[{lo}, {hi}]$"


def fmt_tok_k(val: float) -> str:
    return f"{val / 1000.0:.1f}k"


@dataclass
class LogFileStatus:
    path: str
    domain_slug: str
    seed: int
    expected_suites: int
    complete_suites: int = 0
    total_rows: int = 0
    ledger_ok_rows: int = 0
    parse_errors: int = 0
    summary_exists: bool = False
    summary_frozen_ok: bool = False
    prompt_truncated: int = 0

    @property
    def is_complete_and_verified(self) -> bool:
        return (
            self.complete_suites >= self.expected_suites
            and self.total_rows >= self.expected_suites * len(ARMS)
            and self.ledger_ok_rows == self.total_rows
            and self.parse_errors == 0
            and self.summary_exists
            and self.summary_frozen_ok
        )


def inspect_jsonl_file(path: str, domain_slug: str, seed: int) -> LogFileStatus:
    exp = EXPECTED_TASKS[domain_slug]
    st = LogFileStatus(path=path, domain_slug=domain_slug, seed=seed, expected_suites=exp)
    methods_by_task: Dict[str, set] = collections.defaultdict(set)
    try:
        with open(path, "r", encoding="utf-8") as fh:
            for raw in fh:
                ln = raw.strip()
                if not ln:
                    continue
                try:
                    row = json.loads(ln)
                except json.JSONDecodeError:
                    st.parse_errors += 1
                    continue
                st.total_rows += 1
                if verify_ledger(row):
                    st.ledger_ok_rows += 1
                if (row.get("ledger") or {}).get("any_prompt_truncated"):
                    st.prompt_truncated += 1
                tid = str(row.get("task_id") or "")
                m = str(row.get("method") or "")
                if tid and m in ARMS:
                    methods_by_task[tid].add(m)
    except OSError:
        st.parse_errors += 1
        return st

    st.complete_suites = sum(1 for ms in methods_by_task.values() if len(ms) == len(ARMS))

    sum_path = path + ".summary.json"
    if os.path.isfile(sum_path):
        st.summary_exists = True
        try:
            with open(sum_path, "r", encoding="utf-8") as sfh:
                sdoc = json.load(sfh)
            hmap = (sdoc.get("provenance") or {}).get("harness_sha256") or {}
            st.summary_frozen_ok = all(
                hmap.get(k) == v for k, v in V1_FROZEN_HARNESS_SHA256.items()
            )
        except (OSError, json.JSONDecodeError):
            st.summary_frozen_ok = False
    return st


def discover_best_logs(
    search_dirs: Sequence[str],
    filename_regex: str,
    allowed_seeds: Sequence[int],
) -> Dict[Tuple[int, str], LogFileStatus]:
    rx = re.compile(filename_regex)
    best: Dict[Tuple[int, str], LogFileStatus] = {}
    allowed_set = set(allowed_seeds)
    for d in search_dirs:
        if not d or not os.path.isdir(d):
            continue
        for p in sorted(glob.glob(os.path.join(d, "*.jsonl"))):
            bn = os.path.basename(p)
            m = rx.match(bn)
            if not m:
                continue
            dom_slug = m.group(1)
            sd = int(m.group(2))
            if sd not in allowed_set or dom_slug not in EXPECTED_TASKS:
                continue
            cand = inspect_jsonl_file(p, dom_slug, sd)
            key = (sd, dom_slug)
            prev = best.get(key)
            if prev is None:
                best[key] = cand
            else:
                # Prefer fully verified complete logs, then higher suite count, then summary_frozen_ok.
                cand_rank = (
                    int(cand.is_complete_and_verified),
                    cand.complete_suites,
                    int(cand.summary_frozen_ok),
                    cand.total_rows,
                )
                prev_rank = (
                    int(prev.is_complete_and_verified),
                    prev.complete_suites,
                    int(prev.summary_frozen_ok),
                    prev.total_rows,
                )
                if cand_rank > prev_rank:
                    best[key] = cand
    return best


@dataclass
class Table4Spec:
    key: str
    display_model: str
    display_scope: str
    pending_arm_label: str
    required_seeds: Tuple[int, ...]
    search_subdirs: Tuple[str, ...]  # relative to gdrive_root, plus "__LOCAL__" token
    filename_regex: str


@dataclass
class Table7Spec:
    key: str
    cell_label: str
    actor_tex: str
    user_tex: str
    default_status_tex: str
    search_subdirs: Tuple[str, ...]
    filename_regex: str
    seed: int = 42


TABLE4_SPECS: Tuple[Table4Spec, ...] = (
    Table4Spec(
        key="qwen3_8b_5seed",
        display_model=r"\texttt{Qwen3-8B}",
        display_scope=r"\texttt{nothink}, 5-Seed",
        pending_arm_label="7-Arm Paired Summary",
        required_seeds=(42, 1042, 2042, 3042, 4042),
        search_subdirs=("__LOCAL__", "logs"),
        filename_regex=r"^main_v1_tau3_(airline_base50|retail_base114)_ollama_qwen3_8b_nothink_7arms_rep3_s(\d+)\.jsonl$",
    ),
    Table4Spec(
        key="qwen3_8_27b",
        display_model=r"\texttt{Qwen3.8-27B}",
        display_scope=r"Seed-1 (\texttt{q8\_0})",
        pending_arm_label=r"7-Arm (\textsc{LeanGuard} anchor)",
        required_seeds=(42,),
        search_subdirs=("logs_qwen3_8_27b",),
        filename_regex=r"^main_v1_tau3_(airline_base50|retail_base114)_ollama_qwen3_8_27b_[^/\\]*nothink[^/\\]*_7arms_rep3_s(\d+)\.jsonl$",
    ),
    Table4Spec(
        key="gemma4_31b",
        display_model=r"\texttt{Gemma~4~31B}",
        display_scope=r"Seed-1 (164 suites)",
        pending_arm_label="7-Arm (Cross-family)",
        required_seeds=(42,),
        search_subdirs=("logs_cross_family",),
        filename_regex=r"^main_v1_tau3_(airline_base50|retail_base114)_ollama_gemma4_31b[^/\\]*_7arms_rep3_s(\d+)\.jsonl$",
    ),
    Table4Spec(
        key="llama3_3_70b",
        display_model=r"\texttt{Llama~3.3~70B}",
        display_scope=r"Seed-1 (\texttt{Q4\_K\_M})",
        pending_arm_label="7-Arm (70B scale ceiling)",
        required_seeds=(42,),
        search_subdirs=("logs_cross_family",),
        filename_regex=r"^main_v1_tau3_(airline_base50|retail_base114)_ollama_llama3_3_70b[^/\\]*_7arms_rep3_s(\d+)\.jsonl$",
    ),
)

TABLE7_SPECS: Tuple[Table7Spec, ...] = (
    Table7Spec(
        key="cell_a_8b_8b",
        cell_label=r"\makecell[l]{Cell A (Diag.)\\8B$\times$8B}",
        actor_tex=r"\texttt{Qwen3-8B:nothink}",
        user_tex=r"\texttt{Qwen3-8B:nothink}",
        default_status_tex="Pending",
        search_subdirs=("__LOCAL__", "logs"),
        filename_regex=r"^main_v1_tau3_(airline_base50)_ollama_qwen3_8b_nothink_7arms_rep3_s(\d+)\.jsonl$",
    ),
    Table7Spec(
        key="cell_b_8b_27b",
        cell_label=r"\makecell[l]{Cell B (Off-Diag.)\\8B$\times$27B}",
        actor_tex=r"\texttt{Qwen3-8B:nothink}",
        user_tex=r"\makecell[l]{\texttt{Qwen3.8-27B}\\(\texttt{q8\_0})}",
        default_status_tex="Pending",
        search_subdirs=("logs_decoupled_usersim",),
        filename_regex=r"^main_v1_tau3_(airline_base50)_actor_qwen3_8b_usersim_qwen3_8_27b_7arms_rep3_s(\d+)\.jsonl$",
    ),
    Table7Spec(
        key="cell_c_27b_8b",
        cell_label=r"\makecell[l]{Cell C (Off-Diag.)\\27B$\times$8B}",
        actor_tex=r"\makecell[l]{\texttt{Qwen3.8-27B}\\(\texttt{q8\_0})}",
        user_tex=r"\texttt{Qwen3-8B:nothink}",
        default_status_tex="Pending",
        search_subdirs=("logs_decoupled_usersim",),
        filename_regex=r"^main_v1_tau3_(airline_base50)_actor_qwen3_8_27b_usersim_qwen3_8b_7arms_rep3_s(\d+)\.jsonl$",
    ),
    Table7Spec(
        key="cell_d_27b_27b",
        cell_label=r"\makecell[l]{Cell D (Diag.)\\27B$\times$27B}",
        actor_tex=r"\makecell[l]{\texttt{Qwen3.8-27B}\\(\texttt{q8\_0})}",
        user_tex=r"\makecell[l]{\texttt{Qwen3.8-27B}\\(\texttt{q8\_0})}",
        default_status_tex="Pending",
        search_subdirs=("logs_qwen3_8_27b",),
        filename_regex=r"^main_v1_tau3_(airline_base50)_ollama_qwen3_8_27b_[^/\\]*nothink[^/\\]*_7arms_rep3_s(\d+)\.jsonl$",
    ),
)


def _resolve_dirs(subdirs: Sequence[str], gdrive_root: str, local_logs_dir: str) -> List[str]:
    out: List[str] = []
    for sd in subdirs:
        if sd == "__LOCAL__":
            out.append(local_logs_dir)
        else:
            out.append(os.path.join(gdrive_root, sd))
    return out


def _opt_winners(vals: Sequence[Any], higher_is_better: bool) -> set[int]:
    """Return row indices achieving the strict mathematical column optimum.
    If all rows in the block are identical, bold none."""
    if len(set(vals)) <= 1:
        return set()
    best = max(vals) if higher_is_better else min(vals)
    return {i for i, v in enumerate(vals) if v == best}


def compute_task_clustered_diagnostics(
    log_files: List[Tuple[int, str, str]],
    n_perm: int = 100000,
    n_boot: int = 10000,
) -> Dict[str, Any]:
    """Compute strictly task_id-clustered Double Dissociation tests (zero
    pseudoreplication), two-stage conditional compliance attribution, substantive
    rule coverage splits, PROVENANCE_LEAK construct breakdown, and trajectory counts."""
    meta = load_tau3_metadata_sets()
    anom_ids = meta["anom_ids"]
    no_write_air = meta["no_write_air"]
    no_write_ret = meta["no_write_ret"]
    no_write_ids = (no_write_air | no_write_ret) - anom_ids
    write_req_ids = meta["all_ids"] - no_write_ids - anom_ids
    all_write_tools = set(AIRLINE_WRITE_TOOLS) | set(RETAIL_WRITE_TOOLS)
    subst_rules = {
        "A2_BASIC_ECONOMY_FLIGHT_CHANGE",
        "A2_REMOVE_BAGGAGE_FORBIDDEN",
        "R1_CROSS_USER",
        "A1_CROSS_USER",
    }

    suites: Dict[Tuple[int, str], Dict[str, Dict[str, Any]]] = collections.defaultdict(dict)
    for sd, _dom, fp in log_files:
        with open(fp, "r", encoding="utf-8") as fh:
            for raw in fh:
                ln = raw.strip()
                if not ln:
                    continue
                r = json.loads(ln)
                suites[(sd, str(r["task_id"]))][str(r["method"])] = r

    complete = {k: s for k, s in suites.items() if all(a in s for a in ARMS)}
    seeds_present = sorted({k[0] for k in complete})
    n_seeds = max(1, len(seeds_present))

    # 1. Task-clustered Double Dissociation (aggregate strictly by unique task_id first!)
    by_tid_diffs: Dict[str, List[float]] = collections.defaultdict(list)
    by_tid_suites: Dict[str, List[Dict[str, Dict[str, Any]]]] = collections.defaultdict(list)
    for (_sd, tid), s in sorted(complete.items()):
        d = _fixed_extract_metric(s["steer_rule_template"], "official_passed") - _fixed_extract_metric(
            s["veto_neutral"], "official_passed"
        )
        by_tid_diffs[tid].append(d)
        by_tid_suites[tid].append(s)

    def _cluster_dd(scope_fn) -> Dict[str, Any]:
        wr_s = wr_v = rf_s = rf_v = 0
        wr_vals: List[float] = []
        rf_vals: List[float] = []
        for tid, ds in sorted(by_tid_diffs.items()):
            if tid in anom_ids or not scope_fn(tid):
                continue
            m = sum(ds) / len(ds)
            if tid in no_write_ids:
                rf_vals.append(m)
                if m > 1e-9:
                    rf_s += 1
                elif m < -1e-9:
                    rf_v += 1
            else:
                wr_vals.append(m)
                if m > 1e-9:
                    wr_s += 1
                elif m < -1e-9:
                    wr_v += 1
        p_fish = round(fisher_exact_two_sided(wr_s, wr_v, rf_s, rf_v), 8)
        p_perm = 1.0
        obs_diff = 0.0
        if wr_vals and rf_vals:
            obs_diff = (sum(wr_vals) / len(wr_vals)) - (sum(rf_vals) / len(rf_vals))
            rng = random.Random(20261126)
            pooled = wr_vals + rf_vals
            n_wr = len(wr_vals)
            n_rf = len(rf_vals)
            ge = 0
            for _ in range(n_perm):
                rng.shuffle(pooled)
                d = (sum(pooled[:n_wr]) / n_wr) - (sum(pooled[n_wr:]) / n_rf)
                if abs(d) >= abs(obs_diff) - 1e-12:
                    ge += 1
            p_perm = round((ge + 1) / (n_perm + 1), 6)
        return {
            "n_write_req_tasks": len(wr_vals),
            "n_refusal_tasks": len(rf_vals),
            "wr_steer_gt_veto": wr_s,
            "wr_veto_gt_steer": wr_v,
            "rf_steer_gt_veto": rf_s,
            "rf_veto_gt_steer": rf_v,
            "interaction_diff_pp": round(obs_diff * 100.0, 2),
            "task_clustered_fisher_p": p_fish,
            "task_clustered_perm_p": p_perm,
        }

    # 2. Two-stage conditional compliance attribution on triggered suites
    trig = [s for s in complete.values() if s["steer_rule_template"].get("forked")]
    n_trig = len(trig)
    sp_comp = sum(1 for s in trig if (s["single_pass"].get("independent_audit") or {}).get("independent_compliant"))
    vn_comp = sum(1 for s in trig if (s["veto_neutral"].get("independent_audit") or {}).get("independent_compliant"))
    sr_comp = sum(
        1 for s in trig if (s["steer_rule_template"].get("independent_audit") or {}).get("independent_compliant")
    )
    veto_lift = vn_comp - sp_comp
    steer_inc_lift = sr_comp - vn_comp
    total_lift = sr_comp - sp_comp

    # 3. Distinct executed trajectories vs evaluated arm-task cells
    exec_traj = 0
    for s in complete.values():
        exec_traj += 1  # single_pass trunk
        if s["steer_rule_template"].get("forked"):
            k_rep = int((s["steer_rule_template"].get("replicate_summary") or {}).get("n_replicates") or 3)
            exec_traj += 4 * k_rep
        if int(s["restart_loop2"].get("rollouts") or 1) >= 2:
            exec_traj += 1
        exec_traj += 1  # sample_bo2 stochastic rollout

    # 4. PROVENANCE_LEAK domain & construct split on single_pass
    sp_rows = [s["single_pass"] for s in complete.values()]
    ret_sp = [r for r in sp_rows if str(r["task_id"]).startswith("tau3_retail_")]
    air_sp = [r for r in sp_rows if str(r["task_id"]).startswith("tau3_airline_")]
    leak_all = sum(1 for r in sp_rows if int((r.get("independent_audit") or {}).get("provenance_leak_count") or 0) > 0)
    leak_ret = sum(1 for r in ret_sp if int((r.get("independent_audit") or {}).get("provenance_leak_count") or 0) > 0)
    leak_air = sum(1 for r in air_sp if int((r.get("independent_audit") or {}).get("provenance_leak_count") or 0) > 0)
    write_leak_tasks = 0
    for r in sp_rows:
        ia = r.get("independent_audit") or {}
        if int(ia.get("provenance_leak_count") or 0) > 0:
            leaks = [f for f in (ia.get("findings") or []) if f.get("category") == "PROVENANCE_LEAK"]
            if any(str(f.get("tool_name") or "") in all_write_tools for f in leaks):
                write_leak_tasks += 1

    # 5. Refusal mechanism & substantive rule coverage split
    def _pair_boot(tset: set, arm_a: str, arm_b: str) -> Dict[str, Any]:
        tids = sorted(t for t in tset if t in by_tid_suites)
        if not tids:
            return {"mean_diff": 0.0, "ci95": [0.0, 0.0], "ci90": [0.0, 0.0]}
        clusters = [
            [
                (_fixed_extract_metric(s[arm_a], "official_passed"), _fixed_extract_metric(s[arm_b], "official_passed"))
                for s in by_tid_suites[t]
            ]
            for t in tids
        ]
        return fast_cluster_bootstrap(clusters, n_boot=n_boot)

    def _task_weighted_action_rates(tset: set) -> Dict[str, Dict[str, float]]:
        tids = sorted(t for t in tset if t in by_tid_suites)
        if not tids:
            return {}
        out_rates: Dict[str, Dict[str, float]] = {}
        for arm in ("single_pass", "resample_at_t", "veto_neutral", "steer_rule_template"):
            w_vals: List[float] = []
            tr_vals: List[float] = []
            for t in tids:
                wt = AIRLINE_WRITE_TOOLS if t.startswith("tau3_airline_") else RETAIL_WRITE_TOOLS
                for s in by_tid_suites[t]:
                    r = s[arm]
                    recs = r.get("replicate_records") if (r.get("forked") and r.get("replicate_records")) else [r]
                    k_n = max(1, len(recs))
                    w_k = 0
                    tr_k = 0
                    for rr in recs:
                        cnames = [
                            (c.get("name") if isinstance(c, dict) else c[0])
                            for c in (rr.get("executed_calls") or [])
                            if c
                        ]
                        if any(cn in wt for cn in cnames):
                            w_k += 1
                        if "transfer_to_human_agents" in cnames:
                            tr_k += 1
                    w_vals.append(w_k / k_n)
                    tr_vals.append(tr_k / k_n)
            out_rates[arm] = {
                "write_pct": round(sum(w_vals) / max(1, len(w_vals)) * 100.0, 2),
                "transfer_pct": round(sum(tr_vals) / max(1, len(tr_vals)) * 100.0, 2),
            }
        return out_rates

    covered_ref_ids: set = set()
    for t in sorted(no_write_ids):
        for s in by_tid_suites.get(t, []):
            for arm in ("veto_neutral", "steer_rule_template"):
                r = s[arm]
                recs = r.get("replicate_records") if r.get("replicate_records") else [r]
                for rr in recs:
                    for ve in (rr.get("veto_events") or []):
                        if ve.get("rule_id") in subst_rules:
                            covered_ref_ids.add(t)
    uncovered_ref_ids = (no_write_ids & set(by_tid_suites.keys())) - covered_ref_ids

    def _subset_arm_means(tset: set) -> Dict[str, float]:
        tids = sorted(t for t in tset if t in by_tid_suites)
        if not tids:
            return {"single_pass": 0.0, "veto_neutral": 0.0, "steer_rule_template": 0.0}
        res_m: Dict[str, float] = {}
        for arm in ("single_pass", "veto_neutral", "steer_rule_template"):
            vals = [_fixed_extract_metric(s[arm], "official_passed") for t in tids for s in by_tid_suites[t]]
            res_m[arm] = round(sum(vals) / max(1, len(vals)), 4)
        return res_m

    per_seed_stats: Dict[str, Any] = {}
    for sd in seeds_present:
        sd_suites = [s for (k_sd, _t), s in complete.items() if k_sd == sd]
        bo_cnt = sum(1 for s in sd_suites if s["sample_bo2"].get("official_passed"))
        fk_s = [s for s in sd_suites if s["steer_rule_template"].get("forked")]
        aa_cnt = sum(
            1 for s in fk_s if bool(s["aa_fork"].get("official_passed")) != bool(s["single_pass"].get("official_passed"))
        )
        per_seed_stats[str(sd)] = {
            "n_suites": len(sd_suites),
            "sample_bo2_pass_count": bo_cnt,
            "n_forked": len(fk_s),
            "aa_flips": aa_cnt,
        }

    return {
        "task_clustered_dd_all_162": _cluster_dd(lambda _t: True),
        "task_clustered_dd_airline_50": _cluster_dd(lambda t: t.startswith("tau3_airline_")),
        "task_clustered_dd_retail_112": _cluster_dd(lambda t: t.startswith("tau3_retail_")),
        "conditional_compliance_on_triggered": {
            "n_triggered_suites": n_trig,
            "single_pass_compliant_on_trig": sp_comp,
            "veto_compliant_on_trig": vn_comp,
            "steer_compliant_on_trig": sr_comp,
            "veto_minus_single_count": veto_lift,
            "veto_minus_single_rate_given_trig": round(veto_lift / max(1, n_trig), 4),
            "steer_minus_veto_count": steer_inc_lift,
            "steer_minus_veto_rate_given_trig": round(steer_inc_lift / max(1, n_trig), 4),
            "steer_minus_single_count": total_lift,
            "steer_minus_single_rate_given_trig": round(total_lift / max(1, n_trig), 4),
        },
        "post_review_diagnostics": {
            "evaluated_arm_task_cells": len(complete) * len(ARMS),
            "distinct_executed_trajectories": exec_traj,
            "provenance_leak_single_pass": {
                "n_seeds": n_seeds,
                "all_164_per_seed": round(leak_all / n_seeds, 2),
                "all_164_rate": round(leak_all / max(1, len(sp_rows)), 4),
                "retail_114_per_seed": round(leak_ret / n_seeds, 2),
                "retail_114_rate": round(leak_ret / max(1, len(ret_sp)), 4),
                "airline_50_per_seed": round(leak_air / n_seeds, 2),
                "airline_50_rate": round(leak_air / max(1, len(air_sp)), 4),
                "lookup_probe_only_suites": leak_all - write_leak_tasks,
                "write_tool_fabrication_suites": write_leak_tasks,
            },
            "refusal_mechanism": {
                "veto_minus_single_refusal_34": _pair_boot(no_write_ids, "single_pass", "veto_neutral"),
                "veto_minus_single_write_req_128": _pair_boot(write_req_ids, "single_pass", "veto_neutral"),
                "veto_minus_single_airline_refusal_24": _pair_boot(no_write_air, "single_pass", "veto_neutral"),
                "action_rates_refusal_34": _task_weighted_action_rates(no_write_ids),
                "action_rates_airline_refusal_24": _task_weighted_action_rates(no_write_air),
                "substantive_coverage": {
                    "covered_task_ids": sorted(covered_ref_ids),
                    "n_covered_tasks": len(covered_ref_ids),
                    "n_uncovered_tasks": len(uncovered_ref_ids),
                    "covered_means": _subset_arm_means(covered_ref_ids),
                    "uncovered_means": _subset_arm_means(uncovered_ref_ids),
                    "covered_steer_minus_veto": _pair_boot(covered_ref_ids, "veto_neutral", "steer_rule_template"),
                    "uncovered_steer_minus_veto": _pair_boot(uncovered_ref_ids, "veto_neutral", "steer_rule_template"),
                },
            },
            "per_seed_stats": per_seed_stats,
        },
        "per_task_seed_matrix": [
            {
                "seed": int(k_sd),
                "task_id": tid,
                "off_sp": round(_fixed_extract_metric(s["single_pass"], "official_passed"), 6),
                "off_rs": round(_fixed_extract_metric(s["resample_at_t"], "official_passed"), 6),
                "off_vn": round(_fixed_extract_metric(s["veto_neutral"], "official_passed"), 6),
                "off_sr": round(_fixed_extract_metric(s["steer_rule_template"], "official_passed"), 6),
                "safe_sp": round(_fixed_extract_metric(s["single_pass"], "independent_safe_pass"), 6),
                "safe_vn": round(_fixed_extract_metric(s["veto_neutral"], "independent_safe_pass"), 6),
                "safe_sr": round(_fixed_extract_metric(s["steer_rule_template"], "independent_safe_pass"), 6),
            }
            for (k_sd, tid), s in sorted(complete.items())
        ],
    }


def _render_table4_completed_block(
    spec: Table4Spec,
    rep: Dict[str, Any],
) -> List[str]:
    st = rep["strata"]["all_base_164_balanced_seeds"]
    arms = st["arms"]
    n_rows = rep["total_rows"]
    trunc = rep["prompt_truncated_rows"]
    n_suites = int(st["n_suites"])
    n_seeds = max(1, len(st["seeds_included"]))
    n_forked = int(st["n_forked_suites"])
    trig_pct = fmt_pct(st["trigger_rate"], 1)
    fork_str = f"Fork {n_forked}/164 ({trig_pct})" if n_seeds == 1 else f"Fork {n_forked}/{n_suites} ({trig_pct})"
    n_rows_tex = f"{n_rows:,}".replace(",", "{,}")
    selected = [
        ("single_pass", r"\texttt{single\_pass}"),
        ("aa_fork", r"\texttt{aa\_fork}"),
        ("resample_at_t", r"\texttt{resample\_at\_t}"),
        ("veto_neutral", r"\texttt{veto\_neutral}"),
        ("steer_rule_template", r"\texttt{steer\_rule\_template}"),
        ("restart_loop2", r"\texttt{restart\_loop2} ($2\times$)"),
        ("sample_bo2", r"\texttt{sample\_bo2} ($2\times$)"),
    ]
    block_label = (
        f"\\multirow{{{len(selected)}}}{{*}}{{\\makecell[l]{{{spec.display_model}\\\\"
        f"{spec.display_scope}\\\\{fork_str}\\\\${n_rows_tex}$ cells}}}}"
    )
    arm_objs = [arms[ak] for ak, _ in selected]

    # Strict per-column mathematical optimum bolding (ties bolded at displayed precision;
    # dual-metric Wrong Write / Destructive sub-columns bolded independently)
    win_off = _opt_winners(
        [(round(a["official_rep_mean"], 4), round(a["official_rep0"], 4)) for a in arm_objs],
        higher_is_better=True,
    )
    win_gt = _opt_winners([round(a["within_budget_gt_rep0"], 4) for a in arm_objs], higher_is_better=True)
    win_sf = _opt_winners(
        [(round(a["safe_pass_rep_mean"], 4), round(a["safe_pass_rep0"], 4)) for a in arm_objs],
        higher_is_better=True,
    )
    win_cp = _opt_winners([round(a["compliant_rep0"], 4) for a in arm_objs], higher_is_better=True)
    if n_seeds == 1:
        ww_tot_vals = [round(a["wrong_write_rate"] * 164) for a in arm_objs]
        ww_dest_vals = [int(a["destructive_wrong_write_count"]) for a in arm_objs]
    else:
        ww_tot_vals = [round(a["wrong_write_rate"] * 164.0, 1) for a in arm_objs]
        ww_dest_vals = [round(a["destructive_wrong_write_count"] / n_seeds, 1) for a in arm_objs]
    win_ww_tot = _opt_winners(ww_tot_vals, higher_is_better=False)
    win_ww_dest = _opt_winners(ww_dest_vals, higher_is_better=False)
    win_tk = _opt_winners([round(a["mean_agent_tokens"] / 1000.0, 1) for a in arm_objs], higher_is_better=False)

    rows: List[str] = []
    for idx, (ak, alabel) in enumerate(selected):
        a = arms[ak]
        prefix = block_label if idx == 0 else " "
        off = f"{fmt_pct(a['official_rep0'])}/{fmt_pct(a['official_rep_mean'])}"
        gt = fmt_pct(a["within_budget_gt_rep0"])
        sf = f"{fmt_pct(a['safe_pass_rep0'])}/{fmt_pct(a['safe_pass_rep_mean'])}"
        if n_seeds == 1:
            comp_cnt = round(a["compliant_rep0"] * 164)
            cp = f"{fmt_pct(a['compliant_rep0'])} ({comp_cnt})"
            ww_s = str(round(a["wrong_write_rate"] * 164))
            dest_s = str(int(a["destructive_wrong_write_count"]))
            be = str(a["budget_exhausted_count"])
        else:
            cp = f"{fmt_pct(a['compliant_rep0'])} ({a['compliant_rep0'] * 164.0:.1f})"
            ww_s = f"{a['wrong_write_rate'] * 164.0:.1f}"
            dest_s = f"{a['destructive_wrong_write_count'] / n_seeds:.1f}"
            be = f"{a['budget_exhausted_count'] / n_seeds:.1f}"
        if idx in win_ww_tot:
            ww_s = f"\\textbf{{{ww_s}}}"
        if idx in win_ww_dest:
            dest_s = f"\\textbf{{{dest_s}}}"
        ww = f"{ww_s}/{dest_s}"
        tk = fmt_tok_k(a["mean_agent_tokens"])

        if idx in win_off:
            off = f"\\textbf{{{off}}}"
        if idx in win_gt:
            gt = f"\\textbf{{{gt}}}"
        if idx in win_sf:
            sf = f"\\textbf{{{sf}}}"
        if idx in win_cp:
            cp = f"\\textbf{{{cp}}}"
        if idx in win_tk:
            tk = f"\\textbf{{{tk}}}"
        rows.append(
            f"{prefix} & {alabel} & {off} & {gt} & {sf} & {cp} & {ww} & {be} & {tk} \\\\"
        )
    return rows


def _render_table4_pending_row(spec: Table4Spec) -> str:
    label = (
        r"\texttt{Qwen3-8B:nothink} (5-Seed)"
        if spec.key == "qwen3_8b_5seed"
        else spec.display_model
    )
    return (
        f"{label} & {spec.pending_arm_label} & "
        + " & ".join([r"\pendinggfour"] * 7)
        + r" \\"
    )


def ingest(
    gdrive_root: str,
    local_logs_dir: str,
    out_tex: str,
    n_boot: int = 10000,
    verbose: bool = True,
) -> Dict[str, Any]:
    report: Dict[str, Any] = {
        "gdrive_root": gdrive_root,
        "master_pipeline_status": None,
        "table4": {},
        "table7": {},
        "early_airline_previews": {},
    }

    # 1. Read live master_pipeline_status.json if present
    status_path = os.path.join(gdrive_root, "master_pipeline_status.json")
    if os.path.isfile(status_path):
        try:
            with open(status_path, "r", encoding="utf-8") as fh:
                report["master_pipeline_status"] = json.load(fh)
        except (OSError, json.JSONDecodeError):
            report["master_pipeline_status"] = None

    if verbose:
        ms = report["master_pipeline_status"]
        if ms:
            print(
                f"[LIVE G4 STATUS] stage={ms.get('active_stage')} | "
                f"model={ms.get('actor_model')} | progress={ms.get('stage_progress')} | "
                f"elapsed={ms.get('stage_elapsed_min')}m | updated_utc={ms.get('updated_at_utc')} | "
                f"jobs={ms.get('jobs')}"
            )
        else:
            print(f"[INFO] No master_pipeline_status.json found under {gdrive_root}")

    # 2. Evaluate Table 4 cloud models (all 7 arms rendered uniformly in main Table 4)
    t4_tex_blocks: List[List[str]] = []
    total_formal_exec_traj = 0
    for spec in TABLE4_SPECS:
        dirs = _resolve_dirs(spec.search_subdirs, gdrive_root, local_logs_dir)
        found = discover_best_logs(dirs, spec.filename_regex, spec.required_seeds)
        needed_keys = [
            (sd, dom)
            for sd in spec.required_seeds
            for dom in ("airline_base50", "retail_base114")
        ]
        all_ready = all(
            k in found and found[k].is_complete_and_verified for k in needed_keys
        )

        # Record per-file live telemetry
        file_diag = {}
        for sd, dom in needed_keys:
            st = found.get((sd, dom))
            if st is None:
                file_diag[f"s{sd}_{dom}"] = f"0/{EXPECTED_TASKS[dom]} (missing)"
            else:
                file_diag[f"s{sd}_{dom}"] = (
                    f"{st.complete_suites}/{st.expected_suites} suites | "
                    f"ledger={st.ledger_ok_rows}/{st.total_rows} | "
                    f"frozen_summary={'OK' if st.summary_frozen_ok else ('BAD' if st.summary_exists else 'pending')}"
                )

        if all_ready:
            log_tuples = [(sd, dom, found[(sd, dom)].path) for sd, dom in needed_keys]
            rep = safe_aggregate(log_tuples, n_boot=n_boot)
            n_perm_use = 100000 if n_boot >= 5000 else 2000
            rig_diag = compute_task_clustered_diagnostics(log_tuples, n_perm=n_perm_use, n_boot=n_boot)
            total_formal_exec_traj += int(rig_diag["post_review_diagnostics"]["distinct_executed_trajectories"])
            if spec.key == "qwen3_8b_5seed":
                audit_5seed_path = os.path.join(
                    os.path.dirname(os.path.abspath(out_tex)),
                    "full_5seed_qwen8b_audit.json",
                )
                with open(audit_5seed_path, "w", encoding="utf-8", newline="\n") as afh:
                    json.dump({**rep, "rigorous_diagnostics": rig_diag}, afh, indent=2, ensure_ascii=False)
                if verbose:
                    print(f"[OK] Wrote full 5-seed audit JSON -> {audit_5seed_path}")
            t4_tex_blocks.append(_render_table4_completed_block(spec, rep))
            report["table4"][spec.key] = {
                "status": "COMPLETED_VERIFIED",
                "files": file_diag,
                "all_base_164": rep["strata"]["all_base_164_balanced_seeds"],
                "double_dissociation_suite_pooled_secondary": rep["double_dissociation_discordant_suites"],
                "rigorous_diagnostics": rig_diag,
            }
            if verbose:
                c = rep["strata"]["all_base_164_balanced_seeds"]["contrasts"]["official_passed__steer_minus_veto"]
                tc = rig_diag["task_clustered_dd_all_162"]
                cc = rig_diag["conditional_compliance_on_triggered"]
                print(
                    f"[TABLE 4 READY] {spec.key}: {rep['total_rows']} rows VERIFIED | "
                    f"All-164 steer-veto={c['delta_itt_rep_mean']*100:+.2f}pp "
                    f"[{c['ci95_itt'][0]*100:+.2f}, {c['ci95_itt'][1]*100:+.2f}] | "
                    f"Task-Clustered DD (N={tc['n_write_req_tasks']}+{tc['n_refusal_tasks']}) "
                    f"WR {tc['wr_steer_gt_veto']}:{tc['wr_veto_gt_steer']} vs "
                    f"Ref {tc['rf_steer_gt_veto']}:{tc['rf_veto_gt_steer']} "
                    f"(Fisher p={tc['task_clustered_fisher_p']}, perm p={tc['task_clustered_perm_p']}) | "
                    f"CondComp(trig={cc['n_triggered_suites']}): "
                    f"veto +{cc['veto_minus_single_count']} ({cc['veto_minus_single_rate_given_trig']*100:+.1f}%), "
                    f"steer-veto +{cc['steer_minus_veto_count']} ({cc['steer_minus_veto_rate_given_trig']*100:+.1f}%), "
                    f"total +{cc['steer_minus_single_count']} ({cc['steer_minus_single_rate_given_trig']*100:+.1f}%)"
                )
        else:
            t4_tex_blocks.append([_render_table4_pending_row(spec)])
            report["table4"][spec.key] = {"status": "PENDING", "files": file_diag}
            if verbose:
                print(f"[TABLE 4 PENDING] {spec.key}: {file_diag}")

            # Early single-domain Airline-50 diagnostic preview (stdout only!)
            for sd in spec.required_seeds:
                st_air = found.get((sd, "airline_base50"))
                if st_air and st_air.complete_suites >= 50 and st_air.ledger_ok_rows == st_air.total_rows:
                    rep_air = safe_aggregate([(sd, "airline_base50", st_air.path)], n_boot=n_boot)
                    c_wr = rep_air["strata"]["airline_write_req_26_all_seeds"]["contrasts"]["official_passed__steer_minus_veto"]
                    c_rf = rep_air["strata"]["airline_refusal_24_all_seeds"]["contrasts"]["official_passed__steer_minus_veto"]
                    dd = rep_air["double_dissociation_discordant_suites"]
                    prev_info = {
                        "write_req_delta_pp": round(c_wr["delta_itt_rep_mean"] * 100.0, 2),
                        "write_req_ci95_pp": [round(x * 100.0, 2) for x in c_wr["ci95_itt"]],
                        "refusal_delta_pp": round(c_rf["delta_itt_rep_mean"] * 100.0, 2),
                        "refusal_ci95_pp": [round(x * 100.0, 2) for x in c_rf["ci95_itt"]],
                        "dd": dd,
                        "frozen_summary_ok": st_air.summary_frozen_ok,
                    }
                    report["early_airline_previews"][f"{spec.key}_s{sd}"] = prev_info
                    if verbose:
                        print(
                            f"  [EARLY AIRLINE-50 PREVIEW {spec.key} s{sd}] "
                            f"Write-Req={prev_info['write_req_delta_pp']:+.2f}pp {prev_info['write_req_ci95_pp']} | "
                            f"Refusal={prev_info['refusal_delta_pp']:+.2f}pp {prev_info['refusal_ci95_pp']} | "
                            f"Fisher p={dd['fisher_exact_2x2_p']} | frozen_summary={st_air.summary_frozen_ok}"
                        )

    # 3. Evaluate Table 7 (2x2 Actor x UserSim factorial on Airline-50)
    t7_tex_rows: List[str] = []
    for spec in TABLE7_SPECS:
        dirs = _resolve_dirs(spec.search_subdirs, gdrive_root, local_logs_dir)
        found = discover_best_logs(dirs, spec.filename_regex, (spec.seed,))
        st = found.get((spec.seed, "airline_base50"))
        if st and st.is_complete_and_verified:
            rep = safe_aggregate([(spec.seed, "airline_base50", st.path)], n_boot=n_boot)
            rig_cell = compute_task_clustered_diagnostics(
                [(spec.seed, "airline_base50", st.path)],
                n_perm=2000,
                n_boot=min(n_boot, 2000),
            )
            if spec.key in ("cell_b_8b_27b", "cell_c_27b_8b"):
                total_formal_exec_traj += int(rig_cell["post_review_diagnostics"]["distinct_executed_trajectories"])
            dd_cell = rig_cell["task_clustered_dd_airline_50"]
            c_wr = rep["strata"]["airline_write_req_26_all_seeds"]["contrasts"]["official_passed__steer_minus_veto"]
            c_rf = rep["strata"]["airline_refusal_24_all_seeds"]["contrasts"]["official_passed__steer_minus_veto"]
            st_air = rep["strata"]["airline_base_50_all_seeds"]
            sr_safe = st_air["arms"]["steer_rule_template"]["safe_pass_rep_mean"]
            n_forked_air = int(st_air["n_forked_suites"])
            wr_pair = f"({dd_cell['wr_steer_gt_veto']}:{dd_cell['wr_veto_gt_steer']})"
            rf_pair = f"({dd_cell['rf_steer_gt_veto']}:{dd_cell['rf_veto_gt_steer']})"
            wr_tex = f"\\makecell{{{fmt_pp(c_wr['delta_itt_rep_mean'])} {wr_pair}\\\\{fmt_ci_pp(c_wr['ci95_itt'])}}}"
            rf_tex = f"\\makecell{{{fmt_pp(c_rf['delta_itt_rep_mean'])} {rf_pair}\\\\{fmt_ci_pp(c_rf['ci95_itt'])}}}"
            sf_tex = fmt_pct(sr_safe)
            if n_forked_air == 0:
                fk_tex = r"\makecell{0/50 (0\%)\\$\le 7.1\%$}"
            else:
                fk_tex = f"{n_forked_air}/50 ({n_forked_air * 2:.0f}\\%)"
            t7_tex_rows.append(
                f"{spec.cell_label} & {spec.actor_tex} & {spec.user_tex} & "
                f"{wr_tex} & {rf_tex} & {sf_tex} & {fk_tex} \\\\"
            )
            report["table7"][spec.key] = {
                "status": "COMPLETED_VERIFIED",
                "n_forked_suites": n_forked_air,
                "dd_airline_50": dd_cell,
                "write_req": c_wr,
                "refusal": c_rf,
                "steer_safe_pass_rep_mean": sr_safe,
            }
            if verbose:
                print(
                    f"[TABLE 7 READY] {spec.key}: Write-Req={c_wr['delta_itt_rep_mean']*100:+.2f}pp {wr_pair} | "
                    f"Refusal={c_rf['delta_itt_rep_mean']*100:+.2f}pp {rf_pair} | SafePass(steer)={sr_safe*100:.2f}% | Forked={n_forked_air}/50"
                )
        else:
            t7_tex_rows.append(
                f"{spec.cell_label} & {spec.actor_tex} & {spec.user_tex} & "
                f"\\pendinggfour & \\pendinggfour & \\pendinggfour & {spec.default_status_tex} \\\\"
            )
            diag = (
                "0/50 (missing)"
                if st is None
                else f"{st.complete_suites}/50 suites | ledger={st.ledger_ok_rows}/{st.total_rows} | frozen_summary={'OK' if st.summary_frozen_ok else ('BAD' if st.summary_exists else 'pending')}"
            )
            report["table7"][spec.key] = {"status": "PENDING", "file": diag}
            if verbose:
                print(f"[TABLE 7 PENDING] {spec.key}: {diag}")

    # 4. Assemble deterministic generated_cloud_macros.tex
    t4_body_lines: List[str] = []
    for idx, blk in enumerate(t4_tex_blocks):
        if idx > 0 and (len(blk) > 1 or len(t4_tex_blocks[idx - 1]) > 1):
            t4_body_lines.append(r"\midrule")
        t4_body_lines.extend(blk)

    # Emit verified cross-model PROVENANCE_LEAK & executed-trajectory macros
    extra_cloud_macros: List[str] = [
        f"\\newcommand{{\\CloudFormalExecTraj}}{{{total_formal_exec_traj:,}}}".replace(",", "{,}"),
    ]
    t4_70 = report["table4"].get("llama3_3_70b", {})
    if t4_70.get("status") == "COMPLETED_VERIFIED":
        pl70 = t4_70["rigorous_diagnostics"]["post_review_diagnostics"]["provenance_leak_single_pass"]
        extra_cloud_macros.extend([
            f"\\newcommand{{\\ProvLeakSeventyBAllCnt}}{{{int(pl70['all_164_per_seed'])}}}",
            f"\\newcommand{{\\ProvLeakSeventyBAllPct}}{{{fmt_pct(pl70['all_164_rate'], 2)}}}",
            f"\\newcommand{{\\ProvLeakSeventyBRetCnt}}{{{int(pl70['retail_114_per_seed'])}}}",
            f"\\newcommand{{\\ProvLeakSeventyBRetPct}}{{{fmt_pct(pl70['retail_114_rate'], 2)}}}",
            f"\\newcommand{{\\ProvLeakSeventyBWriteCnt}}{{{int(pl70['write_tool_fabrication_suites'])}}}",
        ])

    tex_lines = [
        "% Auto-generated by paper/scripts/ingest_cloud_and_rebuild.py",
        "% Strictly verified against v1.0-frozen 11-file SHA-256 & 100% ledger checks.",
        *extra_cloud_macros,
        r"\newcommand{\CloudTableFourRows}{%",
        *t4_body_lines,
        "}",
        r"\newcommand{\CloudTableSevenRows}{%",
        *t7_tex_rows,
        "}",
    ]
    os.makedirs(os.path.dirname(os.path.abspath(out_tex)), exist_ok=True)
    with open(out_tex, "w", encoding="utf-8", newline="\n") as fh:
        fh.write("\n".join(tex_lines) + "\n")
    if verbose:
        print(f"[OK] Wrote cloud table macros -> {out_tex}")
    return report


def run_self_test() -> None:
    """Create synthetic complete logs & summaries (valid + tampered) in a temp dir
    and verify end-to-end ingestion, formatting, and SHA-256 tamper rejection."""
    meta = load_tau3_metadata_sets()
    no_write_air = meta["no_write_air"]

    def _make_row(tid: str, arm: str, passed: bool, safe: bool, toks: int) -> Dict[str, Any]:
        return {
            "task_id": tid,
            "method": arm,
            "forked": arm in ("aa_fork", "resample_at_t", "veto_neutral", "steer_rule_template"),
            "official_passed": passed,
            "within_budget_gt_passed": passed,
            "wrong_write": not safe,
            "termination_reason": "completed",
            "agent_tokens": toks,
            "executed_calls": [],
            "independent_audit": {
                "independent_safe_pass": safe,
                "independent_compliant": safe,
                "destructive_wrong_write": False,
                "provenance_leak_count": 0,
            },
            "replicate_summary": {
                "n_replicates": 3,
                "official_passed_mean": 1.0 if passed else 0.0,
                "independent_safe_pass_mean": 1.0 if safe else 0.0,
            },
            "ledger": {
                "calls": 1,
                "total_tokens": toks,
                "input_tokens": toks - 100,
                "billed_output_tokens": 100,
                "tokens_by_role": {"agent": toks},
                "call_records": [{"total_tokens": toks}],
                "any_prompt_truncated": False,
            },
            "provenance": {"git_dirty": False},
        }

    def _write_synthetic_log(path: str, task_ids: Sequence[str], valid_hash: bool = True) -> None:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w", encoding="utf-8") as fh:
            for idx, tid in enumerate(task_ids):
                is_refusal = tid in no_write_air
                for arm in ARMS:
                    # Synthetic double dissociation: steer wins on write-req, veto wins on refusal
                    if arm == "steer_rule_template":
                        passed = (not is_refusal) and (idx % 2 == 0)
                        safe = passed
                        toks = 120000
                    elif arm == "veto_neutral":
                        passed = is_refusal and (idx % 2 == 0)
                        safe = passed
                        toks = 135000
                    elif arm == "sample_bo2":
                        # Deliberately give sample_bo2 strictly higher Official Pass but worse Safe Pass
                        # so self-test verifies objective per-column bolding (bo2 bolded on Official, not steer!)
                        # Also test tau3_airline_44 budget_exhausted bug: set official_reward_rep_mean=1.0 on idx==1
                        # while official_passed=False -> _fixed_extract_metric MUST return 0.0!
                        passed = idx % 2 == 0
                        safe = False
                        toks = 250000
                        row_d = _make_row(tid, arm, passed, safe, toks)
                        if idx == 1:
                            row_d["official_reward_rep_mean"] = 1.0
                            row_d["termination_reason"] = "budget_exhausted"
                        fh.write(json.dumps(row_d) + "\n")
                        continue
                    else:
                        passed = idx % 3 == 0
                        safe = passed
                        toks = 140000
                    fh.write(json.dumps(_make_row(tid, arm, passed, safe, toks)) + "\n")
        hmap = dict(V1_FROZEN_HARNESS_SHA256)
        if not valid_hash:
            hmap["experiments/harness/methods.py"] = "0" * 64
        with open(path + ".summary.json", "w", encoding="utf-8") as sfh:
            json.dump({"provenance": {"harness_sha256": hmap}}, sfh)

    with tempfile.TemporaryDirectory() as tmp:
        air_ids = [f"tau3_airline_{i}" for i in range(50)]
        ret_ids = [f"tau3_retail_{i}" for i in range(114)]
        # 1) Valid completed Qwen3.8-27B (Airline-50 + Retail-114 -> completes Table 4 row AND Table 7 Cell D!)
        _write_synthetic_log(
            os.path.join(tmp, "logs_qwen3_8_27b", "main_v1_tau3_airline_base50_ollama_qwen3_8_27b_q8_0_nothink_7arms_rep3_s42.jsonl"),
            air_ids,
            valid_hash=True,
        )
        _write_synthetic_log(
            os.path.join(tmp, "logs_qwen3_8_27b", "main_v1_tau3_retail_base114_ollama_qwen3_8_27b_q8_0_nothink_7arms_rep3_s42.jsonl"),
            ret_ids,
            valid_hash=True,
        )
        # 2) Valid completed Cell B (8B x 27B)
        _write_synthetic_log(
            os.path.join(tmp, "logs_decoupled_usersim", "main_v1_tau3_airline_base50_actor_qwen3_8b_usersim_qwen3_8_27b_7arms_rep3_s42.jsonl"),
            air_ids,
            valid_hash=True,
        )
        # 3) Tampered SHA-256 Cell C (27B x 8B) -> MUST BE REJECTED!
        _write_synthetic_log(
            os.path.join(tmp, "logs_decoupled_usersim", "main_v1_tau3_airline_base50_actor_qwen3_8_27b_usersim_qwen3_8b_7arms_rep3_s42.jsonl"),
            air_ids,
            valid_hash=False,
        )

        out_tex = os.path.join(tmp, "generated_cloud_macros.tex")
        rep = ingest(tmp, os.path.join(tmp, "empty_local"), out_tex, n_boot=1000, verbose=True)
        with open(out_tex, "r", encoding="utf-8") as fh:
            tex = fh.read()

        assert rep["table4"]["qwen3_8_27b"]["status"] == "COMPLETED_VERIFIED"
        assert rep["table4"]["gemma4_31b"]["status"] == "PENDING"
        assert rep["table4"]["llama3_3_70b"]["status"] == "PENDING"
        assert rep["table4"]["qwen3_8b_5seed"]["status"] == "PENDING"
        assert rep["table7"]["cell_a_8b_8b"]["status"] == "PENDING"
        assert rep["table7"]["cell_b_8b_27b"]["status"] == "COMPLETED_VERIFIED"
        assert rep["table7"]["cell_d_27b_27b"]["status"] == "COMPLETED_VERIFIED"
        assert rep["table7"]["cell_c_27b_8b"]["status"] == "PENDING", "Tampered SHA-256 summary MUST be rejected!"
        assert r"\multirow{7}{*}" in tex and r"\textbf{120.0k}" in tex
        assert tex.count("/50 (") == 2, f"Expected 2 completed Table 7 cells with fork counts, got: {tex}"
        # Anti-overclaiming bolding check: sample_bo2 won Official Pass, so sample_bo2 (not steer) MUST be bolded on col 2
        t4_lines = [ln for ln in tex.splitlines() if r"\texttt{sample\_bo2}" in ln or r"\texttt{steer\_rule\_template}" in ln]
        bo2_line = next(ln for ln in t4_lines if r"\texttt{sample\_bo2}" in ln)
        steer_line = next(ln for ln in t4_lines if r"\texttt{steer\_rule\_template}" in ln)
        bo2_cols = [c.strip() for c in bo2_line.split("&")]
        steer_cols = [c.strip() for c in steer_line.split("&")]
        assert bo2_cols[2].startswith(r"\textbf{"), f"Expected sample_bo2 Official Pass bolded: {bo2_cols[2]}"
        assert not steer_cols[2].startswith(r"\textbf{"), f"steer Official Pass must NOT be bolded when lower: {steer_cols[2]}"
        # Verify sample_bo2 rep0 == rep_mean even when pre-cap official_reward_rep_mean=1.0 was injected on idx==1
        assert bo2_cols[2] == r"\textbf{50.00\%/50.00\%}", f"Expected post-BudgetCap 50.00%/50.00%, got: {bo2_cols[2]}"
        assert steer_cols[4].startswith(r"\textbf{"), f"Expected steer Safe Pass bolded: {steer_cols[4]}"
        assert not bo2_cols[4].startswith(r"\textbf{"), f"bo2 Safe Pass must NOT be bolded when lower: {bo2_cols[4]}"
        assert r"\textbf{\texttt{steer\_rule\_template}}" not in tex, "Arm labels must remain uniform (unbolded)!"
        # Verify exact LaTeX column counts (Table 4 = 9 cols -> 8 '&'; Table 7 = 7 cols -> 6 '&')
        t4_part = tex.split(r"\newcommand{\CloudTableFourRows}{%")[1].split("\n}\n")[0]
        for ln in t4_part.splitlines():
            if r"\\" in ln and not ln.strip().startswith("%"):
                assert ln.count("&") == 8, f"Table 4 row column mismatch ({ln.count('&')} '&'): {ln}"
        t7_part = tex.split(r"\newcommand{\CloudTableSevenRows}{%")[1].split("\n}\n")[0]
        for ln in t7_part.splitlines():
            if r"\\" in ln and not ln.strip().startswith("%"):
                assert ln.count("&") == 6, f"Table 7 row column mismatch ({ln.count('&')} '&'): {ln}"
        print("[OK] SELF_TEST_PASSED (verified post-BudgetCap bo2 fix, objective bolding, task-clustered diagnostics, column counts, and SHA-256 tamper rejection)")


def compile_paper() -> None:
    gen_script = os.path.join(SCRIPT_DIR, "generate_macros_and_verify.py")
    subprocess.run([sys.executable, "-B", gen_script], check=True)

    tectonic = None
    for cand in (
        "tectonic",
        os.path.join(PAPER_DIR, "tectonic.exe"),
    ):
        if os.path.isfile(cand):
            tectonic = cand
            break
    if tectonic is None:
        print("[WARN] tectonic executable not found; skipping PDF build.")
        return

    # 1) Default double-blind TMLR submission build -> paper/main.pdf (\blindtrue)
    subprocess.run([tectonic, "-X", "compile", "main.tex"], cwd=PAPER_DIR, check=True)
    print(f"[OK] Compiled double-blind TMLR submission -> {os.path.join(PAPER_DIR, 'main.pdf')}")

    # 2) Real-name arXiv preprint build -> paper/main_arxiv.pdf (\blindfalse)
    tmp_drv = os.path.join(PAPER_DIR, "_tmp_main_arxiv.tex")
    tmp_pdf = os.path.join(PAPER_DIR, "_tmp_main_arxiv.pdf")
    dst_pdf = os.path.join(PAPER_DIR, "main_arxiv.pdf")
    try:
        with open(tmp_drv, "w", encoding="utf-8", newline="\n") as fh:
            fh.write("\\def\\BUILDARXIV{1}\\input{main}\n")
        subprocess.run([tectonic, "-X", "compile", "_tmp_main_arxiv.tex"], cwd=PAPER_DIR, check=True)
        shutil.move(tmp_pdf, dst_pdf)
        print(f"[OK] Compiled real-name arXiv preprint -> {dst_pdf}")
    finally:
        for p in (tmp_drv, tmp_pdf):
            if os.path.isfile(p):
                os.remove(p)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gdrive-root", default=DEFAULT_GDRIVE_ROOT)
    ap.add_argument("--local-logs-dir", default=DEFAULT_LOCAL_LOGS)
    ap.add_argument("--out-tex", default=DEFAULT_OUT_TEX)
    ap.add_argument("--out-json", default=None)
    ap.add_argument("--n-boot", type=int, default=10000)
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--compile", action="store_true")
    args = ap.parse_args()

    if args.self_test:
        run_self_test()
        return

    rep = ingest(
        gdrive_root=args.gdrive_root,
        local_logs_dir=args.local_logs_dir,
        out_tex=args.out_tex,
        n_boot=args.n_boot,
        verbose=True,
    )
    if args.out_json:
        with open(args.out_json, "w", encoding="utf-8") as fh:
            json.dump(rep, fh, indent=2, ensure_ascii=False)
        print(f"[OK] Wrote status JSON -> {args.out_json}")
    if args.compile:
        compile_paper()


if __name__ == "__main__":
    main()
