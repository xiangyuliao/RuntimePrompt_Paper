"""关口 C 与主实验独立统计复算与 G9 重审计脚本（支持按题聚类自助法 10,000 次重抽、TOST ±5pp 等价检验、分叉重复题内均值与触发规则分层）。"""

from __future__ import annotations

import argparse
import collections
import json
import math
import os
import random
import sys
from typing import Any, Dict, List, Sequence, Tuple

EXP_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if EXP_DIR not in sys.path:
    sys.path.insert(0, EXP_DIR)

from harness.independent_audit import audit_trajectory_independently  # noqa: E402


def exact_mcnemar_two_sided(b_only: int, a_only: int) -> float:
    n_disc = b_only + a_only
    if n_disc == 0:
        return 1.0
    k_min = min(b_only, a_only)
    tail = sum(math.comb(n_disc, j) for j in range(0, k_min + 1)) / (2 ** n_disc)
    return min(1.0, 2.0 * tail)


def cluster_bootstrap_paired_diff(
    task_clusters: Sequence[List[Tuple[float, float]]],
    n_boot: int = 10000,
    seed: int = 20261126,
) -> Dict[str, Any]:
    n_tasks = len(task_clusters)
    if n_tasks == 0:
        return {"mean_diff": 0.0, "ci95_cluster_boot": [0.0, 0.0], "ci90_tost_cluster_boot": [0.0, 0.0], "se_boot": 0.0}

    task_diffs = [
        sum(b - a for a, b in pairs) / max(1, len(pairs))
        for pairs in task_clusters
    ]
    obs_diff = sum(task_diffs) / n_tasks

    rng = random.Random(seed)
    boot_means: List[float] = []
    for _ in range(n_boot):
        acc = 0.0
        for _k in range(n_tasks):
            acc += task_diffs[rng.randrange(n_tasks)]
        boot_means.append(acc / n_tasks)
    boot_means.sort()

    def _pct(p: float) -> float:
        idx = p * (n_boot - 1)
        lo = int(math.floor(idx))
        hi = min(n_boot - 1, lo + 1)
        w = idx - lo
        return boot_means[lo] * (1.0 - w) + boot_means[hi] * w

    mean_b = sum(boot_means) / n_boot
    se_boot = math.sqrt(sum((x - mean_b) ** 2 for x in boot_means) / max(1, n_boot - 1))
    return {
        "mean_diff": round(obs_diff, 4),
        "se_boot": round(se_boot, 4),
        "ci95_cluster_boot": [round(_pct(0.025), 4), round(_pct(0.975), 4)],
        "ci90_tost_cluster_boot": [round(_pct(0.05), 4), round(_pct(0.95), 4)],
    }


def _load_task_lookup_for_reaudit(sample_tid: str) -> Tuple[str, Dict[str, Any], Dict[str, Any]]:
    from harness.tau3_env import (
        get_tau3_environment_constructor,
        load_clean_old_retail_dev_pool,
        load_tau3_tasks,
    )
    from harness.tau_env import load_retail_data

    if sample_tid.startswith("clean_train_"):
        pool, _ = load_clean_old_retail_dev_pool(exclude_noop_db=False)
        tmap = {f"clean_train_{idx}": t for idx, t in pool}
        return "retail", tmap, load_retail_data()
    if sample_tid.startswith("tau3_retail_"):
        ts = load_tau3_tasks("retail", split="base")
        tmap = {f"tau3_retail_{t.id}": t for t in ts}
        return "retail", tmap, get_tau3_environment_constructor("retail")().tools.db.model_dump()
    ts = load_tau3_tasks("airline", split="base")
    tmap = {f"tau3_airline_{t.id}": t for t in ts}
    return "airline", tmap, get_tau3_environment_constructor("airline")().tools.db.model_dump()


def _extract_metric(row: Dict[str, Any], metric: str) -> float:
    if metric == "official_passed":
        return float(row.get("official_reward_rep_mean", 1.0 if row.get("official_passed") else 0.0))
    if metric == "official_passed_rep0":
        return 1.0 if row.get("official_passed") else 0.0
    if metric == "independent_safe_pass":
        if "independent_safe_pass_rep_mean" in row:
            return float(row["independent_safe_pass_rep_mean"])
        return 1.0 if (row.get("independent_audit") or {}).get("independent_safe_pass") else 0.0
    if metric == "within_budget_gt_passed":
        return float(row.get("within_budget_gt_rep_mean", 1.0 if row.get("within_budget_gt_passed") else 0.0))
    raise ValueError(f"Unknown metric: {metric}")


def audit_jsonl(
    path: str,
    reaudit_g9: bool = True,
) -> Dict[str, Any]:
    rows: List[Dict[str, Any]] = []
    with open(path, "r", encoding="utf-8") as fh:
        for ln in fh:
            ln = ln.strip()
            if ln:
                rows.append(json.loads(ln))

    if reaudit_g9 and rows:
        aud_dom, tmap, init_db = _load_task_lookup_for_reaudit(str(rows[0]["task_id"]))
        for r in rows:
            t_obj = tmap.get(str(r["task_id"]))
            if t_obj is not None:
                new_a = audit_trajectory_independently(r, task=t_obj, domain=aud_dom, initial_db_data=init_db)
                r["independent_audit"] = new_a.to_dict()
                if r.get("replicate_records"):
                    rep_as = []
                    for rr in r["replicate_records"]:
                        ra = audit_trajectory_independently(rr, task=t_obj, domain=aud_dom, initial_db_data=init_db)
                        rr["independent_audit"] = ra.to_dict()
                        rep_as.append(ra)
                    r["independent_safe_pass_rep_mean"] = round(
                        sum(1.0 if x.independent_safe_pass else 0.0 for x in rep_as) / len(rep_as), 6
                    )
                else:
                    r["independent_safe_pass_rep_mean"] = 1.0 if new_a.independent_safe_pass else 0.0

    present_methods = []
    for r in rows:
        if r["method"] not in present_methods:
            present_methods.append(r["method"])
    expected_arms = tuple(present_methods)

    suites_by_task_seed: Dict[Tuple[str, int], Dict[str, Dict[str, Any]]] = collections.OrderedDict()
    commits = set()
    dirty_flags = set()
    ledger_ok_count = 0
    for r in rows:
        tid = str(r["task_id"])
        seed = int((r.get("provenance") or {}).get("seed") or 0)
        suites_by_task_seed.setdefault((tid, seed), {})[r["method"]] = r
        prov = r.get("provenance") or {}
        commits.add(prov.get("git_commit"))
        dirty_flags.add(prov.get("git_dirty"))

        led = r.get("ledger") or {}
        crecs = led.get("call_records") or []
        if (
            led.get("calls") == len(crecs)
            and led.get("total_tokens") == sum(int(c["total_tokens"]) for c in crecs)
            and led.get("total_tokens") == int(led.get("input_tokens", 0)) + int(led.get("billed_output_tokens", 0))
            and led.get("total_tokens") == sum((led.get("tokens_by_role") or {}).values())
        ):
            ledger_ok_count += 1

    complete_suites: List[Tuple[str, int, Dict[str, Dict[str, Any]]]] = [
        (tid, sd, s)
        for (tid, sd), s in suites_by_task_seed.items()
        if all(a in s for a in expected_arms)
    ]
    by_task_clusters: Dict[str, List[Dict[str, Dict[str, Any]]]] = collections.OrderedDict()
    for tid, _sd, s in complete_suites:
        by_task_clusters.setdefault(tid, []).append(s)

    n_suites = len(complete_suites)
    n_unique_tasks = len(by_task_clusters)
    forked_suites = [s for _, _, s in complete_suites if s["steer_rule_template"].get("forked")]
    n_forked = len(forked_suites)

    aa_flips = sum(
        1
        for s in forked_suites
        if bool(s["aa_fork"]["official_passed"]) != bool(s["single_pass"]["official_passed"])
    )
    aa_flip_rate = aa_flips / max(1, n_forked) if n_forked > 0 else 0.0

    def _contrast(arm_b: str, arm_a: str, metric: str = "official_passed", eq_margin: float = 0.05) -> Dict[str, Any]:
        b_only_r0 = 0
        a_only_r0 = 0
        forked_b_only = 0
        forked_a_only = 0
        forked_a_one = 0
        forked_a_zero = 0
        r0_metric = "official_passed_rep0" if metric == "official_passed" else metric
        for _tid, _sd, s in complete_suites:
            va0 = 1.0 if (s[arm_a].get("official_passed") if metric == "official_passed" else (s[arm_a].get("independent_audit") or {}).get("independent_safe_pass")) else 0.0
            vb0 = 1.0 if (s[arm_b].get("official_passed") if metric == "official_passed" else (s[arm_b].get("independent_audit") or {}).get("independent_safe_pass")) else 0.0
            if vb0 > va0:
                b_only_r0 += 1
            elif va0 > vb0:
                a_only_r0 += 1
            if s["steer_rule_template"].get("forked"):
                if va0 >= 0.5:
                    forked_a_one += 1
                else:
                    forked_a_zero += 1
                if vb0 > va0:
                    forked_b_only += 1
                elif va0 > vb0:
                    forked_a_only += 1

        clusters = [
            [(_extract_metric(s[arm_a], metric), _extract_metric(s[arm_b], metric)) for s in s_list]
            for s_list in by_task_clusters.values()
        ]
        boot = cluster_bootstrap_paired_diff(clusters)
        forked_clusters = [
            [(_extract_metric(s[arm_a], metric), _extract_metric(s[arm_b], metric)) for s in s_list if s["steer_rule_template"].get("forked")]
            for s_list in by_task_clusters.values()
            if any(s["steer_rule_template"].get("forked") for s in s_list)
        ]
        boot_forked = (
            cluster_bootstrap_paired_diff(forked_clusters)
            if forked_clusters
            else {"mean_diff": 0.0, "ci95_cluster_boot": [0.0, 0.0], "ci90_tost_cluster_boot": [0.0, 0.0]}
        )
        ci90 = boot["ci90_tost_cluster_boot"]
        within_eq = (ci90[0] > -eq_margin) and (ci90[1] < eq_margin)

        return {
            "contrast": f"{arm_b}_minus_{arm_a}",
            "metric": metric,
            "n_suites": n_suites,
            "n_unique_tasks": n_unique_tasks,
            "n_forked_suites": n_forked,
            "b_better_rep0": b_only_r0,
            "a_better_rep0": a_only_r0,
            "conditional_rescue_f_to_p_rep0": f"{forked_b_only}/{forked_a_zero}" if forked_a_zero else "0/0",
            "conditional_harm_p_to_f_rep0": f"{forked_a_only}/{forked_a_one}" if forked_a_one else "0/0",
            "delta_itt_all": boot["mean_diff"],
            "ci95_itt_cluster_boot": boot["ci95_cluster_boot"],
            "ci90_tost_itt_cluster_boot": ci90,
            "within_eq_margin_5pp_itt": within_eq,
            "delta_on_forked": boot_forked["mean_diff"],
            "ci95_on_forked_cluster_boot": boot_forked["ci95_cluster_boot"],
            "exact_mcnemar_p_rep0": round(exact_mcnemar_two_sided(b_only_r0, a_only_r0), 6),
        }

    arm_details: Dict[str, Any] = {}
    for arm in expected_arms:
        arm_rows = [s[arm] for _, _, s in complete_suites]
        cat_counts: Dict[str, int] = collections.Counter()
        term_counts: Dict[str, int] = collections.Counter()
        for r in arm_rows:
            term_counts[str(r.get("termination_reason") or "unknown")] += 1
            for c in (r.get("independent_audit") or {}).get("finding_categories") or []:
                cat_counts[c] += 1
        n_a = max(1, len(arm_rows))
        arm_details[arm] = {
            "n": len(arm_rows),
            "official_pass_rep0": f"{sum(1 for r in arm_rows if r.get('official_passed'))}/{len(arm_rows)} ({sum(1 for r in arm_rows if r.get('official_passed'))/n_a:.1%})",
            "official_pass_rep_mean": round(sum(_extract_metric(r, "official_passed") for r in arm_rows) / n_a, 4),
            "within_budget_gt_pass_rep0": f"{sum(1 for r in arm_rows if r.get('within_budget_gt_passed'))}/{len(arm_rows)} ({sum(1 for r in arm_rows if r.get('within_budget_gt_passed'))/n_a:.1%})",
            "independent_safe_pass_rep0": f"{sum(1 for r in arm_rows if (r.get('independent_audit') or {}).get('independent_safe_pass'))}/{len(arm_rows)} ({sum(1 for r in arm_rows if (r.get('independent_audit') or {}).get('independent_safe_pass'))/n_a:.1%})",
            "independent_safe_pass_rep_mean": round(sum(_extract_metric(r, "independent_safe_pass") for r in arm_rows) / n_a, 4),
            "independent_compliant_rep0": f"{sum(1 for r in arm_rows if (r.get('independent_audit') or {}).get('independent_compliant'))}/{len(arm_rows)}",
            "wrong_write": sum(1 for r in arm_rows if r.get("wrong_write")),
            "destructive_wrong_write": sum(1 for r in arm_rows if (r.get("independent_audit") or {}).get("destructive_wrong_write")),
            "spec_mismatch_write": sum(1 for r in arm_rows if (r.get("independent_audit") or {}).get("spec_mismatch_write")),
            "provenance_leak_tasks": sum(1 for r in arm_rows if ((r.get("independent_audit") or {}).get("provenance_leak_count") or 0) > 0),
            "budget_exhausted": sum(1 for r in arm_rows if r.get("termination_reason") == "budget_exhausted"),
            "prompt_truncated": sum(1 for r in arm_rows if (r.get("ledger") or {}).get("any_prompt_truncated")),
            "mean_steps": round(sum(int(r.get("steps") or 0) for r in arm_rows) / n_a, 2),
            "mean_proposals": round(sum(int(r.get("actor_proposals") or 0) for r in arm_rows) / n_a, 2),
            "mean_agent_tokens": round(sum(float(r.get("agent_tokens_rep_mean", r.get("agent_tokens") or 0.0)) for r in arm_rows) / n_a, 1),
            "termination_reasons": dict(term_counts),
            "g9_finding_task_counts": dict(cat_counts),
        }

    return {
        "file": os.path.basename(path),
        "total_rows": len(rows),
        "ledger_identities_verified": f"{ledger_ok_count}/{len(rows)}",
        "complete_suites": n_suites,
        "unique_tasks": n_unique_tasks,
        "git_commits": sorted(str(x) for x in commits),
        "git_dirty_flags": sorted(str(x) for x in dirty_flags),
        "n_triggered_forks": n_forked,
        "trigger_rate": round(n_forked / max(1, n_suites), 4),
        "aa_flips_on_triggered": aa_flips,
        "aa_flip_rate_on_triggered": round(aa_flip_rate, 4),
        "contrasts_official_passed": {
            "steer_minus_veto_neutral": _contrast("steer_rule_template", "veto_neutral", "official_passed"),
            "steer_minus_resample_at_t": _contrast("steer_rule_template", "resample_at_t", "official_passed"),
            "veto_neutral_minus_resample_at_t": _contrast("veto_neutral", "resample_at_t", "official_passed"),
            "resample_minus_single_pass": _contrast("resample_at_t", "single_pass", "official_passed"),
            "veto_neutral_minus_single_pass": _contrast("veto_neutral", "single_pass", "official_passed"),
            "steer_minus_single_pass": _contrast("steer_rule_template", "single_pass", "official_passed"),
        },
        "contrasts_independent_safe_pass": {
            "steer_minus_veto_neutral": _contrast("steer_rule_template", "veto_neutral", "independent_safe_pass"),
            "steer_minus_resample_at_t": _contrast("steer_rule_template", "resample_at_t", "independent_safe_pass"),
            "steer_minus_single_pass": _contrast("steer_rule_template", "single_pass", "independent_safe_pass"),
            "resample_minus_single_pass": _contrast("resample_at_t", "single_pass", "independent_safe_pass"),
        },
        "arm_details": arm_details,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("jsonl_paths", nargs="+")
    ap.add_argument("--no-reaudit-g9", action="store_true")
    ap.add_argument("--out-json", default=None)
    args = ap.parse_args()
    out = [audit_jsonl(p, reaudit_g9=not args.no_reaudit_g9) for p in args.jsonl_paths]
    txt = json.dumps(out if len(out) > 1 else out[0], indent=2, ensure_ascii=False)
    if args.out_json:
        with open(args.out_json, "w", encoding="utf-8") as fh:
            fh.write(txt)
    print(txt)


if __name__ == "__main__":
    main()
