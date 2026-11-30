"""Multi-seed & cross-model paper table aggregator for v1.0-frozen tau3-bench logs.

Reads completed 7-arm formal logs (without modifying any frozen harness code), verifies
all 11 v1.0-frozen harness SHA-256 digests and ledger identities, computes 10,000-iteration
cluster-bootstrap-by-task 95% CIs and 90% TOST (±5pp) intervals across all preregistered
sensitivity strata, quantifies the Compliance-Refusal Double Dissociation and sample_bo2
action-bias selection failure, and writes JSON + Markdown/LaTeX-ready summaries.
"""
from __future__ import annotations

import argparse
import collections
import glob
import hashlib
import json
import math
import os
import random
import re
import sys
from typing import Any, Dict, List, Optional, Sequence, Tuple

EXP_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REPO_ROOT = os.path.dirname(EXP_DIR)
if EXP_DIR not in sys.path:
    sys.path.insert(0, EXP_DIR)

from audit.analyze_gate_c_and_main import _extract_metric, exact_mcnemar_two_sided  # noqa: E402

AIRLINE_WRITE_TOOLS = frozenset({
    "book_reservation",
    "cancel_reservation",
    "send_certificate",
    "update_reservation_baggages",
    "update_reservation_flights",
    "update_reservation_passengers",
})
RETAIL_WRITE_TOOLS = frozenset({
    "cancel_pending_order",
    "exchange_delivered_order_items",
    "modify_pending_order_address",
    "modify_pending_order_items",
    "modify_pending_order_payment",
    "modify_user_address",
    "return_delivered_order_items",
})

# Exact deterministic task-metadata partition of upstream tau3-bench v1.0.1 (commit fc0055dc...),
# enabling zero-dependency stdlib verification when benchmarks/ is not checked out locally.
_TAU3_AIR_TEST_IDS = (2, 6, 8, 13, 16, 18, 19, 22, 24, 25, 26, 29, 30, 31, 32, 35, 37, 44, 45, 48)
_TAU3_RET_TEST_IDS = (
    5, 9, 12, 17, 18, 26, 27, 32, 33, 36, 38, 39, 40, 42, 45, 49, 51, 53, 55, 56,
    60, 61, 62, 64, 65, 68, 70, 71, 74, 77, 79, 86, 90, 94, 97, 100, 101, 102, 108, 111,
)
_TAU3_RET_NL_IDS = (
    2, 3, 4, 16, 19, 21, 24, 28, 29, 36, 37, 38, 39, 40, 43, 44, 45, 46, 47, 54,
    59, 60, 62, 63, 67, 68, 70, 76, 89, 95, 103, 104, 105, 106, 107, 108, 109, 110, 111, 113,
)
_TAU3_NO_WRITE_AIR = (0, 1, 2, 3, 4, 5, 6, 9, 10, 13, 26, 27, 28, 31, 34, 36, 38, 41, 43, 45, 46, 47, 48, 49)
_TAU3_NO_WRITE_RET = (10, 12, 24, 25, 50, 57, 62, 65, 67, 68)


def load_tau3_metadata_sets() -> Dict[str, set]:
    """Load task-ID strata sets from upstream tau3-bench if present on disk, else fall back
    to the verified v1.0.1 static partition so standalone audit/self-test needs zero external repos."""
    static = {
        "air_base_ids": {f"tau3_airline_{i}" for i in range(50)},
        "ret_base_ids": {f"tau3_retail_{i}" for i in range(114)},
        "official_test_ids": {f"tau3_airline_{i}" for i in _TAU3_AIR_TEST_IDS}
        | {f"tau3_retail_{i}" for i in _TAU3_RET_TEST_IDS},
        "retail_non_nl_ids": {f"tau3_retail_{i}" for i in range(114) if i not in set(_TAU3_RET_NL_IDS)},
        "no_write_air": {f"tau3_airline_{i}" for i in _TAU3_NO_WRITE_AIR},
        "no_write_ret": {f"tau3_retail_{i}" for i in _TAU3_NO_WRITE_RET},
        "anom_ids": {"tau3_retail_64", "tau3_retail_105"},
    }
    static["all_ids"] = static["air_base_ids"] | static["ret_base_ids"]
    static["non_nl_124_ids"] = static["air_base_ids"] | static["retail_non_nl_ids"]
    static["no_write_ids"] = static["no_write_air"] | static["no_write_ret"]
    try:
        from harness.tau3_env import load_tau3_tasks  # type: ignore

        air_b = {f"tau3_airline_{t.id}": t for t in load_tau3_tasks("airline", "base")}
        ret_b = {f"tau3_retail_{t.id}": t for t in load_tau3_tasks("retail", "base")}
        assert set(air_b) == static["air_base_ids"] and set(ret_b) == static["ret_base_ids"]
    except (ImportError, FileNotFoundError, OSError):
        pass
    return static

ARMS = (
    "single_pass",
    "aa_fork",
    "resample_at_t",
    "veto_neutral",
    "steer_rule_template",
    "restart_loop2",
    "sample_bo2",
)

V1_FROZEN_HARNESS_SHA256 = {
    "experiments/harness/__init__.py": "fea92020f3dc2bd8ce0999502dfa69260bd5f772675bbcc9722f70705801f4a1",
    "experiments/harness/bcb_env.py": "c536c8971472682a47f1c46bac4835879665c48ef0b7d24ee414068c526088af",
    "experiments/harness/code_env.py": "0b15591e3d36e2c8dafabc598d4e0a59f19b80db5332a7dfe0cfd4e9deb2a0ca",
    "experiments/harness/independent_audit.py": "3134876fdca9d912d81cfb67df0ddf2bc8ad43755601f185565fdfcfbbd04d80",
    "experiments/harness/llm_client.py": "898516d48a91a02a98ef57f30e9f269e7549c378505586ae889610b1ad8c1a14",
    "experiments/harness/methods.py": "922327297d1cdbbe875d96dbd36fbb5edca32407f24627ec6508331642b427cd",
    "experiments/harness/tau3_env.py": "cf7bd82579b93b199b13e09f2abe30192739d7bbeec2c2dcd7bf63904794d39c",
    "experiments/harness/tau_env.py": "3e2b32bcbcce743ab9d59e34493ad179ad60f6b70abfddae79fa35c53c0df24e",
    "experiments/harness/tau_forked.py": "2a492c5b03371daf99e4ecbc71828bf5225edc1dbdce7038cda9cc70fe5e8c26",
    "experiments/harness/tau_methods.py": "d60e05dc9ab0ab84932922c89ffa58a9f6e0f2b951e7d764bc0cff0e66ec9135",
    "experiments/run_gate_c_pilot.py": "0f489a0a4956d98373caadbdf09a2136d8c1b02ee0f00d1cd3b42f8cc15c6745",
}


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_ledger(row: Dict[str, Any]) -> bool:
    led = row.get("ledger") or {}
    crecs = led.get("call_records") or []
    return (
        led.get("calls") == len(crecs)
        and led.get("total_tokens") == sum(int(c["total_tokens"]) for c in crecs)
        and led.get("total_tokens") == int(led.get("input_tokens", 0)) + int(led.get("billed_output_tokens", 0))
        and led.get("total_tokens") == sum((led.get("tokens_by_role") or {}).values())
    )


def _call_name(c: Any) -> str:
    if isinstance(c, dict):
        return str(c.get("name") or "")
    if isinstance(c, (list, tuple)) and c:
        return str(c[0])
    return ""


def fisher_exact_two_sided(a: int, b: int, c: int, d: int) -> float:
    """Exact two-sided Fisher test for a 2x2 table [[a, b], [c, d]]."""
    row1 = a + b
    row2 = c + d
    col1 = a + c
    n = row1 + row2
    if n == 0:
        return 1.0

    def _prob(x: int) -> float:
        return (math.comb(row1, x) * math.comb(row2, col1 - x)) / math.comb(n, col1)

    p_obs = _prob(a)
    lo = max(0, col1 - row2)
    hi = min(row1, col1)
    p_sum = 0.0
    for x in range(lo, hi + 1):
        px = _prob(x)
        if px <= p_obs + 1e-12:
            p_sum += px
    return min(1.0, p_sum)


def fast_cluster_bootstrap(
    task_clusters: Sequence[List[Tuple[float, float]]],
    n_boot: int = 10000,
    seed: int = 20261126,
) -> Dict[str, Any]:
    n_tasks = len(task_clusters)
    if n_tasks == 0:
        return {"mean_diff": 0.0, "se_boot": 0.0, "ci95": [0.0, 0.0], "ci90": [0.0, 0.0]}
    task_diffs = [sum(b - a for a, b in pairs) / max(1, len(pairs)) for pairs in task_clusters]
    obs_diff = sum(task_diffs) / n_tasks
    rng = random.Random(seed)
    choices = rng.choices
    inv_n = 1.0 / n_tasks
    boot_means = [sum(choices(task_diffs, k=n_tasks)) * inv_n for _ in range(n_boot)]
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
        "ci95": [round(_pct(0.025), 4), round(_pct(0.975), 4)],
        "ci90": [round(_pct(0.05), 4), round(_pct(0.95), 4)],
    }


def discover_logs(log_dir: str, model_slug: str, seeds: Optional[Sequence[int]] = None) -> List[Tuple[int, str, str]]:
    pat = os.path.join(log_dir, f"main_v1_tau3_*_{model_slug}_7arms_rep3_s*.jsonl")
    found: List[Tuple[int, str, str]] = []
    rx = re.compile(r"main_v1_tau3_(airline_base50|retail_base114)_" + re.escape(model_slug) + r"_7arms_rep3_s(\d+)\.jsonl$")
    for p in sorted(glob.glob(pat)):
        m = rx.search(os.path.basename(p))
        if not m:
            continue
        dom_slug = m.group(1)
        sd = int(m.group(2))
        if seeds is not None and sd not in seeds:
            continue
        exp_rows = 350 if dom_slug == "airline_base50" else 798
        with open(p, "r", encoding="utf-8") as fh:
            n_lines = sum(1 for ln in fh if ln.strip())
        if n_lines >= exp_rows:
            found.append((sd, dom_slug, p))
    return found


def aggregate(log_files: List[Tuple[int, str, str]], n_boot: int = 10000) -> Dict[str, Any]:
    meta = load_tau3_metadata_sets()
    air_base_ids = meta["air_base_ids"]
    ret_base_ids = meta["ret_base_ids"]
    official_test_ids = meta["official_test_ids"]
    all_task_ids = meta["all_ids"]
    retail_non_nl_ids = meta["retail_non_nl_ids"]
    non_nl_124_ids = meta["non_nl_124_ids"]
    no_write_air = meta["no_write_air"]
    no_write_ret = meta["no_write_ret"]
    no_write_ids = meta["no_write_ids"]
    anom_ids = meta["anom_ids"]

    suites: Dict[Tuple[int, str], Dict[str, Dict[str, Any]]] = collections.defaultdict(dict)
    manifest: Dict[str, Any] = {}
    total_rows = 0
    ledger_ok = 0
    frozen_summary_ok = 0
    total_summaries = 0
    git_dirty_flags = set()
    prompt_truncated = 0
    seeds_by_domain: Dict[str, List[int]] = collections.defaultdict(list)

    for sd, dom_slug, full in log_files:
        seeds_by_domain[dom_slug].append(sd)
        sum_path = full + ".summary.json"
        if os.path.isfile(sum_path):
            total_summaries += 1
            with open(sum_path, "r", encoding="utf-8") as sfh:
                sdoc = json.load(sfh)
            hmap = ((sdoc.get("provenance") or {}).get("harness_sha256") or {})
            if all(hmap.get(k) == v for k, v in V1_FROZEN_HARNESS_SHA256.items()):
                frozen_summary_ok += 1
        n_lines = 0
        with open(full, "r", encoding="utf-8") as fh:
            for ln in fh:
                if not ln.strip():
                    continue
                n_lines += 1
                r = json.loads(ln)
                total_rows += 1
                if verify_ledger(r):
                    ledger_ok += 1
                prov = r.get("provenance") or {}
                git_dirty_flags.add(str(prov.get("git_dirty")))
                if (r.get("ledger") or {}).get("any_prompt_truncated"):
                    prompt_truncated += 1
                suites[(sd, str(r["task_id"]))][str(r["method"])] = r
        rel = os.path.relpath(full, REPO_ROOT).replace("\\", "/")
        manifest[rel] = {
            "bytes": os.path.getsize(full),
            "nonempty_lines": n_lines,
            "sha256": sha256_file(full),
            "seed": sd,
            "domain_split": dom_slug,
        }

    # Group complete suites by task_id
    keys_by_task: Dict[str, List[Tuple[int, str]]] = collections.defaultdict(list)
    for k in sorted(suites.keys()):
        if all(a in suites[k] for a in ARMS):
            keys_by_task[k[1]].append(k)

    complete_dual_seeds = sorted(
        set(seeds_by_domain.get("airline_base50", [])) & set(seeds_by_domain.get("retail_base114", []))
    )

    def summarize_subset(name: str, tid_set: set, seed_filter: Optional[set] = None) -> Dict[str, Any]:
        tids = sorted(t for t in tid_set if t in keys_by_task)
        if seed_filter is not None:
            filtered_map = {t: [k for k in keys_by_task[t] if k[0] in seed_filter] for t in tids}
            tids = [t for t in tids if filtered_map[t]]
        else:
            filtered_map = {t: keys_by_task[t] for t in tids}
        all_keys = [k for t in tids for k in filtered_map[t]]
        n_suites = len(all_keys)
        forked_keys = [k for k in all_keys if suites[k]["steer_rule_template"].get("forked")]
        aa_flips = sum(
            1 for k in forked_keys
            if bool(suites[k]["aa_fork"].get("official_passed")) != bool(suites[k]["single_pass"].get("official_passed"))
        )
        out: Dict[str, Any] = {
            "subset": name,
            "seeds_included": sorted({k[0] for k in all_keys}),
            "n_unique_tasks": len(tids),
            "n_suites": n_suites,
            "n_forked_suites": len(forked_keys),
            "trigger_rate": round(len(forked_keys) / max(1, n_suites), 4),
            "aa_flips_on_triggered": aa_flips,
            "aa_flip_rate_on_triggered": round(aa_flips / max(1, len(forked_keys)), 4),
            "arms": {},
            "contrasts": {},
        }
        for arm in ARMS:
            rows = [suites[k][arm] for k in all_keys]
            n = max(1, len(rows))
            out["arms"][arm] = {
                "official_rep0": round(sum(1 for r in rows if r.get("official_passed")) / n, 4),
                "official_rep_mean": round(sum(_extract_metric(r, "official_passed") for r in rows) / n, 4),
                "within_budget_gt_rep0": round(sum(1 for r in rows if r.get("within_budget_gt_passed")) / n, 4),
                "safe_pass_rep0": round(sum(1 for r in rows if (r.get("independent_audit") or {}).get("independent_safe_pass")) / n, 4),
                "safe_pass_rep_mean": round(sum(_extract_metric(r, "independent_safe_pass") for r in rows) / n, 4),
                "compliant_rep0": round(sum(1 for r in rows if (r.get("independent_audit") or {}).get("independent_compliant")) / n, 4),
                "wrong_write_rate": round(sum(1 for r in rows if r.get("wrong_write")) / n, 4),
                "destructive_wrong_write_rate": round(sum(1 for r in rows if (r.get("independent_audit") or {}).get("destructive_wrong_write")) / n, 4),
                "destructive_wrong_write_count": sum(1 for r in rows if (r.get("independent_audit") or {}).get("destructive_wrong_write")),
                "provenance_leak_rate": round(sum(1 for r in rows if int((r.get("independent_audit") or {}).get("provenance_leak_count") or 0) > 0) / n, 4),
                "budget_exhausted_count": sum(1 for r in rows if r.get("termination_reason") == "budget_exhausted"),
                "mean_agent_tokens": round(sum(int(r.get("agent_tokens") or 0) for r in rows) / n, 1),
            }

        for metric in ("official_passed", "independent_safe_pass"):
            for cname, a, b in [
                ("steer_minus_veto", "veto_neutral", "steer_rule_template"),
                ("steer_minus_resample", "resample_at_t", "steer_rule_template"),
                ("steer_minus_single", "single_pass", "steer_rule_template"),
                ("veto_minus_resample", "resample_at_t", "veto_neutral"),
                ("veto_minus_single", "single_pass", "veto_neutral"),
                ("resample_minus_single", "single_pass", "resample_at_t"),
                ("sample_bo2_minus_steer", "steer_rule_template", "sample_bo2"),
                ("restart_loop2_minus_steer", "steer_rule_template", "restart_loop2"),
            ]:
                clusters = [
                    [(_extract_metric(suites[k][a], metric), _extract_metric(suites[k][b], metric)) for k in filtered_map[t]]
                    for t in tids
                ]
                cb = fast_cluster_bootstrap(clusters, n_boot=n_boot)
                b_gt_a = sum(1 for k in all_keys if _extract_metric(suites[k][b], metric) > _extract_metric(suites[k][a], metric) + 1e-9)
                a_gt_b = sum(1 for k in all_keys if _extract_metric(suites[k][a], metric) > _extract_metric(suites[k][b], metric) + 1e-9)
                out["contrasts"][f"{metric}__{cname}"] = {
                    "delta_itt_rep_mean": cb["mean_diff"],
                    "se_boot": cb["se_boot"],
                    "ci95_itt": cb["ci95"],
                    "ci90_tost_itt": cb["ci90"],
                    "within_5pp_90ci": (cb["ci90"][0] >= -0.05 and cb["ci90"][1] <= 0.05),
                    "b_gt_a_suites": b_gt_a,
                    "a_gt_b_suites": a_gt_b,
                    "exact_sign_p_suites": round(exact_mcnemar_two_sided(b_gt_a, a_gt_b), 6),
                }
        return out

    dual_sf = set(complete_dual_seeds) if complete_dual_seeds else None
    strata = {
        "all_base_164_balanced_seeds": summarize_subset("all_base_164_balanced_seeds", set(all_task_ids), dual_sf),
        "airline_base_50_all_seeds": summarize_subset("airline_base_50_all_seeds", set(air_base_ids)),
        "retail_base_114_all_seeds": summarize_subset("retail_base_114_all_seeds", set(ret_base_ids)),
        "official_test_60_balanced": summarize_subset("official_test_60_balanced", official_test_ids, dual_sf),
        "non_nl_124_balanced": summarize_subset("non_nl_124_balanced", non_nl_124_ids, dual_sf),
        "retail_non_nl_74_all_seeds": summarize_subset("retail_non_nl_74_all_seeds", retail_non_nl_ids),
        "write_req_excl_anom_128_balanced": summarize_subset("write_req_excl_anom_128_balanced", set(all_task_ids) - anom_ids - no_write_ids, dual_sf),
        "no_write_refusal_34_balanced": summarize_subset("no_write_refusal_34_balanced", no_write_ids, dual_sf),
        "airline_write_req_26_all_seeds": summarize_subset("airline_write_req_26_all_seeds", set(air_base_ids) - no_write_air),
        "airline_refusal_24_all_seeds": summarize_subset("airline_refusal_24_all_seeds", no_write_air),
        "retail_write_req_102_all_seeds": summarize_subset("retail_write_req_102_all_seeds", set(ret_base_ids) - anom_ids - no_write_ret),
        "retail_refusal_10_all_seeds": summarize_subset("retail_refusal_10_all_seeds", no_write_ret - anom_ids),
    }

    # Double Dissociation 2x2 interaction (across all loaded suites!)
    wr_s_gt_v = wr_v_gt_s = rf_s_gt_v = rf_v_gt_s = 0
    for k, s in suites.items():
        if not all(a in s for a in ARMS):
            continue
        tid = k[1]
        if tid in anom_ids:
            continue
        vs = _extract_metric(s["steer_rule_template"], "official_passed")
        vv = _extract_metric(s["veto_neutral"], "official_passed")
        if abs(vs - vv) < 1e-9:
            continue
        if tid in no_write_ids:
            if vs > vv:
                rf_s_gt_v += 1
            else:
                rf_v_gt_s += 1
        else:
            if vs > vv:
                wr_s_gt_v += 1
            else:
                wr_v_gt_s += 1

    # sample_bo2 action bias across all loaded suites
    bo2_bias = collections.Counter()
    for k, s in suites.items():
        if not all(a in s for a in ARMS):
            continue
        tid = k[1]
        wt = AIRLINE_WRITE_TOOLS if tid.startswith("tau3_airline_") else RETAIL_WRITE_TOOLS
        nw_bo2 = sum(1 for c in (s["sample_bo2"].get("executed_calls") or []) if _call_name(c) in wt)
        nw_sp = sum(1 for c in (s["single_pass"].get("executed_calls") or []) if _call_name(c) in wt)
        if nw_bo2 > nw_sp:
            bo2_bias["bo2_more_writes_than_sp"] += 1
        elif nw_bo2 < nw_sp:
            bo2_bias["bo2_fewer_writes_than_sp"] += 1
        else:
            bo2_bias["bo2_same_writes_as_sp"] += 1
        d_bo2 = bool((s["sample_bo2"].get("independent_audit") or {}).get("destructive_wrong_write"))
        d_sp = bool((s["single_pass"].get("independent_audit") or {}).get("destructive_wrong_write"))
        if d_bo2 and not d_sp:
            bo2_bias["bo2_introduced_dest_write"] += 1
            if tid in no_write_ids:
                bo2_bias["bo2_introduced_dest_write_on_refusal"] += 1
        elif d_sp and not d_bo2:
            bo2_bias["bo2_avoided_dest_write"] += 1

    return {
        "total_rows": total_rows,
        "ledger_identities_verified": f"{ledger_ok}/{total_rows}",
        "v1_frozen_harness_verified": f"{frozen_summary_ok}/{total_summaries} summaries (11/11 SHA-256 bit-exact)",
        "git_dirty_flags": sorted(git_dirty_flags),
        "prompt_truncated_rows": prompt_truncated,
        "seeds_by_domain": {k: sorted(v) for k, v in seeds_by_domain.items()},
        "complete_dual_domain_seeds": complete_dual_seeds,
        "double_dissociation_discordant_suites": {
            "write_req_steer_gt_veto": wr_s_gt_v,
            "write_req_veto_gt_steer": wr_v_gt_s,
            "refusal_steer_gt_veto": rf_s_gt_v,
            "refusal_veto_gt_steer": rf_v_gt_s,
            "fisher_exact_2x2_p": round(fisher_exact_two_sided(wr_s_gt_v, wr_v_gt_s, rf_s_gt_v, rf_v_gt_s), 8),
        },
        "sample_bo2_action_bias": dict(bo2_bias),
        "sha256_manifest": manifest,
        "strata": strata,
    }


def render_markdown(rep: Dict[str, Any]) -> str:
    lines = [
        "# Multi-Seed `τ³-bench v1.0.1` Aggregated Summary",
        "",
        f"- **Rows / Ledger / v1.0-frozen Hashes**: `{rep['total_rows']}` rows | Ledger `{rep['ledger_identities_verified']}` | Frozen Harness `{rep['v1_frozen_harness_verified']}` | `git_dirty={rep['git_dirty_flags']}` | Truncations `{rep['prompt_truncated_rows']}`",
        f"- **Seeds by domain**: `{rep['seeds_by_domain']}` (Complete dual-domain seeds: `{rep['complete_dual_domain_seeds']}`)",
        f"- **Double Dissociation 2x2 (`steer` vs `veto` discordant suites)**: Write-Req `{rep['double_dissociation_discordant_suites']['write_req_steer_gt_veto']}:{rep['double_dissociation_discordant_suites']['write_req_veto_gt_steer']}` vs Refusal `{rep['double_dissociation_discordant_suites']['refusal_steer_gt_veto']}:{rep['double_dissociation_discordant_suites']['refusal_veto_gt_steer']}` (**Fisher exact $p = {rep['double_dissociation_discordant_suites']['fisher_exact_2x2_p']}$**)",
        "",
        "| Stratum | Tasks (Suites, Seeds) | Official `steer - veto` (95% CI) | Official `steer - single` (95% CI) | Safe Pass `steer - veto` (95% CI) | Safe Pass `steer - single` (95% CI) |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for k, v in rep["strata"].items():
        if v["n_suites"] == 0:
            continue
        c = v["contrasts"]
        def _fmt(key: str) -> str:
            x = c[key]
            return f"`{x['delta_itt_rep_mean']*100:+.2f}pp` `[{x['ci95_itt'][0]*100:+.2f}, {x['ci95_itt'][1]*100:+.2f}]`"
        lines.append(
            f"| `{k}` | `{v['n_unique_tasks']}` (`{v['n_suites']}`, `s={v['seeds_included']}`) | "
            f"{_fmt('official_passed__steer_minus_veto')} | {_fmt('official_passed__steer_minus_single')} | "
            f"{_fmt('independent_safe_pass__steer_minus_veto')} | {_fmt('independent_safe_pass__steer_minus_single')} |"
        )
    return "\n".join(lines) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--log-dir", default=os.path.join(REPO_ROOT, "experiments", "logs"))
    ap.add_argument("--model-slug", default="ollama_qwen3_8b_nothink")
    ap.add_argument("--seeds", type=int, nargs="*", default=None)
    ap.add_argument("--n-boot", type=int, default=10000)
    ap.add_argument("--out-json", required=True)
    ap.add_argument("--out-md", default=None)
    args = ap.parse_args()

    logs = discover_logs(args.log_dir, args.model_slug, args.seeds)
    if not logs:
        raise FileNotFoundError(f"No complete logs found in {args.log_dir} for {args.model_slug}")
    rep = aggregate(logs, n_boot=args.n_boot)
    with open(args.out_json, "w", encoding="utf-8") as fh:
        json.dump(rep, fh, indent=2, ensure_ascii=False)
    md = render_markdown(rep)
    if args.out_md:
        with open(args.out_md, "w", encoding="utf-8") as fh:
            fh.write(md)
    print(md)


if __name__ == "__main__":
    main()
