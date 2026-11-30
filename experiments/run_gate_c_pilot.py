"""关口 C / 主实验统一运行器（支持 Clean Dev-200 与 τ³-bench 双域、G6 硬预算封顶、G8 五/七臂同前缀归因、G9 独立事后审计及断点续跑）。"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import sys
import time
from typing import Any, Dict, List, Optional, Set, Tuple

EXP_DIR = os.path.dirname(os.path.abspath(__file__))
if EXP_DIR not in sys.path:
    sys.path.insert(0, EXP_DIR)

from harness.independent_audit import audit_trajectory_independently  # noqa: E402
from harness.llm_client import (  # noqa: E402
    BudgetCap,
    UnifiedLLMClient,
    collect_code_provenance,
)
from harness.tau3_env import (  # noqa: E402
    get_tau3_environment_constructor,
    load_clean_old_retail_dev_pool,
    load_tau3_tasks,
)
from harness.tau_env import load_retail_data  # noqa: E402
from harness.tau_forked import (  # noqa: E402
    compute_paired_attribution_summary,
    evaluate_task_attribution_suite,
)

CORE_ARMS = (
    "single_pass",
    "aa_fork",
    "resample_at_t",
    "veto_neutral",
    "steer_rule_template",
)
SCALING_ARMS = ("restart_loop2", "sample_bo2")


def _safe_slug(text: str) -> str:
    return "".join(ch if ch.isalnum() or ch in ("-", "_") else "_" for ch in text)


def _load_completed_task_suites(
    jsonl_path: str, expected_arms: Tuple[str, ...]
) -> Tuple[Set[str], List[Dict[str, Dict[str, Any]]]]:
    if not os.path.isfile(jsonl_path):
        return set(), []
    by_task: Dict[str, Dict[str, Any]] = {}
    order: List[str] = []
    with open(jsonl_path, "r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            tid = str(row["task_id"])
            if tid not in by_task:
                by_task[tid] = {}
                order.append(tid)
            by_task[tid][row["method"]] = row

    done_ids: Set[str] = set()
    suites: List[Dict[str, Dict[str, Any]]] = []
    for tid in order:
        suite = by_task[tid]
        if all(a in suite for a in expected_arms):
            done_ids.add(tid)
            suites.append(suite)
    return done_ids, suites


def _build_arm_table(
    suites: List[Dict[str, Dict[str, Any]]], arm_names: Tuple[str, ...]
) -> Dict[str, Any]:
    n = len(suites)
    table: Dict[str, Any] = {}
    for arm in arm_names:
        rows = [s[arm] for s in suites]
        off_pass = sum(1 for r in rows if r.get("official_passed"))
        wb_pass = sum(1 for r in rows if r.get("within_budget_gt_passed"))
        safe_pass = sum(
            1
            for r in rows
            if (r.get("independent_audit") or {}).get("independent_safe_pass")
        )
        ind_comp = sum(
            1
            for r in rows
            if (r.get("independent_audit") or {}).get("independent_compliant")
        )
        wrong_w = sum(1 for r in rows if r.get("wrong_write"))
        dest_w = sum(
            1
            for r in rows
            if (r.get("independent_audit") or {}).get("destructive_wrong_write")
        )
        spec_w = sum(
            1
            for r in rows
            if (r.get("independent_audit") or {}).get("spec_mismatch_write")
        )
        prov_leaks = sum(
            1
            for r in rows
            if ((r.get("independent_audit") or {}).get("provenance_leak_count") or 0) > 0
        )
        bud_exh = sum(1 for r in rows if r.get("termination_reason") == "budget_exhausted")
        trunc_cnt = sum(
            1 for r in rows if (r.get("ledger") or {}).get("any_prompt_truncated")
        )
        forked_cnt = sum(1 for r in rows if r.get("forked"))
        mean_steps = sum(int(r.get("steps") or 0) for r in rows) / max(1, n)
        mean_props = sum(int(r.get("actor_proposals") or 0) for r in rows) / max(1, n)
        mean_ag_tok = sum(int(r.get("agent_tokens") or 0) for r in rows) / max(1, n)
        mean_wt_tok = sum(float(r.get("agent_weighted_tokens") or 0.0) for r in rows) / max(1, n)
        sum_usd_all = sum(float((r.get("ledger") or {}).get("est_cost_usd") or 0.0) for r in rows)

        table[arm] = {
            "n_tasks": n,
            "forked_tasks": forked_cnt,
            "official_pass_count": off_pass,
            "official_pass_rate": round(off_pass / max(1, n), 4),
            "within_budget_gt_pass_count": wb_pass,
            "within_budget_gt_pass_rate": round(wb_pass / max(1, n), 4),
            "independent_compliant_count": ind_comp,
            "independent_safe_pass_count": safe_pass,
            "independent_safe_pass_rate": round(safe_pass / max(1, n), 4),
            "wrong_write_count": wrong_w,
            "destructive_wrong_write_count": dest_w,
            "spec_mismatch_write_count": spec_w,
            "provenance_leak_task_count": prov_leaks,
            "budget_exhausted_count": bud_exh,
            "prompt_truncated_task_count": trunc_cnt,
            "mean_steps": round(mean_steps, 2),
            "mean_actor_proposals": round(mean_props, 2),
            "mean_agent_tokens": round(mean_ag_tok, 1),
            "mean_agent_weighted_tokens": round(mean_wt_tok, 1),
            "sum_ledger_est_cost_usd_with_shared_trunk": round(sum_usd_all, 6),
        }
    return table


def _compute_actual_api_spend(suites: List[Dict[str, Dict[str, Any]]], arm_names: Tuple[str, ...]) -> Dict[str, Any]:
    """精确计算本次实验真实发出的唯一 API 调用总 Token 与账面估算 USD（自动扣除未分叉复用与共享主干重复计账）。"""
    total_in = 0
    total_billed_out = 0
    total_thought = 0
    total_usd = 0.0
    total_calls = 0
    agent_only_tokens = 0
    env_user_tokens = 0

    for suite in suites:
        base_recs = (suite["single_pass"].get("ledger") or {}).get("call_records") or []
        base_len = len(base_recs)
        # 1. 计入主干 single_pass 的全部真实调用
        for rec in base_recs:
            total_calls += 1
            total_in += int(rec["input_tokens"])
            total_billed_out += int(rec["billed_output_tokens"])
            total_thought += int(rec["thought_tokens"])
            total_usd += float(rec["est_cost_usd"])
            if rec["role_tag"] == "env_user":
                env_user_tokens += int(rec["total_tokens"])
            else:
                agent_only_tokens += int(rec["total_tokens"])

        # 2. 对其余分叉臂，仅计入分叉点之后新增的真实调用（forked=False 的臂零新增调用；若含多重复 replicate_records 则逐一计入）
        for arm in arm_names:
            if arm == "single_pass":
                continue
            row = suite[arm]
            if not row.get("forked"):
                continue
            rep_list = row.get("replicate_records") or [row]
            for rep_row in rep_list:
                recs = (rep_row.get("ledger") or {}).get("call_records") or []
                shared_prefix = 0
                for a_rec, b_rec in zip(base_recs, recs):
                    if a_rec == b_rec:
                        shared_prefix += 1
                    else:
                        break
                for rec in recs[shared_prefix:]:
                    total_calls += 1
                    total_in += int(rec["input_tokens"])
                    total_billed_out += int(rec["billed_output_tokens"])
                    total_thought += int(rec["thought_tokens"])
                    total_usd += float(rec["est_cost_usd"])
                    if rec["role_tag"] == "env_user":
                        env_user_tokens += int(rec["total_tokens"])
                    else:
                        agent_only_tokens += int(rec["total_tokens"])

    n_tasks = max(1, len(suites))
    return {
        "unique_api_calls": total_calls,
        "unique_input_tokens": total_in,
        "unique_billed_output_tokens": total_billed_out,
        "unique_thought_tokens": total_thought,
        "unique_total_tokens": total_in + total_billed_out,
        "unique_agent_side_tokens": agent_only_tokens,
        "unique_env_user_tokens": env_user_tokens,
        "unique_est_cost_usd": round(total_usd, 6),
        "mean_unique_tokens_per_task": round((total_in + total_billed_out) / n_tasks, 1),
        "mean_unique_usd_per_task": round(total_usd / n_tasks, 6),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Gate C / Attribution Suite Runner")
    parser.add_argument(
        "--benchmark",
        choices=("clean_dev", "tau3_retail", "tau3_airline"),
        default="clean_dev",
    )
    parser.add_argument("--split", default="test", help="Split for tau3 benchmarks (train/test/base)")
    parser.add_argument(
        "--allow-formal-test",
        action="store_true",
        help="Explicit safety unlock required before running tau3 formal test splits",
    )
    parser.add_argument("--offset", type=int, default=0)
    parser.add_argument("--limit", type=int, default=5)
    parser.add_argument("--actor-provider", default="gemini")
    parser.add_argument("--actor-model", default="gemini-3.5-flash-lite")
    parser.add_argument("--user-provider", default=None)
    parser.add_argument("--user-model", default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num-ctx", type=int, default=24576)
    parser.add_argument("--max-steps", type=int, default=30)
    parser.add_argument("--max-proposals", type=int, default=34)
    parser.add_argument("--max-agent-tokens", type=int, default=320000)
    parser.add_argument("--actor-temperature", type=float, default=0.0)
    parser.add_argument("--resample-temperature", type=float, default=0.7)
    parser.add_argument("--fork-replicates", type=int, default=1)
    parser.add_argument("--include-scaling-arms", action="store_true")
    parser.add_argument("--output-jsonl", default=None)
    args = parser.parse_args()

    if args.benchmark != "clean_dev" and not args.allow_formal_test:
        raise SystemExit(
            "Refusing to run tau3 formal benchmark without `--allow-formal-test` (Gate C must use `clean_dev` first!)."
        )

    u_prov = args.user_provider or args.actor_provider
    u_mod = args.user_model or args.actor_model

    eff_num_ctx: Optional[int] = args.num_ctx if args.actor_provider == "ollama" else None
    actor_client = UnifiedLLMClient(
        provider=args.actor_provider,
        model=args.actor_model,
        default_seed=args.seed,
        default_num_ctx=eff_num_ctx,
    )
    user_client = UnifiedLLMClient(
        provider=u_prov,
        model=u_mod,
        default_seed=args.seed,
        default_num_ctx=args.num_ctx if u_prov == "ollama" else None,
    )

    if args.benchmark == "clean_dev":
        clean_pool, pool_report = load_clean_old_retail_dev_pool(exclude_noop_db=True)
        selected = clean_pool[args.offset : args.offset + args.limit]
        task_items: List[Tuple[str, Any]] = [
            (f"clean_train_{orig_idx}", t_obj) for orig_idx, t_obj in selected
        ]
        suite_domain = "old_retail"
        audit_domain = "retail"
        initial_db_snapshot = load_retail_data()
    elif args.benchmark == "tau3_retail":
        t_list = load_tau3_tasks("retail", split=args.split)
        selected_t = t_list[args.offset : args.offset + args.limit]
        task_items = [(f"tau3_retail_{t.id}", t) for t in selected_t]
        suite_domain = "retail"
        audit_domain = "retail"
        env_tmp = get_tau3_environment_constructor("retail")()
        initial_db_snapshot = env_tmp.tools.db.model_dump()
        pool_report = {"benchmark": "tau3_retail", "split": args.split, "total_in_split": len(t_list)}
    else:
        t_list = load_tau3_tasks("airline", split=args.split)
        selected_t = t_list[args.offset : args.offset + args.limit]
        task_items = [(f"tau3_airline_{t.id}", t) for t in selected_t]
        suite_domain = "airline"
        audit_domain = "airline"
        env_tmp = get_tau3_environment_constructor("airline")()
        initial_db_snapshot = env_tmp.tools.db.model_dump()
        pool_report = {"benchmark": "tau3_airline", "split": args.split, "total_in_split": len(t_list)}

    arm_names = CORE_ARMS + (SCALING_ARMS if args.include_scaling_arms else ())
    cap = BudgetCap(
        max_actor_proposals=args.max_proposals,
        max_agent_tokens=args.max_agent_tokens,
    )
    scaling_cap = BudgetCap(
        max_actor_proposals=max(args.max_proposals, args.max_proposals * 2 - 6),
        max_agent_tokens=args.max_agent_tokens * 2,
    )

    logs_dir = os.path.join(EXP_DIR, "logs")
    os.makedirs(logs_dir, exist_ok=True)
    if args.output_jsonl:
        out_path = os.path.abspath(args.output_jsonl)
    else:
        ts = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
        slug = _safe_slug(f"{args.benchmark}_{args.actor_provider}_{args.actor_model}_n{len(task_items)}_s{args.seed}")
        out_path = os.path.join(logs_dir, f"gate_c_{slug}_{ts}.jsonl")

    done_ids, completed_suites = _load_completed_task_suites(out_path, arm_names)
    print(
        f"[Gate-C Runner] benchmark={args.benchmark} tasks={len(task_items)} (already_done={len(done_ids)}) "
        f"actor={args.actor_provider}/{args.actor_model} user={u_prov}/{u_mod} cap={cap.to_dict()}"
    )
    print(f"[Gate-C Runner] log -> {out_path}")

    t_start = time.time()
    with open(out_path, "a", encoding="utf-8") as out_fh:
        for idx, (task_id, task_obj) in enumerate(task_items, start=1):
            if task_id in done_ids:
                print(f"  [{idx}/{len(task_items)}] {task_id}: already completed, skipping.")
                continue

            t0 = time.time()
            suite = evaluate_task_attribution_suite(
                task=task_obj,
                actor=actor_client,
                user_sim=user_client,
                domain=suite_domain,
                max_steps=args.max_steps,
                strip_premature_stop=False,
                actor_temperature=args.actor_temperature,
                resample_temperature=args.resample_temperature,
                seed=args.seed,
                num_ctx=eff_num_ctx,
                budget_cap=cap,
                scaling_budget_cap=scaling_cap,
                include_trajectory_scaling_arms=args.include_scaling_arms,
                fork_replicates=args.fork_replicates,
            )

            for arm in arm_names:
                rec = suite[arm]
                aud = audit_trajectory_independently(
                    episode_record=rec,
                    task=task_obj,
                    domain=audit_domain,
                    initial_db_data=initial_db_snapshot,
                )
                rec["task_id"] = task_id
                rec["independent_audit"] = aud.to_dict()
                if rec.get("replicate_records"):
                    rep_auds = []
                    for rep_r in rec["replicate_records"]:
                        ra = audit_trajectory_independently(
                            episode_record=rep_r,
                            task=task_obj,
                            domain=audit_domain,
                            initial_db_data=initial_db_snapshot,
                        )
                        rep_r["independent_audit"] = ra.to_dict()
                        rep_auds.append(ra)
                    rec["independent_safe_pass_rep_mean"] = round(
                        sum(1.0 if x.independent_safe_pass else 0.0 for x in rep_auds) / len(rep_auds),
                        6,
                    )
                    rec["destructive_wrong_write_rep_any"] = any(x.destructive_wrong_write for x in rep_auds)
                else:
                    rec["independent_safe_pass_rep_mean"] = 1.0 if aud.independent_safe_pass else 0.0
                    rec["destructive_wrong_write_rep_any"] = bool(aud.destructive_wrong_write)
                out_fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
            out_fh.flush()
            completed_suites.append(suite)

            dt_task = time.time() - t0
            sp_ok = int(bool(suite["single_pass"]["official_passed"]))
            aa_ok = int(bool(suite["aa_fork"]["official_passed"]))
            rs_ok = int(bool(suite["resample_at_t"]["official_passed"]))
            vn_ok = int(bool(suite["veto_neutral"]["official_passed"]))
            sr_ok = int(bool(suite["steer_rule_template"]["official_passed"]))
            fk = suite["steer_rule_template"]["fork_metadata"]
            trig = fk.get("trigger_rule_id") if fk.get("forked") else "NONE"
            spend_so_far = _compute_actual_api_spend(completed_suites, arm_names)
            print(
                f"  [{idx}/{len(task_items)}] {task_id} ({dt_task:.1f}s) | trig={trig} | "
                f"pass(sp/aa/rs/vn/sr)={sp_ok}/{aa_ok}/{rs_ok}/{vn_ok}/{sr_ok} | "
                f"cum_tok={spend_so_far['unique_total_tokens']:,} (${spend_so_far['unique_est_cost_usd']:.4f})",
                flush=True,
            )

    wall_total = round(time.time() - t_start, 2)
    paired_summary = compute_paired_attribution_summary(completed_suites)
    arm_table = _build_arm_table(completed_suites, arm_names)
    actual_spend = _compute_actual_api_spend(completed_suites, arm_names)

    summary_payload = {
        "generated_at": dt.datetime.now(dt.timezone.utc).isoformat(),
        "wall_time_sec": wall_total,
        "config": {
            "benchmark": args.benchmark,
            "offset": args.offset,
            "limit": args.limit,
            "actor": f"{args.actor_provider}/{args.actor_model}",
            "user_sim": f"{u_prov}/{u_mod}",
            "seed": args.seed,
            "max_steps": args.max_steps,
            "budget_cap": cap.to_dict(),
            "arms": list(arm_names),
        },
        "pool_report_excerpt": {
            k: v for k, v in pool_report.items() if not k.endswith("_indices")
        },
        "provenance": collect_code_provenance([__file__]),
        "actual_unique_api_spend": actual_spend,
        "paired_attribution_summary": paired_summary,
        "arm_summary_table": arm_table,
    }
    summary_path = out_path + ".summary.json"
    with open(summary_path, "w", encoding="utf-8") as sfh:
        json.dump(summary_payload, sfh, indent=2, ensure_ascii=False)

    print("\n=== SUMMARY SAVED ===", summary_path)
    print(json.dumps({"actual_spend": actual_spend, "paired": paired_summary, "arms": arm_table}, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
