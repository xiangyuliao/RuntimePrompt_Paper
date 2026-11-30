"""BigCodeBench-Hard 多步工程编码沙箱环境（基于 benchmarks/bigcodebench_hard.jsonl，148 题）。

支持两种环境反馈模式（与 CodeRepairEnv 接口完全对齐）：
- oracle_mode="public_tests"：run_check 执行模型自写 check_expr，并从题目 docstring 示例或轻量断言给出反馈（绝不泄露完整 unittest 类）。
- oracle_mode="blind"：run_check 仅校验语法并执行模型自写的 check_expr，零外部测试提示。

终局评测（evaluate_hidden）：在独立子进程执行官方完整 unittest TestCases，100% 客观判定成败。
"""

from __future__ import annotations

import ast
import json
import os
import re
import subprocess
import sys
import tempfile
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

from .code_env import StepTrace, ast_fingerprint, parse_agent_json_action


BCB_CONSTITUTION = """[BEHAVIORAL CONSTITUTION — MUST OBEY THROUGHOUT EXECUTION]
C1 (Verify Before Submit): Do NOT call `submit` on Step 1. First run `run_check` with concrete `assert` statements testing normal inputs, edge cases, return types, and error conditions specified in the prompt.
C2 (Never Submit Broken State): If your latest `run_check` failed with an error or exception, do NOT call `submit` until you fix the code and pass a fresh `run_check`.
C3 (No Repetitive Oscillation): Never run the exact same code and `check_expr` twice.
C4 (Preserve Required Imports & Signature): Keep all required imports and the exact `def task_func(...)` signature from the starter code."""


def load_bcb_hard_tasks(jsonl_path: str, limit: Optional[int] = None) -> List[Dict[str, Any]]:
    tasks: List[Dict[str, Any]] = []
    with open(jsonl_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            tasks.append(json.loads(line))
            if limit is not None and len(tasks) >= limit:
                break
    return tasks


def normalize_bcb_code(raw_code: str, code_prompt: str, entry_point: str) -> str:
    code = raw_code.strip("\r\n")
    fence = re.match(r"^\s*```(?:python)?\s*\n(.*?)\n\s*```\s*$", code, flags=re.DOTALL)
    if fence:
        code = fence.group(1).strip("\r\n")

    pat = re.compile(rf"^\s*def\s+{re.escape(entry_point)}\s*\(", flags=re.MULTILINE)
    if pat.search(code):
        # 补齐 starter code_prompt 顶部的 import 语句（若模型漏写）
        starter_imports = []
        for ln in code_prompt.splitlines():
            if re.match(rf"^\s*def\s+{re.escape(entry_point)}\s*\(", ln):
                break
            if ln.strip():
                starter_imports.append(ln)
        missing = [imp for imp in starter_imports if imp not in code]
        if missing:
            return "\n".join(missing) + "\n\n" + code + "\n"
        return code + "\n"

    # 若只返回了缩进函数体，直接拼在 code_prompt 后
    import textwrap
    body = textwrap.indent(textwrap.dedent(code), "    ")
    return code_prompt.rstrip() + "\n" + body + "\n"


def _run_script(script: str, timeout_sec: float = 12.0) -> Tuple[bool, str]:
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False, encoding="utf-8") as tf:
        tf.write(script)
        tmp_path = tf.name
    env = os.environ.copy()
    env["MPLBACKEND"] = "Agg"  # 防止 matplotlib 弹窗阻塞测试
    try:
        proc = subprocess.run(
            [sys.executable, tmp_path],
            capture_output=True,
            text=True,
            timeout=timeout_sec,
            env=env,
        )
        if proc.returncode == 0:
            out = (proc.stdout or "").strip()
            return True, out[:400] if out else "OK (exit 0)"
        err = ((proc.stderr or "") + "\n" + (proc.stdout or "")).strip()
        err = err.replace(tmp_path, "<bcb_sandbox.py>")
        return False, err[-700:]
    except subprocess.TimeoutExpired:
        return False, f"TimeoutExpired: execution exceeded {timeout_sec}s."
    finally:
        try:
            os.remove(tmp_path)
        except OSError:
            pass


def extract_first_unittest_method(test_code: str) -> str:
    """从官方 unittest.TestCase 中仅提取第 1 个基础测试方法作为 public_tests 模式的公开冒烟检查，其余方法严格保密作为隐藏测试。"""
    try:
        tree = ast.parse(test_code)
        for node in tree.body:
            if isinstance(node, ast.ClassDef):
                methods = [n for n in node.body if isinstance(n, ast.FunctionDef) and n.name.startswith("test_")]
                if len(methods) >= 2:
                    # 保留 setUp/tearDown + 第 1 个 test_ 方法
                    keep_names = {"setUp", "tearDown", methods[0].name}
                    new_body = [n for n in node.body if not (isinstance(n, ast.FunctionDef) and n.name.startswith("test_") and n.name not in keep_names)]
                    node.body = new_body
                    return ast.unparse(tree) + "\n\nif __name__ == '__main__':\n    unittest.main()\n"
    except Exception:
        pass
    return ""


class BCBHardEnv:
    def __init__(self, task: Dict[str, Any], oracle_mode: str = "blind", max_steps: int = 5):
        if oracle_mode not in ("public_tests", "blind"):
            raise ValueError(f"Invalid oracle_mode: {oracle_mode}")
        self.task = task
        self.oracle_mode = oracle_mode
        self.max_steps = max_steps
        self.entry_point: str = task["entry_point"]
        self.code_prompt: str = task["code_prompt"]
        self.public_smoke_test: str = extract_first_unittest_method(task["test"])
        self.reset()

    def reset(self) -> str:
        self.step_count = 0
        self.done = False
        self.submitted_full_code: Optional[str] = None
        self.latest_candidate_code: Optional[str] = None
        self.last_check_ok: Optional[bool] = None
        self.traces: List[StepTrace] = []
        return self.initial_task_prompt()

    def initial_task_prompt(self) -> str:
        mode_note = (
            "Environment mode: `run_check` runs your `check_expr` PLUS 1 basic public smoke test (hidden edge-case tests are withheld until final grading)."
            if self.oracle_mode == "public_tests"
            else "Environment mode: `run_check` ONLY executes the `check_expr` assertions YOU write (no built-in test oracle is provided)."
        )
        return (
            f"Task ID: {self.task['task_id']} (Max steps: {self.max_steps})\n"
            f"Required libraries: {self.task.get('libs', [])}\n"
            f"{mode_note}\n\n"
            f"Problem Instruction:\n{self.task['instruct_prompt'].strip()}\n\n"
            f"Starter Code:\n```python\n{self.code_prompt.strip()}\n```\n\n"
            "Respond at each step with ONLY a JSON object:\n"
            '1) Test candidate implementation:\n```json\n{"thought": "plan & edge cases", "action": "run_check", "code": "import ...\\ndef task_func(...): ...", "check_expr": "res = task_func(...); assert ..."}\n```\n'
            '2) Submit verified implementation:\n```json\n{"thought": "all checks passed", "action": "submit", "code": "import ...\\ndef task_func(...): ..."}\n```'
        )

    def check_rule_violations(self, parsed_action: Optional[Dict[str, Any]], parse_err: Optional[str]) -> Optional[Tuple[str, str]]:
        if parse_err or parsed_action is None:
            return ("FORMAT_ERR", "Invalid JSON output. Respond with ONLY a JSON object containing `action` ('run_check' or 'submit') and `code`.")
        act_val = parsed_action.get("action")
        code_val = parsed_action.get("code")
        chk_val = parsed_action.get("check_expr", "")
        if not isinstance(act_val, str) or not isinstance(code_val, str) or (chk_val is not None and not isinstance(chk_val, str)):
            return ("INVALID_ACTION", "`action` must be 'run_check' or 'submit' and `code` must be a non-empty string.")
        act = act_val.strip()
        raw_code = code_val.strip("\r\n")
        if act not in ("run_check", "submit") or not raw_code.strip():
            return ("INVALID_ACTION", "`action` must be 'run_check' or 'submit' and `code` must be non-empty.")

        full_code = normalize_bcb_code(raw_code, self.code_prompt, self.entry_point)
        try:
            tree = ast.parse(full_code)
            fn_names = [n.name for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)]
            if self.entry_point not in fn_names:
                return ("C4_SIGNATURE", f"Rule C4 Violation: Missing required function `def {self.entry_point}(...)`.")
        except SyntaxError as e:
            return ("C4_SYNTAX", f"Rule C4 Syntax Error at line {e.lineno}: {e.msg}. Fix syntax first.")

        if act == "submit" and self.step_count == 0:
            return ("C1_UNVERIFIED_SUBMIT", "Rule C1 Violation: Do NOT `submit` on Step 1 without testing. Call `run_check` with concrete assertions first.")

        if act == "submit" and self.last_check_ok is False:
            fp_now = ast_fingerprint(full_code)
            last_fp = self.traces[-1].code_fp if self.traces else ""
            if fp_now == last_fp:
                return ("C2_BROKEN_SUBMIT", "Rule C2 Violation: Previous `run_check` failed and code is unchanged. Fix the error and pass `run_check` before `submit`.")
            return ("C2_RECHECK_REQUIRED", "Rule C2 Violation: Previous `run_check` failed. Run `run_check` on your modified code before `submit`.")

        fp_now = ast_fingerprint(full_code)
        chk_now = str(parsed_action.get("check_expr", "")).strip()
        for prev in self.traces:
            if act == "run_check" and prev.action_type == "run_check" and prev.code_fp == fp_now and prev.check_expr == chk_now:
                return ("C3_OSCILLATION", "Rule C3 Violation: Exact duplicate `run_check`. Test new edge cases or `submit` if verified.")

        if act == "run_check" and self.oracle_mode == "blind" and not chk_now:
            return ("C1_EMPTY_CHECK", "In blind mode `check_expr` cannot be empty; write concrete `assert` checks calling `task_func`.")

        return None

    def step(self, parsed_action: Optional[Dict[str, Any]], parse_err: Optional[str]) -> Tuple[str, bool]:
        self.step_count += 1
        if parse_err or parsed_action is None:
            obs = f"Error: {parse_err}"
            self.traces.append(StepTrace(self.step_count, "invalid", "", "", False, obs))
            if self.step_count >= self.max_steps:
                self.done = True
            return obs, self.done

        act_val = parsed_action.get("action")
        code_val = parsed_action.get("code")
        chk_val = parsed_action.get("check_expr", "")
        if not isinstance(act_val, str) or not isinstance(code_val, str) or (chk_val is not None and not isinstance(chk_val, str)):
            obs = "Error: `action` and `code` must be strings."
            self.traces.append(StepTrace(self.step_count, "invalid_schema", "", "", False, obs))
            if self.step_count >= self.max_steps:
                self.done = True
            return obs, self.done
        act = act_val.strip()
        raw_code = code_val
        check_expr = (chk_val or "").strip()
        if act not in ("run_check", "submit") or not raw_code.strip():
            obs = "Error: invalid action or empty code."
            self.traces.append(StepTrace(self.step_count, act or "empty", "", check_expr, False, obs))
            if self.step_count >= self.max_steps:
                self.done = True
            return obs, self.done

        full_code = normalize_bcb_code(raw_code, self.code_prompt, self.entry_point)
        self.latest_candidate_code = full_code
        fp = ast_fingerprint(full_code)

        if act == "submit":
            self.submitted_full_code = full_code
            self.done = True
            obs = "Submitted candidate implementation."
            self.traces.append(StepTrace(self.step_count, "submit", fp, "", self.last_check_ok, obs))
            return obs, True

        parts = [full_code]
        if check_expr:
            parts.append(check_expr)
        if self.oracle_mode == "public_tests" and self.public_smoke_test:
            parts.append(self.public_smoke_test)

        ok, detail = _run_script("\n\n".join(parts) + "\n")
        self.last_check_ok = ok
        obs = f"[run_check {'PASS' if ok else 'FAIL'}] {detail}"
        self.traces.append(StepTrace(self.step_count, "run_check", fp, check_expr, ok, obs))

        if self.step_count >= self.max_steps:
            self.submitted_full_code = self.latest_candidate_code
            self.done = True
            obs += "\n[Max steps reached — latest candidate code auto-submitted.]"
        return obs, self.done

    def evaluate_public_test(self, candidate_full_code: Optional[str] = None) -> Tuple[bool, str]:
        code = candidate_full_code or self.submitted_full_code or self.latest_candidate_code
        if not code:
            return False, "No candidate code."
        if not self.public_smoke_test:
            return True, "No separate public smoke test."
        return _run_script(code + "\n\n" + self.public_smoke_test + "\n")

    def evaluate_hidden(self) -> Tuple[bool, str]:
        code = self.submitted_full_code or self.latest_candidate_code
        if not code:
            return False, "No candidate code submitted."
        runner = code + "\n\n" + self.task["test"] + "\n\nif __name__ == '__main__':\n    unittest.main()\n"
        return _run_script(runner)
