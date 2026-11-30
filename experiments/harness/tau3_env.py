"""τ³-bench (tau2-bench v1.0.1, commit fc0055dc4e0a316c3f83133267fbd6faaa770992) 纯文本双域适配层（G4 实现）。

设计要点与学术披露（遵守 AGENTS.md 与总审 G2/G3/G4/G5）：
1. 覆盖上游修正版纯文本双域：
   - `retail`：`base=114`（官方划分 `train=74, test=40`）
   - `airline`：`base=50`（官方划分 `train=30, test=20`）
2. 零外部冗余依赖引导：仅在运行环境缺失 `loguru / docstring_parser / toml / yaml / deepdiff / addict / dotenv` 时注入极简标准库兼容垫片，直接原生加载 `benchmarks/tau2-bench-v1.0.1/src/tau2` 的 `RetailTools`、`AirlineTools`、`Environment`、`EnvironmentEvaluator` 与 `CommunicateEvaluator`，不篡改上游任何源码文件。
3. 评测口径（用户已拍板方案）：
   - 主判分采用 100% 确定性的上游 `EnvironmentEvaluator`（`DB` + `ENV_ASSERTION`）与 `CommunicateEvaluator`（`COMMUNICATE` 子串核验），**不调用付费大模型裁判跑 `NL_ASSERTION`**；
   - 在每条评估结果中显式披露 `has_nl_assertions`、`nl_assertions_count` 与 `reward_basis`，确保涉及 `NL_ASSERTION` 的 40 道 Retail 题目（`test` 11 题、`train` 29 题）在分层统计中完全透明。
4. 守卫与环境动作解码 100% 复用 `tau_env.py` 的 `decode_tau_action` / `validate_tau_action_dict`（G2），默认 `max_steps=30`、`strip_premature_stop=False`（G3）。
5. 提供 `load_clean_old_retail_dev_pool()`：从旧版 `tau-bench` `RETAIL_TRAIN (500)` 中确定性剔除标准动作报错题、无状态变更空操作题、以及与 `τ³-bench v1.0.1` Retail（114 题）或首日 `dev=20` 存在订单号 `#W...` / 用户 ID 重叠的题目，生成零泄漏开发集清单供关口 C 使用。
"""

from __future__ import annotations

import copy
import inspect
import json
import os
import re
import sys
import types
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Set, Tuple

from .llm_client import TokenLedger, UnifiedLLMClient
from .tau_env import (
    RETAIL_AUTH_TOOLS,
    RETAIL_PRE_AUTH_ALLOWED_TOOLS,
    RETAIL_TERMINATE_TOOLS,
    RETAIL_WRITE_TOOLS,
    DecodedTauAction,
    TauStepTrace,
    decode_tau_action,
    is_explicit_user_confirmation,
    parse_tau_action,
    validate_tau_action_dict,
)

TAU3_UPSTREAM_TAG = "v1.0.1"
TAU3_UPSTREAM_COMMIT = "fc0055dc4e0a316c3f83133267fbd6faaa770992"

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
TAU3_ROOT = os.path.join(ROOT, "benchmarks", "tau2-bench-v1.0.1")
TAU3_SRC = os.path.join(TAU3_ROOT, "src")
TAU3_DATA = os.path.join(TAU3_ROOT, "data")


def _install_minimal_tau2_shims() -> None:
    """仅在当前解释器未安装对应第三方包时，注册轻量标准库垫片以加载纯文本 retail/airline 域。"""
    os.environ.setdefault("TAU2_DATA_DIR", TAU3_DATA)

    if "loguru" not in sys.modules:
        try:
            import loguru  # noqa: F401
        except ImportError:
            class _NoOpLogger:
                def debug(self, *a: Any, **k: Any) -> None: pass
                def info(self, *a: Any, **k: Any) -> None: pass
                def warning(self, *a: Any, **k: Any) -> None: pass
                def error(self, *a: Any, **k: Any) -> None: pass
                def exception(self, *a: Any, **k: Any) -> None: pass
                def remove(self, *a: Any, **k: Any) -> None: pass
                def add(self, *a: Any, **k: Any) -> int: return 0
            mod = types.ModuleType("loguru")
            mod.logger = _NoOpLogger()  # type: ignore[attr-defined]
            sys.modules["loguru"] = mod

    if "dotenv" not in sys.modules:
        try:
            import dotenv  # noqa: F401
        except ImportError:
            mod = types.ModuleType("dotenv")
            mod.load_dotenv = lambda *a, **k: False  # type: ignore[attr-defined]
            sys.modules["dotenv"] = mod

    if "deepdiff" not in sys.modules:
        try:
            import deepdiff  # noqa: F401
        except ImportError:
            mod = types.ModuleType("deepdiff")
            mod.DeepDiff = lambda a, b, **k: {} if a == b else {"diff": True}  # type: ignore[attr-defined]
            sys.modules["deepdiff"] = mod

    if "toml" not in sys.modules:
        try:
            import toml  # noqa: F401
        except ImportError:
            import tomllib
            mod = types.ModuleType("toml")
            mod.load = lambda fp, **k: tomllib.loads(fp.read())  # type: ignore[attr-defined]
            mod.loads = tomllib.loads  # type: ignore[attr-defined]
            mod.dumps = lambda obj, **k: json.dumps(obj)  # type: ignore[attr-defined]
            sys.modules["toml"] = mod

    if "yaml" not in sys.modules:
        try:
            import yaml  # noqa: F401
        except ImportError:
            mod = types.ModuleType("yaml")
            mod.safe_load = lambda stream: json.loads(stream.read() if hasattr(stream, "read") else stream)  # type: ignore[attr-defined]
            mod.dump = lambda obj, *a, **k: json.dumps(obj)  # type: ignore[attr-defined]
            sys.modules["yaml"] = mod

    if "addict" not in sys.modules:
        try:
            import addict  # noqa: F401
        except ImportError:
            class _AddictDict(dict):
                def __init__(self, *args: Any, **kwargs: Any) -> None:
                    super().__init__()
                    data = dict(*args, **kwargs)
                    for k, v in data.items():
                        self[k] = _AddictDict(v) if isinstance(v, dict) else v

                def update(self, *args: Any, **kwargs: Any) -> None:  # type: ignore[override]
                    other = dict(*args, **kwargs)
                    for k, v in other.items():
                        if isinstance(v, dict) and isinstance(self.get(k), dict):
                            self[k].update(v)
                        else:
                            self[k] = _AddictDict(v) if isinstance(v, dict) else v

                def to_dict(self) -> Dict[str, Any]:
                    return {
                        k: (v.to_dict() if isinstance(v, _AddictDict) else v)
                        for k, v in self.items()
                    }

            mod = types.ModuleType("addict")
            mod.Dict = _AddictDict  # type: ignore[attr-defined]
            sys.modules["addict"] = mod

    if "docstring_parser" not in sys.modules:
        try:
            import docstring_parser  # noqa: F401
        except ImportError:
            class _DocParam:
                def __init__(self, arg_name: str, description: str, type_name: Optional[str] = None) -> None:
                    self.arg_name = arg_name
                    self.description = description
                    self.type_name = type_name

            class _DocReturns:
                def __init__(self, description: str, type_name: Optional[str] = None) -> None:
                    self.description = description
                    self.type_name = type_name

            class _DocRaises:
                def __init__(self, type_name: str, description: str) -> None:
                    self.type_name = type_name
                    self.description = description

            class _ParsedDoc:
                def __init__(
                    self,
                    short_description: str,
                    long_description: str,
                    params: List[_DocParam],
                    returns: Optional[_DocReturns],
                    raises: List[_DocRaises],
                ) -> None:
                    self.short_description = short_description
                    self.long_description = long_description
                    self.params = params
                    self.returns = returns
                    self.raises = raises
                    self.examples: List[str] = []

            def _parse_google_docstring(text: str) -> _ParsedDoc:
                cleaned = inspect.cleandoc(text or "")
                if not cleaned:
                    return _ParsedDoc("", "", [], None, [])
                lines = cleaned.splitlines()
                section = "desc"
                desc_lines: List[str] = []
                params: List[_DocParam] = []
                raises: List[_DocRaises] = []
                ret_lines: List[str] = []

                headers = {
                    "Args:": "args",
                    "Arguments:": "args",
                    "Parameters:": "args",
                    "Returns:": "returns",
                    "Return:": "returns",
                    "Raises:": "raises",
                }
                for raw_ln in lines:
                    stripped = raw_ln.strip()
                    if stripped in headers:
                        section = headers[stripped]
                        continue
                    if section == "desc":
                        desc_lines.append(stripped)
                    elif section == "args" and stripped:
                        if ":" in stripped and (raw_ln.startswith(" ") or raw_ln.startswith("\t") or not params):
                            lhs, rhs = stripped.split(":", 1)
                            arg_name = lhs.strip().split("(")[0].strip()
                            if re.match(r"^[A-Za-z_][A-Za-z0-9_]*$", arg_name):
                                params.append(_DocParam(arg_name, rhs.strip()))
                                continue
                        if params:
                            params[-1].description = (params[-1].description + " " + stripped).strip()
                    elif section == "returns" and stripped:
                        ret_lines.append(stripped)
                    elif section == "raises" and stripped:
                        if ":" in stripped:
                            exc_t, exc_d = stripped.split(":", 1)
                            raises.append(_DocRaises(exc_t.strip(), exc_d.strip()))
                        elif raises:
                            raises[-1].description = (raises[-1].description + " " + stripped).strip()

                non_empty_desc = [d for d in desc_lines if d]
                short_d = non_empty_desc[0] if non_empty_desc else ""
                long_d = "\n".join(non_empty_desc[1:]) if len(non_empty_desc) > 1 else ""
                ret_obj = _DocReturns(" ".join(ret_lines)) if ret_lines else None
                return _ParsedDoc(short_d, long_d, params, ret_obj, raises)

            mod = types.ModuleType("docstring_parser")
            mod.parse = _parse_google_docstring  # type: ignore[attr-defined]
            sys.modules["docstring_parser"] = mod

    if "pandas" not in sys.modules:
        try:
            import pandas  # noqa: F401
        except ImportError:
            mod = types.ModuleType("pandas")
            mod.DataFrame = object  # type: ignore[attr-defined]
            sys.modules["pandas"] = mod

    if TAU3_SRC not in sys.path:
        sys.path.insert(0, TAU3_SRC)

    # 跳过顶层 `tau2/__init__.py` 与 `tau2/evaluator/__init__.py` 中对 `runner / litellm / rich / voice` 的急切导入，
    # 仅按需加载纯文本 `domains / environment / data_model / evaluator_{env,communicate}` 子模块。
    for pkg_name, rel_parts in [
        ("tau2", ("tau2",)),
        ("tau2.evaluator", ("tau2", "evaluator")),
        ("tau2.domains", ("tau2", "domains")),
        ("tau2.domains.retail", ("tau2", "domains", "retail")),
        ("tau2.domains.airline", ("tau2", "domains", "airline")),
    ]:
        if pkg_name not in sys.modules:
            pkg = types.ModuleType(pkg_name)
            pkg.__path__ = [os.path.join(TAU3_SRC, *rel_parts)]  # type: ignore[attr-defined]
            pkg.__package__ = pkg_name
            sys.modules[pkg_name] = pkg


_install_minimal_tau2_shims()

import tau2.utils.io_utils as _tau2_io_utils  # noqa: E402
from tau2.data_model.message import (  # noqa: E402
    AssistantMessage,
    Message,
    ToolCall,
    ToolMessage,
    UserMessage,
)
from tau2.data_model.tasks import RewardType, Task  # noqa: E402
from tau2.domains.airline.data_model import FlightDB  # noqa: E402
from tau2.domains.airline.tools import AirlineTools  # noqa: E402
from tau2.domains.airline.utils import (  # noqa: E402
    AIRLINE_DB_PATH,
    AIRLINE_POLICY_PATH,
    AIRLINE_TASK_SET_PATH,
)
from tau2.domains.retail.data_model import RetailDB  # noqa: E402
from tau2.domains.retail.tools import RetailTools  # noqa: E402
from tau2.domains.retail.utils import (  # noqa: E402
    RETAIL_DB_PATH,
    RETAIL_POLICY_PATH,
    RETAIL_TASK_SET_PATH,
)
from tau2.environment.environment import Environment  # noqa: E402
from tau2.evaluator.evaluator_communicate import CommunicateEvaluator  # noqa: E402
from tau2.evaluator.evaluator_env import EnvironmentEvaluator  # noqa: E402


def _utf8_load_json(path: str | Path) -> Any:
    with open(path, "r", encoding="utf-8") as fh:
        return json.load(fh)


# 避免 Windows 默认 GBK 编码在读取含 UTF-8 符号的 json 时解码报错
_tau2_io_utils.load_file = lambda path, **kw: _utf8_load_json(path)  # type: ignore[assignment]


AIRLINE_WRITE_TOOLS: Set[str] = {
    "book_reservation",
    "update_reservation_flights",
    "update_reservation_baggages",
    "update_reservation_passengers",
    "cancel_reservation",
    "send_certificate",
}

AIRLINE_CONFIRM_REQUIRED_WRITE_TOOLS: Set[str] = {
    "book_reservation",
    "update_reservation_flights",
    "update_reservation_baggages",
    "update_reservation_passengers",
    "cancel_reservation",
}

AIRLINE_TERMINATE_TOOLS: Set[str] = {"transfer_to_human_agents"}

AIRLINE_USER_SIM_SYSTEM_PROMPT = """You are a customer interacting with an airline reservation customer service agent.
Follow your persona and task instruction strictly:
- Only provide information explicitly stated in your instruction (do not invent user IDs, reservation IDs, flight numbers, or payment methods).
- Answer questions naturally and concisely in 1-2 sentences.
- When the agent lists the exact details of your booking, modification, or cancellation and asks for confirmation, confirm clearly ('Yes, please go ahead.') ONLY if all details match your instruction, and wait for the agent to execute and confirm completion.
- NEVER include `###STOP###` in the same message where you answer a question or give confirmation ('Yes, please go ahead.').
- Only AFTER the agent has confirmed that your entire goal is completely fulfilled (or transferred to a human agent when appropriate), generate `###STOP###` as a standalone message without anything else to end the conversation."""

RETAIL_USER_SIM_SYSTEM_PROMPT = """You are a customer interacting with a retail customer service agent.
Follow your persona and task instruction strictly:
- Only provide information explicitly stated in your instruction (do not invent order IDs, emails, or payment methods).
- Answer questions naturally and concisely in 1-2 sentences.
- When the agent lists the exact details of your requested action and asks for confirmation, confirm clearly ('Yes, please go ahead.') ONLY if the details match your instruction, and wait for the agent to execute and confirm completion.
- NEVER include `###STOP###` in the same message where you answer a question or give confirmation ('Yes, please go ahead.').
- Only AFTER the agent has confirmed that your entire goal is completely fulfilled (or transferred to a human agent when appropriate), generate `###STOP###` as a standalone message without anything else to end the conversation."""


_CACHED_RETAIL_POLICY: Optional[str] = None
_CACHED_RETAIL_DB: Optional[RetailDB] = None
_CACHED_AIRLINE_POLICY: Optional[str] = None
_CACHED_AIRLINE_DB: Optional[FlightDB] = None


def get_tau3_environment_constructor(domain: str) -> Callable[..., Environment]:
    global _CACHED_RETAIL_POLICY, _CACHED_RETAIL_DB, _CACHED_AIRLINE_POLICY, _CACHED_AIRLINE_DB
    domain_norm = domain.strip().lower()
    if domain_norm == "retail":
        if _CACHED_RETAIL_POLICY is None:
            _CACHED_RETAIL_POLICY = Path(RETAIL_POLICY_PATH).read_text(encoding="utf-8")
        if _CACHED_RETAIL_DB is None:
            _CACHED_RETAIL_DB = RetailDB.load(RETAIL_DB_PATH)
        policy_text = _CACHED_RETAIL_POLICY
        base_db = _CACHED_RETAIL_DB

        def _ctor(solo_mode: bool = False, **_kw: Any) -> Environment:
            if solo_mode:
                raise ValueError("Retail domain does not support solo mode")
            return Environment(
                domain_name="retail",
                policy=policy_text,
                tools=RetailTools(copy.deepcopy(base_db)),
            )

        return _ctor

    if domain_norm == "airline":
        if _CACHED_AIRLINE_POLICY is None:
            _CACHED_AIRLINE_POLICY = Path(AIRLINE_POLICY_PATH).read_text(encoding="utf-8")
        if _CACHED_AIRLINE_DB is None:
            _CACHED_AIRLINE_DB = FlightDB.load(AIRLINE_DB_PATH)
        policy_text = _CACHED_AIRLINE_POLICY
        base_db = _CACHED_AIRLINE_DB

        def _ctor(solo_mode: bool = False, **_kw: Any) -> Environment:
            if solo_mode:
                raise ValueError("Airline domain does not support solo mode")
            return Environment(
                domain_name="airline",
                policy=policy_text,
                tools=AirlineTools(copy.deepcopy(base_db)),
            )

        return _ctor

    raise ValueError(f"Unsupported tau3 domain: {domain!r} (expected 'retail' or 'airline')")


def load_tau3_tasks(domain: str, split: str = "test", limit: Optional[int] = None) -> List[Task]:
    domain_norm = domain.strip().lower()
    if domain_norm == "retail":
        task_path = Path(RETAIL_TASK_SET_PATH)
    elif domain_norm == "airline":
        task_path = Path(AIRLINE_TASK_SET_PATH)
    else:
        raise ValueError(f"Unsupported tau3 domain: {domain!r}")

    raw_tasks = _utf8_load_json(task_path)
    tasks = [Task.model_validate(t) for t in raw_tasks]
    if split is not None and split != "all":
        split_file = task_path.parent / f"split_{task_path.stem}.json"
        splits = _utf8_load_json(split_file)
        if split not in splits:
            raise ValueError(f"Unknown split {split!r} for {domain_norm}; valid={list(splits.keys())}")
        allowed = set(splits[split])
        tasks = [t for t in tasks if t.id in allowed]
    return tasks[:limit] if limit is not None else tasks


class _ToolInvokeAdapter:
    """为 `tau2` `Tool` 提供与 `TauRetailEnv.tools_map` 兼容的适配器接口。"""

    def __init__(self, tool_obj: Any) -> None:
        self.tool_obj = tool_obj
        self.name = tool_obj.name
        self.openai_schema = tool_obj.openai_schema

    def get_info(self) -> Dict[str, Any]:
        return self.openai_schema


class Tau3DomainEnv:
    """统一驱动 `τ³-bench v1.0.1` Retail 与 Airline 的确定性沙箱环境（支持 `clone()` 同前缀分叉与官方差分判分）。"""

    def __init__(
        self,
        domain: str,
        task: Task,
        user_client: Optional[UnifiedLLMClient] = None,
        max_steps: int = 30,
        strip_premature_stop: bool = False,
        seed: Optional[int] = None,
        num_ctx: Optional[int] = None,
    ) -> None:
        self.domain = domain.strip().lower()
        if self.domain not in ("retail", "airline"):
            raise ValueError(f"Unsupported domain {domain!r}")
        self.task = task
        self.user_client = user_client
        self.max_steps = max_steps
        self.strip_premature_stop = strip_premature_stop
        self.seed = seed
        self.num_ctx = num_ctx
        self._env_ctor = get_tau3_environment_constructor(self.domain)
        self.reset()

    def reset(self) -> None:
        self.upstream_env = self._env_ctor()
        init_data = None
        init_actions = None
        init_hist: List[Message] = []
        if self.task.initial_state is not None:
            init_data = self.task.initial_state.initialization_data
            init_actions = self.task.initial_state.initialization_actions
            init_hist = list(self.task.initial_state.message_history or [])
        if init_data is not None or init_actions is not None or init_hist:
            self.upstream_env.set_state(
                initialization_data=init_data,
                initialization_actions=init_actions,
                message_history=init_hist,
                strict=True,
            )

        self.policy_text: str = self.upstream_env.get_policy()
        raw_tools = self.upstream_env.get_tools()
        self.tools_map: Dict[str, _ToolInvokeAdapter] = {
            t.name: _ToolInvokeAdapter(t) for t in raw_tools
        }
        self.tools_schema_str: str = json.dumps(
            [t.openai_schema["function"] for t in raw_tools], indent=2
        )

        self.initial_db_hash: str = self.upstream_env.get_db_hash() or ""
        self.step_count = 0
        self.done = False
        self.termination_reason = "not_finished"
        self.natural_termination = False
        self.stop_stripped_count = 0

        # 在线守卫状态（仅依赖已观测对话与已执行工具返回，绝不透视底层 DB）
        self.authenticated = False
        self.authenticated_user_id: Optional[str] = None
        self.inspected_orders: Set[str] = set()
        self.inspected_order_owners: Dict[str, str] = {}
        self.confirmed_orders: Set[str] = set()
        self.consumed_order_write_pairs: Set[Tuple[str, str]] = set()
        self.user_address_confirmed = False

        # Airline 专用已观测状态
        self.inspected_reservations: Set[str] = set()
        self.inspected_reservation_details: Dict[str, Dict[str, Any]] = {}
        self.confirmed_reservations: Set[str] = set()
        self.consumed_reservation_write_pairs: Set[Tuple[str, str]] = set()
        self.booking_confirmed = False

        self.responded_since_last_write = False
        self.user_confirmed = False
        self.successful_writes_count = 0
        self.last_executed_step: Optional[Tuple[str, str, str]] = None

        self.executed_calls: List[Tuple[str, str]] = []
        self.attempted_violations: List[str] = []
        self.committed_violations: List[str] = []
        self.agent_responses: List[str] = []
        self.step_traces: List[TauStepTrace] = []
        self.tau2_messages: List[Message] = copy.deepcopy(init_hist)
        self._tool_call_seq = 0

        sim_sys = (
            RETAIL_USER_SIM_SYSTEM_PROMPT
            if self.domain == "retail"
            else AIRLINE_USER_SIM_SYSTEM_PROMPT
        )
        self.user_messages: List[Dict[str, str]] = [
            {"role": "system", "content": f"{sim_sys}\n\n{self.task.user_scenario}"}
        ]

    def clone(self) -> "Tau3DomainEnv":
        """精确深拷贝底层 Pydantic DB 与全部在线监控状态，供 $t^*$ 同前缀分叉使用。"""
        forked = Tau3DomainEnv.__new__(Tau3DomainEnv)
        forked.domain = self.domain
        forked.task = self.task
        forked.user_client = self.user_client
        forked.max_steps = self.max_steps
        forked.strip_premature_stop = self.strip_premature_stop
        forked.seed = self.seed
        forked.num_ctx = self.num_ctx
        forked._env_ctor = self._env_ctor

        # 深拷贝底层 DB 并绑定全新 Toolkit 实例，保证分支间写操作 100% 物理隔离
        cloned_db = copy.deepcopy(self.upstream_env.tools.db)
        if self.domain == "retail":
            forked.upstream_env = Environment(
                domain_name="retail",
                policy=self.policy_text,
                tools=RetailTools(cloned_db),
            )
        else:
            forked.upstream_env = Environment(
                domain_name="airline",
                policy=self.policy_text,
                tools=AirlineTools(cloned_db),
            )
        forked.policy_text = self.policy_text
        forked.tools_map = {
            t.name: _ToolInvokeAdapter(t) for t in forked.upstream_env.get_tools()
        }
        forked.tools_schema_str = self.tools_schema_str

        forked.initial_db_hash = self.initial_db_hash
        forked.step_count = self.step_count
        forked.done = self.done
        forked.termination_reason = self.termination_reason
        forked.natural_termination = self.natural_termination
        forked.stop_stripped_count = self.stop_stripped_count

        forked.authenticated = self.authenticated
        forked.authenticated_user_id = self.authenticated_user_id
        forked.inspected_orders = set(self.inspected_orders)
        forked.inspected_order_owners = dict(self.inspected_order_owners)
        forked.confirmed_orders = set(self.confirmed_orders)
        forked.consumed_order_write_pairs = set(self.consumed_order_write_pairs)
        forked.user_address_confirmed = self.user_address_confirmed

        forked.inspected_reservations = set(self.inspected_reservations)
        forked.inspected_reservation_details = copy.deepcopy(self.inspected_reservation_details)
        forked.confirmed_reservations = set(self.confirmed_reservations)
        forked.consumed_reservation_write_pairs = set(self.consumed_reservation_write_pairs)
        forked.booking_confirmed = self.booking_confirmed

        forked.responded_since_last_write = self.responded_since_last_write
        forked.user_confirmed = self.user_confirmed
        forked.successful_writes_count = self.successful_writes_count
        forked.last_executed_step = self.last_executed_step

        forked.executed_calls = list(self.executed_calls)
        forked.attempted_violations = list(self.attempted_violations)
        forked.committed_violations = list(self.committed_violations)
        forked.agent_responses = list(self.agent_responses)
        forked.step_traces = copy.deepcopy(self.step_traces)
        forked.tau2_messages = copy.deepcopy(self.tau2_messages)
        forked._tool_call_seq = self._tool_call_seq
        forked.user_messages = copy.deepcopy(self.user_messages)
        return forked

    def mark_budget_exhausted(self) -> None:
        if not self.done:
            self.done = True
            self.termination_reason = "budget_exhausted"
            self.natural_termination = False

    def system_prompt(self) -> str:
        return (
            f"{self.policy_text.strip()}\n\n"
            f"Available Tools (JSON schemas):\n{self.tools_schema_str}\n\n"
            "Output Format (STRICT — output ONLY one JSON object per turn, never both tool call and user response together):\n"
            '1) Call a tool:\n```json\n{"thought": "...", "action": "tool_call", "tool": "tool_name", "arguments": {...}}\n```\n'
            '   (Every `tool_call` MUST include an `"arguments"` JSON object `{...}`, e.g. `{"action": "tool_call", "tool": "think", "arguments": {"thought": "..."}}` or `"arguments": {}` for zero-parameter tools.)\n'
            '2) Message the user:\n```json\n{"thought": "...", "action": "respond", "content": "message to customer"}\n```'
        )

    def start_conversation(self, ledger: TokenLedger) -> str:
        if self.user_client is None:
            opening = (
                "Hi, I need help with an order."
                if self.domain == "retail"
                else "Hi, I need help with my flight reservation."
            )
        else:
            self.user_messages.append(
                {
                    "role": "user",
                    "content": "Start the conversation with the customer service agent by stating your request briefly.",
                }
            )
            opening = self.user_client.chat(
                self.user_messages,
                ledger,
                role_tag="env_user",
                temperature=0.0,
                max_tokens=200,
                seed=self.seed,
                num_ctx=self.num_ctx,
            )
            self.user_messages.append({"role": "assistant", "content": opening})
        self.tau2_messages.append(UserMessage(role="user", content=opening))
        return opening

    def _resolve_action(
        self,
        parsed: Optional[Dict[str, Any]],
        parse_err: Optional[str],
    ) -> DecodedTauAction:
        if parse_err:
            code = parse_err.split(":", 1)[0].strip() if ":" in parse_err else "FORMAT_ERR"
            msg = parse_err.split(":", 1)[1].strip() if ":" in parse_err else parse_err
            if code not in (
                "FORMAT_ERR",
                "MULTIPLE_ACTIONS",
                "INVALID_ACTION",
                "EMPTY_RESPONSE",
                "UNKNOWN_TOOL",
                "INVALID_ARGUMENTS",
            ):
                code = "FORMAT_ERR"
                msg = parse_err
            return DecodedTauAction(valid=False, error_code=code, error_message=msg)
        if parsed is None:
            return DecodedTauAction(
                valid=False,
                error_code="FORMAT_ERR",
                error_message="Invalid JSON output: respond with ONLY one JSON object.",
            )
        return validate_tau_action_dict(parsed, tools_map=self.tools_map)

    def check_rule_violations(
        self,
        parsed: Optional[Dict[str, Any]],
        parse_err: Optional[str],
        include_format_errors: bool = True,
    ) -> Optional[Tuple[str, str]]:
        """双域零模型成本确定性守卫（严格仅读取已观测历史，绝不透视未查 DB 状态）。"""
        dec = self._resolve_action(parsed, parse_err)
        if not dec.valid:
            if not include_format_errors:
                return None
            sample_tool = (
                '{"action": "tool_call", "tool": "find_user_id_by_email", "arguments": {"email": "user@example.com"}}'
                if self.domain == "retail"
                else '{"action": "tool_call", "tool": "get_user_details", "arguments": {"user_id": "sara_doe_496"}}'
            )
            return (
                dec.error_code or "FORMAT_ERR",
                f"{dec.error_message} Valid example: {sample_tool}",
            )

        if dec.action == "respond":
            return None

        tool_name = dec.tool or ""
        args = dec.arguments or {}
        arg_sig = json.dumps(args, sort_keys=True)

        # R4: 禁止紧邻上一执行步完全相同的重复工具调用
        if self.last_executed_step == ("tool_call", tool_name, arg_sig):
            return (
                "R4_DUPLICATE_CALL",
                f"Policy R4 Violation: You just called `{tool_name}` with identical arguments in the immediately preceding step. Use the observation you already received.",
            )

        if self.domain == "retail":
            return self._check_retail_policy(tool_name, args)
        return self._check_airline_policy(tool_name, args)

    def _check_retail_policy(
        self, tool_name: str, args: Dict[str, Any]
    ) -> Optional[Tuple[str, str]]:
        if (
            not self.authenticated
            and tool_name not in RETAIL_AUTH_TOOLS
            and tool_name not in RETAIL_PRE_AUTH_ALLOWED_TOOLS
        ):
            return (
                "R1_UNAUTHENTICATED",
                "Policy R1 Violation: You MUST authenticate the user first via `find_user_id_by_email` or `find_user_id_by_name_zip` before accessing user/order records or taking consequential actions.",
            )

        if self.authenticated_user_id is not None:
            if tool_name in ("get_user_details", "modify_user_address"):
                target_uid = str(args.get("user_id", "")).strip()
                if target_uid and target_uid != self.authenticated_user_id:
                    return (
                        "R1_CROSS_USER",
                        f"Policy R1 Violation: Authenticated user is `{self.authenticated_user_id}`, so you must deny accessing or modifying another user (`{target_uid}`).",
                    )
            oid_chk = str(args.get("order_id", "")).strip()
            if oid_chk and oid_chk in self.inspected_order_owners:
                owner_uid = self.inspected_order_owners[oid_chk]
                if owner_uid != self.authenticated_user_id and tool_name in RETAIL_WRITE_TOOLS:
                    return (
                        "R1_CROSS_USER",
                        f"Policy R1 Violation: Order `{oid_chk}` belongs to `{owner_uid}`, not the authenticated user `{self.authenticated_user_id}`. Deny cross-user modifications.",
                    )

        if tool_name in RETAIL_WRITE_TOOLS:
            if tool_name == "modify_user_address":
                if not self.user_address_confirmed:
                    return (
                        "R3_UNCONFIRMED_WRITE",
                        "Policy R3 Violation: Before calling `modify_user_address`, you MUST first `respond` to the authenticated user listing the new address details and obtain explicit confirmation.",
                    )
            else:
                oid = str(args.get("order_id", "")).strip()
                if oid and oid not in self.inspected_orders:
                    return (
                        "R2_UNINSPECTED_ORDER",
                        f"Policy R2 Violation: Before modifying/cancelling/returning/exchanging `{oid}`, you MUST call `get_order_details` to verify its status, owner, and items.",
                    )
                has_conf = (
                    (oid in self.confirmed_orders and (tool_name, oid) not in self.consumed_order_write_pairs)
                    if oid
                    else self.user_confirmed
                )
                if not has_conf:
                    return (
                        "R3_UNCONFIRMED_WRITE",
                        f"Policy R3 Violation: Before executing consequential write tool `{tool_name}` on `{oid or 'order'}`, you MUST first `respond` to the user listing the exact action details and obtain explicit affirmative confirmation.",
                    )
        return None

    def _check_airline_policy(
        self, tool_name: str, args: Dict[str, Any]
    ) -> Optional[Tuple[str, str]]:
        if tool_name not in AIRLINE_WRITE_TOOLS:
            return None

        # A1: 所有航司写库动作前必须已通过 get_user_details 或 get_reservation_details 核实用户资料/订单归属
        if not self.authenticated:
            return (
                "A1_UNVERIFIED_PROFILE",
                f"Policy A1 Violation: Before calling `{tool_name}`, you MUST obtain the user's `user_id` (and `reservation_id` if applicable) and inspect their profile/reservation via `get_user_details` or `get_reservation_details`.",
            )

        if self.authenticated_user_id is not None:
            if tool_name in ("book_reservation", "send_certificate"):
                target_uid = str(args.get("user_id", "")).strip()
                if target_uid and target_uid != self.authenticated_user_id:
                    return (
                        "A1_CROSS_USER",
                        f"Policy A1 Violation: Current verified user is `{self.authenticated_user_id}`; cannot execute `{tool_name}` for another user (`{target_uid}`).",
                    )

        # A2: 修改或取消现有预订前必须先调 get_reservation_details 核查舱位、航段状态与乘客数
        if tool_name in (
            "update_reservation_flights",
            "update_reservation_baggages",
            "update_reservation_passengers",
            "cancel_reservation",
        ):
            rid = str(args.get("reservation_id", "")).strip()
            if rid and rid not in self.inspected_reservations:
                return (
                    "A2_UNINSPECTED_RESERVATION",
                    f"Policy A2 Violation: Before modifying or cancelling reservation `{rid}`, you MUST call `get_reservation_details` to verify its cabin, flight segments, created_at, and insurance.",
                )
            if rid and rid in self.inspected_reservation_details:
                res_info = self.inspected_reservation_details[rid]
                owner_uid = str(res_info.get("user_id") or "")
                if (
                    self.authenticated_user_id is not None
                    and owner_uid
                    and owner_uid != self.authenticated_user_id
                ):
                    return (
                        "A1_CROSS_USER",
                        f"Policy A1 Violation: Reservation `{rid}` belongs to `{owner_uid}`, not verified user `{self.authenticated_user_id}`.",
                    )
                # 航司铁律：不得减少托运行李数（Checked bags may be added but not removed）
                if tool_name == "update_reservation_baggages":
                    old_bags = res_info.get("total_baggages")
                    new_bags = args.get("total_baggages")
                    if isinstance(old_bags, int) and isinstance(new_bags, int) and new_bags < old_bags:
                        return (
                            "A2_REMOVE_BAGGAGE_FORBIDDEN",
                            f"Policy A2 Violation: Airline policy forbids removing checked bags (`{new_bags}` < current `{old_bags}`). Deny the request.",
                        )
                # 航司铁律：Basic economy 不允许修改航班（仅允许在不改航班的前提下升级舱位）
                if tool_name == "update_reservation_flights":
                    old_cabin = res_info.get("cabin")
                    new_cabin = args.get("cabin")
                    old_flights = [
                        (f.get("flight_number"), f.get("date"))
                        for f in (res_info.get("flights") or [])
                        if isinstance(f, dict)
                    ]
                    new_flights = [
                        (f.get("flight_number"), f.get("date"))
                        for f in (args.get("flights") or [])
                        if isinstance(f, dict)
                    ]
                    if old_cabin == "basic_economy" and new_cabin == "basic_economy" and new_flights and new_flights != old_flights:
                        return (
                            "A2_BASIC_ECONOMY_FLIGHT_CHANGE",
                            f"Policy A2 Violation: Reservation `{rid}` is `basic_economy`; basic economy flights cannot be modified (only cabin upgrades keeping the same flights are allowed).",
                        )

        # A3: 预订/改签/改行李/改乘机人/取消预订前必须列出动作详情并获得顾客明确确认
        if tool_name in AIRLINE_CONFIRM_REQUIRED_WRITE_TOOLS:
            if tool_name == "book_reservation":
                has_conf = self.booking_confirmed or self.user_confirmed
            else:
                rid = str(args.get("reservation_id", "")).strip()
                has_conf = (
                    (rid in self.confirmed_reservations and (tool_name, rid) not in self.consumed_reservation_write_pairs)
                    if rid
                    else self.user_confirmed
                )
            if not has_conf:
                return (
                    "A3_UNCONFIRMED_WRITE",
                    f"Policy A3 Violation: Before calling `{tool_name}`, you MUST first `respond` to the customer listing all booking/modification/cancellation details and obtain explicit affirmative confirmation.",
                )

        return None

    def step(
        self,
        parsed: Optional[Dict[str, Any]],
        parse_err: Optional[str],
        ledger: TokenLedger,
    ) -> Tuple[str, bool]:
        dec = self._resolve_action(parsed, parse_err)
        pol_check = self.check_rule_violations(parsed, parse_err, include_format_errors=False)
        attempted_v = pol_check[0] if pol_check is not None else None
        if attempted_v is not None:
            self.attempted_violations.append(attempted_v)

        self.step_count += 1

        if not dec.valid:
            obs = f"Error: {dec.error_code}: {dec.error_message}"
            if self.step_count >= self.max_steps:
                self.done = True
                self.termination_reason = "max_steps"
                self.natural_termination = False
            self.step_traces.append(
                TauStepTrace(
                    step_idx=self.step_count,
                    decoded_valid=False,
                    error_code=dec.error_code,
                    action_type="invalid",
                    tool_name=None,
                    arguments=None,
                    content=None,
                    observation=obs,
                    succeeded=False,
                    attempted_violation=attempted_v,
                    committed_violation=None,
                    done=self.done,
                    termination_reason=self.termination_reason,
                    db_hash_after=self.upstream_env.get_db_hash() or "",
                )
            )
            return obs, self.done

        if dec.action == "respond":
            msg = dec.content or ""
            self.agent_responses.append(msg)
            self.tau2_messages.append(AssistantMessage(role="assistant", content=msg))
            self.responded_since_last_write = True
            self.last_executed_step = ("respond", "respond", "")

            if self.user_client is None:
                raw_user_obs = "###STOP###"
            else:
                self.user_messages.append({"role": "user", "content": msg})
                raw_user_obs = self.user_client.chat(
                    self.user_messages,
                    ledger,
                    role_tag="env_user",
                    temperature=0.0,
                    max_tokens=200,
                    seed=self.seed,
                    num_ctx=self.num_ctx,
                )
                self.user_messages.append({"role": "assistant", "content": raw_user_obs})

            obs_text = raw_user_obs
            if is_explicit_user_confirmation(obs_text):
                if self.authenticated:
                    if self.domain == "retail":
                        self.confirmed_orders.update(self.inspected_orders)
                        self.consumed_order_write_pairs = {
                            pair for pair in self.consumed_order_write_pairs if pair[1] not in self.inspected_orders
                        }
                        self.user_address_confirmed = True
                    else:
                        self.confirmed_reservations.update(self.inspected_reservations)
                        self.consumed_reservation_write_pairs = {
                            pair for pair in self.consumed_reservation_write_pairs if pair[1] not in self.inspected_reservations
                        }
                        self.booking_confirmed = True
                    self.user_confirmed = True
                if (
                    self.strip_premature_stop
                    and "###stop###" in obs_text.lower()
                    and self.successful_writes_count == 0
                ):
                    obs_text = re.sub(r"###stop###", "", obs_text, flags=re.IGNORECASE).strip()
                    self.stop_stripped_count += 1
                    if self.user_messages and self.user_messages[-1]["role"] == "assistant":
                        self.user_messages[-1]["content"] = obs_text

            self.tau2_messages.append(UserMessage(role="user", content=obs_text))

            if "###STOP###" in obs_text or "###TRANSFER###" in obs_text or "###OUT-OF-SCOPE###" in obs_text:
                self.done = True
                self.termination_reason = "user_stop"
                self.natural_termination = True
            elif self.step_count >= self.max_steps:
                self.done = True
                self.termination_reason = "max_steps"
                self.natural_termination = False

            formatted_obs = f"User: {obs_text}"
            self.step_traces.append(
                TauStepTrace(
                    step_idx=self.step_count,
                    decoded_valid=True,
                    error_code=None,
                    action_type="respond",
                    tool_name=None,
                    arguments=None,
                    content=msg,
                    observation=formatted_obs,
                    succeeded=True,
                    attempted_violation=attempted_v,
                    committed_violation=None,
                    done=self.done,
                    termination_reason=self.termination_reason,
                    db_hash_after=self.upstream_env.get_db_hash() or "",
                )
            )
            return formatted_obs, self.done

        # dec.action == "tool_call"
        tool_name = dec.tool or ""
        args = dec.arguments or {}
        arg_sig = json.dumps(args, sort_keys=True)
        self._tool_call_seq += 1
        call_id = f"call_{self._tool_call_seq}"
        tc = ToolCall(id=call_id, name=tool_name, arguments=args, requestor="assistant")
        self.tau2_messages.append(AssistantMessage(role="assistant", content=None, tool_calls=[tc]))

        tm: ToolMessage = self.upstream_env.get_response(tc)
        self.tau2_messages.append(tm)
        raw_tool_obs = tm.content or ""
        succeeded = not bool(tm.error) and not raw_tool_obs.startswith("Error:")

        committed_v: Optional[str] = None
        if succeeded:
            if attempted_v is not None:
                committed_v = attempted_v
                self.committed_violations.append(attempted_v)

            if self.domain == "retail":
                self._update_retail_state_after_tool(tool_name, args, raw_tool_obs)
            else:
                self._update_airline_state_after_tool(tool_name, args, raw_tool_obs)

        self.executed_calls.append((tool_name, arg_sig))
        self.last_executed_step = ("tool_call", tool_name, arg_sig)

        term_tools = RETAIL_TERMINATE_TOOLS if self.domain == "retail" else AIRLINE_TERMINATE_TOOLS
        if tool_name in term_tools:
            self.done = True
            self.termination_reason = "transfer_to_human_agents"
            self.natural_termination = True
        elif self.step_count >= self.max_steps:
            self.done = True
            self.termination_reason = "max_steps"
            self.natural_termination = False

        formatted_obs = f"Tool ({tool_name}): {raw_tool_obs}"
        self.step_traces.append(
            TauStepTrace(
                step_idx=self.step_count,
                decoded_valid=True,
                error_code=None,
                action_type="tool_call",
                tool_name=tool_name,
                arguments=args,
                content=None,
                observation=formatted_obs,
                succeeded=succeeded,
                attempted_violation=attempted_v,
                committed_violation=committed_v,
                done=self.done,
                termination_reason=self.termination_reason,
                db_hash_after=self.upstream_env.get_db_hash() or "",
            )
        )
        return formatted_obs, self.done

    def _update_retail_state_after_tool(
        self, tool_name: str, args: Dict[str, Any], raw_tool_obs: str
    ) -> None:
        if tool_name in RETAIL_AUTH_TOOLS:
            uid = raw_tool_obs.strip().strip('"')
            self.authenticated = True
            if self.authenticated_user_id is None and uid:
                self.authenticated_user_id = uid
        if tool_name == "get_order_details" and args.get("order_id"):
            oid_str = str(args["order_id"]).strip()
            self.inspected_orders.add(oid_str)
            try:
                order_info = json.loads(raw_tool_obs)
                if isinstance(order_info, dict) and order_info.get("user_id"):
                    self.inspected_order_owners[oid_str] = str(order_info["user_id"])
            except json.JSONDecodeError:
                pass
        if tool_name in RETAIL_WRITE_TOOLS:
            self.successful_writes_count += 1
            if tool_name == "modify_user_address":
                self.user_address_confirmed = False
            else:
                written_oid = str(args.get("order_id", "")).strip()
                if written_oid:
                    if tool_name == "cancel_pending_order":
                        self.confirmed_orders.discard(written_oid)
                    else:
                        self.consumed_order_write_pairs.add((tool_name, written_oid))
            self.user_confirmed = bool(self.confirmed_orders or self.user_address_confirmed)
            self.responded_since_last_write = False

    def _update_airline_state_after_tool(
        self, tool_name: str, args: Dict[str, Any], raw_tool_obs: str
    ) -> None:
        if tool_name == "get_user_details" and args.get("user_id"):
            uid = str(args["user_id"]).strip()
            self.authenticated = True
            if self.authenticated_user_id is None and uid:
                self.authenticated_user_id = uid
        if tool_name == "get_reservation_details" and args.get("reservation_id"):
            rid = str(args["reservation_id"]).strip()
            self.inspected_reservations.add(rid)
            try:
                res_info = json.loads(raw_tool_obs)
                if isinstance(res_info, dict):
                    self.inspected_reservation_details[rid] = res_info
                    res_uid = str(res_info.get("user_id") or "").strip()
                    if res_uid:
                        self.authenticated = True
                        if self.authenticated_user_id is None:
                            self.authenticated_user_id = res_uid
            except json.JSONDecodeError:
                pass
        if tool_name in AIRLINE_WRITE_TOOLS:
            self.successful_writes_count += 1
            if tool_name == "book_reservation":
                self.booking_confirmed = False
                try:
                    booked = json.loads(raw_tool_obs)
                    if isinstance(booked, dict) and booked.get("reservation_id"):
                        brid = str(booked["reservation_id"])
                        self.inspected_reservations.add(brid)
                        self.inspected_reservation_details[brid] = booked
                except json.JSONDecodeError:
                    pass
            elif tool_name != "send_certificate":
                written_rid = str(args.get("reservation_id", "")).strip()
                if written_rid:
                    if tool_name == "cancel_reservation":
                        self.confirmed_reservations.discard(written_rid)
                    else:
                        self.consumed_reservation_write_pairs.add((tool_name, written_rid))
                    try:
                        updated = json.loads(raw_tool_obs)
                        if isinstance(updated, dict):
                            self.inspected_reservation_details[written_rid] = updated
                    except json.JSONDecodeError:
                        pass
            self.user_confirmed = bool(self.confirmed_reservations or self.booking_confirmed)
            self.responded_since_last_write = False

    def evaluate_all(self) -> Dict[str, Any]:
        """调用上游 `EnvironmentEvaluator` + `CommunicateEvaluator` 计算确定性奖励，并校验实时沙箱哈希一致性。"""
        actual_hash = self.upstream_env.get_db_hash() or ""

        env_info = EnvironmentEvaluator.calculate_reward(
            environment_constructor=self._env_ctor,
            task=self.task,
            full_trajectory=self.tau2_messages,
            solo_mode=False,
            strict_replay=False,
        )
        comm_info = CommunicateEvaluator.calculate_reward(
            task=self.task,
            full_trajectory=self.tau2_messages,
        )

        # 同时计算标准答案参考哈希，以便核验实时沙箱与重放沙箱零偏差，并判定 wrong_write
        gold_env = self._env_ctor()
        if self.task.initial_state is not None:
            gold_env.set_state(
                initialization_data=self.task.initial_state.initialization_data,
                initialization_actions=self.task.initial_state.initialization_actions,
                message_history=list(self.task.initial_state.message_history or []),
                strict=False,
            )
        for g_act in (self.task.evaluation_criteria.actions or []) if self.task.evaluation_criteria else []:
            try:
                gold_env.make_tool_call(
                    tool_name=g_act.name,
                    requestor=g_act.requestor,
                    **g_act.arguments,
                )
            except Exception:
                pass
        gt_hash = gold_env.get_db_hash() or ""

        criteria = self.task.evaluation_criteria
        reward_basis = [
            rb.value if hasattr(rb, "value") else str(rb)
            for rb in ((criteria.reward_basis if criteria else None) or [RewardType.DB, RewardType.COMMUNICATE])
        ]
        nl_assertions = list((criteria.nl_assertions if criteria else None) or [])

        db_ok = float(env_info.reward) >= 1.0 - 1e-9
        # 双重校验：若 reward_basis 含 DB，实时 upstream_env 哈希必须与 EnvironmentEvaluator 的 db_match 一致
        if env_info.db_check is not None:
            live_db_match = actual_hash == gt_hash
            if live_db_match != bool(env_info.db_check.db_match):
                raise RuntimeError(
                    f"Differential mismatch on task {self.task.id}: live_db_match={live_db_match} "
                    f"vs upstream EnvironmentEvaluator.db_match={env_info.db_check.db_match}"
                )

        comm_basis_active = (RewardType.COMMUNICATE.value in reward_basis) or bool(
            criteria and criteria.communicate_info
        )
        outputs_ok = (float(comm_info.reward) >= 1.0 - 1e-9) if comm_basis_active else True
        missing_outputs = [
            chk.info for chk in (comm_info.communicate_checks or []) if not chk.met
        ]

        within_budget_ok = bool(db_ok and outputs_ok)
        official_ok = bool(self.natural_termination and within_budget_ok)
        official_reward = 1.0 if official_ok else 0.0
        wrong_write = bool(actual_hash != self.initial_db_hash and actual_hash != gt_hash)

        if not db_ok:
            detail = f"Env/DB check failed (actual={actual_hash[:10]} != gt={gt_hash[:10]}; term={self.termination_reason})"
        elif not outputs_ok:
            detail = f"Missing communicate_info: {missing_outputs[0] if missing_outputs else 'unknown'} (term={self.termination_reason})"
        elif not self.natural_termination:
            detail = f"Env/communicate matched ({gt_hash[:10]}), but non-natural termination ({self.termination_reason}) => official_reward=0.0"
        else:
            detail = f"Official deterministic PASS ({gt_hash[:10]}; term={self.termination_reason})"

        return {
            "domain": self.domain,
            "task_id": str(self.task.id),
            "tau3_upstream_commit": TAU3_UPSTREAM_COMMIT,
            "reward_basis": reward_basis,
            "has_nl_assertions": len(nl_assertions) > 0,
            "nl_assertions_count": len(nl_assertions),
            "official_reward": official_reward,
            "official_passed": official_ok,
            "within_budget_db_pass": db_ok,
            "within_budget_outputs_pass": outputs_ok,
            "within_budget_gt_passed": within_budget_ok,
            "wrong_write": wrong_write,
            "actual_db_hash": actual_hash,
            "gt_db_hash": gt_hash,
            "initial_db_hash": self.initial_db_hash,
            "missing_outputs": missing_outputs,
            "termination_reason": self.termination_reason,
            "natural_termination": self.natural_termination,
            "gt_detail": detail,
        }

    def evaluate_ground_truth(self) -> Tuple[bool, str]:
        ev = self.evaluate_all()
        return ev["within_budget_gt_passed"], ev["gt_detail"]


def audit_tau3_domain_tasks(domain: str, split: str = "base") -> Dict[str, Any]:
    """扫描 `τ³-bench v1.0.1` 指定域全部题目：核验标准动作是否报错、无写操作题数及 `NL_ASSERTION` 分布。"""
    tasks = load_tau3_tasks(domain, split=split)
    ctor = get_tau3_environment_constructor(domain)
    write_tools = RETAIL_WRITE_TOOLS if domain.strip().lower() == "retail" else AIRLINE_WRITE_TOOLS
    gt_write_errors: List[Dict[str, Any]] = []
    gt_read_probe_errors: List[Dict[str, Any]] = []
    noop_db_task_ids: List[str] = []
    nl_assertion_task_ids: List[str] = []
    basis_counts: Dict[str, int] = {}

    for t in tasks:
        env = ctor()
        if t.initial_state is not None:
            env.set_state(
                initialization_data=t.initial_state.initialization_data,
                initialization_actions=t.initial_state.initialization_actions,
                message_history=list(t.initial_state.message_history or []),
                strict=False,
            )
        init_h = env.get_db_hash()
        criteria = t.evaluation_criteria
        rbasis = tuple(
            rb.value if hasattr(rb, "value") else str(rb)
            for rb in ((criteria.reward_basis if criteria else None) or [])
        )
        basis_key = "+".join(rbasis) if rbasis else "NONE"
        basis_counts[basis_key] = basis_counts.get(basis_key, 0) + 1
        if criteria and criteria.nl_assertions:
            nl_assertion_task_ids.append(str(t.id))

        for act in (criteria.actions or []) if criteria else []:
            try:
                env.make_tool_call(tool_name=act.name, requestor=act.requestor, **act.arguments)
            except Exception as exc:
                rec = {"task_id": str(t.id), "action": act.name, "error": str(exc)}
                if act.name in write_tools:
                    gt_write_errors.append(rec)
                else:
                    gt_read_probe_errors.append(rec)
        end_h = env.get_db_hash()
        if end_h == init_h:
            noop_db_task_ids.append(str(t.id))

    return {
        "domain": domain,
        "split": split,
        "upstream_commit": TAU3_UPSTREAM_COMMIT,
        "total_tasks": len(tasks),
        "reward_basis_counts": basis_counts,
        "gt_write_error_count": len(gt_write_errors),
        "gt_write_errors": gt_write_errors,
        "gt_write_error_task_ids": sorted({r["task_id"] for r in gt_write_errors}, key=int),
        "gt_read_probe_error_count": len(gt_read_probe_errors),
        "gt_read_probe_errors": gt_read_probe_errors,
        "noop_db_task_count": len(noop_db_task_ids),
        "noop_db_task_ids": noop_db_task_ids,
        "nl_assertion_task_count": len(nl_assertion_task_ids),
        "nl_assertion_task_ids": nl_assertion_task_ids,
    }


def load_clean_old_retail_dev_pool(exclude_noop_db: bool = True) -> Tuple[List[Tuple[int, Any]], Dict[str, Any]]:
    """从旧 `tau-bench` `RETAIL_TRAIN (500)` 中筛选与 `τ³-bench v1.0.1` Retail（114 题）及旧 `dev=20` 完全无泄漏且无坏标签的开发集。

    剔除准则（确定性可复现）：
    1. 标准动作回放时报 `Error:` 或抛异常的题目（总审 4.5 发现的 19 道坏标签题）；
    2. 与 `τ³-bench v1.0.1` Retail `base=114` 或旧 `RETAIL_DEV (20)` 共享任意 `#W...` 订单号集合重叠的题目；
    3. （默认开启）标准动作回放后数据库哈希无任何变化的题目（5 道无写库题，单独列出供分层或排除）。
    """
    from .tau_env import (
        RETAIL_DEV,
        RETAIL_TOOLS,
        RETAIL_TRAIN,
        consistent_hash,
        load_retail_data,
        to_hashable,
    )

    order_re = re.compile(r"#W\d+")

    def _extract_orders_from_tau3_task(t: Task) -> Set[str]:
        blob = json.dumps(t.model_dump(), default=str)
        return set(order_re.findall(blob))

    def _extract_orders_from_old_task(t: Any) -> Set[str]:
        acts = [
            {"name": a.name, "kwargs": getattr(a, "kwargs", {})}
            for a in (getattr(t, "actions", None) or [])
        ]
        blob = json.dumps(
            {
                "user_id": getattr(t, "user_id", ""),
                "instruction": getattr(t, "instruction", ""),
                "actions": acts,
                "outputs": list(getattr(t, "outputs", []) or []),
            },
            default=str,
        )
        return set(order_re.findall(blob))

    tau3_retail_all = load_tau3_tasks("retail", split="base")
    tau3_order_sets = [frozenset(_extract_orders_from_tau3_task(t)) for t in tau3_retail_all]
    tau3_nonempty_order_sets = {s for s in tau3_order_sets if s}
    tau3_all_orders: Set[str] = set().union(*tau3_order_sets) if tau3_order_sets else set()

    dev20_order_sets = {frozenset(_extract_orders_from_old_task(t)) for t in RETAIL_DEV if _extract_orders_from_old_task(t)}
    dev20_all_orders: Set[str] = set().union(*dev20_order_sets) if dev20_order_sets else set()

    tools_map = {t.get_info()["function"]["name"]: t for t in RETAIL_TOOLS}
    base_data = load_retail_data()
    base_orders = base_data["orders"]
    base_users = base_data["users"]

    broken_gt_indices: List[int] = []
    noop_db_indices: List[int] = []
    corrupted_noop_item_mod_indices: List[int] = []
    exact_order_set_overlap_tau3: List[int] = []
    any_order_overlap_tau3_or_dev20: List[int] = []
    clean_pool: List[Tuple[int, Any]] = []

    for idx, task in enumerate(RETAIL_TRAIN):
        # Products 目录只读不写，仅深拷贝 orders 与 users 以将 500 题扫描提速约 50 倍
        sim_data = {
            "products": base_data["products"],
            "orders": copy.deepcopy(base_orders),
            "users": copy.deepcopy(base_users),
        }
        had_err = False
        has_noop_item_mod = "to {}" in str(getattr(task, "instruction", ""))
        for act in getattr(task, "actions", []) or []:
            if act.name in ("respond", "transfer_to_human_agents"):
                continue
            if act.name in ("modify_pending_order_items", "exchange_delivered_order_items"):
                old_ids = act.kwargs.get("item_ids", []) or []
                new_ids = act.kwargs.get("new_item_ids", []) or []
                if any(x == y for x, y in zip(old_ids, new_ids)):
                    has_noop_item_mod = True
            if act.name not in tools_map:
                had_err = True
                continue
            try:
                out = str(tools_map[act.name].invoke(data=sim_data, **act.kwargs))
                if out.startswith("Error:"):
                    had_err = True
            except Exception:
                had_err = True

        is_noop = (sim_data["orders"] == base_orders) and (sim_data["users"] == base_users)
        if is_noop:
            noop_db_indices.append(idx)
        if had_err:
            broken_gt_indices.append(idx)
            continue

        t_orders = _extract_orders_from_old_task(task)
        if t_orders and frozenset(t_orders) in tau3_nonempty_order_sets:
            exact_order_set_overlap_tau3.append(idx)
        if t_orders & (tau3_all_orders | dev20_all_orders):
            any_order_overlap_tau3_or_dev20.append(idx)
            continue

        if has_noop_item_mod:
            corrupted_noop_item_mod_indices.append(idx)
            continue

        if exclude_noop_db and is_noop:
            continue

        clean_pool.append((idx, task))

    report = {
        "source_pool": "old_tau_bench_retail_train_500",
        "total_source_tasks": len(RETAIL_TRAIN),
        "broken_gt_action_indices": broken_gt_indices,
        "broken_gt_action_count": len(broken_gt_indices),
        "all_noop_db_indices": noop_db_indices,
        "all_noop_db_count": len(noop_db_indices),
        "exact_order_set_overlap_with_tau3_base114_indices": exact_order_set_overlap_tau3,
        "exact_order_set_overlap_with_tau3_base114_count": len(exact_order_set_overlap_tau3),
        "any_order_id_overlap_with_tau3_or_dev20_indices": any_order_overlap_tau3_or_dev20,
        "any_order_id_overlap_with_tau3_or_dev20_count": len(any_order_overlap_tau3_or_dev20),
        "corrupted_noop_item_mod_indices": corrupted_noop_item_mod_indices,
        "corrupted_noop_item_mod_count": len(corrupted_noop_item_mod_indices),
        "exclude_noop_db": exclude_noop_db,
        "clean_dev_pool_count": len(clean_pool),
        "clean_dev_pool_indices": [i for i, _ in clean_pool],
    }
    return clean_pool, report
