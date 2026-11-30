"""修复本地 Ollama qwen3-8b 的官方 ChatML 模板、停止符与长程上下文窗口（G7 升级版）。

G7 核查与修复要点（对齐 `FINAL_REVIEW_2026-11-25_Claude.md:166–167, 282`）：
1. 修复旧版 Go 模板中 `{{- end }}` 与 `{{- range }}` 吞掉 `<|im_end|>` 后换行符的缺陷，改用显式 `{{"\\n"}}` 保证每个 `<|im_end|>` 后严格输出单个 `\\n`，与 Qwen3 官方 `tokenizer_config.json` ChatML 逐字节一致。
2. 将默认 `PARAMETER num_ctx` 从 `12288` 提升至 **`24576`**，留足 30 步长程工具对话（约 16.4k）加 1,536 输出余量，防止静默上下文截断。
3. 提供纯 Python 离线校验函数 `render_go_chat_template()` 与 `verify_qwen3_modelfile_chatml()`，无需启动 Ollama 服务即可在单元测试中断言模板渲染字节一致性；模型注册逻辑严格置于 `if __name__ == "__main__":` 下，导入本模块绝不修改外部目录或调用子进程。
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import tempfile
import time
import urllib.request
from typing import Dict, List, Optional, Sequence

RECOMMENDED_NUM_CTX = 24576
DEFAULT_GGUF_DIR = r"E:\Tools\ollama_models\gguf"
DEFAULT_GGUF_PATH = os.path.join(DEFAULT_GGUF_DIR, "Qwen3-8B-Q4_K_M.gguf")

# 旧版有缺陷的模板（保留常量仅供 G7 回归单元测试验证检测器能抓出 `<|im_end|>` 缺换行 bug）
LEGACY_BUGGY_CHAT_TEMPLATE = """{{- if .System }}<|im_start|>system
{{ .System }}<|im_end|>
{{- end }}
{{- range .Messages }}
{{- if ne .Role "system" }}<|im_start|>{{ .Role }}
{{ .Content }}<|im_end|>
{{- end }}
{{- end }}<|im_start|>assistant
"""

# 修复后的官方对齐 Go 模板：显式使用 `{{"\n"}}`，零 `{{-` 空白吞噬歧义
QWEN3_THINK_CHAT_TEMPLATE = (
    '{{ if .System }}<|im_start|>system{{"\\n"}}{{ .System }}<|im_end|>{{"\\n"}}{{ end }}'
    '{{ range .Messages }}{{ if ne .Role "system" }}<|im_start|>{{ .Role }}{{"\\n"}}{{ .Content }}<|im_end|>{{"\\n"}}{{ end }}{{ end }}'
    '<|im_start|>assistant{{"\\n"}}'
)

QWEN3_FAST_NOTHINK_CHAT_TEMPLATE = (
    '{{ if .System }}<|im_start|>system{{"\\n"}}{{ .System }}<|im_end|>{{"\\n"}}{{ end }}'
    '{{ range .Messages }}{{ if ne .Role "system" }}<|im_start|>{{ .Role }}{{"\\n"}}{{ .Content }}<|im_end|>{{"\\n"}}{{ end }}{{ end }}'
    '<|im_start|>assistant{{"\\n"}}<think>{{"\\n\\n"}}</think>{{"\\n\\n"}}'
)


def build_qwen3_modelfile(
    gguf_path: str = DEFAULT_GGUF_PATH,
    fast_nothink: bool = False,
    num_ctx: int = RECOMMENDED_NUM_CTX,
) -> str:
    tmpl = QWEN3_FAST_NOTHINK_CHAT_TEMPLATE if fast_nothink else QWEN3_THINK_CHAT_TEMPLATE
    return (
        f'FROM "{gguf_path}"\n'
        f'TEMPLATE """{tmpl}"""\n'
        'PARAMETER stop "<|im_end|>"\n'
        'PARAMETER stop "<|endoftext|>"\n'
        f"PARAMETER num_ctx {int(num_ctx)}\n"
    )


def official_qwen3_chatml_reference(
    messages: Sequence[Dict[str, str]],
    fast_nothink: bool = False,
) -> str:
    """按 HuggingFace Qwen3 官方 ChatML 规范生成参考提示串。"""
    chunks: List[str] = []
    sys_msgs = [m["content"] for m in messages if m.get("role") == "system"]
    if sys_msgs:
        sys_joined = "\n\n".join(sys_msgs)
        chunks.append(f"<|im_start|>system\n{sys_joined}<|im_end|>\n")
    for m in messages:
        role = m.get("role", "")
        if role == "system":
            continue
        chunks.append(f"<|im_start|>{role}\n{m.get('content', '')}<|im_end|>\n")
    if fast_nothink:
        chunks.append("<|im_start|>assistant\n<think>\n\n</think>\n\n")
    else:
        chunks.append("<|im_start|>assistant\n")
    return "".join(chunks)


def render_go_chat_template(template_str: str, messages: Sequence[Dict[str, str]]) -> str:
    """精确模拟 Go `text/template` 的 `{{-` / `-}}` 空白裁剪与聊天控制结构（用于离线模板审计）。"""
    token_re = re.compile(r"\{\{(-?)\s*(.*?)\s*(-?)\}\}", flags=re.DOTALL)
    tokens: List[tuple] = []
    pos = 0
    for m in token_re.finditer(template_str):
        lit = template_str[pos : m.start()]
        if m.group(1) == "-":
            lit = lit.rstrip(" \t\r\n")
        tokens.append(("LIT", lit))
        tokens.append(("ACT", m.group(2).strip(), m.group(3) == "-"))
        pos = m.end()
    tokens.append(("LIT", template_str[pos:]))

    # 处理 `-}}` 对后续紧邻字面量的前导空白裁剪
    normalized: List[tuple] = []
    trim_next = False
    for tok in tokens:
        if tok[0] == "LIT":
            txt = tok[1].lstrip(" \t\r\n") if trim_next else tok[1]
            trim_next = False
            normalized.append(("LIT", txt))
        else:
            _, expr, trim_right = tok
            trim_next = bool(trim_right)
            normalized.append(("ACT", expr))

    sys_msgs = [m["content"] for m in messages if m.get("role") == "system"]
    system_val = "\n\n".join(sys_msgs) if sys_msgs else ""
    msg_objs = [{"Role": m.get("role", ""), "Content": m.get("content", "")} for m in messages]

    def _eval_block(seq: List[tuple], idx: int, cur_msg: Optional[Dict[str, str]]) -> tuple[str, int]:
        out: List[str] = []
        i = idx
        while i < len(seq):
            kind, val = seq[i]
            if kind == "LIT":
                out.append(val)
                i += 1
                continue
            if val == "end":
                return "".join(out), i + 1
            if val == ".System":
                out.append(system_val)
                i += 1
            elif val == ".Role":
                out.append(cur_msg["Role"] if cur_msg else "")
                i += 1
            elif val == ".Content":
                out.append(cur_msg["Content"] if cur_msg else "")
                i += 1
            elif val.startswith('"') and val.endswith('"'):
                out.append(bytes(val[1:-1], "utf-8").decode("unicode_escape"))
                i += 1
            elif val == "if .System":
                inner, next_i = _eval_block(seq, i + 1, cur_msg)
                if system_val:
                    out.append(inner)
                i = next_i
            elif val == 'if ne .Role "system"':
                inner, next_i = _eval_block(seq, i + 1, cur_msg)
                if cur_msg and cur_msg["Role"] != "system":
                    out.append(inner)
                i = next_i
            elif val == "range .Messages":
                # 找到匹配的 end 索引后对每条消息求值
                _, end_i = _eval_block(seq, i + 1, None)
                sub_seq = seq[i + 1 : end_i - 1]
                for item in msg_objs:
                    rendered_item, _ = _eval_block(sub_seq, 0, item)
                    out.append(rendered_item)
                i = end_i
            else:
                raise ValueError(f"Unsupported Go template action in verifier: {val!r}")
        return "".join(out), i

    rendered, _ = _eval_block(normalized, 0, None)
    return rendered


def verify_qwen3_modelfile_chatml(
    modelfile_text: str,
    fast_nothink: bool = False,
    min_num_ctx: int = RECOMMENDED_NUM_CTX,
) -> Dict[str, object]:
    """核验 Modelfile 的模板是否与官方 Qwen3 ChatML 逐字节相等，且 `num_ctx >= min_num_ctx`。"""
    m_tmpl = re.search(r'TEMPLATE\s+"""(.*?)"""', modelfile_text, flags=re.DOTALL)
    if not m_tmpl:
        return {"valid": False, "reason": "missing_template"}
    tmpl_str = m_tmpl.group(1)

    m_ctx = re.search(r"PARAMETER\s+num_ctx\s+(\d+)", modelfile_text)
    num_ctx_val = int(m_ctx.group(1)) if m_ctx else 0

    probe_msgs = [
        {"role": "system", "content": "Retail policy here."},
        {"role": "user", "content": "Customer: Hi, cancel order #W1."},
        {"role": "assistant", "content": '{"action": "respond", "content": "Email please?"}'},
        {"role": "user", "content": "User: a@b.com"},
    ]
    rendered = render_go_chat_template(tmpl_str, probe_msgs)
    expected = official_qwen3_chatml_reference(probe_msgs, fast_nothink=fast_nothink)
    missing_im_end_newline = "<|im_end|><|im_start|>" in rendered

    valid = (rendered == expected) and (num_ctx_val >= min_num_ctx) and not missing_im_end_newline
    return {
        "valid": valid,
        "template_exact_match": rendered == expected,
        "missing_im_end_newline": missing_im_end_newline,
        "num_ctx": num_ctx_val,
        "min_num_ctx": min_num_ctx,
        "rendered_sample": rendered,
        "expected_sample": expected,
    }


def _bench_online(model_name: str, prompt: str, max_tok: int = 256) -> None:
    for i in range(2):
        req = urllib.request.Request(
            "http://127.0.0.1:11434/api/chat",
            data=json.dumps(
                {
                    "model": model_name,
                    "messages": [
                        {"role": "system", "content": "You are a precise assistant. Respond in valid JSON only."},
                        {"role": "user", "content": "Say OK" if i == 0 else prompt},
                    ],
                    "stream": False,
                    "options": {
                        "temperature": 0.0,
                        "num_predict": max_tok,
                        "num_ctx": RECOMMENDED_NUM_CTX,
                    },
                }
            ).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        t0 = time.time()
        res = json.loads(urllib.request.urlopen(req, timeout=90).read().decode("utf-8"))
        dt = time.time() - t0
        if i == 1:
            ed = res.get("eval_duration", 1) / 1e9
            ec = res.get("eval_count", 0)
            pc = res.get("prompt_eval_count", 0)
            content = res["message"]["content"]
            print(
                f"[{model_name}] wall={dt:.2f}s | in={pc} | out={ec} | "
                f"gen_speed={ec/max(0.001,ed):.1f} tok/s | sample={content[:140]!r}"
            )


def main() -> None:
    ollama_exe = os.path.join(os.environ.get("LOCALAPPDATA", ""), "Programs", "Ollama", "ollama.exe")
    env = os.environ.copy()
    env["OLLAMA_MODELS"] = r"E:\Tools\ollama_models"

    for name, fast_flag in [("qwen3-8b", False), ("qwen3-8b-fast", True)]:
        mf_content = build_qwen3_modelfile(DEFAULT_GGUF_PATH, fast_nothink=fast_flag, num_ctx=RECOMMENDED_NUM_CTX)
        chk = verify_qwen3_modelfile_chatml(mf_content, fast_nothink=fast_flag)
        if not chk["valid"]:
            raise RuntimeError(f"Modelfile ChatML check failed for {name}: {chk}")
        with tempfile.NamedTemporaryFile("w", suffix=f"_{name}.Modelfile", encoding="utf-8", delete=False) as tf:
            tf.write(mf_content)
            tmp_path = tf.name
        try:
            subprocess.run([ollama_exe, "create", name, "-f", tmp_path], env=env, check=True)
            print(f"Created verified Ollama model: {name} (num_ctx={RECOMMENDED_NUM_CTX})")
        finally:
            if os.path.exists(tmp_path):
                os.remove(tmp_path)

    _bench_online("qwen3-8b-fast", "Output a JSON action calling tool `get_order_details` with order_id `#W5442520`.", 200)
    _bench_online("qwen3-8b", "Output a JSON action calling tool `get_order_details` with order_id `#W5442520`.", 512)


if __name__ == "__main__":
    main()
