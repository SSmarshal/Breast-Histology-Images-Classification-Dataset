#!/usr/bin/env python3
"""Generate a migration inventory for porting old RL code to Python 3.10 + PyTorch/TorchRL.

Usage:
  python tools/porting_inventory.py --root path/to/source --format markdown
"""

from __future__ import annotations

import argparse
import pathlib
import re
from dataclasses import dataclass

TEXT_EXTS = {".py", ".m", ".txt", ".md", ".yaml", ".yml", ".json"}


@dataclass
class Item:
    path: pathlib.Path
    category: str
    reasons: list[str]


RULES = [
    (
        "python2_syntax",
        re.compile(r"\bxrange\(|\biteritems\(|print\s+[^\(]"),
        "疑似 Python2 语法，需升级为 Python3.10",
    ),
    (
        "framework_old",
        re.compile(r"tensorflow|tf\.|keras|theano|caffe", re.IGNORECASE),
        "依赖旧深度学习框架，需迁移到 PyTorch/TorchRL",
    ),
    (
        "custom_rl_loop",
        re.compile(r"for\s+.*in\s+range\(.*epoch|rollout|advantage|gae", re.IGNORECASE),
        "疑似自定义 RL 训练循环，可映射到 TorchRL 组件",
    ),
    (
        "physics_core",
        re.compile(r"dynamics|kinematics|quaternion|inertia|thrust", re.IGNORECASE),
        "疑似动力学/物理核心，优先保持数学逻辑不变",
    ),
    (
        "reward_done",
        re.compile(r"reward|terminate|done|success", re.IGNORECASE),
        "疑似奖励或终止条件，需重点做等价性测试",
    ),
]


def classify(text: str) -> tuple[str, list[str]]:
    hits = [desc for _, pattern, desc in RULES if pattern.search(text)]
    if not hits:
        return "可直接复用候选", ["未命中高风险规则"]

    must_modify = any("Python2" in h or "旧深度学习框架" in h or "自定义 RL" in h for h in hits)
    if must_modify:
        return "必须修改", hits

    if any("动力学" in h or "奖励" in h for h in hits):
        return "可复用但需验证", hits

    return "可直接复用候选", hits


def collect(root: pathlib.Path) -> list[Item]:
    items: list[Item] = []
    for p in root.rglob("*"):
        if not p.is_file() or p.suffix.lower() not in TEXT_EXTS:
            continue
        try:
            text = p.read_text(encoding="utf-8", errors="ignore")
        except Exception:
            continue
        category, reasons = classify(text)
        items.append(Item(path=p, category=category, reasons=reasons))
    return items


def to_markdown(items: list[Item], root: pathlib.Path) -> str:
    lines = [
        "# Porting Inventory",
        "",
        "| File | Category | Reasons |",
        "|---|---|---|",
    ]
    for it in sorted(items, key=lambda x: str(x.path)):
        rel = it.path.relative_to(root)
        reasons = "；".join(it.reasons)
        lines.append(f"| `{rel}` | {it.category} | {reasons} |")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=pathlib.Path, required=True, help="Source tree root")
    parser.add_argument("--format", choices=["markdown", "plain"], default="plain")
    args = parser.parse_args()

    if not args.root.exists() or not args.root.is_dir():
        raise SystemExit(f"Invalid --root: {args.root}")

    items = collect(args.root)
    if args.format == "markdown":
        print(to_markdown(items, args.root))
    else:
        for it in items:
            rel = it.path.relative_to(args.root)
            print(f"{rel}\t{it.category}\t{'；'.join(it.reasons)}")


if __name__ == "__main__":
    main()
