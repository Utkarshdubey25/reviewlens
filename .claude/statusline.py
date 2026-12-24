#!/usr/bin/env python3
"""Status line for ReviewLens: model, context usage, git branch.

Claude Code pipes a JSON blob to this script on stdin and prints whatever it
writes to stdout. Invoked from .claude/settings.json.

Reads the git branch straight out of .git/HEAD rather than shelling out to git,
because this runs on every render and must stay fast.

Test it without Claude Code:
    echo '{"model":{"display_name":"Sonnet"},"context_window":{"used_percentage":34}}' \
        | python .claude/statusline.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

RESET = "\033[0m"
DIM = "\033[2m"
BOLD = "\033[1m"
BLUE = "\033[38;5;69m"
GREEN = "\033[38;5;78m"
YELLOW = "\033[38;5;214m"
RED = "\033[38;5;203m"


def dig(data, *path, default=None):
    """Walk nested dicts, returning `default` the moment anything is missing."""
    current = data
    for key in path:
        if not isinstance(current, dict):
            return default
        current = current.get(key)
        if current is None:
            return default
    return current


def git_branch() -> str:
    """Parse .git/HEAD directly — no subprocess, no latency."""
    for parent in [Path.cwd(), *Path.cwd().parents]:
        head = parent / ".git" / "HEAD"
        if head.is_file():
            try:
                text = head.read_text(encoding="utf-8").strip()
            except OSError:
                return ""
            if text.startswith("ref: refs/heads/"):
                return text.removeprefix("ref: refs/heads/")
            return text[:7]                      # detached HEAD -> short sha
        if (parent / ".git").exists():           # worktree or submodule
            break
    return ""


def context_colour(pct: float) -> str:
    """Green under 40%, amber to 60%, red past that (context rot is real)."""
    if pct < 40:
        return GREEN
    if pct < 60:
        return YELLOW
    return RED


def main() -> None:
    try:
        raw = sys.stdin.read()
        data = json.loads(raw) if raw.strip() else {}
    except json.JSONDecodeError:
        data = {}

    parts = [f"{BOLD}{BLUE}ReviewLens{RESET}"]

    model = (dig(data, "model", "display_name")
             or dig(data, "model", "id")
             or "unknown")
    parts.append(f"{DIM}{model}{RESET}")

    pct = dig(data, "context_window", "used_percentage")
    if isinstance(pct, (int, float)):
        parts.append(f"{context_colour(pct)}ctx {pct:.0f}%{RESET}")

    branch = git_branch()
    if branch:
        parts.append(f"{DIM}{branch}{RESET}")

    cost = dig(data, "cost", "total_cost_usd")
    if isinstance(cost, (int, float)) and cost > 0:
        parts.append(f"{DIM}${cost:.3f}{RESET}")

    print(f"  {DIM}·{RESET}  ".join(parts))


if __name__ == "__main__":
    main()
