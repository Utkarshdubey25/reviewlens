#!/usr/bin/env python3
"""Sound notification on selected Claude Code hook events.

Invoked by .claude/settings.json. Reads the hook event JSON on stdin, plays a
short sound, exits 0 no matter what — a notification must never break a session.

Design notes:
  * Only low-frequency events are wired up (Stop, Notification, SubagentStop).
    Hooking PreToolUse/PostToolUse would beep on every single tool call.
  * No audio assets are bundled. On Windows we use the built-in system sounds,
    which start instantly and cost nothing to download.
  * Drop a WAV at .claude/hooks/sounds/<event>.wav to override a sound.
  * Playback is synchronous *within this process*, but the hook is registered
    with "async": true so Claude Code does not wait for it. If your build of
    the CLI ignores "async", the worst case is a ~1 second pause on Stop.
  * Enable/disable per event in notify-config.json.
"""

from __future__ import annotations

import argparse
import json
import platform
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
CONFIG = HERE / "notify-config.json"
SOUNDS = HERE / "sounds"

DEFAULT_CONFIG = {
    "Stop": "info",
    "Notification": "warn",
    "SubagentStop": "info",
}

# Windows system sounds, by name.
SYSTEM_SOUNDS = {
    "info": "MB_ICONASTERISK",
    "warn": "MB_ICONEXCLAMATION",
    "error": "MB_ICONHAND",
    "question": "MB_ICONQUESTION",
    "default": "MB_OK",
}


def load_config() -> dict:
    """Config maps event name -> sound name, or -> false/null to disable."""
    if CONFIG.exists():
        try:
            return json.loads(CONFIG.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as error:
            print(f"notify: bad config, using defaults: {error}", file=sys.stderr)
    return dict(DEFAULT_CONFIG)


def play_windows(sound_name: str) -> bool:
    try:
        import winsound
    except ImportError:
        return False

    wav = SOUNDS / f"{sound_name}.wav"
    try:
        if wav.exists():
            winsound.PlaySound(str(wav),
                               winsound.SND_FILENAME | winsound.SND_NODEFAULT)
        else:
            flag = getattr(winsound, SYSTEM_SOUNDS.get(sound_name, "MB_OK"))
            winsound.MessageBeep(flag)
        return True
    except (RuntimeError, OSError):
        return False


def play_posix(sound_name: str) -> bool:
    """No audio assets on macOS/Linux — a terminal bell is the portable option."""
    try:
        sys.stdout.write("\a")
        sys.stdout.flush()
        return True
    except OSError:
        return False


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--agent", default=None,
                        help="agent name, if invoked from a subagent hook")
    args = parser.parse_args()

    try:
        raw = sys.stdin.read().strip()
        event = json.loads(raw).get("hook_event_name", "") if raw else ""
    except json.JSONDecodeError:
        event = ""

    if not event and args.agent:
        event = "SubagentStop"

    config = load_config()
    sound = config.get(event)
    if not sound or sound is False:
        sys.exit(0)

    if platform.system() == "Windows":
        play_windows(str(sound))
    else:
        play_posix(str(sound))

    sys.exit(0)


if __name__ == "__main__":
    main()
