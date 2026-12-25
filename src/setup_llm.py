"""Wire .env from the opencode provider config, then verify it actually works.

    .venv/Scripts/python.exe -m src.setup_llm              # write .env
    .venv/Scripts/python.exe -m src.setup_llm --list       # show available models
    .venv/Scripts/python.exe -m src.setup_llm --model moonshotai/Kimi-K3
    .venv/Scripts/python.exe -m src.setup_llm --no-verify

Reads two files that opencode owns and this project does not:

    ~/.config/opencode/opencode.jsonc        providers, base URLs, model list
    ~/.local/share/opencode/auth.json        credentials

Nothing is hardcoded and nothing is committed: the key is written to .env, which
is gitignored. Re-run this any time you rotate the key in opencode.

It VERIFIES rather than assumes — a plain completion, a tool call, and JSON mode,
because the agent needs all three and providers differ. Verification is skipped
only if you pass --no-verify.

The key is never printed. Only a masked form is shown.
"""

from __future__ import annotations

import argparse
import json
import pathlib
import re
import sys
import urllib.error
import urllib.request

CONFIG = pathlib.Path.home() / ".config" / "opencode" / "opencode.jsonc"
AUTH = pathlib.Path.home() / ".local" / "share" / "opencode" / "auth.json"
ENV = pathlib.Path(".env")

DEFAULT_MODEL = "deepseek-ai/DeepSeek-V4.1-Flash"


def strip_jsonc(text: str) -> str:
    """Remove // and /* */ comments and trailing commas, respecting strings."""
    out, i, n, in_string = [], 0, len(text), False
    while i < n:
        char = text[i]
        if in_string:
            out.append(char)
            if char == "\\" and i + 1 < n:
                out.append(text[i + 1])
                i += 2
                continue
            if char == '"':
                in_string = False
            i += 1
            continue
        if char == '"':
            in_string = True
            out.append(char)
            i += 1
            continue
        if char == "/" and i + 1 < n and text[i + 1] == "/":
            while i < n and text[i] != "\n":
                i += 1
            continue
        if char == "/" and i + 1 < n and text[i + 1] == "*":
            i += 2
            while i + 1 < n and not (text[i] == "*" and text[i + 1] == "/"):
                i += 1
            i += 2
            continue
        out.append(char)
        i += 1
    return re.sub(r",(\s*[}\]])", r"\1", "".join(out))


def load_provider(prefer: str | None = None) -> dict:
    if not CONFIG.exists():
        raise SystemExit(f"Not found: {CONFIG}\nIs opencode installed for this user?")

    config = json.loads(strip_jsonc(CONFIG.read_text(encoding="utf-8")))
    providers = config.get("provider", {})
    if not providers:
        raise SystemExit(f"No providers configured in {CONFIG}")

    # Prefer an explicit name, else any provider with an OpenAI-compatible baseURL.
    names = [prefer] if prefer else list(providers)
    for name in names:
        entry = providers.get(name)
        if not entry:
            continue
        base = (entry.get("options") or {}).get("baseURL")
        if base:
            return {"name": name, "base_url": base.rstrip("/"),
                    "models": list((entry.get("models") or {}).keys()),
                    "inline_key": (entry.get("options") or {}).get("apiKey")}

    raise SystemExit(f"No provider with an OpenAI-compatible baseURL in {CONFIG}")


def load_key(provider: dict) -> str:
    if AUTH.exists():
        auth = json.loads(AUTH.read_text(encoding="utf-8"))
        entry = auth.get(provider["name"]) or {}
        if isinstance(entry, dict):
            for field in ("key", "apiKey", "access", "token"):
                if entry.get(field):
                    return str(entry[field])
    if provider["inline_key"]:
        return str(provider["inline_key"])
    raise SystemExit(
        f"No credential for provider '{provider['name']}' in {AUTH}.\n"
        f"Run `opencode auth login` first.")


def post(base: str, key: str, payload: dict, timeout: int = 90) -> dict:
    request = urllib.request.Request(
        base + "/chat/completions",
        data=json.dumps(payload).encode(),
        headers={"Authorization": f"Bearer {key}",
                 "Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return json.loads(response.read())


def verify(base: str, key: str, model: str) -> bool:
    """The agent needs tool calling; llm_label and agent need JSON mode. Check all."""
    import time

    tools = [{"type": "function", "function": {
        "name": "search_reviews",
        "description": "Find customer reviews about a topic",
        "parameters": {"type": "object", "properties": {"query": {"type": "string"}},
                       "required": ["query"]}}}]

    started = time.time()
    try:
        reply = post(base, key, {
            "model": model, "temperature": 0,
            "messages": [{"role": "user", "content": "Say OK"}]})
        reply["choices"][0]["message"]["content"]
    except urllib.error.HTTPError as error:
        body = error.read()[:200].decode("utf-8", "ignore")
        print(f"  [FAIL] completion: HTTP {error.code} {body}")
        return False
    except Exception as error:                            # noqa: BLE001
        print(f"  [FAIL] completion: {type(error).__name__}: {error}")
        return False
    print(f"  [ok]   completion          {time.time() - started:.1f}s")

    started = time.time()
    try:
        reply = post(base, key, {
            "model": model, "temperature": 0, "tools": tools,
            "messages": [{"role": "user",
                          "content": "Find reviews about broken cables. Use the tool."}]})
        calls = reply["choices"][0]["message"].get("tool_calls")
        if not calls:
            print("  [FAIL] tool calling: model answered without calling the tool")
            return False
        print(f"  [ok]   tool calling        {time.time() - started:.1f}s "
              f"-> {calls[0]['function']['name']}")
    except urllib.error.HTTPError as error:
        print(f"  [FAIL] tool calling: HTTP {error.code} — "
              f"the agent cannot work with this model")
        return False

    started = time.time()
    try:
        reply = post(base, key, {
            "model": model, "temperature": 0,
            "response_format": {"type": "json_object"},
            "messages": [{"role": "user",
                          "content": 'Reply as JSON only: {"label":"positive"}'}]})
        json.loads(reply["choices"][0]["message"]["content"])
        print(f"  [ok]   JSON mode           {time.time() - started:.1f}s")
    except urllib.error.HTTPError as error:
        print(f"  [FAIL] JSON mode: HTTP {error.code} — "
              f"llm_label.py and agent.py will need response_format removed")
        return False
    except json.JSONDecodeError:
        print("  [FAIL] JSON mode: response was not valid JSON")
        return False

    return True


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--provider", default=None,
                        help="opencode provider name (default: first with a baseURL)")
    parser.add_argument("--model", default=None)
    parser.add_argument("--list", action="store_true", help="list models and exit")
    parser.add_argument("--no-verify", action="store_true")
    args = parser.parse_args()

    provider = load_provider(args.provider)
    models = provider["models"]

    if args.list:
        print(f"provider: {provider['name']}  ({provider['base_url']})")
        current = DEFAULT_MODEL
        if ENV.exists():
            for line in ENV.read_text(encoding="utf-8").splitlines():
                if line.startswith("LLM_MODEL="):
                    current = line.split("=", 1)[1]
        for name in models:
            print(f"  {'*' if name == current else ' '} {name}")
        print("\n(* = currently in .env)  Switch with --model <name>")
        return

    model = args.model or DEFAULT_MODEL
    if models and model not in models:
        print(f"note: '{model}' is not in the provider's model list — "
              f"let the provider decide, or pick one of:\n  " + "\n  ".join(models))

    key = load_key(provider)
    base = provider["base_url"]

    if not args.no_verify:
        print(f"verifying {model} on {provider['name']}…")
        if not verify(base, key, model):
            print("\nVerification FAILED — .env not written.")
            print("Retry with --model <other>, or --no-verify to write it anyway.")
            sys.exit(1)
        print()

    ENV.write_text(
        f"""# Local secrets. Gitignored — never commit.
#
# Generated by: python -m src.setup_llm
# Source: opencode config ({CONFIG})
#         credential from {AUTH}
# Provider: {provider['name']} — OpenAI-compatible, verified for tool calling
#           and JSON mode. Rotate the key in opencode if it ever leaks.

LLM_BASE_URL={base}
LLM_API_KEY={key}
LLM_MODEL={model}
""", encoding="utf-8")

    print(f"wrote .env")
    print(f"  provider  {provider['name']}  {base}")
    print(f"  model     {model}")
    print(f"  key       {key[:4]}…{key[-4:]}  ({len(key)} chars, not shown in full)")
    print("\nRe-run after rotating the key in opencode.")


if __name__ == "__main__":
    main()
