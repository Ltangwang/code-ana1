#!/usr/bin/env python
"""Smoke test for the cloud provider configured in config/settings.yaml.

Sends one minimal chat completion and prints model id, HTTP status, the reply,
token usage and latency as a single JSON line. The API key is never printed.

Usage (from the repo root):
    python scripts/cloud_ping.py
    python scripts/cloud_ping.py --max-tokens 32 --prompt "Reply with the single digit 7."
    python scripts/cloud_ping.py --base-url https://dashscope.aliyuncs.com/compatible-mode/v1

--base-url / --model override what the config says and may be repeated, so one
key can be tried against several endpoints in a single run. Exit code is 0 only
if every request succeeded.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_BASE_URL = "https://dashscope.aliyuncs.com/compatible-mode/v1"
DEFAULT_PROMPT = "Reply with exactly the single digit 7 and nothing else."


def load_cloud_provider() -> Dict[str, str]:
    """The default cloud provider from settings.yaml with ${VAR} api_key expanded."""
    import yaml
    from dotenv import load_dotenv

    load_dotenv(ROOT / ".env")
    cfg = yaml.safe_load(open(ROOT / "config" / "settings.yaml", encoding="utf-8"))
    cloud = cfg.get("cloud", {}) or {}
    name = cloud.get("default_provider", "dashscope")
    prov = dict(cloud.get(name, {}) or {})
    key = prov.get("api_key", "") or ""
    if key.startswith("${") and key.endswith("}"):
        key = os.getenv(key[2:-1], "") or ""
    return {
        "provider": str(name),
        "model": str(prov.get("model", "")),
        "base_url": str(prov.get("base_url", "") or DEFAULT_BASE_URL).rstrip("/"),
        "api_key": key,
    }


def scrub(text: str, key: str) -> str:
    return text.replace(key, "sk-****") if key else text


def ping(base_url: str, api_key: str, model: str, prompt: str, max_tokens: int) -> Dict[str, object]:
    from openai import OpenAI

    client = OpenAI(api_key=api_key, base_url=base_url, timeout=float(os.getenv("CLOUD_PING_TIMEOUT", "60")), max_retries=0)
    t0 = time.time()
    try:
        resp = client.chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": prompt}],
            max_tokens=max_tokens,
            temperature=0.0,
        )
    except Exception as exc:  # report, do not raise: the point is to see why it failed
        body = getattr(exc, "body", None) or getattr(exc, "message", None)
        detail = body if isinstance(body, dict) else {"message": scrub(str(exc), api_key)}
        return {
            "ok": False,
            "base_url": base_url,
            "model": model,
            "status": getattr(exc, "status_code", None),
            "error": detail,
            "latency_s": round(time.time() - t0, 2),
        }
    usage = resp.usage.model_dump() if resp.usage is not None else {}
    return {
        "ok": True,
        "base_url": base_url,
        "model": model,
        "model_returned": resp.model,
        "reply": (resp.choices[0].message.content or "").strip()[:200] if resp.choices else None,
        "finish_reason": resp.choices[0].finish_reason if resp.choices else None,
        "usage": usage,
        "latency_s": round(time.time() - t0, 2),
    }


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--base-url", action="append", default=None, help="override; may be repeated")
    ap.add_argument("--model", default=None, help="override the model id")
    ap.add_argument("--prompt", default=DEFAULT_PROMPT)
    ap.add_argument("--max-tokens", type=int, default=16)
    args = ap.parse_args(argv)

    conf = load_cloud_provider()
    print(json.dumps({k: (v if k != "api_key" else {"prefix": v[:5], "length": len(v)}) for k, v in conf.items()}, ensure_ascii=False), flush=True)
    if not conf["api_key"]:
        print(json.dumps({"ok": False, "error": "no API key resolved from config/.env"}), flush=True)
        return 2

    model = args.model or conf["model"]
    urls = [u.rstrip("/") for u in (args.base_url or [conf["base_url"]])]
    results = [ping(u, conf["api_key"], model, args.prompt, args.max_tokens) for u in urls]
    for r in results:
        print(json.dumps(r, ensure_ascii=False, default=str), flush=True)
    return 0 if all(r["ok"] for r in results) else 1


if __name__ == "__main__":
    sys.exit(main())
