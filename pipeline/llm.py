"""Thin OpenAI-compatible client for the shared gateway.

Uses only the stdlib (urllib) so it runs under any python on this box without a
dependency install. Provides: chat, vision chat (images in), and image gen.
"""
from __future__ import annotations

import base64
import json
import mimetypes
import shutil
import subprocess
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

from config import GATEWAY_API_KEY, GATEWAY_BASE_URL

_FFMPEG = shutil.which("ffmpeg")


def _post(path: str, payload: dict, timeout: float = 600.0, retries: int = 3) -> dict:
    url = f"{GATEWAY_BASE_URL}/{path.lstrip('/')}"
    data = json.dumps(payload).encode()
    last = None
    for attempt in range(retries):
        req = urllib.request.Request(
            url,
            data=data,
            headers={
                "Authorization": f"Bearer {GATEWAY_API_KEY}",
                "Content-Type": "application/json",
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return json.loads(resp.read().decode())
        except urllib.error.HTTPError as e:
            body = e.read().decode(errors="ignore")
            last = RuntimeError(f"HTTP {e.code}: {body[:500]}")
        except Exception as e:  # noqa: BLE001
            last = e
        time.sleep(2 * (attempt + 1))
    raise last  # type: ignore[misc]


def _data_url(image_path: str | Path, max_px: int | None = None) -> str:
    """Encode an image as a data URL. If max_px is set and ffmpeg is available,
    downscale to a JPEG first (big PNG renders otherwise make vision calls crawl)."""
    p = Path(image_path)
    if max_px and _FFMPEG:
        try:
            tmp = Path(tempfile.mkstemp(suffix=".jpg")[1])
            subprocess.run(
                [_FFMPEG, "-y", "-loglevel", "error", "-i", str(p),
                 "-vf", f"scale='min({max_px},iw)':-1", "-q:v", "4", str(tmp)],
                check=True, capture_output=True,
            )
            b64 = base64.b64encode(tmp.read_bytes()).decode()
            tmp.unlink(missing_ok=True)
            return f"data:image/jpeg;base64,{b64}"
        except Exception:  # noqa: BLE001  fall back to raw
            pass
    mime = mimetypes.guess_type(p.name)[0] or "image/png"
    b64 = base64.b64encode(p.read_bytes()).decode()
    return f"data:{mime};base64,{b64}"


def chat(
    messages: list[dict],
    model: str,
    temperature: float = 0.7,
    max_tokens: int | None = None,
    timeout: float = 600.0,
) -> str:
    payload: dict[str, Any] = {"model": model, "messages": messages, "temperature": temperature}
    if max_tokens:
        payload["max_tokens"] = max_tokens
    out = _post("chat/completions", payload, timeout=timeout)
    return out["choices"][0]["message"]["content"]


def chat_vision(
    prompt: str,
    image_paths: list[str | Path],
    model: str,
    system: str | None = None,
    temperature: float = 0.3,
    timeout: float = 300.0,
    max_px: int | None = 512,
) -> str:
    content: list[dict] = [{"type": "text", "text": prompt}]
    for ip in image_paths:
        content.append({"type": "image_url", "image_url": {"url": _data_url(ip, max_px=max_px)}})
    messages: list[dict] = []
    if system:
        messages.append({"role": "system", "content": system})
    messages.append({"role": "user", "content": content})
    return chat(messages, model=model, temperature=temperature, timeout=timeout)


def gen_image(
    prompt: str,
    out_path: str | Path,
    model: str,
    size: str = "1024x1024",
    timeout: float = 300.0,
) -> Path:
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {"model": model, "prompt": prompt, "size": size, "n": 1}
    out = _post("images/generations", payload, timeout=timeout)
    item = out["data"][0]
    if item.get("b64_json"):
        out_path.write_bytes(base64.b64decode(item["b64_json"]))
    elif item.get("url"):
        with urllib.request.urlopen(item["url"], timeout=timeout) as resp:
            out_path.write_bytes(resp.read())
    else:
        raise RuntimeError(f"image response had neither b64_json nor url: {list(item)}")
    return out_path


def extract_json(text: str) -> Any:
    """Pull the first JSON object/array out of an LLM reply (handles ```json fences)."""
    t = text.strip()
    if "```" in t:
        # take the content of the first fenced block
        parts = t.split("```")
        for i in range(1, len(parts), 2):
            block = parts[i]
            if block.lstrip().startswith("json"):
                block = block.lstrip()[4:]
            block = block.strip()
            if block and block[0] in "{[":
                try:
                    return json.loads(block)
                except json.JSONDecodeError:
                    continue
    # fall back: first {...} or [...] span
    for opener, closer in (("{", "}"), ("[", "]")):
        a = t.find(opener)
        b = t.rfind(closer)
        if a != -1 and b > a:
            try:
                return json.loads(t[a : b + 1])
            except json.JSONDecodeError:
                pass
    raise ValueError(f"no JSON found in reply: {text[:300]}")


def extract_code(text: str, lang: str = "python") -> str:
    """Pull the first fenced code block (```python ... ```) out of an LLM reply."""
    if "```" in text:
        parts = text.split("```")
        for i in range(1, len(parts), 2):
            block = parts[i]
            stripped = block.lstrip()
            if stripped.startswith(lang):
                return stripped[len(lang):].lstrip("\n")
            # also accept an unlabelled fence
            return block.lstrip("\n")
    return text
