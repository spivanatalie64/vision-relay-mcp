#!/usr/bin/env python3
"""vision-relay — read a screenshot/image, return what it says.

An MCP stdio server exposing one tool, describe_image, with three
pluggable backends:
  - ocr        local easyocr (text backing, file-based, no network)
  - local      Ollama vision model on 127.0.0.1:11434 (default: qwen2.5vl:7b)
  - openrouter nvidia/nemotron-3.5-super-vl:free via OpenRouter (remote)

Why this exists: the agent running in this environment can't see images.
Panels, terminal screenshots, and logs pasted into a transcript are
fine to handle by text - so this tool turns images into that text.

Personal paths are never baked in. The OpenRouter key is read from the
user's existing config file at call time; the OCR model directory is
$HOME/.data/vision_model. Nothing in this repo is a secret.
"""

from __future__ import annotations

import base64
import contextlib
import io
import json
import os
import sys
import urllib.request
import urllib.error
from pathlib import Path

# Ollama is a local service owned by Natalie; don't move it around.
OLLAMA_URL = os.environ.get("OLLAMA_URL", "http://127.0.0.1:11434")
OLLAMA_VISION_MODEL = os.environ.get("OLLAMA_VISION_MODEL", "qwen2.5vl:7b")
# The OCR models live in this folder rather than inside the repo, so the
# repo stays lean and the model cache survives a cleanup of ~/.tools.
VISION_MODEL_DIR = Path(os.path.expanduser(
    os.environ.get("VISION_MODEL_DIR", "~/.data/vision_model")))
# The OpenRouter key is a secret. It is never baked into the repo; if the
# file exists we use it, otherwise the backend reports that it is off.
OPENROUTER_KEY_FILE = Path(os.path.expanduser(
    os.environ.get("OPENROUTER_KEY_FILE", "~/.config/opencode/openrouter-api-key.txt")))
OPENROUTER_URL = os.environ.get("OPENROUTER_URL", "https://openrouter.ai/api/v1/chat/completions")
OPENROUTER_MODEL = os.environ.get("OPENROUTER_MODEL", "nvidia/nemotron-3.5-super-vl:free")

DEFAULT_PROMPT = "Describe everything you see in this image in as much detail as you can."

# One easyocr reader per process, lazily loaded, so a single MCP server
# call does not redo the model load every time.
_OCR_READER = None


def _load_ocr_reader():
    global _OCR_READER
    if _OCR_READER is not None:
        return _OCR_READER
    import easyocr  # deferred: pulls in torch (~GBs) on first use
    # easyocr prints model-download progress to stdout, which would corrupt
    # the stdio protocol. It must never leak into stdout.
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(buf):
        _OCR_READER = easyocr.Reader(
            ["en"],
            gpu=False,
            model_storage_directory=str(VISION_MODEL_DIR),
        )
    return _OCR_READER


def _backend_ocr(image_path: str, prompt: str) -> str:
    try:
        from PIL import Image
        reader = _load_ocr_reader()
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(buf):
            results = reader.readtext(image_path, detail=0, paragraph=True)
        text = "\n".join(results).strip()
        if not text:
            return "No text detected in image."
        return text
    except Exception as e:
        return f"(ocr backend failed: {type(e).__name__}: {e})"


def _backend_local(image_path: str, prompt: str) -> str:
    buf = io.StringIO()
    # quick health check so the agent knows we tried and failed fast
    try:
        with urllib.request.urlopen(OLLAMA_URL + "/api/tags", timeout=10) as r:
            tags = json.loads(r.read())
        models = [t.get("name", "") for t in tags.get("models", [])]
        if OLLAMA_VISION_MODEL not in models:
            return (f"(local vision backend: ollama reachable but {OLLAMA_VISION_MODEL!r} "
                    f"is not installed. Try: ollama pull {OLLAMA_VISION_MODEL})")
    except Exception as e:
        return (f"(local vision backend: ollama unreachable at {OLLAMA_URL} - {type(e).__name__}: {e})")

    try:
        from PIL import Image
        with Image.open(image_path) as im:
            if im.mode != "RGB":
                im = im.convert("RGB")
            # screenshots are usually small; 640px is plenty for text, and
            # keeps the ollama prompt modest
            if max(im.size) > 1024:
                im.thumbnail((1024, 1024))
            buf_img = io.BytesIO()
            im.save(buf_img, format="PNG")
            b64 = base64.b64encode(buf_img.getvalue()).decode("ascii")

        payload = {
            "model": OLLAMA_VISION_MODEL,
            "messages": [{"role": "user", "content": prompt, "images": [b64]}],
            "stream": False,
        }
        req = urllib.request.Request(
            OLLAMA_URL + "/api/chat",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=300) as r:
            data = json.loads(r.read())
        text = (data.get("message") or {}).get("content", "").strip()
        return text or "(local vision backend: model returned no text)"
    except Exception as e:
        return f"(local vision backend failed: {type(e).__name__}: {e})"


def _backend_openrouter(image_path: str, prompt: str) -> str:
    if not OPENROUTER_KEY_FILE.exists():
        return (f"(openrouter backend: no key file at {OPENROUTER_KEY_FILE} - "
               f"put an OpenRouter API key there, then retry)")
    try:
        key = OPENROUTER_KEY_FILE.read_text(encoding="utf-8").strip()
        if not key:
            return f"(openrouter backend: key file {OPENROUTER_KEY_FILE} is empty)"
        from PIL import Image
        with Image.open(image_path) as im:
            if im.mode != "RGB":
                im = im.convert("RGB")
            if max(im.size) > 1024:
                im.thumbnail((1024, 1024))
            buf_img = io.BytesIO()
            im.save(buf_img, format="PNG")
            b64 = base64.b64encode(buf_img.getvalue()).decode("ascii")

        payload = {
            "model": OPENROUTER_MODEL,
            "messages": [{
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt},
                    {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}},
                ],
            }],
            "max_tokens": 1024,
        }
        req = urllib.request.Request(
            OPENROUTER_URL,
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Authorization": f"Bearer {key}",
                "Content-Type": "application/json",
                "HTTP-Referer": "https://acreetionos.org",
                "X-Title": "vision-relay",
            },
        )
        with urllib.request.urlopen(req, timeout=120) as r:
            data = json.loads(r.read())
        text = ((data.get("choices") or [{}])[0].get("message") or {}).get("content", "")
        # OpenRouter may include an error object instead
        if not text and data.get("error"):
            return f"(openrouter backend error: {data['error']})"
        return text.strip() or "(openrouter backend: model returned no text)"
    except urllib.error.HTTPError as e:
        try:
            body = e.read().decode("utf-8", errors="replace")[:500]
        except Exception:
            body = ""
        return f"(openrouter backend HTTP {e.code}: {body})"
    except Exception as e:
        return f"(openrouter backend failed: {type(e).__name__}: {e})"


BACKENDS = {"ocr": _backend_ocr, "local": _backend_local, "openrouter": _backend_openrouter}


def describe_image_impl(image_path: str, backend: str, prompt: str) -> str:
    path = Path(os.path.expanduser(image_path))
    if not path.is_file():
        return f"(image not found: {path})"

    from PIL import Image
    try:
        im = Image.open(path)
        dims = im.size
        im.close()
    except Exception as e:
        return f"(image unreadable: {type(e).__name__}: {e})"

    prompt = prompt.strip() or DEFAULT_PROMPT

    if backend == "auto":
        order = ["local", "ocr", "openrouter"]
    elif backend == "all":
        order = ["ocr", "local", "openrouter"]
    elif backend in BACKENDS:
        order = [backend]
    else:
        return f"(unknown backend {backend!r}; use one of: auto, all, ocr, local, openrouter)"

    sections = []
    winner = None
    for name in order:
        text = BACKENDS[name](str(path), prompt)
        sections.append(f"## {name}\n\n{text}")
        if backend == "auto" and not text.startswith("("):
            winner = name
            break

    header = f"# vision-relay — {path.name} ({dims[0]}x{dims[1]})\n"
    if winner:
        header += f"# answered by: {winner}\n"
    return header + "\n\n".join(sections)


def main() -> None:
    # Deferred so the mcp import failure is reported cleanly, not a stack trace.
    from mcp.server.fastmcp import FastMCP

    mcp_server = FastMCP("vision-relay")

    @mcp_server.tool()
    def describe_image(image_path: str, backend: str = "auto", prompt: str = DEFAULT_PROMPT) -> str:
        """Read an image (screenshot, photo, diagram) and return its content as text.

        Backends (auto tries local Ollama vision, OCR, then OpenRouter, and
        labels which one answered):
          ocr        - local easyocr text extraction (no network, no keys)
          local      - Ollama vision model on 127.0.0.1:11434 (default qwen2.5vl:7b)
          openrouter - OpenRouter vision model (default nvidia/nemotron-3.5-super-vl:free)
          all        - run every backend and report all of them

        Args:
            image_path: absolute path (or ~) to an image file.
            backend: auto | all | ocr | local | openrouter
            prompt: optional question to ask a vision model about the image.
                    OCR backends ignore this and report the text in the image.
        """
        return describe_image_impl(image_path, backend, prompt)

    mcp_server.run(transport="stdio")


if __name__ == "__main__":
    main()
