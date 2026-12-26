#!/usr/bin/env python3
"""vision-relay — read a screenshot/image, return what it says.

An MCP stdio server exposing one tool, describe_image, which sends the
image to an OpenRouter vision model (default nvidia/nemotron-3.5-super-vl:free)
and returns the model's description as text.

Why this exists: the agent running in this environment can't see pixels.
Panels, terminal screenshots, and logs pasted into a transcript are
fine to handle by text - so this tool turns images into that text.

The provider and key are the ones this environment already uses: the
OpenRouter endpoint and the openrouter_api_key from this process's
environment, falling back to the key file the opencode config already
references. The key is never baked into the repo.
"""

from __future__ import annotations

import base64
import io
import json
import os
import urllib.request
import urllib.error
from pathlib import Path

DEFAULT_PROMPT = "Describe everything you see in this image in as much detail as you can."

OPENROUTER_URL = os.environ.get("OPENROUTER_URL", "https://openrouter.ai/api/v1/chat/completions")
OPENROUTER_MODEL = os.environ.get("OPENROUTER_MODEL", "nvidia/nemotron-3.5-super-vl:free")
# The key file is the one the opencode config points at; same secret, same
# place it lives today. It is read on every call, never cached in the repo.
OPENROUTER_KEY_FILE = Path(os.path.expanduser(
    os.environ.get("OPENROUTER_KEY_FILE", "~/.config/opencode/openrouter-api-key.txt")))


def _load_openrouter_key() -> str | None:
    # the env var is what this session runs on; the file is the same key
    # for any other MCP client that doesn't inherit the env.
    env_key = os.environ.get("openrouter_api_key") or os.environ.get("OPENROUTER_API_KEY")
    if env_key and env_key.strip():
        return env_key.strip()
    if OPENROUTER_KEY_FILE.exists():
        key = OPENROUTER_KEY_FILE.read_text(encoding="utf-8").strip()
        if key:
            return key
    return None


def _image_as_png_b64(image_path: str) -> str:
    from PIL import Image
    with Image.open(image_path) as im:
        if im.mode != "RGB":
            im = im.convert("RGB")
        if max(im.size) > 1024:
            im.thumbnail((1024, 1024))
        buf = io.BytesIO()
        im.save(buf, format="PNG")
        return base64.b64encode(buf.getvalue()).decode("ascii")


def describe_image_impl(image_path: str, prompt: str) -> str:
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

    key = _load_openrouter_key()
    if not key:
        return (f"(openrouter: no key - set openrouter_api_key in the environment, or put the "
               f"key at {OPENROUTER_KEY_FILE})")

    try:
        b64 = _image_as_png_b64(str(path))
    except Exception as e:
        return f"(image unreadable: {type(e).__name__}: {e})"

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
            "X-Title": "vision-relay",
        },
    )
    try:
        with urllib.request.urlopen(req, timeout=180) as r:
            data = json.loads(r.read())
    except urllib.error.HTTPError as e:
        try:
            body = e.read().decode("utf-8", errors="replace")[:500]
        except Exception:
            body = ""
        return f"(openrouter: HTTP {e.code}: {body})"
    except Exception as e:
        return f"(openrouter: {type(e).__name__}: {e})"

    text = ((data.get("choices") or [{}])[0].get("message") or {}).get("content", "")
    if not text and data.get("error"):
        return f"(openrouter: {data['error']})"
    if not text:
        return "(openrouter: model returned no text)"

    return f"# vision-relay — {path.name} ({dims[0]}x{dims[1]})\n\n{text.strip()}"


def main() -> None:
    from mcp.server.fastmcp import FastMCP

    mcp_server = FastMCP("vision-relay")

    @mcp_server.tool()
    def describe_image(image_path: str, prompt: str = DEFAULT_PROMPT) -> str:
        """Read an image (screenshot, photo, diagram) and return its content as text.

        Sends the image to the OpenRouter vision model this environment uses
        (default nvidia/nemotron-3.5-super-vl:free) and returns the model's
        description.

        Args:
            image_path: absolute path (or ~) to an image file.
            prompt: optional question to ask about the image.
        """
        return describe_image_impl(image_path, prompt)

    mcp_server.run(transport="stdio")


if __name__ == "__main__":
    main()
