#!/usr/bin/env python3
"""vision-relay — read a screenshot/image, return what it says.

An MCP stdio server exposing one tool, describe_image, which sends the
image to an NVIDIA vision model (native Build/Inference API) and returns
the model's description as text.

Why this exists: the agent running in this environment can't see pixels.
Panels, terminal screenshots, and logs pasted into a transcript are
fine to handle by text - so this tool turns images into that text.

This server runs on ssh-us, where the NVIDIA token (NGI_enable) lives.
It is never baked into the repo. The key is read on every call: the
environment first, then the NGI_enable assignment in ~/.bashrc, parsed
the way it's written there (never printed, never returned to callers).
"""

from __future__ import annotations

import base64
import binascii
import io
import json
import os
import urllib.request
import urllib.error
from pathlib import Path

DEFAULT_PROMPT = "Describe everything you see in this image in as much detail as you can."

NVIDIA_URL = os.environ.get("NVIDIA_URL", "https://integrate.api.nvidia.com/v1/chat/completions")
NVIDIA_MODEL = os.environ.get("NVIDIA_MODEL", "nvidia/nemotron-3.5-super-vl-120b-a12b")
# The model list endpoint found the native equivalent of the model the
# project used before (nvidia/nemotron-3.5-super-vl:free on OpenRouter).
# Overridable so a cheaper or different VL model can be swapped in
# without a code change.


def _load_key() -> str | None:
    # the env var is what an interactive shell sources; the file fallback
    # is for the MCP launch which runs with a bare environment. Neither
    # is ever printed or returned to the caller.
    env_key = os.environ.get("NGI_enable")
    if env_key and env_key.strip():
        return env_key.strip()
    try:
        for line in Path.home().joinpath(".bashrc").read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line.startswith("NGI_enable="):
                val = line.split("=", 1)[1].strip().strip("'\"")
                if val:
                    return val
    except Exception:
        pass
    return None


def _load_image_from_base64(b64: str) -> tuple[bytes, str]:
    # Accept raw base64 or a data: URI. The content arrives with the call
    # because this server runs on ssh-us while the screenshots live on
    # the local machine; decoding here keeps a plain path out of the way.
    s = b64.strip()
    if s.startswith("data:"):
        # data:image/png;base64,<payload>
        try:
            _, payload = s.split(",", 1)
            s = payload
        except ValueError:
            raise ValueError("unreadable data URI")
    try:
        data = base64.b64decode(s, validate=True)
    except binascii.Error as e:
        raise ValueError(f"bad base64: {e}")
    return data, "png"


def _load_image_from_path(image_path: str) -> tuple[bytes, str]:
    path = Path(os.path.expanduser(image_path))
    if not path.is_file():
        raise FileNotFoundError(f"image not found: {path}")
    return path.read_bytes(), "png"


def _image_as_png_b64(data: bytes, fmt: str) -> str:
    # Re-encode through PIL so anything the model dislikes (palette,
    # alpha, odd sizes) is normalized to PNG RGB — same behavior the
    # OpenRouter backend had, kept for consistency.
    from PIL import Image
    with Image.open(io.BytesIO(data)) as im:
        if im.mode != "RGB":
            im = im.convert("RGB")
        if max(im.size) > 1024:
            im.thumbnail((1024, 1024))
        buf = io.BytesIO()
        im.save(buf, format="PNG")
        return base64.b64encode(buf.getvalue()).decode("ascii")


def describe_image_impl(image_path: str, image_base64: str, prompt: str) -> str:
    # Resolve the image: path wins (file already on this server); otherwise
    # decode the base64 payload that rode in with the call.
    try:
        if image_path and image_path.strip():
            raw, _ = _load_image_from_path(image_path)
            source = f"path: {image_path}"
        elif image_base64 and image_base64.strip():
            raw, _ = _load_image_from_base64(image_base64)
            source = "base64: inline content"
        else:
            return "(no image given: pass image_path (ssh-us path) or image_base64 (content))"
    except FileNotFoundError as e:
        return f"({e})"
    except Exception as e:
        return f"(image unreadable: {type(e).__name__}: {e})"

    try:
        from PIL import Image
        with Image.open(io.BytesIO(raw)) as im:
            dims = im.size
    except Exception as e:
        return f"(image unreadable: {type(e).__name__}: {e})"

    prompt = prompt.strip() or DEFAULT_PROMPT

    key = _load_key()
    if not key:
        return ("(nvidia: no key - set NGI_enable in the environment, or add the "
               "NGI_enable assignment to ~/.bashrc on ssh-us)")

    try:
        b64 = _image_as_png_b64(raw, "png")
    except Exception as e:
        return f"(image unreadable: {type(e).__name__}: {e})"

    payload = {
        "model": NVIDIA_MODEL,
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
        NVIDIA_URL,
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Authorization": f"Bearer {key}",
            "Content-Type": "application/json",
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
        return f"(nvidia: HTTP {e.code}: {body})"
    except Exception as e:
        return f"(nvidia: {type(e).__name__}: {e})"

    text = ((data.get("choices") or [{}])[0].get("message") or {}).get("content", "")
    if not text and data.get("error"):
        return f"(nvidia: {data['error']})"
    if not text:
        return "(nvidia: model returned no text)"

    return f"# vision-relay — {source} ({dims[0]}x{dims[1]})\n\n{text.strip()}"


def main() -> None:
    from mcp.server.fastmcp import FastMCP

    mcp_server = FastMCP("vision-relay")

    @mcp_server.tool()
    def describe_image(image_path: str = "", image_base64: str = "", prompt: str = DEFAULT_PROMPT) -> str:
        """Read an image (screenshot, photo, diagram) and return its content as text.

        Sends the image to the NVIDIA vision model (native Build/Inference
        API, default nvidia/nemotron-3.5-super-vl-120b-a12b) and returns
        the model's description.

        Args:
            image_path: path on ssh-us to an image file (for images already
                on ssh-us).
            image_base64: the image as base64 content (or a data: URI).
                Use this for screenshots on this machine — the file never
                leaves this machine except inside this call.
            prompt: optional question to ask about the image.
        """
        return describe_image_impl(image_path, image_base64, prompt)

    mcp_server.run(transport="stdio")


if __name__ == "__main__":
    main()
