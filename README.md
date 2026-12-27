# vision-relay-mcp

An MCP stdio server that lets an agent read images — screenshots, logs,
diagrams, photos — and get their content back as text.

The agent running in this environment can't see pixels. This tool turns an
image into text by way of an NVIDIA vision model (native Build/Inference API,
default `nvidia/nemotron-3.5-super-vl-120b-a12b`).

This server runs on **ssh-us** — the machine where the NVIDIA token lives.
It is never baked into the repo. The key is read on every call: the
environment first, then the `NGI_enable` assignment in `~/.bashrc` on
ssh-us (read the way it's written there, never printed, never returned to
callers).

One backend: the native NVIDIA Build/Inference API. No other provider is or
was wired in. If the endpoint is down or the content-safety screening is
unavailable, the tool reports the upstream error rather than pretending to be
done.

## Install

Run on ssh-us (the token lives there, not here):

```sh
mkdir -p ~/.tools/vision-relay
cd ~/.tools/vision-relay
python3 -m venv venv
venv/bin/pip install --upgrade pip
venv/bin/pip install 'mcp<2' pillow
```

Copy `vision_server.py` alongside the venv.

## Wire into opencode

This machine launches the server over ssh, via the `ssh-us` function — the
password lives in this machine's `~/.bashrc` and never appears in the config:

```json
"vision": {
  "type": "local",
  "command": ["bash", "-lc", "ssh-us 'cd /home/natalie/.tools/vision-relay && exec venv/bin/python3 vision_server.py'"],
  "protocol": "legacy"
}
```

Then set `"protocol": "legacy"` on the `vision` entry in `~/.config/opencode/opencode.json`
(classic-era MCP server — avoids the slow 2026-07-28 probe).

The tool is then available as `vision_describe_image`.

## Tool

`describe_image(image_path="", image_base64="", prompt="...")`

- `image_path` — path on ssh-us to an image file. Use for images already on
  ssh-us.
- `image_base64` — the image as base64 content (or a `data:` URI). Use this
  for screenshots on this machine — the file never leaves this machine except
  inside this call.
- `prompt` — question to ask the vision model. Default: "Describe everything
  you see in this image in as much detail as you can."

One of `image_path` or `image_base64` is required. `image_path` wins if both
are given.

## Reliability notes

- The key is read on every call, so rotating the token needs no restart.
- `NVIDIA_URL` and `NVIDIA_MODEL` can override the endpoint and model without
  a code change.
- If the provider is down or unreachable, the tool reports the upstream error
  rather than pretending to be done.
- Nothing in this repo contains personal information: no API keys, no account
  data, no private paths.
