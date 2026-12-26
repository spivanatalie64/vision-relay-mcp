# vision-relay-mcp

An MCP stdio server that lets an agent read images — screenshots, logs,
diagrams, photos — and get their content back as text.

The agent running in this environment can't see pixels. This tool turns an
image into text by way of an OpenRouter vision model (default
`nvidia/nemotron-3.5-super-vl:free`).

One backend: the OpenRouter provider and key this environment already uses
(`openrouter_api_key` in the environment, or the key file the opencode config
references at `~/.config/opencode/openrouter-api-key.txt`). The key is never
baked into the repo.

## Install

```sh
mkdir -p ~/.tools/vision-relay
cd ~/.tools/vision-relay
uv venv --system-site-packages venv
uv pip install --python venv/bin/python3 'mcp<2' pillow
```

## Wire into opencode

```sh
opencode mcp add vision --global -- /absolute/path/to/venv/bin/python3 /absolute/path/to/vision_server.py
```

Then set `"protocol": "legacy"` on the `vision` entry in `~/.config/opencode/opencode.json`
(classic-era MCP server — avoids the slow 2026-07-28 probe).

The tool is then available as `vision_describe_image`.

## Tool

`describe_image(image_path, prompt="...")`

- `image_path` — absolute path (or `~`-prefixed) to an image.
- `prompt` — question to ask the vision model. Default: "Describe everything
  you see in this image in as much detail as you can."

## Reliability notes

- The OpenRouter key is read on every call (env first, then the key file), so
  rotating the key needs no restart.
- If the provider is down or unreachable, the tool reports the upstream error
  rather than pretending to be done.
- Nothing in this repo contains personal information: no API keys, no account
  data, no private paths.
