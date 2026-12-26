# vision-relay

An MCP stdio server that lets an agent read images — screenshots, logs,
diagrams, photos — and get their content back as text.

The agent running in this environment can't see pixels. This tool turns an
image into text by way of one or more of three backends:

| backend     | what it does                                                | how the model is provided                                                  |
|-------------|------------------------------------------------------------|----------------------------------------------------------------------------|
| `ocr`       | extracts the text in the image                              | local easyocr, models stored in `~/.data/vision_model/`                    |
| `local`     | describes the image                                         | Ollama serving a vision model (default `qwen2.5vl:7b`) on 127.0.0.1:11434  |
| `openrouter`| describes the image                                         | OpenRouter, default model `nvidia/nemotron-3.5-super-vl:free` (remote, needs a key) |

`backend="auto"` (the default) tries `local` → `ocr` → `openrouter` and says
in the output which one answered. `backend="all"` runs every backend and
reports each section separately.

## Install

```sh
mkdir -p ~/.tools/vision-relay
cd ~/.tools/vision-relay
uv venv --system-site-packages venv
uv pip install --python venv/bin/python3 'mcp<2' easyocr pillow
```

Optional, for the local vision backend: `ollama pull qwen2.5vl:7b`
(about 6 GB). Ollama models live in `~/.ollama/models` (the standard Ollama
layout) because the running `ollama.service` serves from there.

## Wire into opencode

Add a `vision` entry to the `mcp` section of `~/.config/opencode/opencode.json`
(see the config's schema; the tools are then available as `vision_describe_image`):

```jsonc
{
  "mcp": {
    "vision": {
      "type": "local",
      "command": ["/absolute/path/to/venv/bin/python3", "/absolute/path/to/vision_server.py"],
      "protocol": "legacy"
    }
  }
}
```

Do **not** paste the API key into that file or anywhere in the repo.

## OpenRouter backend

Reads the key from `~/.config/opencode/openrouter-api-key.txt` (the same file
the `openrouter` provider already uses). It is never baked into the repo. To
override, set `OPENROUTER_KEY_FILE`, `OPENROUTER_URL`, `OPENROUTER_MODEL`,
`OLLAMA_URL`, `OLLAMA_VISION_MODEL`, or `VISION_MODEL_DIR` as environment
variables.

## Model storage

OCR models live in `~/.data/vision_model/`. Keep it separate from the code
folder so the repo stays code-only and the model cache survives a cleanup of
`~/.tools`. Ollama models live in `~/.ollama/models` (the standard layout the
running Ollama service serves from); this tool does not override that path
without changing the systemd unit.

Nothing in this repo contains personal information: no API keys, no account
data, no private paths.

## Tool

`describe_image(image_path, backend="auto", prompt="...")`

- `image_path` — absolute path (or `~`-prefixed) to an image.
- `backend` — `auto` | `all` | `ocr` | `local` | `openrouter`.
- `prompt` — question for the vision backends. OCR ignores it and reports the
  text in the image.

## Reliability notes

- easyocr loads lazily on first OCR call and prints nothing to stdout
  (stdout is the MCP protocol channel).
- Local/OpenRouter backends read the key file on every call, so rotating the
  key does not require a restart.
- First OCR call is slow (downloads ~150 MB of models on first run).
