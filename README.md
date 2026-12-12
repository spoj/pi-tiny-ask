# pi-tiny-ask

A tiny pi extension that adds an `ask` tool for sending local media to another configured model or generating an image.

The main agent chooses the model; there are no extension settings. Tested with Pi 1.10.0.

## Try it

```bash
pi -e .
```

Then ask pi to inspect an image, PDF, audio file, or video. The tool accepts standard `provider/model` IDs and paths relative to pi's working directory. For text responses, the optional `api` parameter overrides only the request serializer; it does not change the provider endpoint, authentication, or model ID. When omitted, the registered model API remains authoritative. An explicit `api` also permits models absent from the local catalog. The configured endpoint must accept the selected serializer.

```json
{
  "model": "my-gateway/gemini-3.5-flash-lite",
  "api": "openai-completions",
  "prompt": "Transcribe this audio.",
  "files": ["voice.oga"]
}
```

Each text call sends one prompt and all files in one request. Pi's Messages adapter handles Anthropic streaming, OAuth and client identification, including on custom Messages endpoints. It uses `/v1/messages?beta=true`. Anthropic and OpenAI Responses requests are streamed internally and returned as one complete answer: Anthropic so catalog token limits do not trigger the SDK's non-streaming limit, and OpenAI Responses because Sign in with ChatGPT accepts only streamed, unstored requests. Anthropic Messages accepts images and PDFs, OpenAI Responses accepts images and PDFs, OpenAI Chat Completions sends images, audio, and PDFs using their standard content blocks, and Google AI or Vertex sends images, PDFs, audio, and video inline. Video is not represented by the OpenAI Chat Completions serializer. Provider/model support still determines whether a request succeeds; this extension does not switch models or retry with another format. Audio is sent without transcoding; `.oga` is normalized to the `ogg` format name. Native OpenAI audio accepts WAV/MP3; other formats are passed through for compatible gateways that support them. Files are sent inline, so this extension is intended for small files.

Requests use Pi's resolved credentials, headers, and configured endpoint; providers without an endpoint are rejected rather than falling back to an SDK default, except Google Vertex, which derives its own endpoint. Explicit header removals are preserved for Anthropic and OpenAI requests. Google rejects removals of SDK-generated headers rather than silently recreating them. Azure OpenAI, Codex, GitHub Copilot, and Cloudflare endpoint placeholders are not supported; use Pi directly for those providers. Extension-defined custom streaming implementations are not invoked. Truncated, filtered, or refused responses return any partial text plus an explicit `[ask: ...]` status note.

Configured model `compat.openRouterRouting` and `compat.vercelGatewayRouting` preferences are preserved in Anthropic and OpenAI text requests. OpenAI text requests also receive the model's `samplingParams`, which win over routing fields, as in Pi. Unsupported routing/serializer combinations fail before sending a request. When a provider has routing settings, unregistered models must be registered explicitly so `ask` does not guess their restrictions.

Registered text models count toward Pi's session usage and cost at catalog prices. For native image generation, `ask` passes through Pi's usage, including image tokens and provider-reported cost when available. Unregistered models and direct image requests aren't counted.

Text responses up to 50 KiB / 2,000 lines are returned directly. Larger responses return a head preview and the path to the complete response in a temporary file; use `read` with `offset` and `limit` to inspect sections. This limits model-context output, not generation. Provider truncation or refusal notices remain visible beside the preview. Response files remain available until normal operating-system temp cleanup.

## Generate images

Set `output` to the destination path. Omit `api` to use Pi's image registry, including OpenRouter, Radius, and extension-provided image models. `ask` saves the first image Pi returns. Use `files` for reference images if the model accepts them. Optional `aspectRatio` and `size` (e.g. `1K`, `2K`, `4K`) are passed to native image models only; supported values depend on the model.

```json
{
  "model": "openrouter/google/gemini-3-pro-image",
  "prompt": "Paint the lighthouse at dusk in watercolor.",
  "files": ["lighthouse.png"],
  "aspectRatio": "16:9",
  "size": "2K",
  "output": "art/dusk.png"
}
```

Pi selects the endpoint by the registered image API, not the model name. For example, `openrouter/google/gemini-3-pro-image` uses `openrouter-chat-images` (`/chat/completions`), while `openrouter/bytedance-seed/seedream-4.5` uses `openrouter-images` (`/images`). A failed or text-only result doesn't overwrite the file or trigger another request.

Direct generation still works without a Pi image entry:

- `google/gemini-3.1-flash-image` and `google-vertex/gemini-3.1-flash-image` accept reference images. Vertex supports an API key or ADC with project and location. If Google returns no image, the error includes its stop or block reason and any text it sent instead.
- `openai/gpt-image-2` uses the Images API: generation without files, edits with reference images. An explicit `api` bypasses the image registry; both OpenAI serializers select this API even on custom gateways.
- OpenRouter IDs missing from the image catalog use `/images`. To preserve older configurations, a matching chat registration for a `/images` model or a chat entry pointing to a different endpoint also keeps the direct `/images` request with its own headers. Direct requests don't accept `aspectRatio` or `size`.

Native requests use Pi's image-model credentials and headers, not headers scoped to a chat model with the same ID. OpenRouter chat images preserve the matching chat model's `compat.openRouterRouting`. Direct `/images` accepts `only`, `order`, `ignore`, `sort`, `allow_fallbacks`, and provider-specific `options`. If routing is configured but there is no matching chat entry, register one in `models.json` so `ask` can check the restrictions. Unsupported routing is rejected, not dropped. Text sampling parameters aren't sent to image endpoints.

## Install

```bash
pi install git:github.com/spoj/pi-tiny-ask
```
