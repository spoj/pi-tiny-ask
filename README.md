# pi-tiny-ask

Give Pi an `ask` tool to inspect local files with another model or generate an image. Pi chooses the model and supplies its credentials. There are no extension settings.

```bash
pi install git:github.com/spoj/pi-tiny-ask
```

To try a checkout, run `npm ci` and `pi -e .`. Tested with Pi 1.10.0.

## Inspect media

Ask Pi to transcribe audio, read a PDF, or inspect an image or video. The tool sends one prompt and all files in a single request. Paths are relative to Pi's working directory. Files go inline, so keep them small.

```json
{
  "model": "my-gateway/gemini-3.5-flash-lite",
  "api": "openai-completions",
  "prompt": "Transcribe this audio.",
  "files": ["voice.oga"]
}
```

Normally omit `api`. Set it to override the request format or use a model missing from Pi's catalog. It doesn't change the provider, model ID, or credentials. The endpoint and model must support the format and inputs you choose.

| `api` | Inputs besides text |
| --- | --- |
| `anthropic-messages`, `openai-responses` | Images, PDFs |
| `openai-completions` | Images, PDFs, audio |
| `google-generative-ai`, `google-vertex` | Images, PDFs, audio, video |

Audio isn't transcoded. `.oga` is labeled `ogg`. OpenAI accepts WAV and MP3; other formats are for compatible gateways.

Anthropic and OpenAI Responses stream internally but return one answer. Partial answers include an `[ask: ...]` note for truncation, filtering or refusal. Above 50 KiB or 2,000 lines, Pi sees a preview and a temporary file path. Use `read` with `offset` and `limit` to inspect the rest before the OS cleans up the file.

## Codemode

From 0.5, `await tools.ask(...)` returns an object, not the displayed string. Use `text` for the answer without UI notes, `status` for a provider cutoff or refusal, and `fullOutputPath` for the complete response when the answer exceeds the preview limit. Tool errors reject. Direct calls still show the same text.

```js
const result = await tools.ask({ model, prompt, files });
return result.status || result.fullOutputPath ? result : result.text;
```

For an image saved to a named file, `result.output` is its path and `result.text` is empty. For an inline preview without a fixed destination, use codemode's `models.generateImages()` and `image()` directly.

## Generate an image

Set `output` to save the first image. Omit `api` to use Pi's image registry, including Radius, OpenRouter and extension-provided models. `files` supplies reference images. Only registered image models accept `aspectRatio` and `size`, and supported values vary by model.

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

Pi selects the registered endpoint: `openrouter-chat-images` uses `/chat/completions`, while `openrouter-images` uses `/images`. Failed or text-only Pi results leave the file untouched. `ask` never retries with a different format or model.

An explicit `api` bypasses the image registry. Direct generation also works without a catalog entry:

- **OpenAI:** `openai/gpt-image-2` uses the Images API. Both OpenAI formats generate without files and edit with reference images.
- **Google:** `google/gemini-3.1-flash-image` and its `google-vertex` equivalent accept reference images. Vertex takes an API key or ADC with project and location.
- **OpenRouter:** Unknown IDs use `/images`. A matching chat registration for a `/images` model or a chat entry pointing to a different endpoint keeps the direct `/images` request with its custom headers. Otherwise Pi uses the image entry's headers, not the chat entry's.

## Gateways and accounting

- Pi's Anthropic adapter handles OAuth and calls `/v1/messages?beta=true`. OpenAI Responses uses unstored streams for Sign in with ChatGPT. The Google and OpenAI SDKs load on demand.
- Configure endpoints and headers in Pi. Only Vertex can derive a missing endpoint. OpenAI ignores ambient organization, project and custom headers. Anthropic and OpenAI honor explicit header removals; Google rejects removals it cannot honor.
- Anthropic and OpenAI text requests preserve `compat.openRouterRouting` and `compat.vercelGatewayRouting`. OpenAI `samplingParams` take precedence. Image requests omit text sampling. OpenRouter chat images preserve chat routing; direct `/images` accepts `only`, `order`, `ignore`, `sort`, `allow_fallbacks` and `options`. Unsupported restrictions fail before sending. When routing is configured, register a matching chat entry in `models.json`.
- Use Pi directly for Azure OpenAI, Codex, GitHub Copilot, Cloudflare endpoint placeholders and extension-defined chat transports.
- Session totals include registered text models at catalog prices and Pi image usage with reported costs when available. Unregistered models and direct image requests aren't counted.
