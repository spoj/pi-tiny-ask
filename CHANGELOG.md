# Changelog

## [0.5.1]

- Treat failed and cancelled Responses streams as tool errors. Keep usage and read final-only gateway output.
- Cancel media reads promptly. Stage image writes before replacing a destination so a failed or cancelled write cannot truncate it.

## [0.5.0]

- **Codemode change:** `tools.ask()` now returns an object. Read `text` for the answer, `status` for provider notices, `fullOutputPath` for spilled text and `output` for saved images. Direct tool calls still show the same text.
- Cancel queued image saves without overwriting an existing file.

## [0.4.0]

- Use Pi's Anthropic transport instead of bundling another SDK and hardcoding a client version.
- Load the Google and OpenAI SDKs on demand. Keep global OpenAI headers out of gateway requests.
- Generate images with Pi's image registry, including Radius and both OpenRouter image APIs. Native calls support `aspectRatio` and `size` and report usage and cost to Pi.
- Keep direct Google, Vertex, OpenAI, and custom OpenRouter image requests. Failed generations don't retry on another endpoint.
