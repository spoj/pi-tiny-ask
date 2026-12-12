# Changelog

## [0.4.0]

- Generate images with Pi's image registry, including Radius and both OpenRouter image APIs. Native calls support `aspectRatio` and `size` and report usage and cost to Pi.
- Keep direct Google, Vertex, OpenAI, and custom OpenRouter image requests. Failed generations don't retry on another endpoint.
