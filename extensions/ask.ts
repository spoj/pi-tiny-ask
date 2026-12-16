import { lstat, mkdir, mkdtemp, readFile, realpath, rename, rm, stat, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import path from "node:path";
import type { Api, ImageApi, ImageModel, Model, OpenAICompletionsCompat, Provider } from "@earendil-works/pi-ai";
import { truncateHead, withFileMutationQueue, type ExtensionAPI, type ExtensionContext, type ModelRegistry } from "@earendil-works/pi-coding-agent";
import { Type, type Static } from "typebox";
import { callProvider, MEDIA_KINDS, type Answer, type MediaFile, type Serializer } from "../src/providers.ts";

const parameters = Type.Object({
  model: Type.String({ description: "Exact provider/model ID" }),
  // A plain enum, since Google rejects the anyOf/const that Type.Union would send.
  api: Type.Optional(Type.Unsafe<Serializer>({ type: "string", enum: Object.keys(MEDIA_KINDS), description: "Override the API serializer" })),
  prompt: Type.String({ description: "What the other model should do" }),
  files: Type.Optional(Type.Array(Type.String(), { description: "Media paths relative to the workspace" })),
  output: Type.Optional(Type.String({ description: "Save an image from a Pi image model or an OpenAI, OpenRouter, Google, or Vertex endpoint" })),
  aspectRatio: Type.Optional(Type.String({ description: "Pi image models only, e.g. 16:9" })),
  size: Type.Optional(Type.String({ description: "Pi image models only, e.g. 1K, 2K, 4K" })),
});
type Params = Static<typeof parameters>;

// Keep display annotations out of the answer a script parses. Images are returned by path.
const outputSchema = Type.Object({
  text: Type.String({ description: "Answer or bounded preview; empty for a saved image" }),
  status: Type.Optional(Type.String({ description: "Provider truncation, filtering or refusal" })),
  fullOutputPath: Type.Optional(Type.String({ description: "Full text when the preview was clipped" })),
  output: Type.Optional(Type.String({ description: "Saved image path" })),
});

const MEDIA: Record<string, [string, MediaFile["kind"]]> = {
  ".png": ["image/png", "image"],
  ".jpg": ["image/jpeg", "image"],
  ".jpeg": ["image/jpeg", "image"],
  ".webp": ["image/webp", "image"],
  ".gif": ["image/gif", "image"],
  ".pdf": ["application/pdf", "document"],
  ".oga": ["audio/ogg", "audio"],
  ".ogg": ["audio/ogg", "audio"],
  ".opus": ["audio/opus", "audio"],
  ".mp3": ["audio/mpeg", "audio"],
  ".wav": ["audio/wav", "audio"],
  ".m4a": ["audio/mp4", "audio"],
  ".aac": ["audio/aac", "audio"],
  ".mp4": ["video/mp4", "video"],
  ".webm": ["video/webm", "video"],
  ".mov": ["video/quicktime", "video"],
};

async function readMedia(cwd: string, paths: string[], api: string, allowed: readonly MediaFile["kind"][], signal?: AbortSignal): Promise<MediaFile[]> {
  signal?.throwIfAborted();
  // Validate the entire batch before starting any potentially large reads.
  const inputs = paths.map((file) => {
    const filePath = path.resolve(cwd, file.replace(/^@/, ""));
    const media = MEDIA[path.extname(filePath).toLowerCase()];
    if (!media) throw new Error(`Unsupported file: ${file}`);
    const name = path.basename(filePath);
    const [mimeType, kind] = media;
    if (!allowed.includes(kind)) {
      throw new Error(`ask ${api} serializer does not support ${kind} input: ${name}`);
    }
    return { filePath, name, mimeType, kind };
  });
  return Promise.all(inputs.map(async ({ filePath, ...media }) => ({ ...media, data: await readFile(filePath, { signal }) })));
}

async function saveImage(output: string, image: string, signal?: AbortSignal): Promise<void> {
  const data = Buffer.from(image, "base64");
  if (data.length === 0) throw new Error("Image provider returned an empty image");
  await withFileMutationQueue(output, async () => {
    signal?.throwIfAborted();
    // Stage on the same filesystem, following an existing symlink just as writeFile would.
    const existing = await lstat(output).catch((error) => {
      if (error.code !== "ENOENT") throw error;
    });
    const target = existing?.isSymbolicLink() ? await realpath(output) : output;
    const info = target === output ? existing : await stat(target);
    if (info && !info.isFile()) throw new Error("Image destination is not a regular file");
    const parent = path.dirname(target);
    await mkdir(parent, { recursive: true });
    const stage = await mkdtemp(path.join(parent, ".pi-ask-"));
    try {
      const file = path.join(stage, "image");
      await writeFile(file, data, { signal, mode: info ? info.mode & 0o777 : 0o600 });
      signal?.throwIfAborted();
      await rename(file, target);
    } finally {
      await rm(stage, { recursive: true, force: true });
    }
  });
}

function serializer(api: string | undefined, provider: Provider): Serializer {
  if (!api) {
    const apis = new Set(provider.getModels().map((candidate) => candidate.api));
    if (apis.size !== 1) throw new Error(`Cannot infer the API serialization format for unregistered ${provider.id} models`);
    [api] = apis;
  }
  if (!Object.hasOwn(MEDIA_KINDS, api)) throw new Error(`ask does not support the ${api} API`);
  return api as Serializer;
}

function gateway(model?: Model<Api>) {
  const compat = model?.compat as OpenAICompletionsCompat | undefined;
  return compat?.openRouterRouting || compat?.vercelGatewayRouting ? compat : undefined;
}

// Never send media if the selected API cannot enforce the configured provider restrictions.
function routingFor(model: Model<Api> | undefined, api: string, generate: boolean) {
  const { openRouterRouting: provider, vercelGatewayRouting: gatewayOptions } = gateway(model) ?? {};
  if (!provider && !gatewayOptions) return {};
  if (!generate && ["anthropic-messages", "openai-completions", "openai-responses"].includes(api)) {
    return { provider, providerOptions: gatewayOptions && { gateway: gatewayOptions } };
  }
  const routerImage = api === "openrouter-images" || api === "openrouter-chat-images";
  if (routerImage && model?.provider === "openrouter" && provider && !gatewayOptions) {
    if (api === "openrouter-images") {
      const unsupported = Object.keys(provider).find((key) => !["only", "order", "ignore", "sort", "allow_fallbacks", "options"].includes(key));
      if (unsupported) throw new Error(`OpenRouter images do not support configured routing option: ${unsupported}`);
    }
    return { provider };
  }
  throw new Error(`ask cannot preserve configured gateway routing for ${generate ? "image generation with " : ""}${api}`);
}

async function credentials(registry: ModelRegistry, providerId: string, model?: Model<Api>) {
  if (model) {
    const auth = await registry.getApiKeyAndHeaders(model);
    if (!auth.ok) throw new Error(auth.error);
    return auth;
  }
  const resolved = await registry.getProviderAuth(providerId);
  if (!resolved) throw new Error(`Provider has no configured authentication: ${providerId}`);
  return { ...resolved.auth, env: resolved.env };
}

async function generateImage(
  ctx: ExtensionContext, image: ImageModel<ImageApi>, params: Params, routing: Record<string, unknown>, signal?: AbortSignal,
): Promise<Answer> {
  if (params.files?.length && !image.input.includes("image")) throw new Error(`${params.model} does not support reference images`);
  const files = await readMedia(ctx.cwd, params.files ?? [], image.api, ["image"], signal);
  signal?.throwIfAborted();
  const result = await ctx.modelRegistry.generateImages(image, {
    input: [
      { type: "text", text: params.prompt },
      ...files.map((file) => ({ type: "image" as const, data: file.data.toString("base64"), mimeType: file.mimeType })),
    ],
  }, {
    signal, maxRetries: 0, sessionId: ctx.sessionManager.getSessionId(),
    aspectRatio: params.aspectRatio, size: params.size,
    onPayload: routing.provider ? (payload) => Object.assign({}, payload, routing) : undefined,
  });
  const block = result.output.find((item) => item.type === "image");
  if (result.stopReason === "stop" && block?.data) return { image: block.data, usage: result.usage };
  const reason = result.errorMessage ?? result.output.find((item) => item.type === "text")?.text;
  const status = result.stopReason === "stop" ? "Image provider returned no image" : `Image generation ${result.stopReason}`;
  return { error: reason ? `${status}: ${truncateHead(reason).content}` : status, usage: result.usage };
}

async function ask(ctx: ExtensionContext, params: Params, signal?: AbortSignal): Promise<Answer> {
  const slash = params.model.indexOf("/");
  if (slash < 1 || slash === params.model.length - 1) throw new Error("model must use provider/model format");
  const providerId = params.model.slice(0, slash);
  const modelId = params.model.slice(slash + 1);
  const { modelRegistry: registry } = ctx;
  const provider = registry.getProvider(providerId);
  if (!provider) throw new Error(`Provider not found: ${providerId}`);
  const model = registry.find(providerId, modelId);
  if (!model && !params.api && !params.output) throw new Error(`Model not found: ${params.model}`);
  if (!model && provider.getModels().some(gateway)) {
    throw new Error(`Register ${params.model} as a chat model to resolve its gateway routing`);
  }

  const generate = Boolean(params.output);
  const openRouter = generate && providerId === "openrouter" && !params.api;
  const image = generate && !params.api ? registry.findOfType?.("image", providerId, modelId) : undefined;
  // Pi image registrations do not inherit a same-ID chat model's custom endpoint or headers.
  const legacy = openRouter && model && image && (image.api === "openrouter-images" || model.baseUrl !== image.baseUrl);
  if (image && !legacy) {
    return generateImage(ctx, image, params, routingFor(model, image.api, true), signal);
  }
  if (params.aspectRatio !== undefined || params.size !== undefined) {
    throw new Error("aspectRatio and size require output and a registered Pi image model without an api override");
  }

  const api = openRouter ? "openrouter-images" : serializer(params.api ?? model?.api, provider);
  const routing = routingFor(model, api, generate);
  const auth = await credentials(registry, providerId, model);
  const baseUrl = auth.baseUrl ?? model?.baseUrl ?? provider.baseUrl;
  if (!baseUrl && (params.api || api !== "google-vertex")) throw new Error(`Provider has no configured endpoint: ${providerId}`);
  const headers: Record<string, string | null> = {};
  for (const [name, value] of Object.entries({ ...provider.headers, ...auth.headers })) headers[name.toLowerCase()] = value;
  const allowed = api === "openrouter-images" || generate ? ["image"] as const : MEDIA_KINDS[api];
  const files = await readMedia(ctx.cwd, params.files ?? [], api, allowed, signal);
  signal?.throwIfAborted();
  return callProvider({
    providerId, modelId, model, api, routing, apiKey: auth.apiKey, baseUrl, headers,
    env: auth.env, prompt: params.prompt, files, generate, signal,
  });
}

async function preview(text: string, status?: string) {
  const head = truncateHead(text);
  let fullOutputPath: string | undefined;
  if (head.truncated) {
    const directory = await mkdtemp(path.join(tmpdir(), "pi-ask-"));
    fullOutputPath = path.join(directory, "response.txt");
    await writeFile(fullOutputPath, text, "utf8");
    text = `${head.content}\n\n[ask: response preview truncated. Full response: ${fullOutputPath}]`;
  }
  if (status) text = [text, `[ask: ${status}]`].filter(Boolean).join("\n\n");
  const structuredContent: Static<typeof outputSchema> = { text: head.content };
  if (status) structuredContent.status = status;
  if (fullOutputPath) structuredContent.fullOutputPath = fullOutputPath;
  return { text, structuredContent };
}

export default function (pi: ExtensionAPI): void {
  pi.registerTool({
    name: "ask",
    label: "Tiny Ask",
    description: "Send one prompt and local media files to a configured Anthropic, OpenAI-compatible, Google, or Google Vertex model. Text above 50 KiB or 2,000 lines is previewed with a file path. Set output to generate an image.",
    promptSnippet: "Inspect local media or generate an image with a configured model",
    promptGuidelines: [
      "Use ask for media understanding by another model or to save an image to a specific path. For inline image generation in codemode, use models.generateImages() and image().",
    ],
    parameters,
    outputSchema,
    async execute(_toolCallId, params, signal, _onUpdate, ctx) {
      signal?.throwIfAborted();
      const answer = await ask(ctx, params, signal);
      signal?.throwIfAborted();
      const details = { model: params.model, files: params.files ?? [], output: params.output };
      const { usage } = answer;
      if ("error" in answer) return { content: [{ type: "text", text: answer.error }], details, usage, isError: true };
      if ("image" in answer) {
        await saveImage(path.resolve(ctx.cwd, params.output!), answer.image, signal);
        return {
          content: [{ type: "text", text: `Image saved to ${params.output}` }],
          structuredContent: { text: "", output: params.output! }, details, usage,
        };
      }
      const { text, structuredContent } = await preview(answer.text, answer.status);
      const { status, fullOutputPath } = structuredContent;
      return { content: [{ type: "text", text }], structuredContent, details: { ...details, status, fullOutputPath }, usage };
    },
  });
}
