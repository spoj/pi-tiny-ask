import { mkdir, mkdtemp, readFile, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import path from "node:path";
import Anthropic from "@anthropic-ai/sdk";
import { truncateHead, withFileMutationQueue, type ExtensionAPI } from "@earendil-works/pi-coding-agent";
import { FinishReason, GoogleGenAI, Modality, ResourceScope } from "@google/genai";
import { calculateCost, type Api, type Model, type OpenAICompletionsCompat, type Usage } from "@earendil-works/pi-ai";
import OpenAI, { toFile } from "openai";
import { Type } from "typebox";

const MEDIA = {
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
} as const;

type MediaKind = (typeof MEDIA)[keyof typeof MEDIA][1];

const MEDIA_KINDS = {
  "anthropic-messages": ["image", "document"],
  "openai-completions": ["image", "audio", "document"],
  "openai-responses": ["image", "document"],
  "google-generative-ai": ["image", "document", "audio", "video"],
  "google-vertex": ["image", "document", "audio", "video"],
} satisfies Record<string, readonly MediaKind[]>;
const SUPPORTED_APIS = Object.keys(MEDIA_KINDS) as (keyof typeof MEDIA_KINDS)[];

type MediaFile = {
  data: Buffer;
  name: string;
  mimeType: string;
  kind: MediaKind;
};
type Request = {
  api: Api;
  apiKey?: string;
  baseUrl?: string;
  env: Record<string, string | undefined>;
  files: MediaFile[];
  headers: Record<string, string | null>;
  maxTokens?: number;
  providerId: string;
  modelId: string;
  output?: string;
  prompt: string;
  routing: Record<string, unknown>;
  samplingParams?: Record<string, unknown>;
  signal?: AbortSignal;
};
// Token counts as the provider reports them; cached input is not part of `input`.
type Tokens = Pick<Usage, "input" | "output" | "cacheRead" | "cacheWrite">;
type Answer = { text: string; status?: string; tokens?: Tokens };

function generationApi(providerId: string, model: Model<Api> | undefined, providerModels: readonly Model<Api>[]): Api {
  if (model) return model.api;
  const apis = [...new Set(providerModels.map((candidate) => candidate.api))];
  if (apis.length === 1) return apis[0];
  throw new Error(`Cannot infer the API serialization format for unregistered ${providerId} models`);
}

async function readMedia(cwd: string, paths: string[], api: string, allowed: readonly MediaKind[]): Promise<MediaFile[]> {
  return Promise.all(paths.map(async (file): Promise<MediaFile> => {
    const filePath = path.resolve(cwd, file.replace(/^@/, ""));
    const media = MEDIA[path.extname(filePath).toLowerCase() as keyof typeof MEDIA];
    if (!media) throw new Error(`Unsupported file: ${file}`);
    const name = path.basename(filePath);
    const [mimeType, kind] = media;
    if (!allowed.includes(kind)) {
      throw new Error(`ask ${api} serializer does not support ${kind} input: ${name}`);
    }
    return {
      data: await readFile(filePath),
      name,
      mimeType,
      kind,
    };
  }));
}

async function saveImage(output: string, data: Buffer): Promise<void> {
  if (data.length === 0) throw new Error("Image provider returned an empty image");
  await mkdir(path.dirname(output), { recursive: true });
  await withFileMutationQueue(output, () => writeFile(output, data));
}

function dataUri(file: MediaFile): string {
  return `data:${file.mimeType};base64,${file.data.toString("base64")}`;
}

async function callAnthropic(request: Request): Promise<Answer> {
  if (request.output) throw new Error("Anthropic does not support image generation");
  const content: Anthropic.Messages.ContentBlockParam[] = [{ type: "text", text: request.prompt }];
  for (const file of request.files) {
    content.push(file.kind === "document"
      ? {
        type: "document",
        source: { type: "base64", media_type: "application/pdf", data: file.data.toString("base64") },
      }
      : {
        type: "image",
        source: {
          type: "base64",
          media_type: file.mimeType as "image/jpeg" | "image/png" | "image/gif" | "image/webp",
          data: file.data.toString("base64"),
        },
      });
  }
  // Anthropic OAuth requires the Claude Code identity as well as bearer auth.
  const oauth = request.apiKey?.includes("sk-ant-oat") ?? false;
  const client = new Anthropic({
    apiKey: oauth ? null : request.apiKey ?? "pi-auth",
    authToken: oauth ? request.apiKey ?? null : null,
    baseURL: request.baseUrl,
    defaultHeaders: {
      ...(oauth ? {
        "anthropic-beta": "claude-code-20250219,oauth-2025-04-20",
        // Anthropic rejects OAuth requests for newer models from older Claude Code versions; track Pi's pi-ai.
        "user-agent": "claude-cli/2.1.322",
        "x-app": "cli",
      } : {}),
      ...request.headers,
    },
    maxRetries: 0,
  });
  const response = await client.messages.stream({
    model: request.modelId,
    max_tokens: request.maxTokens ?? 16_384,
    ...(oauth ? { system: "You are Claude Code, Anthropic's official CLI for Claude." } : {}),
    messages: [{ role: "user", content }],
    ...request.routing,
  }, { signal: request.signal }).finalMessage();
  const { usage } = response;
  const status = response.stop_reason === "max_tokens"
    ? "response truncated (max_tokens)"
    : response.stop_reason === "refusal" ? "model refused the request" : undefined;
  return {
    text: response.content
      .filter((block) => block.type === "text")
      .map((block) => block.text)
      .join("\n")
      .trim(),
    status,
    tokens: { input: usage.input_tokens, output: usage.output_tokens, cacheRead: usage.cache_read_input_tokens ?? 0, cacheWrite: usage.cache_creation_input_tokens ?? 0 },
  };
}

async function callOpenRouterImage(request: Request): Promise<void> {
  const headers = new Headers();
  if (request.apiKey) headers.set("authorization", `Bearer ${request.apiKey}`);
  for (const [name, value] of Object.entries(request.headers)) {
    if (value === null) headers.delete(name);
    else headers.set(name, value);
  }
  headers.set("content-type", "application/json");
  const response = await fetch(`${request.baseUrl!.replace(/\/$/, "")}/images`, {
    method: "POST",
    headers,
    body: JSON.stringify({
      model: request.modelId,
      prompt: request.prompt,
      n: 1,
      ...request.routing,
      ...(request.files.length ? {
        input_references: request.files.map((file) => ({
          type: "image_url",
          image_url: { url: dataUri(file) },
        })),
      } : {}),
    }),
    signal: request.signal,
  });
  if (!response.ok) throw new Error(`Image provider returned ${response.status} ${response.statusText}: ${await response.text()}`);
  const payload = await response.json() as { error?: { message?: string }; data?: Array<{ b64_json?: string }> };
  if (payload.error) throw new Error(payload.error.message || "Image provider returned an error");
  const data = payload.data?.[0]?.b64_json?.replace(/^data:image\/[^;]+;base64,/, "");
  if (!data) throw new Error("Image provider returned no image");
  await saveImage(request.output!, Buffer.from(data, "base64"));
}

async function callOpenAI(request: Request): Promise<Answer | undefined> {
  const client = new OpenAI({
    apiKey: request.apiKey ?? "pi-auth",
    baseURL: request.baseUrl,
    defaultHeaders: request.headers,
    maxRetries: 0,
  });

  if (request.output) {
    const response = request.files.length
      ? await client.images.edit({
        model: request.modelId,
        prompt: request.prompt,
        image: await Promise.all(request.files.map((file) => toFile(file.data, file.name, { type: file.mimeType }))),
      }, { signal: request.signal })
      : await client.images.generate({ model: request.modelId, prompt: request.prompt }, { signal: request.signal });
    const image = response.data?.[0];
    if (image?.b64_json) {
      await saveImage(request.output, Buffer.from(image.b64_json, "base64"));
      return;
    }
    throw new Error("Image provider returned no image");
  }

  if (request.api === "openai-completions") {
    const content: Array<OpenAI.Chat.Completions.ChatCompletionContentPart | {
      type: "input_audio";
      input_audio: { data: string; format: string };
    }> = [{ type: "text", text: request.prompt }];
    for (const file of request.files) {
      if (file.kind === "audio") {
        const extension = path.extname(file.name).slice(1).toLowerCase();
        content.push({
          type: "input_audio",
          input_audio: { data: file.data.toString("base64"), format: extension === "oga" ? "ogg" : extension },
        });
      } else if (file.kind === "document") {
        content.push({
          type: "file",
          file: { filename: file.name, file_data: dataUri(file) },
        });
      } else {
        content.push({ type: "image_url", image_url: { url: dataUri(file) } });
      }
    }
    const response = await client.chat.completions.create({
      model: request.modelId,
      messages: [{
        role: "user",
        // Compatible endpoints can accept audio formats beyond the SDK's WAV/MP3 types.
        content: content as OpenAI.Chat.Completions.ChatCompletionContentPart[],
      }],
      ...request.routing,
      ...request.samplingParams,
    }, { signal: request.signal });
    const choice = response.choices[0];
    const status = choice?.message.refusal
      ? "model refused the request"
      : choice?.finish_reason === "length"
        ? "response truncated (length)"
        : choice?.finish_reason === "content_filter" ? "response blocked by content filter" : undefined;
    const cached = response.usage?.prompt_tokens_details?.cached_tokens ?? 0;
    return {
      text: response.choices.map((choice) => choice.message.content ?? choice.message.refusal ?? "").join("\n").trim(),
      status,
      tokens: response.usage && { input: response.usage.prompt_tokens - cached, output: response.usage.completion_tokens, cacheRead: cached, cacheWrite: 0 },
    };
  }

  const content: OpenAI.Responses.ResponseInputContent[] = [{ type: "input_text", text: request.prompt }];
  for (const file of request.files) {
    content.push(file.kind === "document"
      ? {
        type: "input_file",
        filename: file.name,
        file_data: dataUri(file),
      }
      : {
        type: "input_image",
        detail: "auto",
        image_url: dataUri(file),
      });
  }
  // Sign in with ChatGPT accepts only unstored, streamed responses, streams events the SDK's stream helper rejects,
  // and leaves the output out of the final response.
  const stream = await client.responses.create({
    model: request.modelId,
    input: [{ role: "user", content }],
    store: false,
    stream: true,
    ...request.routing,
    ...request.samplingParams,
  }, { signal: request.signal });
  const output: OpenAI.Responses.ResponseOutputItem[] = [];
  let response: OpenAI.Responses.Response | undefined;
  for await (const event of stream) {
    if (event.type === "error") throw new Error(event.message);
    if (event.type === "response.output_item.done") output.push(event.item);
    if (event.type === "response.completed" || event.type === "response.incomplete" || event.type === "response.failed") {
      response = event.response;
    }
  }
  if (!response) throw new Error("Responses stream ended without a response");
  const parts = output.filter((item) => item.type === "message").flatMap((item) => item.content);
  const refusal = parts.find((part) => part.type === "refusal");
  const status = refusal
    ? "model refused the request"
    : response.status === "incomplete"
      ? `response incomplete (${response.incomplete_details?.reason ?? "unknown"})`
      : response.status === "failed"
        ? (response.error?.message ? `response failed: ${response.error.message}` : "response failed")
        : response.status === "cancelled" ? "response cancelled" : undefined;
  const text = parts.flatMap((part) => (part.type === "output_text" ? [part.text] : [])).join("");
  const cached = response.usage?.input_tokens_details.cached_tokens ?? 0;
  const tokens = response.usage && { input: response.usage.input_tokens - cached, output: response.usage.output_tokens, cacheRead: cached, cacheWrite: 0 };
  return { text: text || refusal?.refusal || "", status, tokens };
}

async function callGoogle(request: Request): Promise<Answer | undefined> {
  const vertex = request.api === "google-vertex";
  const project = request.env.GOOGLE_CLOUD_PROJECT ?? request.env.GCLOUD_PROJECT;
  const location = request.env.GOOGLE_CLOUD_LOCATION;
  const baseUrl = request.baseUrl?.includes("{location}") ? undefined : request.baseUrl;
  const vertexApiKey = request.apiKey ?? (vertex && baseUrl && (!project || !location) ? "pi-auth" : undefined);
  if (vertex && !baseUrl && !vertexApiKey && !project) {
    throw new Error("Vertex requires GOOGLE_CLOUD_PROJECT or GCLOUD_PROJECT");
  }
  if (vertex && !baseUrl && !vertexApiKey && !location) throw new Error("Vertex requires GOOGLE_CLOUD_LOCATION");
  const versionedBaseUrl = baseUrl && new URL(baseUrl).pathname.split("/").some((part) => /^v\d+(?:beta\d*)?$/.test(part));
  const headers: Record<string, string> = {};
  for (const [name, value] of Object.entries(request.headers)) {
    if (value === null) {
      if (["authorization", "x-goog-api-key", "content-type", "user-agent", "x-goog-api-client", "x-goog-user-project"].includes(name)) {
        throw new Error(`Google SDK cannot suppress configured header: ${name}`);
      }
      continue;
    }
    headers[name === "user-agent" ? "User-Agent" : name === "content-type" ? "Content-Type" : name] = value;
  }
  const httpOptions = {
    headers,
    retryOptions: { attempts: 1 },
    ...(baseUrl ? {
      baseUrl,
      ...(vertex ? { baseUrlResourceScope: ResourceScope.COLLECTION } : {}),
    } : {}),
    ...(versionedBaseUrl ? { apiVersion: "" } : {}),
  };
  const client = new GoogleGenAI({
    vertexai: vertex,
    ...(vertex
      ? vertexApiKey ? { apiKey: vertexApiKey } : {
        project,
        location,
        ...(request.env.GOOGLE_APPLICATION_CREDENTIALS ? {
          googleAuthOptions: { keyFilename: request.env.GOOGLE_APPLICATION_CREDENTIALS },
        } : {}),
      }
      : { apiKey: request.apiKey ?? "pi-auth" }),
    apiVersion: vertex ? "v1" : "v1beta",
    httpOptions,
  });
  const response = await client.models.generateContent({
    model: request.modelId,
    contents: [{ role: "user", parts: [
      { text: request.prompt },
      ...request.files.map((file) => ({
        inlineData: { mimeType: file.mimeType, data: file.data.toString("base64") },
      })),
    ] }],
    config: {
      ...(request.output ? { responseModalities: [Modality.TEXT, Modality.IMAGE] } : {}),
      abortSignal: request.signal,
    },
  });
  const finishReason = response.candidates
    ?.map((candidate) => candidate.finishReason)
    .find((reason) => reason !== undefined && reason !== FinishReason.STOP && reason !== FinishReason.FINISH_REASON_UNSPECIFIED);
  const status = finishReason
    ? finishReason === FinishReason.MAX_TOKENS ? "response truncated (MAX_TOKENS)" : `response stopped early (${finishReason})`
    : response.promptFeedback?.blockReason ? `prompt blocked (${response.promptFeedback.blockReason})` : undefined;
  const counts = response.usageMetadata;
  const cached = counts?.cachedContentTokenCount ?? 0;
  const tokens = counts && {
    input: (counts.promptTokenCount ?? 0) - cached, output: (counts.candidatesTokenCount ?? 0) + (counts.thoughtsTokenCount ?? 0), cacheRead: cached, cacheWrite: 0,
  };
  if (!request.output) return { text: response.text?.trim() ?? "", status, tokens };
  let data: string | undefined;
  for (const candidate of response.candidates ?? []) {
    for (const part of candidate.content?.parts ?? []) data = part.inlineData?.data ?? data;
  }
  if (!data) throw new Error(["Image provider returned no image", status, response.text?.trim()].filter(Boolean).join(": "));
  await saveImage(request.output, Buffer.from(data, "base64"));
}

export default function (pi: ExtensionAPI): void {
  pi.registerTool({
    name: "ask",
    label: "Tiny Ask",
    description: "Send one prompt and local media files to a configured Anthropic, OpenAI-compatible, Google, or Google Vertex model. Text above 50 KiB or 2,000 lines is previewed with a file path. Set output to generate an image.",
    promptSnippet: "Inspect local media or generate an image with a configured model",
    promptGuidelines: [
      "Use ask when a task needs image, audio, video, or PDF understanding that would benefit from another model.",
    ],
    parameters: Type.Object({
      model: Type.String({ description: "Exact provider/model ID" }),
      // A plain enum, since Google rejects the anyOf/const that Type.Union would send.
      api: Type.Optional(Type.Unsafe<(typeof SUPPORTED_APIS)[number]>({ type: "string", enum: SUPPORTED_APIS, description: "Override the API serializer" })),
      prompt: Type.String({ description: "What the other model should do" }),
      files: Type.Optional(Type.Array(Type.String(), { description: "Media paths relative to the workspace" })),
      output: Type.Optional(Type.String({ description: "Save an image from a Pi image model or an OpenAI, OpenRouter, Google, or Vertex endpoint" })),
      aspectRatio: Type.Optional(Type.String({ description: "Pi image models only, e.g. 16:9" })),
      size: Type.Optional(Type.String({ description: "Pi image models only, e.g. 1K, 2K, 4K" })),
    }),
    async execute(_toolCallId, params, signal, _onUpdate, ctx) {
      signal?.throwIfAborted();
      const slash = params.model.indexOf("/");
      if (slash < 1 || slash === params.model.length - 1) throw new Error("model must use provider/model format");
      const providerId = params.model.slice(0, slash);
      const modelId = params.model.slice(slash + 1);
      const model = ctx.modelRegistry.find(providerId, modelId);
      if (!model && !params.api && !params.output) throw new Error(`Model not found: ${params.model}`);
      const provider = ctx.modelRegistry.getProvider(providerId);
      if (!provider) throw new Error(`Provider not found: ${providerId}`);
      const output = params.output ? path.resolve(ctx.cwd, params.output) : undefined;
      const details = { model: params.model, files: params.files ?? [], output: params.output };
      const openRouterImage = output !== undefined && providerId === "openrouter" && !params.api;
      let imageModel = output && !params.api ? ctx.modelRegistry.findOfType?.("image", providerId, modelId) : undefined;
      // Keep legacy OpenRouter /images registrations: Pi doesn't apply a same-ID
      // chat entry's model headers or custom endpoint to its image operation.
      if (openRouterImage && model && imageModel && (imageModel.api === "openrouter-images" || model.baseUrl !== imageModel.baseUrl)) {
        imageModel = undefined;
      }
      if (!imageModel && (params.aspectRatio !== undefined || params.size !== undefined)) {
        throw new Error("aspectRatio and size require output and a registered Pi image model without an api override");
      }
      const api = params.api ?? imageModel?.api ?? (openRouterImage
        ? "openai-completions"
        : output ? generationApi(providerId, model, provider.getModels()) : model!.api);
      if (!imageModel && !(SUPPORTED_APIS as readonly string[]).includes(api)) {
        throw new Error(`ask does not support the ${api} API`);
      }
      if (!model && provider.getModels().some((candidate) => {
        const compat = candidate.compat as OpenAICompletionsCompat | undefined;
        return compat?.openRouterRouting || compat?.vercelGatewayRouting;
      })) {
        throw new Error(`Register ${params.model} as a chat model to resolve its gateway routing`);
      }
      const compat = model?.compat as OpenAICompletionsCompat | undefined;
      const routing = {
        ...(compat?.openRouterRouting ? { provider: compat.openRouterRouting } : {}),
        ...(compat?.vercelGatewayRouting ? { providerOptions: { gateway: compat.vercelGatewayRouting } } : {}),
      };
      const openAIText = !output && (api === "openai-completions" || api === "openai-responses");
      const routedText = openAIText || (!output && api === "anthropic-messages");
      const routedChatImage = openRouterImage && imageModel?.api === "openrouter-chat-images" && !compat?.vercelGatewayRouting;
      if (Object.keys(routing).length && !routedText && !routedChatImage) {
        if (!openRouterImage || imageModel || compat?.vercelGatewayRouting) {
          throw new Error(`ask cannot preserve configured gateway routing for ${output ? "image generation with " : ""}${api}`);
        }
        const unsupported = Object.keys(compat?.openRouterRouting ?? {}).find((key) =>
          !["only", "order", "ignore", "sort", "allow_fallbacks", "options"].includes(key));
        if (unsupported) throw new Error(`OpenRouter images do not support configured routing option: ${unsupported}`);
      }

      if (imageModel && output) {
        if (details.files.length && !imageModel.input.includes("image")) {
          throw new Error(`${params.model} does not support reference images`);
        }
        const files = await readMedia(ctx.cwd, details.files, api, ["image"]);
        signal?.throwIfAborted();
        const result = await ctx.modelRegistry.generateImages(imageModel, {
          input: [
            { type: "text", text: params.prompt },
            ...files.map((file) => ({ type: "image" as const, data: file.data.toString("base64"), mimeType: file.mimeType })),
          ],
        }, {
          signal, maxRetries: 0, sessionId: ctx.sessionManager.getSessionId(),
          aspectRatio: params.aspectRatio, size: params.size,
          onPayload: routing.provider ? (payload) => Object.assign({}, payload, routing) : undefined,
        });
        signal?.throwIfAborted();
        const block = result.output.find((item) => item.type === "image");
        if (result.stopReason !== "stop" || !block?.data) {
          const reason = result.errorMessage ?? result.output.find((item) => item.type === "text")?.text;
          const status = result.stopReason === "stop" ? "Image provider returned no image" : `Image generation ${result.stopReason}`;
          return {
            content: [{ type: "text", text: reason ? `${status}: ${truncateHead(reason).content}` : status }],
            details, usage: result.usage, isError: true,
          };
        }
        await saveImage(output, Buffer.from(block.data, "base64"));
        return {
          content: [{ type: "text", text: `Image saved to ${params.output}` }],
          details, usage: result.usage,
        };
      }

      let resolved: { apiKey?: string; baseUrl?: string; headers?: Record<string, string | null>; env?: Record<string, string> };
      if (model) {
        const auth = await ctx.modelRegistry.getApiKeyAndHeaders(model);
        if (!auth.ok) throw new Error(auth.error);
        resolved = auth;
      } else {
        const auth = await ctx.modelRegistry.getProviderAuth(providerId);
        if (!auth) throw new Error(`Provider has no configured authentication: ${providerId}`);
        resolved = { ...auth.auth, env: auth.env };
      }
      const env = { ...process.env, ...resolved.env };
      const baseUrl = resolved.baseUrl ?? model?.baseUrl ?? provider.baseUrl;
      const nativeVertex = !params.api && api === "google-vertex";
      if (!baseUrl && !nativeVertex) throw new Error(`Provider has no configured endpoint: ${providerId}`);

      const allowed: readonly MediaKind[] = output ? ["image"] : MEDIA_KINDS[api as keyof typeof MEDIA_KINDS];
      const files = await readMedia(ctx.cwd, details.files, api, allowed);

      const headers: Record<string, string | null> = {};
      for (const [name, value] of Object.entries({ ...provider.headers, ...resolved.headers })) {
        headers[name.toLowerCase()] = value;
      }
      const request: Request = {
        api,
        apiKey: resolved.apiKey,
        baseUrl,
        env,
        providerId,
        files,
        headers,
        maxTokens: model?.maxTokens,
        modelId,
        output,
        prompt: params.prompt,
        routing,
        samplingParams: model?.samplingParams,
        signal,
      };

      signal?.throwIfAborted();
      let answer: Answer | undefined;
      if (openRouterImage) await callOpenRouterImage(request);
      else if (request.api === "anthropic-messages") answer = await callAnthropic(request);
      else if (request.api === "google-generative-ai" || request.api === "google-vertex") {
        answer = await callGoogle(request);
      } else if (request.api === "openai-completions" || request.api === "openai-responses") {
        answer = await callOpenAI(request);
      }

      const text = answer?.text ?? "";
      const status = answer?.status;
      let result = text;
      let fullOutputPath: string | undefined;
      const preview = truncateHead(text);
      if (preview.truncated) {
        const directory = await mkdtemp(path.join(tmpdir(), "pi-ask-"));
        fullOutputPath = path.join(directory, "response.txt");
        await writeFile(fullOutputPath, text, "utf8");
        result = `${preview.content}\n\n[ask: response preview truncated. Full response: ${fullOutputPath}]`;
      }
      if (status) result = result ? `${result}\n\n[ask: ${status}]` : `[ask: ${status}]`;
      // Pi adds a tool's usage to the session totals; only registered models have prices.
      const tokens = answer?.tokens;
      const usage = tokens && {
        ...tokens, totalTokens: tokens.input + tokens.output + tokens.cacheRead + tokens.cacheWrite, cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0, total: 0 },
      };
      if (model && usage) calculateCost(model, usage);
      return {
        content: [{ type: "text", text: output ? `Image saved to ${params.output}` : result }],
        details: { ...details, status, fullOutputPath },
        usage: model && usage,
      };
    },
  });
}
