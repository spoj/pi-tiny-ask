import path from "node:path";
import { calculateCost, type Api, type Model, type Usage } from "@earendil-works/pi-ai";
import { anthropicMessagesApi, normalizeContext } from "@earendil-works/pi-ai/compat";
import type OpenAI from "openai";

export type MediaFile = { data: Buffer; name: string; mimeType: string; kind: "image" | "document" | "audio" | "video" };

export const MEDIA_KINDS = {
  "anthropic-messages": ["image", "document"],
  "openai-completions": ["image", "audio", "document"],
  "openai-responses": ["image", "document"],
  "google-generative-ai": ["image", "document", "audio", "video"],
  "google-vertex": ["image", "document", "audio", "video"],
} satisfies Record<string, readonly MediaFile["kind"][]>;
export type Serializer = keyof typeof MEDIA_KINDS;

type Request = {
  api: Serializer | "openrouter-images";
  apiKey?: string;
  baseUrl?: string;
  env?: Record<string, string>;
  files: MediaFile[];
  headers: Record<string, string | null>;
  model?: Model<Api>;
  providerId: string;
  modelId: string;
  generate: boolean;
  prompt: string;
  routing: Record<string, unknown>;
  signal?: AbortSignal;
};

export type Answer = { usage?: Usage } & (
  | { text: string; status?: string }
  | { image: string }
  | { error: string }
);

export async function callProvider(request: Request): Promise<Answer> {
  switch (request.api) {
    case "anthropic-messages": return callAnthropic(request);
    case "google-generative-ai":
    case "google-vertex": return callGoogle(request);
    case "openai-completions":
    case "openai-responses":
    case "openrouter-images": return callOpenAI(request);
  }
}

// OpenAI and Google include cache hits in prompt tokens. Pi counts them separately.
function price(model: Model<Api> | undefined, prompt: number, output: number, cacheRead = 0): Usage | undefined {
  if (!model) return;
  const usage = {
    input: prompt - cacheRead, output, cacheRead, cacheWrite: 0, totalTokens: prompt + output,
    cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0, total: 0 },
  };
  calculateCost(model, usage);
  return usage;
}

// Use Pi's transport (including OAuth identity and streaming) even on custom Messages endpoints.
// Only the wire content needs overriding: Pi's generic user message has no PDF block.
const anthropic = anthropicMessagesApi();

async function callAnthropic(request: Request): Promise<Answer> {
  if (request.generate) throw new Error("Anthropic does not support image generation");
  const { model, providerId, modelId, baseUrl, prompt, files, apiKey, headers, signal, routing } = request;
  const content = [
    { type: "text", text: prompt },
    ...files.map(({ kind, mimeType, data }) => ({
      type: kind,
      source: { type: "base64", media_type: mimeType, data: data.toString("base64") },
    })),
  ];
  // Pi requires a recognized auth field. Gateways can use their own header instead;
  // satisfy the adapter locally without sending a placeholder credential.
  const headerOnly = !apiKey && providerId !== "anthropic";
  const response = await anthropic.stream({
    // The Messages SDK appends /v1 itself. A shared gateway may already include it.
    provider: providerId, id: modelId, name: modelId, baseUrl: baseUrl!.replace(/\/v1\/?$/, ""), api: "anthropic-messages",
    input: ["text", "image"], reasoning: false, contextWindow: 0, maxTokens: model?.maxTokens ?? 16_384,
    cost: model?.cost ?? { input: 0, output: 0, cacheRead: 0, cacheWrite: 0 },
  }, normalizeContext({ messages: [{ role: "user", content: prompt, timestamp: Date.now() }] }), {
    apiKey: headerOnly ? "pi-auth" : apiKey,
    headers: headerOnly ? { "x-api-key": null, authorization: null, ...headers } : headers,
    env: request.env, signal, maxRetries: 0, cacheRetention: "none",
    onPayload: (payload) => Object.assign({}, payload, routing, { messages: [{ role: "user", content }] }),
  }).result();
  signal?.throwIfAborted();
  const refused = response.rawStopReason === "refusal";
  if (!refused && response.stopReason === "error") throw new Error(response.errorMessage ?? "Anthropic request failed");
  return {
    text: response.content.filter((part) => part.type === "text").map((part) => part.text).join("\n").trim(),
    status: refused ? "model refused the request" : response.stopReason === "length" ? "response truncated (max_tokens)" : undefined,
    usage: model && response.usage,
  };
}

function dataUri(file: MediaFile): string {
  return `data:${file.mimeType};base64,${file.data.toString("base64")}`;
}

async function callOpenAI(request: Request): Promise<Answer> {
  const { default: OpenAI, toFile } = await import("openai");
  const { api, apiKey, baseUrl, files, headers, modelId: model, prompt, routing, signal } = request;
  // The SDK injects global OpenAI headers even on third-party gateways. Use only Pi's credentials.
  const defaults: Record<string, string | null> = {};
  for (const line of process.env.OPENAI_CUSTOM_HEADERS?.split("\n") ?? []) {
    const colon = line.indexOf(":");
    if (colon > 0) defaults[line.slice(0, colon).trim().toLowerCase()] = null;
  }
  const client = new OpenAI({
    apiKey: apiKey ?? "pi-auth", adminAPIKey: null, organization: null, project: null,
    baseURL: baseUrl,
    defaultHeaders: { ...defaults, authorization: apiKey ? `Bearer ${apiKey}` : null, ...headers },
    maxRetries: 0,
  });

  if (api === "openrouter-images") {
    // Legacy gateways may return raw base64 without a media type, unlike Pi's image API.
    const refs = files.map((file) => ({ type: "image_url", image_url: { url: dataUri(file) } }));
    const result = await client.post<{ error?: { message?: string }; data?: { b64_json?: string }[] }>("/images", {
      body: { model, prompt, n: 1, ...routing, input_references: refs.length ? refs : undefined }, signal,
    });
    if (result.error) throw new Error(result.error.message || "Image provider returned an error");
    const image = result.data?.[0]?.b64_json?.replace(/^data:image\/[^;]+;base64,/, "");
    if (!image) throw new Error("Image provider returned no image");
    return { image };
  }
  if (request.generate) {
    const result = files.length
      ? await client.images.edit({
        model, prompt, image: await Promise.all(files.map((file) => toFile(file.data, file.name, { type: file.mimeType }))),
      }, { signal })
      : await client.images.generate({ model, prompt }, { signal });
    const image = result.data?.[0]?.b64_json;
    if (!image) throw new Error("Image provider returned no image");
    return { image };
  }
  return api === "openai-completions" ? chatCompletion(client, request) : responses(client, request);
}

async function chatCompletion(client: OpenAI, request: Request): Promise<Answer> {
  const content: OpenAI.Chat.Completions.ChatCompletionContentPart[] = [{ type: "text", text: request.prompt }];
  for (const file of request.files) {
    if (file.kind === "audio") {
      const extension = path.extname(file.name).slice(1).toLowerCase();
      // Compatible gateways support formats beyond the SDK's WAV/MP3 types.
      const format = (extension === "oga" ? "ogg" : extension) as "wav" | "mp3";
      content.push({ type: "input_audio", input_audio: { data: file.data.toString("base64"), format } });
    } else if (file.kind === "document") {
      content.push({ type: "file", file: { filename: file.name, file_data: dataUri(file) } });
    } else {
      content.push({ type: "image_url", image_url: { url: dataUri(file) } });
    }
  }
  const { choices, usage } = await client.chat.completions.create({
    model: request.modelId,
    messages: [{ role: "user", content }],
    ...request.routing,
    ...request.model?.samplingParams,
  }, { signal: request.signal });
  const first = choices[0];
  const status = first?.message.refusal ? "model refused the request"
    : first?.finish_reason === "length" ? "response truncated (length)"
    : first?.finish_reason === "content_filter" ? "response blocked by content filter" : undefined;
  return {
    text: choices.map(({ message }) => message.content ?? message.refusal ?? "").join("\n").trim(), status,
    usage: usage && price(request.model, usage.prompt_tokens, usage.completion_tokens, usage.prompt_tokens_details?.cached_tokens),
  };
}

async function responses(client: OpenAI, request: Request): Promise<Answer> {
  const content: OpenAI.Responses.ResponseInputContent[] = [{ type: "input_text", text: request.prompt }];
  for (const file of request.files) {
    content.push(file.kind === "document"
      ? { type: "input_file", filename: file.name, file_data: dataUri(file) }
      : { type: "input_image", detail: "auto", image_url: dataUri(file) });
  }
  // Sign in with ChatGPT accepts only unstored, streamed responses, streams events the SDK's stream helper rejects,
  // and leaves the output out of the final response.
  const stream = await client.responses.create({
    model: request.modelId,
    input: [{ role: "user", content }],
    store: false,
    stream: true,
    ...request.routing,
    ...request.model?.samplingParams,
  }, { signal: request.signal });
  const output: OpenAI.Responses.ResponseOutputItem[] = [];
  let response: OpenAI.Responses.Response | undefined;
  for await (const event of stream) {
    if (event.type === "error") throw new Error(event.message);
    if (event.type === "response.output_item.done") output.push(event.item);
    if ("response" in event && ["response.completed", "response.incomplete", "response.failed", "response.cancelled"].includes(event.type)) {
      response = event.response;
    }
  }
  if (!response) throw new Error("Responses stream ended without a response");
  const usage = response.usage && price(request.model, response.usage.input_tokens, response.usage.output_tokens, response.usage.input_tokens_details?.cached_tokens);
  // A failed stream may already have sent partial text. Never resolve it as a usable answer.
  if (response.status === "failed" || response.status === "cancelled") {
    const message = response.error?.message;
    return { error: `response ${response.status}${message ? ": " + message : ""}`, usage };
  }
  const parts = (output.length ? output : response.output ?? []).filter((item) => item.type === "message").flatMap((item) => item.content);
  const refusal = parts.find((part) => part.type === "refusal");
  const status = refusal
    ? "model refused the request"
    : response.status === "incomplete"
      ? `response incomplete (${response.incomplete_details?.reason ?? "unknown"})`
      : undefined;
  const text = parts.flatMap((part) => (part.type === "output_text" ? [part.text] : [])).join("");
  return { text: text || refusal?.refusal || "", status, usage };
}

async function callGoogle(request: Request): Promise<Answer> {
  const { FinishReason, GoogleGenAI, Modality, ResourceScope } = await import("@google/genai");
  const vertex = request.api === "google-vertex";
  const env = { ...process.env, ...request.env };
  const project = env.GOOGLE_CLOUD_PROJECT ?? env.GCLOUD_PROJECT;
  const location = env.GOOGLE_CLOUD_LOCATION;
  const baseUrl = request.baseUrl?.includes("{location}") ? undefined : request.baseUrl;
  const apiKey = request.apiKey ?? (vertex && baseUrl && (!project || !location) ? "pi-auth" : undefined);
  if (vertex && !baseUrl && !apiKey && !project) {
    throw new Error("Vertex requires GOOGLE_CLOUD_PROJECT or GCLOUD_PROJECT");
  }
  if (vertex && !baseUrl && !apiKey && !location) throw new Error("Vertex requires GOOGLE_CLOUD_LOCATION");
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
  const keyFilename = env.GOOGLE_APPLICATION_CREDENTIALS;
  const client = new GoogleGenAI({
    vertexai: vertex,
    ...(vertex && !apiKey
      ? { project, location, googleAuthOptions: keyFilename ? { keyFilename } : undefined }
      : { apiKey: apiKey ?? "pi-auth" }),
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
      ...(request.generate ? { responseModalities: [Modality.TEXT, Modality.IMAGE] } : {}),
      abortSignal: request.signal,
    },
  });
  const finishReason = response.candidates
    ?.map((candidate) => candidate.finishReason)
    .find((reason) => reason !== undefined && reason !== FinishReason.STOP && reason !== FinishReason.FINISH_REASON_UNSPECIFIED);
  const status = finishReason
    ? finishReason === FinishReason.MAX_TOKENS ? "response truncated (MAX_TOKENS)" : `response stopped early (${finishReason})`
    : response.promptFeedback?.blockReason ? `prompt blocked (${response.promptFeedback.blockReason})` : undefined;
  if (request.generate) {
    const parts = response.candidates?.flatMap((candidate) => candidate.content?.parts ?? []);
    const image = parts?.find((part) => part.inlineData?.data)?.inlineData?.data;
    if (!image) throw new Error(["Image provider returned no image", status, response.text?.trim()].filter(Boolean).join(": "));
    return { image };
  }
  const counts = response.usageMetadata;
  return {
    text: response.text?.trim() ?? "", status,
    usage: counts && price(request.model, counts.promptTokenCount ?? 0,
      (counts.candidatesTokenCount ?? 0) + (counts.thoughtsTokenCount ?? 0), counts.cachedContentTokenCount),
  };
}
