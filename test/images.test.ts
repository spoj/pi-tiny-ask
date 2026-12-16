import assert from "node:assert/strict";
import { mkdtemp, readFile, rm, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import path from "node:path";
import test, { type TestContext } from "node:test";
import { setImmediate } from "node:timers/promises";
import { ModelRegistry, ModelRuntime, withFileMutationQueue, type ExtensionAPI, type ExtensionToolContext, type ToolDefinition } from "@earendil-works/pi-coding-agent";
import { InMemoryCredentialStore, InMemoryModelsStore } from "@earendil-works/pi-ai";
import register from "../extensions/ask.ts";

async function fixture(t: TestContext, providerId: string, modelId: string) {
  const cwd = await mkdtemp(path.join(tmpdir(), "tiny-ask-images-"));
  t.after(() => rm(cwd, { recursive: true, force: true }));
  const credentials = new InMemoryCredentialStore();
  await credentials.modify(providerId, async () => ({ type: "api_key", key: "test-key" }));
  const runtime = await ModelRuntime.create({
    credentials, modelsPath: null, modelsStore: new InMemoryModelsStore(), refreshOnCreate: false,
  });
  let tool!: ToolDefinition;
  register({ registerTool(definition: ToolDefinition) { tool = definition; } } as ExtensionAPI);
  const modelRegistry = new ModelRegistry(runtime);
  const ctx = { cwd, modelRegistry, sessionManager: { getSessionId: () => "session-123" } } as ExtensionToolContext;
  return {
    cwd, modelRegistry,
    run: (params: Record<string, unknown>, signal?: AbortSignal) => tool.execute("test", {
      model: `${providerId}/${modelId}`,
      prompt: "paint a tiny robot",
      ...params,
    }, signal, undefined, ctx),
  };
}

test("Pi uses OpenRouter /images for image-only models and keeps the billed cost", async (t) => {
  const { cwd, run } = await fixture(t, "openrouter", "bytedance-seed/seedream-4.5");
  await writeFile(path.join(cwd, "ref.png"), "ref");
  const requests: Request[] = [];
  t.mock.method(globalThis, "fetch", async (input: URL, init: RequestInit) => {
    requests.push(new Request(input, init));
    return Response.json({
      data: [{ b64_json: "cGFpbnQ=", media_type: "image/png" }],
      usage: { prompt_tokens: 7, completion_tokens: 12, completion_tokens_details: { image_tokens: 10 }, cost: 0.04 },
    });
  });

  const result = await run({ files: ["@ref.png"], output: "generated/out.png", aspectRatio: "16:9", size: "2K" });
  assert.equal(requests.length, 1);
  assert.equal(requests[0].url, "https://openrouter.ai/api/v1/images");
  assert.equal(requests[0].headers.get("authorization"), "Bearer test-key");
  assert.deepEqual(await requests[0].json(), {
    model: "bytedance-seed/seedream-4.5", prompt: "paint a tiny robot", response_format: "b64_json",
    aspect_ratio: "16:9", resolution: "2K",
    input_references: [{ type: "image_url", image_url: { url: "data:image/png;base64,cmVm" } }],
  });
  assert.equal(await readFile(path.join(cwd, "generated/out.png"), "utf8"), "paint");
  assert.deepEqual(result.content, [{ type: "text", text: "Image saved to generated/out.png" }]);
  assert.deepEqual(result.structuredContent, { text: "", output: "generated/out.png" });
  assert.equal(result.usage?.totalTokens, 19);
  assert.equal(result.usage?.imageOutput, 10);
  assert.equal(result.usage?.cost.total, 0.04);
  assert.equal(result.usage?.cost.totalFromProvider, true);
});

test("Pi image requests pass the session and signal and never save failed or text-only results", async (t) => {
  const { cwd, run, modelRegistry } = await fixture(t, "radius", "gemini-3-pro-image");
  const controller = new AbortController();
  const output = "out.png";
  await writeFile(path.join(cwd, output), "original");
  t.mock.method(globalThis, "fetch", async () => assert.fail("unexpected fallback request"));
  let calls = 0;
  const generate: ModelRegistry["generateImages"] = async (model, context, options) => {
    assert.equal(model.api, "pi-image");
    assert.deepEqual(context.input, [{ type: "text", text: "paint a tiny robot" }]);
    assert.equal(options?.sessionId, "session-123");
    assert.equal(options?.signal, controller.signal);
    assert.equal(options?.maxRetries, 0);
    const info = { provider: model.provider, api: model.api, model: model.id, timestamp: 0 };
    return ++calls === 1 ? {
      ...info, stopReason: "error", errorMessage: "service unavailable",
      output: [{ type: "image", mimeType: "image/png", data: "cGFydGlhbA==" }],
      usage: { input: 3, output: 0, totalTokens: 3, cacheRead: 0, cacheWrite: 0, cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0, total: 0 } },
    } : {
      ...info, stopReason: "stop", output: [{ type: "text", text: "I couldn't draw that." }],
    };
  };
  t.mock.method(modelRegistry, "generateImages", generate);
  const failed = await run({ output }, controller.signal);
  assert.equal(failed.isError, true);
  assert.equal(failed.structuredContent, undefined); // keep failed calls as rejections in codemode
  assert.equal(failed.usage?.totalTokens, 3);
  assert.deepEqual(failed.content, [{ type: "text", text: "Image generation error: service unavailable" }]);
  const empty = await run({ output }, controller.signal);
  assert.equal(empty.isError, true);
  assert.deepEqual(empty.content, [{ type: "text", text: "Image provider returned no image: I couldn't draw that." }]);
  controller.abort();
  await assert.rejects(run({ output }, controller.signal), /abort/i);
  assert.equal(calls, 2);
  assert.equal(await readFile(path.join(cwd, output), "utf8"), "original");
});

test("cancelling a queued image save preserves the existing file", async (t) => {
  const { cwd, run, modelRegistry } = await fixture(t, "radius", "gemini-3-pro-image");
  const controller = new AbortController();
  const output = path.join(cwd, "out.png");
  await writeFile(output, "original");
  const generate: ModelRegistry["generateImages"] = async (model) => ({
    provider: model.provider, api: model.api, model: model.id, timestamp: 0,
    stopReason: "stop", output: [{ type: "image", mimeType: "image/png", data: "cGFpbnQ=" }],
  });
  const generation = t.mock.method(modelRegistry, "generateImages", generate);

  let pending!: ReturnType<typeof run>;
  await withFileMutationQueue(output, async () => {
    pending = run({ output }, controller.signal);
    // Let the in-memory generation finish while we hold the destination's queue.
    await setImmediate();
    assert.equal(generation.mock.callCount(), 1);
    controller.abort();
  });
  await assert.rejects(pending, /abort/i);
  assert.equal(await readFile(output, "utf8"), "original");
});

test("rejects unsupported image inputs and options before a request", async (t) => {
  const { run } = await fixture(t, "openrouter", "recraft/recraft-v2");
  const fetch = t.mock.method(globalThis, "fetch", async () => assert.fail("unexpected request"));
  await assert.rejects(run({ files: ["missing.png"], output: "out.png" }), /does not support reference images/);
  await assert.rejects(run({ model: "openrouter/google/gemini-2.5-flash-image", files: ["missing.pdf"], output: "out.png" }), /does not support document/);
  await assert.rejects(run({ output: "out.png", api: "openai-completions", size: "1K" }), /require output and a registered/);
  assert.equal(fetch.mock.callCount(), 0);
});

test("Google image generation saves inline output", async (t) => {
  const image = Buffer.from("google-image");
  const { cwd, run } = await fixture(t, "google", "gemini-3.1-flash-image");
  let request!: Request;
  let body: any;
  t.mock.method(globalThis, "fetch", async (input: string | Request, init?: RequestInit) => {
    request = new Request(input, init);
    body = await request.clone().json();
    return Response.json({
      candidates: [{
        content: { role: "model", parts: [{ inlineData: { mimeType: "image/png", data: image.toString("base64") } }] },
        finishReason: "STOP",
      }],
    });
  });

  const result = await run({ output: "generated/google.png" });

  assert.match(request.url, /^https:\/\/generativelanguage\.googleapis\.com\/v1beta\/models\/gemini-3\.1-flash-image:generateContent/);
  assert.equal(request.headers.get("x-goog-api-key"), "test-key");
  assert.deepEqual(body.generationConfig.responseModalities, ["TEXT", "IMAGE"]);
  assert.deepEqual(await readFile(path.join(cwd, "generated/google.png")), image);
  assert.equal((result.content[0] as { text: string }).text, "Image saved to generated/google.png");
});

test("Google image generation reports why no image came back", async (t) => {
  const { run } = await fixture(t, "google", "gemini-3.1-flash-image");
  t.mock.method(globalThis, "fetch", async () => Response.json({
    candidates: [{ content: { role: "model", parts: [{ text: "I can't draw that." }] }, finishReason: "IMAGE_SAFETY" }],
  }));

  await assert.rejects(
    run({ output: "blocked.png" }),
    { message: "Image provider returned no image: response stopped early (IMAGE_SAFETY): I can't draw that." },
  );
});

test("Google Vertex image generation uses API-key auth and saves inline output", async (t) => {
  const image = Buffer.from("vertex-image");
  const { cwd, run } = await fixture(t, "google-vertex", "gemini-3.1-flash-image");
  let request!: Request;
  t.mock.method(globalThis, "fetch", async (input: string | Request, init?: RequestInit) => {
    request = new Request(input, init);
    return Response.json({
      candidates: [{
        content: { role: "model", parts: [{ inlineData: { mimeType: "image/png", data: image.toString("base64") } }] },
        finishReason: "STOP",
      }],
    });
  });

  await run({ output: "vertex.png" });

  assert.match(request.url, /^https:\/\/aiplatform\.googleapis\.com\/v1\/publishers\/google\/models\/gemini-3\.1-flash-image:generateContent/);
  assert.equal(request.headers.get("x-goog-api-key"), "test-key");
  assert.equal(request.headers.get("authorization"), null);
  assert.deepEqual(await readFile(path.join(cwd, "vertex.png")), image);
});

test("OpenAI reference-image edits use multipart FormData", async (t) => {
  const reference = Buffer.from("reference-image");
  const generated = Buffer.from("edited-image");
  const { cwd, run } = await fixture(t, "openai", "gpt-image-2");
  await writeFile(path.join(cwd, "reference.png"), reference);
  let request!: Request;
  let sentFormData = false;
  let form!: FormData;
  t.mock.method(globalThis, "fetch", async (input: string | Request, init?: RequestInit) => {
    if (input === "data:,") return new Response();
    sentFormData = init?.body instanceof FormData;
    request = new Request(input, init);
    form = await request.clone().formData();
    return Response.json({ data: [{ b64_json: generated.toString("base64") }] });
  });

  await run({ files: ["reference.png"], output: "edited.png" });

  assert.equal(request.url, "https://api.openai.com/v1/images/edits");
  assert.equal(sentFormData, true);
  assert.match(request.headers.get("content-type") ?? "", /^multipart\/form-data; boundary=/);
  assert.equal(form.get("model"), "gpt-image-2");
  assert.equal(form.get("prompt"), "paint a tiny robot");
  const uploaded = form.get("image[]");
  assert.ok(uploaded instanceof File);
  assert.equal(uploaded.name, "reference.png");
  assert.equal(uploaded.type, "image/png");
  assert.deepEqual(Buffer.from(await uploaded.arrayBuffer()), reference);
  assert.deepEqual(await readFile(path.join(cwd, "edited.png")), generated);
});
