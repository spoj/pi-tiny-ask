import assert from "node:assert/strict";
import { mkdtemp, rm, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import path from "node:path";
import test, { type TestContext } from "node:test";
import { InMemoryCredentialStore, InMemoryModelsStore, type Credential } from "@earendil-works/pi-ai";
import { ModelRegistry, ModelRuntime, type ExtensionAPI, type ExtensionToolContext, type ToolDefinition } from "@earendil-works/pi-coding-agent";
import register from "../extensions/ask.ts";
import { anthropicResponse } from "./anthropic-response.ts";
import { responsesStream } from "./responses-stream.ts";

async function fixture(
  t: TestContext,
  providerId: string,
  credential: Credential = { type: "api_key", key: "test-key" },
  config?: Record<string, unknown>,
) {
  const cwd = await mkdtemp(path.join(tmpdir(), "tiny-ask-providers-"));
  t.after(() => rm(cwd, { recursive: true, force: true }));
  await writeFile(path.join(cwd, "photo.png"), "image");
  await writeFile(path.join(cwd, "report.pdf"), "pdf");
  const credentials = new InMemoryCredentialStore();
  await credentials.modify(providerId, async () => credential);
  const modelsPath = path.join(cwd, "models.json");
  if (config) await writeFile(modelsPath, JSON.stringify({ providers: { [providerId]: config } }));
  const runtime = await ModelRuntime.create({
    credentials, modelsPath, modelsStore: new InMemoryModelsStore(), refreshOnCreate: false,
  });
  const modelRegistry = new ModelRegistry(runtime);
  let tool!: ToolDefinition;
  register({ registerTool(definition: ToolDefinition) { tool = definition; } } as ExtensionAPI);
  const requests: Array<{ url: string; headers: Headers; body: any }> = [];
  t.mock.method(globalThis, "fetch", async (input: string | Request, init?: RequestInit) => {
    const request = new Request(input, init);
    const body = await request.json();
    requests.push({ url: request.url, headers: request.headers, body });
    if (request.url.endsWith("/responses")) return responsesStream();
    return body.stream ? anthropicResponse({ text: "ok" }) : Response.json({
      choices: [{ message: {
        content: "ok",
        ...(body.modalities ? { images: [{ image_url: { url: "data:image/png;base64,aW1hZ2U=" } }] } : {}),
      }, finish_reason: "stop" }],
      data: [{ b64_json: Buffer.from("image").toString("base64") }],
    });
  });
  return {
    runtime, modelRegistry, requests,
    run: (modelId: string, params: Record<string, unknown> = {}) => tool.execute("test", {
      model: `${providerId}/${modelId}`, prompt: "inspect these", ...params,
    }, undefined, undefined, { cwd, modelRegistry, sessionManager: { getSessionId: () => "test" } } as ExtensionToolContext),
  };
}

for (const modelId of ["claude-sonnet-4-6", "claude-opus-4-6"]) {
  test(`streams the catalog token limit for anthropic/${modelId}`, async (t) => {
    const { run, requests, modelRegistry } = await fixture(t, "anthropic");
    const model = modelRegistry.find("anthropic", modelId)!;
    assert.ok(model.maxTokens >= 64_000);
    const result = await run(modelId, { files: ["photo.png", "report.pdf"] });
    assert.equal(requests.length, 1);
    assert.equal(requests[0].url, "https://api.anthropic.com/v1/messages");
    assert.equal(requests[0].body.max_tokens, model.maxTokens);
    assert.equal(requests[0].body.stream, true);
    assert.deepEqual(requests[0].body.messages[0].content.map((block: any) => block.type), ["text", "image", "document"]);
    assert.deepEqual(result.content, [{ type: "text", text: "ok" }]);
  });
}

test("uses resolved Anthropic OAuth as bearer auth with the required identity", async (t) => {
  const token = "sk-ant-oat-test-token";
  const { run, requests, modelRegistry } = await fixture(t, "anthropic", {
    type: "oauth", access: token, refresh: "unused", expires: Date.now() + 3_600_000,
  });
  await run("claude-sonnet-4-6", { files: ["photo.png"] });
  // ask copies the Claude Code version that pi-ai keeps private, so compare it with Pi's own request.
  await modelRegistry.complete(modelRegistry.find("anthropic", "claude-sonnet-4-6")!, { messages: [{ role: "user", content: "hi", timestamp: 0 }] });
  assert.equal(requests[0].headers.get("user-agent"), requests[1].headers.get("user-agent"));
  assert.equal(requests[0].headers.get("authorization"), `Bearer ${token}`);
  assert.equal(requests[0].headers.get("x-api-key"), null);
  assert.match(requests[0].headers.get("anthropic-beta")!, /oauth-2025-04-20/);
  assert.match(requests[0].headers.get("user-agent")!, /^claude-cli\//);
  assert.equal(requests[0].body.system, "You are Claude Code, Anthropic's official CLI for Claude.");
});

test("sends Sign in with ChatGPT an unstored, streamed Responses request", async (t) => {
  const { run, requests } = await fixture(t, "openai", {
    type: "oauth", access: "chatgpt-access-token", refresh: "unused", expires: Date.now() + 3_600_000,
  });
  const result = await run("gpt-4o");
  assert.equal(requests[0].url, "https://api.openai.com/v1/responses");
  assert.equal(requests[0].headers.get("authorization"), "Bearer chatgpt-access-token");
  assert.equal(requests[0].body.store, false);
  assert.equal(requests[0].body.stream, true);
  assert.deepEqual(result.content, [{ type: "text", text: "ok" }]);
});

for (const api of ["openai-completions", "openai-responses"]) {
  test(`preserves configured OpenRouter routing for ${api}`, async (t) => {
    const routing = { only: ["google-ai-studio"], allow_fallbacks: false, data_collection: "deny", zdr: true };
    const { run, requests, runtime } = await fixture(t, "openrouter", undefined, {
      compat: { openRouterRouting: routing },
    });
    const model = runtime.getModels("openrouter").find((model) => model.api === "openai-completions")!;
    await run(model.id, { api, files: ["photo.png"] });
    assert.deepEqual(requests[0].body.provider, routing);
    assert.equal(requests[0].body.model, model.id);
  });

  test(`preserves configured OpenAI sampling parameters for ${api}`, async (t) => {
    const { run, requests } = await fixture(t, "openai", undefined, {
      modelOverrides: { "gpt-4o": { samplingParams: { temperature: 0.25, top_p: 0.8 } } },
    });
    await run("gpt-4o", { api });
    assert.equal(requests[0].body.temperature, 0.25);
    assert.equal(requests[0].body.top_p, 0.8);
  });
}

test("preserves OpenRouter routing with an Anthropic Messages override", async (t) => {
  const routing = { only: ["anthropic"], data_collection: "deny", zdr: true };
  const { run, requests, runtime } = await fixture(t, "openrouter", undefined, {
    baseUrl: "https://openrouter.ai/api", compat: { openRouterRouting: routing },
  });
  const model = runtime.getModels("openrouter")[0];
  await run(model.id, { api: "anthropic-messages" });
  assert.equal(requests[0].url, "https://openrouter.ai/api/v1/messages");
  assert.deepEqual(requests[0].body.provider, routing);
});

test("preserves configured Vercel gateway routing", async (t) => {
  const routing = { only: ["bedrock"], order: ["bedrock"] };
  const { run, requests, runtime } = await fixture(t, "vercel-ai-gateway", undefined, {
    compat: { vercelGatewayRouting: routing },
  });
  const model = runtime.getModels("vercel-ai-gateway")[0];
  assert.equal(model.api, "anthropic-messages");
  await run(model.id, { files: ["photo.png", "report.pdf"] });
  assert.equal(requests[0].url, "https://ai-gateway.vercel.sh/v1/messages");
  assert.deepEqual(requests[0].body.providerOptions, { gateway: routing });
});

test("uses Pi's OpenRouter chat image API for a dual-purpose model, unless api overrides it", async (t) => {
  const id = "google/gemini-3-pro-image";
  const { run, requests } = await fixture(t, "openrouter", undefined, {
    baseUrl: "https://gateway.test/v1", headers: { "x-gateway": "configured" },
    modelOverrides: { [id]: { samplingParams: { temperature: 0.2 } } },
  });
  const result = await run(id, { output: "out.png", files: ["photo.png"], aspectRatio: "4:3", size: "1K" });
  assert.deepEqual(result.content, [{ type: "text", text: "Image saved to out.png" }]);
  assert.equal(requests[0].url, "https://gateway.test/v1/chat/completions");
  assert.equal(requests[0].headers.get("x-gateway"), "configured");
  assert.deepEqual(requests[0].body, {
    model: id, stream: false, modalities: ["image", "text"], image_config: { aspect_ratio: "4:3", image_size: "1K" },
    messages: [{ role: "user", content: [
      { type: "text", text: "inspect these" },
      { type: "image_url", image_url: { url: "data:image/png;base64,aW1hZ2U=" } },
    ] }],
  });
  await run(id, { api: "openai-responses", output: "override.png" });
  assert.equal(requests[1].url, "https://gateway.test/v1/images/generations");
  await run(id);
  assert.equal(requests[2].body.modalities, undefined);
  assert.equal(requests[2].body.temperature, 0.2);
});

test("keeps gateway restrictions on OpenRouter chat images and refuses to guess for image-only IDs", async (t) => {
  const routing = { only: ["google-ai-studio"], data_collection: "deny", zdr: true };
  const { run, requests } = await fixture(t, "openrouter", undefined, { compat: { openRouterRouting: routing } });
  await run("google/gemini-3-pro-image", { output: "out.png" });
  assert.deepEqual(requests[0].body.provider, routing);
  await assert.rejects(run("bytedance-seed/seedream-4.5", { output: "out.png" }), /Register .* to resolve its gateway routing/);
  assert.equal(requests.length, 1);
});

test("does not redirect a custom OpenRouter image endpoint to a same-ID catalog model", async (t) => {
  const id = "google/gemini-3-pro-image";
  const { run, requests } = await fixture(t, "openrouter", undefined, {
    models: [{ id, baseUrl: "https://images.test/v1", headers: { "x-custom": "private" } }],
  });
  await run(id, { output: "out.png" });
  assert.equal(requests.length, 1);
  assert.equal(requests[0].url, "https://images.test/v1/images");
  assert.equal(requests[0].headers.get("x-custom"), "private");
});

test("preserves OpenRouter image routing without forwarding text sampling parameters", async (t) => {
  const routing = { only: ["bytedance"], allow_fallbacks: false, options: { bytedance: { seed: 123 } } };
  const { run, requests } = await fixture(t, "openrouter", undefined, {
    api: "openai-completions",
    compat: { openRouterRouting: routing },
    models: [{ id: "bytedance-seed/seedream-4.5", headers: { "x-image": "configured" }, samplingParams: { temperature: 0.25 } }],
  });
  await run("bytedance-seed/seedream-4.5", { output: "image.png" });
  assert.equal(requests[0].url, "https://openrouter.ai/api/v1/images");
  assert.equal(requests[0].headers.get("x-image"), "configured");
  assert.deepEqual(requests[0].body.provider, routing);
  assert.equal(requests[0].body.temperature, undefined);
});

test("rejects overrides that cannot preserve gateway routing before sending media", async (t) => {
  const { run, requests, runtime } = await fixture(t, "openrouter", undefined, {
    compat: { openRouterRouting: { only: ["google-ai-studio"], data_collection: "deny" } },
  });
  const model = runtime.getModels("openrouter")[0];
  for (const api of ["google-generative-ai", "google-vertex"]) {
    await assert.rejects(run(model.id, { api, files: ["missing.pdf"] }), /cannot preserve configured gateway routing/);
  }
  await assert.rejects(run(model.id, { api: "openai-responses", output: "image.png" }), /cannot preserve configured gateway routing/);
  await assert.rejects(run(model.id, { output: "image.png" }), /OpenRouter images do not support configured routing option: data_collection/);
  await assert.rejects(run("unknown-image-model", { output: "image.png" }), /Register .* to resolve its gateway routing/);
  await assert.rejects(run("unknown-text-model", { api: "openai-completions" }), /Register .* to resolve its gateway routing/);
  assert.equal(requests.length, 0);
});

test("allows unregistered OpenRouter image models when no routing is configured", async (t) => {
  const { run, requests } = await fixture(t, "openrouter");
  await run("unknown-image-model", { output: "image.png" });
  assert.equal(requests[0].url, "https://openrouter.ai/api/v1/images");
});
