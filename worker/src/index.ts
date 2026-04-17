/**
 * Clicky Proxy Worker
 *
 * Proxies requests to Anthropic Claude, AWS Bedrock, AWS Polly, and ElevenLabs so the app never
 * ships with raw API keys. Keys are stored as Cloudflare secrets.
 *
 * Routes:
 *   POST /chat  → Anthropic Messages API or AWS Bedrock (model/provider selected)
 *   POST /tts   → AWS Polly TTS API (default) with ElevenLabs fallback
 */

import { AwsClient } from "aws4fetch";

interface Env {
  ANTHROPIC_API_KEY: string;
  ELEVENLABS_API_KEY?: string;
  ELEVENLABS_VOICE_ID?: string;
  ASSEMBLYAI_API_KEY: string;
  AWS_ACCESS_KEY_ID?: string;
  AWS_SECRET_ACCESS_KEY?: string;
  AWS_SESSION_TOKEN?: string;
  AWS_REGION?: string;
  BEDROCK_MODEL_ID?: string;
  POLLY_VOICE_ID?: string;
  POLLY_ENGINE?: string;
}

type ChatProvider = "anthropic" | "bedrock";

interface ChatRequestBody {
  provider?: ChatProvider | string;
  anthropic_beta?: string | string[];
  model?: string;
  max_tokens?: number;
  stream?: boolean;
  system?: string;
  messages?: unknown[];
  [key: string]: unknown;
}

interface TTSRequestBody {
  text?: unknown;
  [key: string]: unknown;
}

const BEDROCK_MODEL_PREFIX = "bedrock:";
const BEDROCK_ANTHROPIC_VERSION = "bedrock-2023-05-31";
const DEFAULT_AWS_REGION = "us-east-1";
const DEFAULT_POLLY_VOICE_ID = "Joanna";
const DEFAULT_POLLY_ENGINE = "neural";

export default {
  async fetch(request: Request, env: Env): Promise<Response> {
    const url = new URL(request.url);

    if (request.method !== "POST") {
      return new Response("Method not allowed", { status: 405 });
    }

    try {
      if (url.pathname === "/chat") {
        return await handleChat(request, env);
      }

      if (url.pathname === "/tts") {
        return await handleTTS(request, env);
      }

      if (url.pathname === "/transcribe-token") {
        return await handleTranscribeToken(env);
      }
    } catch (error) {
      console.error(`[${url.pathname}] Unhandled error:`, error);
      return new Response(
        JSON.stringify({ error: String(error) }),
        { status: 500, headers: { "content-type": "application/json" } }
      );
    }

    return new Response("Not found", { status: 404 });
  },
};

async function handleChat(request: Request, env: Env): Promise<Response> {
  let chatRequestBody: ChatRequestBody;
  try {
    chatRequestBody = await request.json() as ChatRequestBody;
  } catch {
    return new Response(
      JSON.stringify({ error: "Invalid JSON body for /chat" }),
      { status: 400, headers: { "content-type": "application/json" } }
    );
  }

  if (shouldUseBedrock(chatRequestBody)) {
    return await handleBedrockChat(chatRequestBody, env);
  }

  return await forwardAnthropicChat(chatRequestBody, env);
}

function shouldUseBedrock(chatRequestBody: ChatRequestBody): boolean {
  if (chatRequestBody.provider === "bedrock") {
    return true;
  }

  return typeof chatRequestBody.model === "string"
    && chatRequestBody.model.startsWith(BEDROCK_MODEL_PREFIX);
}

async function forwardAnthropicChat(
  chatRequestBody: ChatRequestBody,
  env: Env,
): Promise<Response> {
  const {
    provider: _ignoredProvider,
    anthropic_beta: anthropicBetaHeader,
    ...anthropicRequestBody
  } = chatRequestBody;
  const serializedRequestBody = JSON.stringify(anthropicRequestBody);

  const anthropicHeaders: Record<string, string> = {
    "x-api-key": env.ANTHROPIC_API_KEY,
    "anthropic-version": "2023-06-01",
    "content-type": "application/json",
  };

  const anthropicBetaHeaderValue = resolveAnthropicBetaHeaderValue(anthropicBetaHeader);
  if (anthropicBetaHeaderValue !== null) {
    anthropicHeaders["anthropic-beta"] = anthropicBetaHeaderValue;
  }

  const response = await fetch("https://api.anthropic.com/v1/messages", {
    method: "POST",
    headers: anthropicHeaders,
    body: serializedRequestBody,
  });

  if (!response.ok) {
    const errorBody = await response.text();
    console.error(`[/chat] Anthropic API error ${response.status}: ${errorBody}`);
    return new Response(errorBody, {
      status: response.status,
      headers: { "content-type": "application/json" },
    });
  }

  return new Response(response.body, {
    status: response.status,
    headers: {
      "content-type": response.headers.get("content-type") || "text/event-stream",
      "cache-control": "no-cache",
    },
  });
}

async function handleBedrockChat(
  chatRequestBody: ChatRequestBody,
  env: Env,
): Promise<Response> {
  if (!env.AWS_ACCESS_KEY_ID || !env.AWS_SECRET_ACCESS_KEY) {
    return new Response(
      JSON.stringify({
        error: "Bedrock credentials missing. Set AWS_ACCESS_KEY_ID and AWS_SECRET_ACCESS_KEY as Worker secrets.",
      }),
      { status: 500, headers: { "content-type": "application/json" } }
    );
  }

  const awsRegion = env.AWS_REGION || DEFAULT_AWS_REGION;
  const bedrockModelId = resolveBedrockModelID(chatRequestBody, env);
  if (!bedrockModelId) {
    return new Response(
      JSON.stringify({
        error: "Bedrock model not provided. Use model 'bedrock:<model-id>' or set provider='bedrock' with model/BEDROCK_MODEL_ID.",
      }),
      { status: 400, headers: { "content-type": "application/json" } }
    );
  }

  const bedrockMessages = Array.isArray(chatRequestBody.messages)
    ? chatRequestBody.messages
    : [];
  const shouldStreamResponse = chatRequestBody.stream === true;

  const bedrockRequestBody: Record<string, unknown> = {
    anthropic_version: BEDROCK_ANTHROPIC_VERSION,
    max_tokens: typeof chatRequestBody.max_tokens === "number" ? chatRequestBody.max_tokens : 1024,
    messages: bedrockMessages,
  };

  const bedrockAnthropicBetaValues = resolveBedrockAnthropicBetaValues(chatRequestBody.anthropic_beta);
  if (bedrockAnthropicBetaValues.length > 0) {
    bedrockRequestBody.anthropic_beta = bedrockAnthropicBetaValues;
  }

  if (Array.isArray(chatRequestBody.tools)) {
    bedrockRequestBody.tools = chatRequestBody.tools;
  }

  if (typeof chatRequestBody.system === "string" && chatRequestBody.system.trim().length > 0) {
    bedrockRequestBody.system = chatRequestBody.system;
  }

  const awsClient = new AwsClient({
    accessKeyId: env.AWS_ACCESS_KEY_ID,
    secretAccessKey: env.AWS_SECRET_ACCESS_KEY,
    sessionToken: env.AWS_SESSION_TOKEN,
  });

  const invokePath = shouldStreamResponse
    ? "invoke-with-response-stream"
    : "invoke";
  const invokeURL = `https://bedrock-runtime.${awsRegion}.amazonaws.com/model/${encodeURIComponent(bedrockModelId)}/${invokePath}`;

  const response = await awsClient.fetch(invokeURL, {
    method: "POST",
    headers: {
      "content-type": "application/json",
      accept: shouldStreamResponse
        ? "application/vnd.amazon.eventstream"
        : "application/json",
    },
    body: JSON.stringify(bedrockRequestBody),
    aws: {
      service: "bedrock",
      region: awsRegion,
    },
  });

  if (!response.ok) {
    const errorBody = await response.text();
    console.error(`[/chat] Bedrock API error ${response.status}: ${errorBody}`);
    return new Response(errorBody, {
      status: response.status,
      headers: { "content-type": "application/json" },
    });
  }

  if (shouldStreamResponse) {
    if (!response.body) {
      return new Response(
        JSON.stringify({ error: "Bedrock stream returned an empty body." }),
        { status: 502, headers: { "content-type": "application/json" } }
      );
    }

    return new Response(buildSSEFromBedrockEventStream(response.body), {
      status: 200,
      headers: {
        "content-type": "text/event-stream",
        "cache-control": "no-cache",
      },
    });
  }

  const bedrockResponsePayload = await response.json() as unknown;
  const anthropicShapedResponse = buildAnthropicShapedBedrockResponse(
    bedrockResponsePayload,
    bedrockModelId,
  );

  return new Response(JSON.stringify(anthropicShapedResponse), {
    status: 200,
    headers: { "content-type": "application/json" },
  });
}

function resolveBedrockModelID(
  chatRequestBody: ChatRequestBody,
  env: Env,
): string | null {
  if (typeof chatRequestBody.model === "string") {
    if (chatRequestBody.model.startsWith(BEDROCK_MODEL_PREFIX)) {
      const trimmedModelId = chatRequestBody.model
        .slice(BEDROCK_MODEL_PREFIX.length)
        .trim();

      return trimmedModelId.length > 0 ? trimmedModelId : null;
    }

    const trimmedModelId = chatRequestBody.model.trim();
    if (trimmedModelId.length > 0 && chatRequestBody.provider === "bedrock") {
      return trimmedModelId;
    }
  }

  const fallbackModelId = env.BEDROCK_MODEL_ID?.trim();
  return fallbackModelId && fallbackModelId.length > 0 ? fallbackModelId : null;
}

function resolveAnthropicBetaHeaderValue(
  anthropicBetaHeader: ChatRequestBody["anthropic_beta"],
): string | null {
  if (typeof anthropicBetaHeader === "string") {
    const trimmedBetaHeader = anthropicBetaHeader.trim();
    return trimmedBetaHeader.length > 0 ? trimmedBetaHeader : null;
  }

  if (Array.isArray(anthropicBetaHeader)) {
    for (const betaHeaderEntry of anthropicBetaHeader) {
      if (typeof betaHeaderEntry !== "string") {
        continue;
      }

      const trimmedBetaHeaderEntry = betaHeaderEntry.trim();
      if (trimmedBetaHeaderEntry.length > 0) {
        return trimmedBetaHeaderEntry;
      }
    }
  }

  return null;
}

function resolveBedrockAnthropicBetaValues(
  anthropicBetaHeader: ChatRequestBody["anthropic_beta"],
): string[] {
  if (typeof anthropicBetaHeader === "string") {
    const trimmedBetaHeader = anthropicBetaHeader.trim();
    return trimmedBetaHeader.length > 0 ? [trimmedBetaHeader] : [];
  }

  if (Array.isArray(anthropicBetaHeader)) {
    const normalizedValues = anthropicBetaHeader
      .filter((candidateValue): candidateValue is string => typeof candidateValue === "string")
      .map((candidateValue) => candidateValue.trim())
      .filter((candidateValue) => candidateValue.length > 0);

    return [...new Set(normalizedValues)];
  }

  return [];
}

function buildAnthropicShapedBedrockResponse(
  payload: unknown,
  bedrockModelId: string,
): Record<string, unknown> {
  const payloadRecord = payload && typeof payload === "object"
    ? payload as Record<string, unknown>
    : {};

  const contentBlocks = extractBedrockContentBlocks(payloadRecord);
  const normalizedContentBlocks = contentBlocks.length > 0
    ? contentBlocks
    : [
      {
        type: "text",
        text: extractAssistantTextFromBedrockPayload(payloadRecord),
      },
    ];

  const shapedResponse: Record<string, unknown> = {
    id: typeof payloadRecord.id === "string" ? payloadRecord.id : "bedrock-proxy-response",
    type: "message",
    role: "assistant",
    model: bedrockModelId,
    content: normalizedContentBlocks,
  };

  if (typeof payloadRecord.stop_reason === "string") {
    shapedResponse.stop_reason = payloadRecord.stop_reason;
  }

  if (payloadRecord.usage && typeof payloadRecord.usage === "object") {
    shapedResponse.usage = payloadRecord.usage;
  }

  return shapedResponse;
}

function extractBedrockContentBlocks(payloadRecord: Record<string, unknown>): unknown[] {
  const directContentBlocks = payloadRecord.content;
  if (Array.isArray(directContentBlocks) && directContentBlocks.length > 0) {
    return directContentBlocks;
  }

  const outputPayload = payloadRecord.output;
  if (outputPayload && typeof outputPayload === "object") {
    const outputMessage = (outputPayload as Record<string, unknown>).message;
    if (outputMessage && typeof outputMessage === "object") {
      const outputContentBlocks = (outputMessage as Record<string, unknown>).content;
      if (Array.isArray(outputContentBlocks) && outputContentBlocks.length > 0) {
        return outputContentBlocks;
      }
    }
  }

  return [];
}

function extractAssistantTextFromBedrockPayload(payload: unknown): string {
  if (!payload || typeof payload !== "object") {
    return "";
  }

  const payloadRecord = payload as Record<string, unknown>;
  const extractedTextChunks: string[] = [];

  const directContentBlocks = payloadRecord.content;
  if (Array.isArray(directContentBlocks)) {
    for (const contentBlock of directContentBlocks) {
      if (
        contentBlock
        && typeof contentBlock === "object"
        && (contentBlock as Record<string, unknown>).type === "text"
        && typeof (contentBlock as Record<string, unknown>).text === "string"
      ) {
        extractedTextChunks.push((contentBlock as Record<string, string>).text);
      }
    }
  }

  const output = payloadRecord.output;
  if (output && typeof output === "object") {
    const outputMessage = (output as Record<string, unknown>).message;
    if (outputMessage && typeof outputMessage === "object") {
      const outputContentBlocks = (outputMessage as Record<string, unknown>).content;
      if (Array.isArray(outputContentBlocks)) {
        for (const contentBlock of outputContentBlocks) {
          if (
            contentBlock
            && typeof contentBlock === "object"
            && (contentBlock as Record<string, unknown>).type === "text"
            && typeof (contentBlock as Record<string, unknown>).text === "string"
          ) {
            extractedTextChunks.push((contentBlock as Record<string, string>).text);
          }
        }
      }
    }
  }

  if (typeof payloadRecord.completion === "string") {
    extractedTextChunks.push(payloadRecord.completion);
  }

  if (typeof payloadRecord.outputText === "string") {
    extractedTextChunks.push(payloadRecord.outputText);
  }

  return extractedTextChunks.join("");
}

function buildSSETextDeltaPayload(assistantText: string): string {
  const textDeltaEvent = {
    type: "content_block_delta",
    index: 0,
    delta: {
      type: "text_delta",
      text: assistantText,
    },
  };

  return `data: ${JSON.stringify(textDeltaEvent)}\n\ndata: [DONE]\n\n`;
}

function buildSSEFromBedrockEventStream(
  bedrockEventStream: ReadableStream<Uint8Array>,
): ReadableStream<Uint8Array> {
  const textEncoder = new TextEncoder();
  const textDecoder = new TextDecoder();
  const parser = new AWSEventStreamParser();

  return new ReadableStream<Uint8Array>({
    async start(controller) {
      const reader = bedrockEventStream.getReader();

      try {
        while (true) {
          const { done, value } = await reader.read();
          if (done) {
            break;
          }

          if (!value || value.length === 0) {
            continue;
          }

          const payloadFrames = parser.push(value);
          for (const payloadFrame of payloadFrames) {
            const eventPayloads = decodeBedrockEventPayload(payloadFrame, textDecoder);
            for (const eventPayload of eventPayloads) {
              controller.enqueue(
                textEncoder.encode(`data: ${JSON.stringify(eventPayload)}\n\n`)
              );
            }
          }
        }

        controller.enqueue(textEncoder.encode("data: [DONE]\n\n"));
        controller.close();
      } catch (error) {
        controller.error(error);
      } finally {
        reader.releaseLock();
      }
    },
  });
}

function decodeBedrockEventPayload(
  payloadFrame: Uint8Array,
  textDecoder: TextDecoder,
): Record<string, unknown>[] {
  const payloadText = textDecoder.decode(payloadFrame).trim();
  if (!payloadText) {
    return [];
  }

  let parsedPayload: unknown;
  try {
    parsedPayload = JSON.parse(payloadText);
  } catch {
    return [];
  }

  return extractAnthropicEventsFromBedrockPayload(parsedPayload, textDecoder);
}

function extractAnthropicEventsFromBedrockPayload(
  payload: unknown,
  textDecoder: TextDecoder,
): Record<string, unknown>[] {
  if (!payload || typeof payload !== "object") {
    return [];
  }

  const payloadRecord = payload as Record<string, unknown>;
  if (typeof payloadRecord.type === "string") {
    return [payloadRecord];
  }

  const chunkContainer = payloadRecord.chunk;
  if (chunkContainer && typeof chunkContainer === "object") {
    const chunkRecord = chunkContainer as Record<string, unknown>;
    const chunkBytes = chunkRecord.bytes;
    if (typeof chunkBytes === "string") {
      const decodedEvents = decodeBedrockChunkBytes(chunkBytes, textDecoder);
      if (decodedEvents.length > 0) {
        return decodedEvents;
      }
    }
  }

  const rootBytes = payloadRecord.bytes;
  if (typeof rootBytes === "string") {
    return decodeBedrockChunkBytes(rootBytes, textDecoder);
  }

  const modelStreamError = payloadRecord.modelStreamErrorException;
  if (modelStreamError && typeof modelStreamError === "object") {
    return [{ type: "error", error: modelStreamError as Record<string, unknown> }];
  }

  const internalServerError = payloadRecord.internalServerException;
  if (internalServerError && typeof internalServerError === "object") {
    return [{ type: "error", error: internalServerError as Record<string, unknown> }];
  }

  const validationError = payloadRecord.validationException;
  if (validationError && typeof validationError === "object") {
    return [{ type: "error", error: validationError as Record<string, unknown> }];
  }

  const throttlingError = payloadRecord.throttlingException;
  if (throttlingError && typeof throttlingError === "object") {
    return [{ type: "error", error: throttlingError as Record<string, unknown> }];
  }

  return [];
}

function decodeBedrockChunkBytes(
  base64Chunk: string,
  textDecoder: TextDecoder,
): Record<string, unknown>[] {
  let decodedChunkBytes: Uint8Array;
  try {
    decodedChunkBytes = base64ToBytes(base64Chunk);
  } catch {
    return [];
  }

  const decodedChunkText = textDecoder.decode(decodedChunkBytes).trim();
  if (!decodedChunkText) {
    return [];
  }

  try {
    const parsedChunkPayload = JSON.parse(decodedChunkText) as unknown;
    if (parsedChunkPayload && typeof parsedChunkPayload === "object") {
      const parsedChunkRecord = parsedChunkPayload as Record<string, unknown>;
      if (typeof parsedChunkRecord.type === "string") {
        return [parsedChunkRecord];
      }
    }
  } catch {
    return [];
  }

  return [];
}

function base64ToBytes(base64Input: string): Uint8Array {
  const binaryText = atob(base64Input);
  const outputBytes = new Uint8Array(binaryText.length);
  for (let byteIndex = 0; byteIndex < binaryText.length; byteIndex += 1) {
    outputBytes[byteIndex] = binaryText.charCodeAt(byteIndex);
  }

  return outputBytes;
}

class AWSEventStreamParser {
  private buffer: Uint8Array = new Uint8Array(0);

  push(chunk: Uint8Array): Uint8Array[] {
    this.buffer = appendUint8Arrays(this.buffer, chunk) as Uint8Array;
    const parsedPayloadFrames: Uint8Array[] = [];

    while (this.buffer.length >= 12) {
      const totalLength = readUInt32BE(this.buffer, 0);
      if (totalLength < 16) {
        this.buffer = new Uint8Array(0);
        return parsedPayloadFrames;
      }

      if (this.buffer.length < totalLength) {
        break;
      }

      const headersLength = readUInt32BE(this.buffer, 4);
      const payloadStartOffset = 12 + headersLength;
      const payloadEndOffset = totalLength - 4;

      if (payloadStartOffset <= payloadEndOffset && payloadEndOffset <= totalLength) {
        parsedPayloadFrames.push(this.buffer.slice(payloadStartOffset, payloadEndOffset));
      }

      this.buffer = this.buffer.slice(totalLength);
    }

    return parsedPayloadFrames;
  }
}

function appendUint8Arrays(first: Uint8Array, second: Uint8Array): Uint8Array {
  const combined = new Uint8Array(first.length + second.length);
  combined.set(first, 0);
  combined.set(second, first.length);
  return combined;
}

function readUInt32BE(bytes: Uint8Array, startOffset: number): number {
  return (
    (bytes[startOffset] << 24)
    | (bytes[startOffset + 1] << 16)
    | (bytes[startOffset + 2] << 8)
    | bytes[startOffset + 3]
  ) >>> 0;
}

async function handleTranscribeToken(env: Env): Promise<Response> {
  const response = await fetch(
    "https://streaming.assemblyai.com/v3/token?expires_in_seconds=480",
    {
      method: "GET",
      headers: {
        authorization: env.ASSEMBLYAI_API_KEY,
      },
    }
  );

  if (!response.ok) {
    const errorBody = await response.text();
    console.error(`[/transcribe-token] AssemblyAI token error ${response.status}: ${errorBody}`);
    return new Response(errorBody, {
      status: response.status,
      headers: { "content-type": "application/json" },
    });
  }

  const data = await response.text();
  return new Response(data, {
    status: 200,
    headers: { "content-type": "application/json" },
  });
}

async function handleTTS(request: Request, env: Env): Promise<Response> {
  let ttsRequestBody: TTSRequestBody;
  try {
    ttsRequestBody = await request.json() as TTSRequestBody;
  } catch {
    return new Response(
      JSON.stringify({ error: "Invalid JSON body for /tts" }),
      { status: 400, headers: { "content-type": "application/json" } }
    );
  }

  const textToSpeak = resolveTextToSpeak(ttsRequestBody);
  if (!textToSpeak) {
    return new Response(
      JSON.stringify({ error: "Missing required 'text' field for /tts" }),
      { status: 400, headers: { "content-type": "application/json" } }
    );
  }

  let pollyErrorBody: string | null = null;
  let pollyErrorStatus: number | null = null;

  if (hasPollyCredentials(env)) {
    const pollyResponse = await synthesizeWithPolly(textToSpeak, env);
    if (pollyResponse.ok) {
      return pollyResponse;
    }

    pollyErrorBody = await pollyResponse.text();
    pollyErrorStatus = pollyResponse.status;
    console.error(`[/tts] Polly API error ${pollyResponse.status}: ${pollyErrorBody}`);
  }

  if (hasElevenLabsConfiguration(env)) {
    const elevenLabsResponse = await synthesizeWithElevenLabs(ttsRequestBody, env);
    if (elevenLabsResponse.ok) {
      return elevenLabsResponse;
    }

    const elevenLabsErrorBody = await elevenLabsResponse.text();
    console.error(`[/tts] ElevenLabs API error ${elevenLabsResponse.status}: ${elevenLabsErrorBody}`);
    return new Response(elevenLabsErrorBody, {
      status: elevenLabsResponse.status,
      headers: {
        "content-type": "application/json",
        "x-tts-provider": "elevenlabs",
      },
    });
  }

  if (pollyErrorBody !== null && pollyErrorStatus !== null) {
    return new Response(pollyErrorBody, {
      status: pollyErrorStatus,
      headers: {
        "content-type": "application/json",
        "x-tts-provider": "polly",
      },
    });
  }

  return new Response(
    JSON.stringify({
      error: "No TTS provider configured. Add AWS credentials for Polly or ElevenLabs secrets as fallback.",
    }),
    { status: 500, headers: { "content-type": "application/json" } }
  );
}

function hasPollyCredentials(env: Env): boolean {
  return Boolean(env.AWS_ACCESS_KEY_ID && env.AWS_SECRET_ACCESS_KEY);
}

function hasElevenLabsConfiguration(env: Env): boolean {
  return Boolean(env.ELEVENLABS_API_KEY && env.ELEVENLABS_VOICE_ID);
}

function resolveTextToSpeak(ttsRequestBody: TTSRequestBody): string | null {
  if (typeof ttsRequestBody.text !== "string") {
    return null;
  }

  const trimmedText = ttsRequestBody.text.trim();
  return trimmedText.length > 0 ? trimmedText : null;
}

function resolvePollyEngine(env: Env): string {
  const configuredEngine = env.POLLY_ENGINE?.trim().toLowerCase();
  if (
    configuredEngine === "standard"
    || configuredEngine === "neural"
    || configuredEngine === "long-form"
    || configuredEngine === "generative"
  ) {
    return configuredEngine;
  }

  return DEFAULT_POLLY_ENGINE;
}

function resolvePollySampleRate(engine: string): string {
  if (engine === "standard") {
    return "22050";
  }

  // AWS Polly defaults to 24kHz for neural/long-form/generative engines.
  return "24000";
}

async function synthesizeWithPolly(
  textToSpeak: string,
  env: Env,
): Promise<Response> {
  const awsRegion = env.AWS_REGION || DEFAULT_AWS_REGION;
  const pollyVoiceId = env.POLLY_VOICE_ID?.trim() || DEFAULT_POLLY_VOICE_ID;
  const pollyEngine = resolvePollyEngine(env);
  const pollySampleRate = resolvePollySampleRate(pollyEngine);

  const awsClient = new AwsClient({
    accessKeyId: env.AWS_ACCESS_KEY_ID!,
    secretAccessKey: env.AWS_SECRET_ACCESS_KEY!,
    sessionToken: env.AWS_SESSION_TOKEN,
  });

  const pollyResponse = await awsClient.fetch(
    `https://polly.${awsRegion}.amazonaws.com/v1/speech`,
    {
      method: "POST",
      headers: {
        "content-type": "application/json",
        accept: "audio/mpeg",
      },
      body: JSON.stringify({
        Engine: pollyEngine,
        OutputFormat: "mp3",
        SampleRate: pollySampleRate,
        Text: textToSpeak,
        VoiceId: pollyVoiceId,
      }),
      aws: {
        service: "polly",
        region: awsRegion,
      },
    }
  );

  if (!pollyResponse.ok) {
    return pollyResponse;
  }

  return new Response(pollyResponse.body, {
    status: pollyResponse.status,
    headers: {
      "content-type": pollyResponse.headers.get("content-type") || "audio/mpeg",
      "x-tts-provider": "polly",
    },
  });
}

async function synthesizeWithElevenLabs(
  ttsRequestBody: TTSRequestBody,
  env: Env,
): Promise<Response> {
  const elevenLabsVoiceId = env.ELEVENLABS_VOICE_ID!;

  const elevenLabsResponse = await fetch(
    `https://api.elevenlabs.io/v1/text-to-speech/${elevenLabsVoiceId}`,
    {
      method: "POST",
      headers: {
        "xi-api-key": env.ELEVENLABS_API_KEY!,
        "content-type": "application/json",
        accept: "audio/mpeg",
      },
      body: JSON.stringify(ttsRequestBody),
    }
  );

  if (!elevenLabsResponse.ok) {
    return elevenLabsResponse;
  }

  return new Response(elevenLabsResponse.body, {
    status: elevenLabsResponse.status,
    headers: {
      "content-type": elevenLabsResponse.headers.get("content-type") || "audio/mpeg",
      "x-tts-provider": "elevenlabs",
    },
  });
}
