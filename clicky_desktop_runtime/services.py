from __future__ import annotations

import base64
import concurrent.futures
import io
import json
import queue
import re
import sys
import tempfile
import threading
import time
import urllib.parse
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import random as _random

from .core import (
    ASSEMBLYAI_STREAMING_WS_URL_TEMPLATE,
    MINIMUM_TTS_SENTENCE_LENGTH,
    POINT_TAG_PATTERN,
    SENTENCE_BOUNDARY_PATTERN,
    VAD_AGGRESSIVENESS,
    VAD_MINIMUM_VOICED_FRAMES_BEFORE_ARMING,
    VAD_SILENCE_THRESHOLD_SECONDS,
    WAKE_WORD_MODEL_NAME,
    apply_pcm16_gain,
    compute_pcm16_audio_stats,
    play_tts_audio_bytes,
)


COMPUTER_USE_BETA_HEADER = "computer-use-2025-11-24"
SUPPORTED_COMPUTER_USE_RESOLUTIONS: List[Tuple[int, int]] = [
    (1024, 768),
    (1280, 800),
    (1366, 768),
]

# ── Retry / Circuit Breaker constants ─────────────────────────────────────────
# These govern the resilience layer that wraps every external HTTP call through
# the Cloudflare Worker. Inspired by production patterns from Alexa, Siri, and
# Google Assistant voice pipelines.

# Maximum number of retry attempts for transient failures (429, 503, network).
RETRY_MAX_ATTEMPTS = 3

# Base delay in seconds for exponential backoff. Actual delay is
# base * 2^attempt + random jitter, capped at RETRY_MAX_DELAY_SECONDS.
RETRY_BASE_DELAY_SECONDS = 0.5
RETRY_MAX_DELAY_SECONDS = 8.0

# HTTP status codes that are safe to retry (transient server-side issues).
RETRYABLE_HTTP_STATUS_CODES = {429, 500, 502, 503, 504}

# Circuit breaker: after this many consecutive failures, stop trying for
# CIRCUIT_BREAKER_COOLDOWN_SECONDS. Prevents hanging the app when the Worker
# is fully down.
CIRCUIT_BREAKER_FAILURE_THRESHOLD = 5
CIRCUIT_BREAKER_COOLDOWN_SECONDS = 60.0

# Maximum number of sentences queued for TTS before we start dropping the oldest
# unfetched ones. Prevents unbounded memory growth on very long Claude responses.
TTS_MAX_QUEUED_SENTENCES = 12


def _compute_retry_delay_with_jitter(attempt_index: int) -> float:
    """
    Exponential backoff with jitter: base * 2^attempt + random(0, base).
    Capped at RETRY_MAX_DELAY_SECONDS. Jitter prevents thundering-herd when
    multiple clients retry simultaneously against the same Worker.
    """
    exponential_delay = RETRY_BASE_DELAY_SECONDS * (2 ** attempt_index)
    jitter = _random.uniform(0.0, RETRY_BASE_DELAY_SECONDS)
    return min(exponential_delay + jitter, RETRY_MAX_DELAY_SECONDS)


class CircuitBreaker:
    """
    Simple circuit breaker that tracks consecutive failures to an external service.

    States:
      CLOSED  — requests pass through normally.
      OPEN    — requests fail immediately (fast-fail) for COOLDOWN seconds.
      After cooldown, one probe request is allowed. If it succeeds, the breaker
      resets to CLOSED. If it fails, the breaker stays OPEN for another cooldown.

    Thread-safe via a lock — multiple background threads (TTS fetches, token
    prefetch, chat) can trip the breaker concurrently.
    """

    def __init__(
        self,
        failure_threshold: int = CIRCUIT_BREAKER_FAILURE_THRESHOLD,
        cooldown_seconds: float = CIRCUIT_BREAKER_COOLDOWN_SECONDS,
    ) -> None:
        self._failure_threshold = failure_threshold
        self._cooldown_seconds = cooldown_seconds
        self._consecutive_failure_count = 0
        self._opened_at_monotonic: Optional[float] = None
        self._lock = threading.Lock()

    @property
    def is_open(self) -> bool:
        with self._lock:
            if self._opened_at_monotonic is None:
                return False
            elapsed_since_opened = time.monotonic() - self._opened_at_monotonic
            if elapsed_since_opened >= self._cooldown_seconds:
                # Cooldown expired — allow one probe request (half-open).
                return False
            return True

    def record_success(self) -> None:
        with self._lock:
            self._consecutive_failure_count = 0
            self._opened_at_monotonic = None

    def record_failure(self) -> None:
        with self._lock:
            self._consecutive_failure_count += 1
            if self._consecutive_failure_count >= self._failure_threshold:
                self._opened_at_monotonic = time.monotonic()
                print(
                    f"[circuit-breaker] OPEN after {self._consecutive_failure_count} consecutive failures. "
                    f"Fast-failing for {self._cooldown_seconds}s.",
                    file=sys.stderr,
                )

    def reset(self) -> None:
        with self._lock:
            self._consecutive_failure_count = 0
            self._opened_at_monotonic = None

class WorkerClient:
    def __init__(self, dependencies: Dict[str, Any], worker_base_url: str) -> None:
        self.requests = dependencies["requests"]
        self.pillow_image = dependencies.get("PIL.Image")
        self.worker_base_url = worker_base_url
        self.is_anthropic_computer_use_available = True

        # Use a persistent Session for HTTP connection pooling (keep-alive).
        # This avoids a fresh TCP + TLS handshake on every /chat, /tts, and
        # /transcribe-token call, cutting ~50-150ms per request.
        self._http_session = self.requests.Session()

        # Circuit breaker shared across all Worker routes. If the Worker is fully
        # down, we fast-fail instead of hanging for 300s on every PTT press.
        self._circuit_breaker = CircuitBreaker()

    # ── Resilience helpers ────────────────────────────────────────────────────

    def _is_retryable_status_code(self, status_code: int) -> bool:
        return status_code in RETRYABLE_HTTP_STATUS_CODES

    def _post_with_retry(
        self,
        url: str,
        max_attempts: int = RETRY_MAX_ATTEMPTS,
        **request_kwargs: Any,
    ) -> Any:
        """
        POST with exponential backoff + jitter + circuit breaker.

        Retries on network errors and retryable HTTP status codes (429, 5xx).
        Respects the circuit breaker — if it's open, fails immediately with a
        clear error message instead of hanging.
        """
        if self._circuit_breaker.is_open:
            raise RuntimeError(
                "Worker circuit breaker is OPEN — too many recent failures. "
                "Requests will resume automatically after cooldown."
            )

        last_exception: Optional[Exception] = None

        for attempt_index in range(max_attempts):
            try:
                response = self._http_session.post(url, **request_kwargs)

                if response.ok:
                    self._circuit_breaker.record_success()
                    return response

                # Non-retryable HTTP error (e.g. 400, 401, 404) — fail immediately.
                if not self._is_retryable_status_code(response.status_code):
                    self._circuit_breaker.record_success()  # Server is reachable, just rejected.
                    return response

                # Retryable HTTP error — log and retry after backoff.
                last_exception = RuntimeError(
                    f"HTTP {response.status_code}: {response.text[:200]}"
                )
                print(
                    f"[retry] Attempt {attempt_index + 1}/{max_attempts} failed with "
                    f"HTTP {response.status_code} for {url}",
                    file=sys.stderr,
                )

            except Exception as network_error:
                last_exception = network_error
                print(
                    f"[retry] Attempt {attempt_index + 1}/{max_attempts} network error "
                    f"for {url}: {network_error}",
                    file=sys.stderr,
                )

            # Don't sleep after the last attempt — we're about to give up.
            if attempt_index < max_attempts - 1:
                delay = _compute_retry_delay_with_jitter(attempt_index)
                time.sleep(delay)

        # All attempts exhausted.
        self._circuit_breaker.record_failure()
        raise RuntimeError(
            f"All {max_attempts} retry attempts failed for {url}: {last_exception}"
        )

    def _best_computer_use_resolution(
        self,
        screenshot_width: int,
        screenshot_height: int,
    ) -> Tuple[int, int]:
        if screenshot_width <= 0 or screenshot_height <= 0:
            return (1280, 800)

        screenshot_aspect_ratio = float(screenshot_width) / float(screenshot_height)

        best_width, best_height = (1280, 800)
        smallest_aspect_ratio_delta = float("inf")
        for candidate_width, candidate_height in SUPPORTED_COMPUTER_USE_RESOLUTIONS:
            candidate_aspect_ratio = float(candidate_width) / float(candidate_height)
            aspect_ratio_delta = abs(screenshot_aspect_ratio - candidate_aspect_ratio)
            if aspect_ratio_delta < smallest_aspect_ratio_delta:
                smallest_aspect_ratio_delta = aspect_ratio_delta
                best_width, best_height = candidate_width, candidate_height

        return (best_width, best_height)

    def _resize_screenshot_for_computer_use(
        self,
        screenshot_png_bytes: bytes,
        target_width: int,
        target_height: int,
    ) -> Optional[bytes]:
        if self.pillow_image is None:
            return None

        try:
            with io.BytesIO(screenshot_png_bytes) as source_buffer:
                source_image = self.pillow_image.open(source_buffer).convert("RGB")

            if hasattr(self.pillow_image, "Resampling"):
                resampling_filter = self.pillow_image.Resampling.LANCZOS
            else:
                resampling_filter = self.pillow_image.LANCZOS

            resized_image = source_image.resize((target_width, target_height), resampling_filter)
            output_buffer = io.BytesIO()
            resized_image.save(output_buffer, format="JPEG", quality=85)
            return output_buffer.getvalue()
        except Exception as resize_error:
            print(f"[pointing] Computer Use resize failed: {resize_error}", file=sys.stderr)
            return None

    def detect_element_location_with_computer_use(
        self,
        model: str,
        user_question: str,
        screenshot_png_bytes: bytes,
        screenshot_width: int,
        screenshot_height: int,
    ) -> Optional[Tuple[int, int, Optional[str]]]:
        if self.pillow_image is None:
            print("[pointing] Computer Use skipped: Pillow is unavailable.", file=sys.stderr)
            return None

        target_width, target_height = self._best_computer_use_resolution(
            screenshot_width=screenshot_width,
            screenshot_height=screenshot_height,
        )
        resized_jpeg_bytes = self._resize_screenshot_for_computer_use(
            screenshot_png_bytes=screenshot_png_bytes,
            target_width=target_width,
            target_height=target_height,
        )
        if resized_jpeg_bytes is None:
            return None

        user_prompt = (
            f'The user asked this question while looking at their screen: "{user_question}"\n\n'
            "Look at the screenshot. If there is a specific UI element the user should interact with, "
            "click on that element. If no specific element applies, respond with text saying no specific element."
        )
        is_bedrock_model = model.startswith("bedrock:")
        selected_provider = "bedrock" if is_bedrock_model else "anthropic"

        if selected_provider == "anthropic" and not self.is_anthropic_computer_use_available:
            print(
                "[pointing] Anthropic Computer Use fallback is disabled due earlier auth failure.",
                file=sys.stderr,
            )
            return None

        anthropic_beta_value: Any = (
            [COMPUTER_USE_BETA_HEADER]
            if is_bedrock_model
            else COMPUTER_USE_BETA_HEADER
        )

        request_body = {
            "provider": selected_provider,
            "model": model,
            "max_tokens": 256,
            "stream": False,
            "anthropic_beta": anthropic_beta_value,
            "tools": [
                {
                    "type": "computer_20251124",
                    "name": "computer",
                    "display_width_px": target_width,
                    "display_height_px": target_height,
                }
            ],
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "image",
                            "source": {
                                "type": "base64",
                                "media_type": "image/jpeg",
                                "data": base64.b64encode(resized_jpeg_bytes).decode("ascii"),
                            },
                        },
                        {
                            "type": "text",
                            "text": user_prompt,
                        },
                    ],
                }
            ],
        }

        try:
            response = self._http_session.post(
                f"{self.worker_base_url}/chat",
                json=request_body,
                timeout=60,
            )
        except Exception as computer_use_error:
            print(f"[pointing] Computer Use request failed: {computer_use_error}", file=sys.stderr)
            return None

        if not response.ok:
            if (
                selected_provider == "anthropic"
                and response.status_code == 401
                and "invalid x-api-key" in response.text
            ):
                self.is_anthropic_computer_use_available = False
                print(
                    "[pointing] Disabling Anthropic Computer Use fallback after 401 invalid x-api-key.",
                    file=sys.stderr,
                )

            print(
                f"[pointing] Computer Use API error ({response.status_code}): {response.text}",
                file=sys.stderr,
            )
            return None

        try:
            response_payload = response.json()
        except Exception as parse_error:
            print(f"[pointing] Computer Use response parse failed: {parse_error}", file=sys.stderr)
            return None

        content_blocks = response_payload.get("content")
        if not isinstance(content_blocks, list):
            return None

        for content_block in content_blocks:
            if not isinstance(content_block, dict):
                continue
            if content_block.get("type") != "tool_use":
                continue

            input_payload = content_block.get("input")
            if not isinstance(input_payload, dict):
                continue

            coordinate_payload = input_payload.get("coordinate")
            if not isinstance(coordinate_payload, list) or len(coordinate_payload) != 2:
                continue

            raw_x_coordinate = coordinate_payload[0]
            raw_y_coordinate = coordinate_payload[1]
            if not isinstance(raw_x_coordinate, (int, float)):
                continue
            if not isinstance(raw_y_coordinate, (int, float)):
                continue

            clamped_x_coordinate = max(0.0, min(float(raw_x_coordinate), float(target_width)))
            clamped_y_coordinate = max(0.0, min(float(raw_y_coordinate), float(target_height)))

            scaled_x_coordinate = int((clamped_x_coordinate / float(target_width)) * float(max(1, screenshot_width)))
            scaled_y_coordinate = int((clamped_y_coordinate / float(target_height)) * float(max(1, screenshot_height)))

            action_label = input_payload.get("action")
            if not isinstance(action_label, str) or not action_label.strip():
                action_label = None

            return (scaled_x_coordinate, scaled_y_coordinate, action_label)

        return None

    def fetch_assemblyai_token(self) -> str:
        response = self._post_with_retry(
            f"{self.worker_base_url}/transcribe-token",
            timeout=60,
        )
        response.raise_for_status()
        payload = response.json()
        token = payload.get("token")
        if not isinstance(token, str) or not token:
            raise RuntimeError("Worker returned invalid transcribe token payload.")
        return token

    def stream_chat(
        self,
        model: str,
        system_prompt: str,
        messages: Sequence[Dict[str, Any]],
        on_stream_text: Callable[[str], None],
    ) -> str:
        if self._circuit_breaker.is_open:
            raise RuntimeError(
                "Worker circuit breaker is OPEN — too many recent failures. "
                "Requests will resume automatically after cooldown."
            )

        request_body = {
            "model": model,
            "max_tokens": 1024,
            "stream": True,
            "system": system_prompt,
            "messages": list(messages),
        }

        full_response_chunks: List[str] = []
        last_exception: Optional[Exception] = None

        # Retry the initial SSE connection up to RETRY_MAX_ATTEMPTS times.
        # Once streaming starts successfully, we don't retry mid-stream — partial
        # responses are better than no response.
        for attempt_index in range(RETRY_MAX_ATTEMPTS):
            try:
                with self._http_session.post(
                    f"{self.worker_base_url}/chat",
                    json=request_body,
                    stream=True,
                    timeout=300,
                ) as response:
                    if not response.ok:
                        if self._is_retryable_status_code(response.status_code):
                            last_exception = RuntimeError(
                                f"/chat failed ({response.status_code}): {response.text[:200]}"
                            )
                            print(
                                f"[retry] Chat attempt {attempt_index + 1}/{RETRY_MAX_ATTEMPTS} "
                                f"failed with HTTP {response.status_code}",
                                file=sys.stderr,
                            )
                            if attempt_index < RETRY_MAX_ATTEMPTS - 1:
                                time.sleep(_compute_retry_delay_with_jitter(attempt_index))
                            continue
                        # Non-retryable error — fail immediately.
                        self._circuit_breaker.record_success()
                        raise RuntimeError(f"/chat failed ({response.status_code}): {response.text}")

                    # Connection succeeded — stream the response.
                    self._circuit_breaker.record_success()

                    for streamed_line in response.iter_lines(decode_unicode=True):
                        if not streamed_line:
                            continue
                        if not streamed_line.startswith("data: "):
                            continue

                        event_json_text = streamed_line[6:]
                        if event_json_text == "[DONE]":
                            break

                        try:
                            event_payload = json.loads(event_json_text)
                        except json.JSONDecodeError:
                            continue

                        if event_payload.get("type") != "content_block_delta":
                            continue

                        delta_payload = event_payload.get("delta") or {}
                        if delta_payload.get("type") != "text_delta":
                            continue

                        text_chunk = delta_payload.get("text", "")
                        if not text_chunk:
                            continue

                        full_response_chunks.append(text_chunk)
                        on_stream_text("".join(full_response_chunks))

                return "".join(full_response_chunks)

            except RuntimeError:
                raise
            except Exception as network_error:
                last_exception = network_error
                print(
                    f"[retry] Chat attempt {attempt_index + 1}/{RETRY_MAX_ATTEMPTS} "
                    f"network error: {network_error}",
                    file=sys.stderr,
                )
                if attempt_index < RETRY_MAX_ATTEMPTS - 1:
                    time.sleep(_compute_retry_delay_with_jitter(attempt_index))

        self._circuit_breaker.record_failure()
        raise RuntimeError(
            f"All {RETRY_MAX_ATTEMPTS} chat retry attempts failed: {last_exception}"
        )

    def request_tts_audio(self, text_to_speak: str) -> bytes:
        # Keep the payload provider-agnostic so the Worker can route to Polly
        # first and ElevenLabs fallback without client-side coupling.
        request_body = {"text": text_to_speak}

        response = self._post_with_retry(
            f"{self.worker_base_url}/tts",
            json=request_body,
            headers={"Accept": "audio/mpeg"},
            timeout=120,
        )

        if not response.ok:
            raise RuntimeError(f"/tts failed ({response.status_code}): {response.text}")

        return response.content


class AssemblyAITokenPrefetcher:
    """
    Keeps a warm AssemblyAI token ready in the background.

    Pre-fetches on startup so the first interaction never waits on a token request.
    After each token is consumed, immediately fetches the next one so subsequent
    interactions are instant too.
    """

    def __init__(self, worker_client: WorkerClient) -> None:
        self._worker_client = worker_client
        self._cached_token: Optional[str] = None
        self._token_cache_lock = threading.Lock()
        self._trigger_prefetch_event = threading.Event()
        self._prefetch_thread = threading.Thread(
            target=self._prefetch_loop,
            daemon=True,
            name="aai-token-prefetch",
        )
        self._prefetch_thread.start()

    def get_token(self) -> str:
        """
        Return a pre-fetched token instantly. If the cache is empty (startup race or
        back-to-back interactions), falls back to a synchronous fetch. Either way,
        triggers a background refresh so the next call is instant.
        """
        with self._token_cache_lock:
            cached_token = self._cached_token
            self._cached_token = None  # consume: each token is single-use

        if cached_token is None:
            # Cache miss — fetch synchronously. Only happens on the very first call
            # if the background prefetch hasn't finished yet.
            print("[warning] AssemblyAI token cache miss, fetching synchronously", file=sys.stderr)
            cached_token = self._worker_client.fetch_assemblyai_token()

        # Signal background thread to fetch the next token for the subsequent interaction.
        self._trigger_prefetch_event.set()
        return cached_token

    def _prefetch_loop(self) -> None:
        # Prefetch immediately at startup so the very first interaction is instant.
        self._do_prefetch()

        while True:
            self._trigger_prefetch_event.wait()
            self._trigger_prefetch_event.clear()
            self._do_prefetch()

    def _do_prefetch(self) -> None:
        # Retry with backoff — a single network blip shouldn't leave the cache empty.
        for attempt_index in range(RETRY_MAX_ATTEMPTS):
            try:
                fresh_token = self._worker_client.fetch_assemblyai_token()
                with self._token_cache_lock:
                    self._cached_token = fresh_token
                return
            except Exception as prefetch_error:
                print(
                    f"[warning] AssemblyAI token prefetch attempt {attempt_index + 1}/{RETRY_MAX_ATTEMPTS} "
                    f"failed: {prefetch_error}",
                    file=sys.stderr,
                )
                if attempt_index < RETRY_MAX_ATTEMPTS - 1:
                    time.sleep(_compute_retry_delay_with_jitter(attempt_index))


class AssemblyAIStreamingSession:
    """
    A single real-time transcription session with AssemblyAI.

    Lifecycle:
      1. open(token)           — called at key-press; opens WS, starts streaming threads
      2. send_audio_chunk(...) — called per audio callback; queues audio for live streaming
      3. finalize()            — called at key-release; drains remaining audio, sends
                                 ForceEndpoint, waits for and returns the final transcript

    By the time finalize() is called, AssemblyAI has already been processing audio for
    the entire duration of the recording, so the wait is minimal (~300ms vs ~2-4s batch).
    """

    def __init__(self, websocket_module: Any) -> None:
        self._ws_module = websocket_module
        self._ws_connection: Any = None
        self._ws_send_lock = threading.Lock()

        # Audio chunks are queued here. The audio send thread drains this queue
        # and streams to the WS in real-time while the user is speaking.
        self._audio_chunk_send_queue: queue.Queue = queue.Queue()
        self._stop_audio_send_flag = threading.Event()

        # Transcript state collected by the recv thread.
        self._committed_turn_transcripts: Dict[int, str] = {}
        self._active_partial_transcript = ""
        self._session_error_message: Optional[str] = None

        # Set by the recv thread when it has collected the final transcript and exited.
        self._recv_finished_event = threading.Event()
        self._finalized_transcript = ""

        self._audio_send_thread: Optional[threading.Thread] = None
        self._recv_thread: Optional[threading.Thread] = None

    def open(self, token: str) -> None:
        """
        Open the WebSocket and start audio-send and recv background threads.
        Retries the WebSocket connection up to 2 times with backoff if the initial
        connection fails (network blip, AssemblyAI momentary overload).
        """
        ws_url = ASSEMBLYAI_STREAMING_WS_URL_TEMPLATE.format(
            token=urllib.parse.quote(token)
        )

        max_ws_connection_attempts = 3
        last_ws_error: Optional[Exception] = None

        for ws_attempt_index in range(max_ws_connection_attempts):
            try:
                self._ws_connection = self._ws_module.create_connection(ws_url, timeout=15)

                # Wait for the "begin" event before starting to stream audio.
                received_begin_event = False
                begin_deadline = time.time() + 5.0
                while time.time() < begin_deadline:
                    raw_message = self._ws_connection.recv()
                    if not raw_message:
                        continue

                    try:
                        parsed_message = json.loads(raw_message)
                    except json.JSONDecodeError:
                        continue

                    if str(parsed_message.get("type", "")).lower() == "begin":
                        received_begin_event = True
                        break

                if not received_begin_event:
                    try:
                        self._ws_connection.close()
                    except Exception:
                        pass
                    raise RuntimeError("AssemblyAI session did not emit begin event within 5 seconds.")

                # Connection succeeded — break out of the retry loop.
                last_ws_error = None
                break

            except Exception as ws_connect_error:
                last_ws_error = ws_connect_error
                print(
                    f"[retry] AssemblyAI WS attempt {ws_attempt_index + 1}/{max_ws_connection_attempts} "
                    f"failed: {ws_connect_error}",
                    file=sys.stderr,
                )
                if ws_attempt_index < max_ws_connection_attempts - 1:
                    time.sleep(_compute_retry_delay_with_jitter(ws_attempt_index))

        if last_ws_error is not None:
            raise RuntimeError(
                f"AssemblyAI WebSocket connection failed after {max_ws_connection_attempts} attempts: "
                f"{last_ws_error}"
            )

        # Use a short socket timeout so the recv thread does not block forever
        # waiting for messages that won't come after ForceEndpoint.
        self._ws_connection.settimeout(0.5)

        self._audio_send_thread = threading.Thread(
            target=self._audio_send_loop,
            daemon=True,
            name="aai-audio-send",
        )
        self._audio_send_thread.start()

        self._recv_thread = threading.Thread(
            target=self._recv_loop,
            daemon=True,
            name="aai-recv",
        )
        self._recv_thread.start()

    def send_audio_chunk(self, pcm_bytes: bytes) -> None:
        """Thread-safe: enqueue a raw PCM16 audio chunk for live streaming to AssemblyAI."""
        if not self._stop_audio_send_flag.is_set():
            self._audio_chunk_send_queue.put(pcm_bytes)

    def send_audio_chunk_immediately(self, pcm_bytes: bytes) -> None:
        """
        Send a raw PCM16 audio chunk directly on the websocket.

        Used by the batch fallback path where we already have the full audio buffer
        and want deterministic sending without queue/stop-flag races.
        """
        if self._stop_audio_send_flag.is_set():
            return
        self._safe_ws_send_binary(pcm_bytes)

    def finalize(self, transcript_wait_timeout_seconds: float = 5.0) -> str:
        """
        Stop accepting new audio, drain and send any remaining buffered chunks,
        send ForceEndpoint, then wait for the recv thread to collect and return
        the final transcript. Owns the WS close — recv loop does not close it.
        """
        # Stop the audio send thread from pulling more chunks off the queue.
        self._stop_audio_send_flag.set()

        # Wait for the audio send thread to actually finish before we drain the
        # queue ourselves. Without this join, we and the thread both drain the queue
        # simultaneously, causing double-sends or missed chunks.
        if self._audio_send_thread is not None:
            self._audio_send_thread.join(timeout=1.0)

        # Drain any chunks that were queued but not yet sent, so we don't lose
        # the tail of the recording (the words said right before key-release).
        while True:
            try:
                remaining_chunk = self._audio_chunk_send_queue.get_nowait()
                self._safe_ws_send_binary(remaining_chunk)
            except queue.Empty:
                break

        # Signal AssemblyAI to finalize the transcript for all audio received so far.
        self._safe_ws_send_json({"type": "ForceEndpoint"})

        # Wait for the recv thread to collect the final transcript and signal done.
        # The recv thread does NOT close the WS — we do it here after it's done.
        self._recv_finished_event.wait(timeout=transcript_wait_timeout_seconds)

        # Cleanly close the WS now that all sending and receiving is done.
        self._safe_ws_send_json({"type": "Terminate"})
        try:
            self._ws_connection.close()
        except Exception:
            pass

        if self._session_error_message:
            raise RuntimeError(self._session_error_message)

        return self._finalized_transcript

    def _safe_ws_send_binary(self, data: bytes) -> None:
        try:
            with self._ws_send_lock:
                self._ws_connection.send_binary(data)
        except Exception as send_error:
            print(f"[warning] WS binary send failed: {send_error}", file=sys.stderr)

    def _safe_ws_send_json(self, payload: Dict[str, Any]) -> None:
        try:
            with self._ws_send_lock:
                self._ws_connection.send(json.dumps(payload))
        except Exception as send_error:
            print(f"[warning] WS JSON send failed: {send_error}", file=sys.stderr)

    def _audio_send_loop(self) -> None:
        """Background thread: pull audio chunks from the queue and stream to AssemblyAI."""
        while not self._stop_audio_send_flag.is_set():
            try:
                audio_chunk = self._audio_chunk_send_queue.get(timeout=0.01)
                self._safe_ws_send_binary(audio_chunk)
            except queue.Empty:
                continue
            except Exception as send_error:
                print(f"[warning] Audio send loop error: {send_error}", file=sys.stderr)
                break

    def _recv_loop(self) -> None:
        """
        Background thread: receive WS messages and collect transcript turns.

        Runs continuously while streaming. After ForceEndpoint is sent, waits a short
        time for the final committed turn, then exits and sets _recv_finished_event.
        """
        # After we receive a final (committed) turn, wait a short time for any
        # additional turns before giving up. None means we haven't seen a final turn yet.
        transcript_finalization_deadline: Optional[float] = None

        try:
            while True:
                if (
                    transcript_finalization_deadline is not None
                    and time.time() > transcript_finalization_deadline
                ):
                    break

                try:
                    raw_message = self._ws_connection.recv()
                except Exception as recv_error:
                    error_text = str(recv_error).lower()

                    is_socket_timeout = (
                        "timed out" in error_text
                        or "timeout" in error_text
                    )
                    if is_socket_timeout:
                        if (
                            transcript_finalization_deadline is not None
                            and time.time() > transcript_finalization_deadline
                        ):
                            break
                        continue

                    # Distinguish a dead connection from normal waiting timeouts.
                    is_connection_dead = (
                        "closed" in error_text
                        or "connection" in error_text
                    )
                    if is_connection_dead:
                        break

                    if (
                        transcript_finalization_deadline is not None
                        and time.time() > transcript_finalization_deadline
                    ):
                        break
                    continue

                if not raw_message:
                    continue

                parsed_message = json.loads(raw_message)
                message_type = str(parsed_message.get("type", "")).lower()

                if message_type == "turn":
                    transcript_text = str(parsed_message.get("transcript", "") or "").strip()
                    turn_order = parsed_message.get("turn_order")
                    if not isinstance(turn_order, int):
                        turn_order = max(self._committed_turn_transcripts.keys(), default=-1) + 1

                    # For U3 Pro, turn_is_formatted can be true for non-final updates.
                    # Only end_of_turn indicates a completed turn.
                    is_turn_final = bool(parsed_message.get("end_of_turn"))

                    if is_turn_final:
                        if transcript_text:
                            self._committed_turn_transcripts[turn_order] = transcript_text
                        self._active_partial_transcript = ""
                        # Give 1 second for any remaining final turns to arrive.
                        transcript_finalization_deadline = time.time() + 1.0
                    else:
                        self._active_partial_transcript = transcript_text

                elif message_type == "termination":
                    break

                elif message_type == "error":
                    error_detail = (
                        parsed_message.get("error")
                        or parsed_message.get("message")
                        or "AssemblyAI error"
                    )
                    self._session_error_message = str(error_detail)
                    break

        finally:
            # Build the final transcript from all committed turns in order.
            ordered_transcript_parts = [
                self._committed_turn_transcripts[key]
                for key in sorted(self._committed_turn_transcripts.keys())
                if self._committed_turn_transcripts[key]
            ]
            if self._active_partial_transcript:
                ordered_transcript_parts.append(self._active_partial_transcript)
            self._finalized_transcript = " ".join(ordered_transcript_parts).strip()

            # Stop the audio send thread if the connection died unexpectedly (i.e.
            # the recv loop exited before finalize() was called). Without this, the
            # audio send loop would keep trying to write to the closed socket.
            self._stop_audio_send_flag.set()

            # Signal finalize() that the transcript is ready. finalize() owns the
            # actual WS close — we do NOT close it here to avoid the race where
            # the recv loop closes the socket while the audio send thread is still writing.
            self._recv_finished_event.set()


class PushToTalkAudioRecorder:
    def __init__(self, dependencies: Dict[str, Any], sample_rate: int = 16_000) -> None:
        self.sounddevice = dependencies["sounddevice"]
        self.sample_rate = sample_rate
        self.stream: Optional[Any] = None
        self.audio_chunks: List[bytes] = []
        self.lock = threading.Lock()
        self._on_audio_chunk_received: Optional[Callable[[bytes], None]] = None

    def _on_audio_chunk(
        self,
        indata: Any,
        frames: int,
        time_info: Any,
        status: Any,
    ) -> None:
        if status:
            print(f"[warning] Audio capture status: {status}", file=sys.stderr)

        chunk_bytes = bytes(indata)

        with self.lock:
            self.audio_chunks.append(chunk_bytes)

        # Stream the chunk to AssemblyAI in real-time if a callback is registered.
        # This is the key difference from the batch model: audio is sent live while
        # the user is still speaking, so transcription is largely done by key-release.
        if self._on_audio_chunk_received is not None:
            try:
                self._on_audio_chunk_received(chunk_bytes)
            except Exception as callback_error:
                print(f"[warning] Audio chunk callback failed: {callback_error}", file=sys.stderr)

    def start(
        self,
        on_audio_chunk_received: Optional[Callable[[bytes], None]] = None,
    ) -> None:
        if self.stream is not None:
            # Wrap in individual try/except so a failed stop() doesn't prevent
            # close() from releasing the device handle. Without this, a broken
            # stream (device disconnected, ALSA error) permanently blocks the mic.
            try:
                self.stream.stop()
            except Exception:
                pass
            try:
                self.stream.close()
            except Exception:
                pass
            self.stream = None

        with self.lock:
            self.audio_chunks = []
            self._on_audio_chunk_received = on_audio_chunk_received

        self.stream = self.sounddevice.RawInputStream(
            samplerate=self.sample_rate,
            channels=1,
            dtype="int16",
            blocksize=512,
            callback=self._on_audio_chunk,
        )
        self.stream.start()

    def stop(self) -> bytes:
        if self.stream is not None:
            self.stream.stop()
            self.stream.close()
            self.stream = None

        with self.lock:
            pcm_bytes = b"".join(self.audio_chunks)
            self.audio_chunks = []
            self._on_audio_chunk_received = None

        return pcm_bytes


class SentenceLevelTTSPlayer:
    """
    Plays TTS audio sentence by sentence as Claude streams its response.

    Instead of waiting for the full Claude response before requesting TTS, this player:
      1. Buffers incoming text deltas from the Claude SSE stream.
      2. Detects sentence boundaries (.  !  ?  blank-line).
      3. Fires a TTS fetch request for each complete sentence immediately.
      4. Plays sentences in order as their audio arrives (fetch overlaps with play).

    This means the user hears the first sentence ~0.5s into Claude's response rather
    than waiting for the entire response to finish.

    Usage:
      player = SentenceLevelTTSPlayer(worker_client, no_tts)
      # As Claude streams:
      player.feed_text_delta(new_delta_chunk)
      # When Claude is done:
      player.flush_and_wait()
    """

    def __init__(self, worker_client: WorkerClient, no_tts: bool) -> None:
        self._worker_client = worker_client
        self._no_tts = no_tts
        self._accumulated_text_buffer = ""

        # Queue of concurrent.futures.Future objects processed in order by the playback
        # thread. None is the sentinel signalling end-of-stream.
        self._ordered_tts_futures: queue.Queue = queue.Queue()
        self._queued_sentence_count = 0
        self._queued_sentence_count_lock = threading.Lock()

        # Thread pool for parallel TTS fetches. Sentence 2 can be fetching while
        # sentence 1 is playing, cutting overall latency significantly.
        self._tts_fetch_executor = concurrent.futures.ThreadPoolExecutor(
            max_workers=3, thread_name_prefix="tts-fetch"
        )

        self._is_interrupted = False
        self._playback_finished_event = threading.Event()
        self._is_currently_playing = False
        self._is_currently_playing_lock = threading.Lock()

        self._playback_thread = threading.Thread(
            target=self._playback_loop,
            daemon=True,
            name="tts-playback",
        )
        self._playback_thread.start()

    @property
    def is_playing(self) -> bool:
        with self._is_currently_playing_lock:
            return self._is_currently_playing

    def feed_text_delta(self, new_text_delta: str) -> None:
        """
        Feed a raw delta chunk from Claude's SSE stream.
        Buffers internally until a sentence boundary is detected, then queues TTS.
        """
        if self._no_tts or self._is_interrupted:
            return

        self._accumulated_text_buffer += POINT_TAG_PATTERN.sub("", new_text_delta)
        self._flush_complete_sentences_to_tts_queue()

    def flush_and_wait(self) -> None:
        """
        Called when Claude has finished streaming. Sends any remaining buffered text
        to TTS (stripping POINT tags), then blocks until all audio has played.
        """
        if not self._no_tts and not self._is_interrupted:
            # Strip the [POINT:...] tag that Claude appends — it should not be spoken aloud.
            remaining_text = POINT_TAG_PATTERN.sub("", self._accumulated_text_buffer).strip()
            if len(remaining_text) >= 5:
                tts_future = self._tts_fetch_executor.submit(
                    self._fetch_tts_audio_for_text, remaining_text
                )
                self._ordered_tts_futures.put(tts_future)

        self._accumulated_text_buffer = ""

        # Sentinel: tells the playback thread there are no more sentences coming.
        self._ordered_tts_futures.put(None)

        # Wait for all queued sentences to finish playing before returning.
        self._playback_finished_event.wait(timeout=90.0)

        self._tts_fetch_executor.shutdown(wait=False)

    def interrupt(self) -> None:
        """
        Stop playback immediately. Called when the user presses PTT while audio
        is playing, so the assistant stops talking and listens right away.
        """
        self._is_interrupted = True
        self._tts_fetch_executor.shutdown(wait=False)
        with self._is_currently_playing_lock:
            self._is_currently_playing = False
        # Unblock flush_and_wait if it is currently waiting.
        self._playback_finished_event.set()

    def _flush_complete_sentences_to_tts_queue(self) -> None:
        """
        Split the buffer on sentence boundaries. Queue each complete sentence for
        a TTS fetch. Keep the incomplete trailing fragment in the buffer for next time.
        Enforces TTS_MAX_QUEUED_SENTENCES to prevent unbounded memory growth.
        """
        sentence_parts = SENTENCE_BOUNDARY_PATTERN.split(self._accumulated_text_buffer)
        if len(sentence_parts) <= 1:
            return  # No complete sentence boundary detected yet.

        for complete_sentence_text in sentence_parts[:-1]:
            # Strip any stray POINT tags from sentence fragments just in case.
            cleaned_sentence = POINT_TAG_PATTERN.sub("", complete_sentence_text).strip()
            if len(cleaned_sentence) >= MINIMUM_TTS_SENTENCE_LENGTH:
                # Enforce max queue depth — drop oldest unfetched sentences if we're
                # over the limit. This prevents unbounded growth on very long responses.
                with self._queued_sentence_count_lock:
                    if self._queued_sentence_count >= TTS_MAX_QUEUED_SENTENCES:
                        print(
                            "[tts] Max queued sentences reached, skipping remaining TTS.",
                            file=sys.stderr,
                        )
                        continue
                    self._queued_sentence_count += 1

                tts_future = self._tts_fetch_executor.submit(
                    self._fetch_tts_audio_for_text, cleaned_sentence
                )
                self._ordered_tts_futures.put(tts_future)

        # Keep whatever comes after the last sentence boundary for the next chunk.
        self._accumulated_text_buffer = sentence_parts[-1]

    def _fetch_tts_audio_for_text(self, text_to_speak: str) -> Optional[bytes]:
        # Single retry before giving up on this sentence. A transient network blip
        # shouldn't cause a gap in the spoken response.
        for tts_attempt_index in range(2):
            try:
                return self._worker_client.request_tts_audio(text_to_speak)
            except Exception as fetch_error:
                if tts_attempt_index == 0:
                    print(
                        f"[warning] TTS fetch failed (retrying once): {fetch_error}",
                        file=sys.stderr,
                    )
                    time.sleep(0.3)
                else:
                    print(
                        f"[warning] TTS fetch failed after retry, skipping sentence: {fetch_error}",
                        file=sys.stderr,
                    )
        return None

    def _playback_loop(self) -> None:
        """
        Background thread: wait for TTS audio futures in arrival order and play each one.
        Playing in strict queue order preserves sentence sequence even if a later
        sentence's audio arrives before an earlier one (short sentences have smaller payloads).
        """
        while not self._is_interrupted:
            try:
                tts_future = self._ordered_tts_futures.get(timeout=0.2)
            except queue.Empty:
                continue

            if tts_future is None:
                # Sentinel: all sentences have been played.
                self._playback_finished_event.set()
                continue

            if self._is_interrupted:
                break

            try:
                audio_bytes = tts_future.result(timeout=15.0)
                if audio_bytes and not self._is_interrupted:
                    with self._is_currently_playing_lock:
                        self._is_currently_playing = True
                    try:
                        play_tts_audio_bytes(audio_bytes)
                    finally:
                        with self._is_currently_playing_lock:
                            self._is_currently_playing = False
            except Exception as playback_error:
                with self._is_currently_playing_lock:
                    self._is_currently_playing = False
                print(f"[warning] TTS playback error: {playback_error}", file=sys.stderr)


class VoiceActivityDetector:
    """
    Thin wrapper around webrtcvad that tracks per-chunk speech/silence decisions
    and signals when the user has stopped speaking.

    Usage:
      vad = VoiceActivityDetector()
      vad.reset()
      for each audio chunk:
          vad.process_chunk(chunk)
          if vad.detected_end_of_speech():
              break  # user finished speaking — finalize the session
    """

    # webrtcvad requires frames of exactly 10, 20, or 30 ms at 16 kHz PCM16.
    # We use 30 ms frames: 16000 samples/s * 0.030 s * 2 bytes/sample = 960 bytes.
    FRAME_DURATION_MS = 30
    SAMPLE_RATE = 16_000
    BYTES_PER_SAMPLE = 2
    FRAME_BYTES = int(SAMPLE_RATE * FRAME_DURATION_MS / 1000) * BYTES_PER_SAMPLE

    def __init__(self) -> None:
        try:
            import webrtcvad as _webrtcvad
            self._vad = _webrtcvad.Vad(VAD_AGGRESSIVENESS)
            self._available = True
        except ImportError:
            print("[wakeword] webrtcvad not available — VAD silence detection disabled.", file=sys.stderr)
            self._vad = None
            self._available = False

        self._voiced_frame_count = 0
        self._silence_frame_count = 0
        self._leftover_bytes = b""
        self._armed = False  # True once enough voiced frames have been seen

        # How many consecutive silent frames equal VAD_SILENCE_THRESHOLD_SECONDS.
        self._silence_frames_to_trigger = int(
            VAD_SILENCE_THRESHOLD_SECONDS * 1000 / self.FRAME_DURATION_MS
        )

    def reset(self) -> None:
        """Reset internal state for a fresh recording session."""
        self._voiced_frame_count = 0
        self._silence_frame_count = 0
        self._leftover_bytes = b""
        self._armed = False

    def process_chunk(self, audio_chunk: bytes) -> None:
        """
        Feed a raw PCM16 audio chunk (any size) into the VAD.
        Internally slices the bytes into properly-sized frames.
        """
        if not self._available:
            return

        buffer = self._leftover_bytes + audio_chunk
        offset = 0
        while offset + self.FRAME_BYTES <= len(buffer):
            frame = buffer[offset : offset + self.FRAME_BYTES]
            offset += self.FRAME_BYTES
            try:
                is_speech_frame = self._vad.is_speech(frame, self.SAMPLE_RATE)
            except Exception:
                is_speech_frame = True  # Treat VAD errors as speech to avoid false stops

            if is_speech_frame:
                self._voiced_frame_count += 1
                self._silence_frame_count = 0
                if self._voiced_frame_count >= VAD_MINIMUM_VOICED_FRAMES_BEFORE_ARMING:
                    self._armed = True
            else:
                self._silence_frame_count += 1

        self._leftover_bytes = buffer[offset:]

    def detected_end_of_speech(self) -> bool:
        """
        Returns True when the VAD has detected sustained silence long enough to
        signal the user has finished speaking.
        """
        if not self._available or not self._armed:
            return False
        return self._silence_frame_count >= self._silence_frames_to_trigger


class WakeWordListener:
    """
    Continuously listens via the microphone for a wake word (e.g. "Hey Jarvis").
    When detected, fires `on_wake_word_detected_callback` on a background thread.

    The microphone stream is paused automatically when `pause()` is called (e.g.
    while a PTT session or response pipeline is active) and resumed with `resume()`.
    This avoids ALSA/PulseAudio conflicts from two simultaneous mic open() calls.

    Usage:
      listener = WakeWordListener(dependencies, callback=my_callback)
      listener.start()
      # Later: listener.pause() / listener.resume() / listener.stop()
    """

    # openWakeWord works on 80 ms chunks at 16 kHz PCM16.
    CHUNK_DURATION_MS = 80
    SAMPLE_RATE = 16_000
    CHUNK_SAMPLES = int(SAMPLE_RATE * CHUNK_DURATION_MS / 1000)  # 1280 samples
    CHUNK_BYTES = CHUNK_SAMPLES * 2  # PCM16 = 2 bytes per sample

    # Detection threshold — scores above this trigger the wake word callback.
    DETECTION_SCORE_THRESHOLD = 0.5

    def __init__(
        self,
        sounddevice_module: Any,
        on_wake_word_detected: Callable[[], None],
    ) -> None:
        self._sounddevice = sounddevice_module
        self._on_wake_word_detected = on_wake_word_detected

        self._is_paused = threading.Event()
        self._is_paused.set()  # Start in "running" state (not paused)
        self._stop_flag = threading.Event()

        self._oww_model: Optional[Any] = None
        self._stream: Optional[Any] = None
        self._inference_thread: Optional[threading.Thread] = None

        # Raw audio chunks queued by the mic callback for the inference loop.
        self._audio_chunk_queue: queue.Queue = queue.Queue(maxsize=50)

    def start(self) -> bool:
        """
        Load the openWakeWord model and start the microphone + inference threads.
        Returns False if openWakeWord is not available, so the caller can skip wake word mode.
        """
        try:
            from openwakeword.model import Model as OWWModel
        except ImportError:
            print("[wakeword] openwakeword not installed — wake word mode disabled.", file=sys.stderr)
            return False

        try:
            import os
            import openwakeword as _oww_pkg
            # Resolve the absolute path to the built-in model file.
            # The Model API changed in v0.4 to use wakeword_model_paths instead of wakeword_models.
            oww_pkg_dir = os.path.dirname(_oww_pkg.__file__)
            built_in_model_path = os.path.join(
                oww_pkg_dir, "resources", "models", f"{WAKE_WORD_MODEL_NAME}_v0.1.onnx"
            )
            if not os.path.exists(built_in_model_path):
                # Fallback: let OWWModel load all default models and filter later.
                built_in_model_path = None

            # Suppress the CUDAExecutionProvider warning — we run on CPU only.
            import warnings
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                if built_in_model_path is not None:
                    self._oww_model = OWWModel(wakeword_model_paths=[built_in_model_path])
                else:
                    self._oww_model = OWWModel()
            print(f"[wakeword] Loaded model '{WAKE_WORD_MODEL_NAME}'. Say the wake word to activate.", file=sys.stderr)
        except Exception as model_load_error:
            print(f"[wakeword] Failed to load wake word model: {model_load_error}", file=sys.stderr)
            return False

        self._inference_thread = threading.Thread(
            target=self._inference_loop,
            daemon=True,
            name="wakeword-inference",
        )
        self._inference_thread.start()

        try:
            self._stream = self._sounddevice.RawInputStream(
                samplerate=self.SAMPLE_RATE,
                channels=1,
                dtype="int16",
                blocksize=self.CHUNK_SAMPLES,
                callback=self._mic_audio_callback,
            )
            self._stream.start()
        except Exception as stream_error:
            print(f"[wakeword] Mic stream failed to open: {stream_error}", file=sys.stderr)
            return False

        return True

    def pause(self) -> None:
        """
        Pause wake word listening (e.g. while PTT or response pipeline is active).
        The mic stream stays open but audio chunks are dropped so inference pauses.
        """
        self._is_paused.clear()
        # Drain the queue so stale audio doesn't trigger a detection on resume.
        while not self._audio_chunk_queue.empty():
            try:
                self._audio_chunk_queue.get_nowait()
            except queue.Empty:
                break
        if self._oww_model is not None:
            try:
                # Reset internal model state so partial detections don't bleed across sessions.
                self._oww_model.reset()
            except Exception:
                pass

    def resume(self) -> None:
        """Resume wake word listening after a PTT session or response finishes."""
        self._is_paused.set()

    def stop(self) -> None:
        """Cleanly stop the mic stream and inference thread."""
        self._stop_flag.set()
        self._is_paused.set()  # Unblock any paused wait so the thread can exit
        if self._stream is not None:
            try:
                self._stream.stop()
                self._stream.close()
            except Exception:
                pass

    def _mic_audio_callback(
        self,
        indata: Any,
        frames: int,
        time_info: Any,
        status: Any,
    ) -> None:
        """Sounddevice mic callback — enqueues raw PCM16 bytes for the inference loop."""
        if self._stop_flag.is_set() or not self._is_paused.is_set():
            return  # Drop audio while stopped or paused
        try:
            self._audio_chunk_queue.put_nowait(bytes(indata))
        except queue.Full:
            pass  # Drop oldest chunks rather than blocking the audio thread

    def _inference_loop(self) -> None:
        """
        Background thread: pulls 80ms audio chunks from the queue and runs the
        openWakeWord model. Fires the callback when score exceeds threshold.
        """
        while not self._stop_flag.is_set():
            # Block on pause — waits until resume() is called.
            self._is_paused.wait(timeout=0.5)
            if self._stop_flag.is_set():
                break

            try:
                audio_chunk = self._audio_chunk_queue.get(timeout=0.1)
            except queue.Empty:
                continue

            if self._oww_model is None:
                continue

            try:
                import numpy as np
                audio_array = np.frombuffer(audio_chunk, dtype=np.int16)
                prediction_scores = self._oww_model.predict(audio_array)
                for model_name, score in prediction_scores.items():
                    if score >= self.DETECTION_SCORE_THRESHOLD:
                        print(
                            f"[wakeword] Wake word detected! model={model_name} score={score:.3f}",
                            file=sys.stderr,
                        )
                        self.pause()  # Prevent re-triggering during the response pipeline
                        try:
                            self._on_wake_word_detected()
                        except Exception as callback_error:
                            print(f"[wakeword] Callback error: {callback_error}", file=sys.stderr)
                        break
            except Exception as inference_error:
                print(f"[wakeword] Inference error: {inference_error}", file=sys.stderr)
