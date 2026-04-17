#!/usr/bin/env python3
"""
Unit tests for the resilience improvements: circuit breaker, retry with backoff,
TTS queue limits, Nova Sonic keepalive, interrupt lock, and state machine watchdog.

These tests use mocks — no network, no audio hardware, no live Worker needed.

Usage:
    cd linux
    python -m pytest tests/test_resilience.py -v
"""

from __future__ import annotations

import os
import sys
import threading
import time
import unittest
from unittest.mock import MagicMock, patch, PropertyMock, call
from typing import Any, Dict, List, Optional

# Ensure the linux package is importable.
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from clicky_desktop_runtime.services import (
    CircuitBreaker,
    WorkerClient,
    AssemblyAITokenPrefetcher,
    AssemblyAIStreamingSession,
    SentenceLevelTTSPlayer,
    CIRCUIT_BREAKER_COOLDOWN_SECONDS,
    CIRCUIT_BREAKER_FAILURE_THRESHOLD,
    RETRY_MAX_ATTEMPTS,
    RETRY_BASE_DELAY_SECONDS,
    RETRYABLE_HTTP_STATUS_CODES,
    TTS_MAX_QUEUED_SENTENCES,
    _compute_retry_delay_with_jitter,
)


# ===================================================================
# Helper: build a mock dependencies dict for WorkerClient
# ===================================================================

def _build_mock_dependencies() -> Dict[str, Any]:
    mock_requests = MagicMock()
    mock_session = MagicMock()
    mock_requests.Session.return_value = mock_session
    return {"requests": mock_requests}


def _build_worker_client(dependencies: Optional[Dict[str, Any]] = None) -> WorkerClient:
    if dependencies is None:
        dependencies = _build_mock_dependencies()
    return WorkerClient(dependencies, "https://test-worker.example.com")


# ===================================================================
# 1. Circuit Breaker
# ===================================================================

class TestCircuitBreaker:
    """Tests for the CircuitBreaker class."""

    def test_starts_closed(self):
        breaker = CircuitBreaker(failure_threshold=3, cooldown_seconds=10.0)
        assert not breaker.is_open

    def test_stays_closed_below_threshold(self):
        breaker = CircuitBreaker(failure_threshold=3, cooldown_seconds=10.0)
        breaker.record_failure()
        breaker.record_failure()
        assert not breaker.is_open

    def test_opens_at_threshold(self):
        breaker = CircuitBreaker(failure_threshold=3, cooldown_seconds=10.0)
        breaker.record_failure()
        breaker.record_failure()
        breaker.record_failure()
        assert breaker.is_open

    def test_success_resets_failure_count(self):
        breaker = CircuitBreaker(failure_threshold=3, cooldown_seconds=10.0)
        breaker.record_failure()
        breaker.record_failure()
        breaker.record_success()
        breaker.record_failure()
        breaker.record_failure()
        # Only 2 consecutive failures after the success — should still be closed.
        assert not breaker.is_open

    def test_cooldown_expires_allows_probe(self):
        breaker = CircuitBreaker(failure_threshold=2, cooldown_seconds=0.1)
        breaker.record_failure()
        breaker.record_failure()
        assert breaker.is_open
        time.sleep(0.15)
        # After cooldown, the breaker should allow a probe (half-open).
        assert not breaker.is_open

    def test_reset_clears_state(self):
        breaker = CircuitBreaker(failure_threshold=2, cooldown_seconds=60.0)
        breaker.record_failure()
        breaker.record_failure()
        assert breaker.is_open
        breaker.reset()
        assert not breaker.is_open

    def test_thread_safety(self):
        """Multiple threads recording failures concurrently should not corrupt state."""
        breaker = CircuitBreaker(failure_threshold=100, cooldown_seconds=60.0)
        errors = []

        def record_many_failures():
            try:
                for _ in range(50):
                    breaker.record_failure()
            except Exception as error:
                errors.append(error)

        threads = [threading.Thread(target=record_many_failures) for _ in range(4)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()

        assert len(errors) == 0
        # 4 threads * 50 failures = 200 total, well above threshold of 100.
        assert breaker.is_open


# ===================================================================
# 2. Retry with Backoff
# ===================================================================

class TestRetryBackoff:
    """Tests for _compute_retry_delay_with_jitter."""

    def test_first_attempt_delay_is_small(self):
        delay = _compute_retry_delay_with_jitter(0)
        # base * 2^0 + jitter = 0.5 + [0, 0.5] = [0.5, 1.0]
        assert 0.0 < delay <= 1.5

    def test_delay_increases_with_attempts(self):
        delays = [_compute_retry_delay_with_jitter(i) for i in range(5)]
        # The average should increase, though jitter makes individual values noisy.
        # Just verify the last delay is larger than the first on average.
        # Run multiple samples to smooth out jitter.
        first_avg = sum(_compute_retry_delay_with_jitter(0) for _ in range(20)) / 20
        last_avg = sum(_compute_retry_delay_with_jitter(4) for _ in range(20)) / 20
        assert last_avg > first_avg

    def test_delay_is_capped(self):
        # Very high attempt index should still be capped.
        for _ in range(20):
            delay = _compute_retry_delay_with_jitter(100)
            assert delay <= 8.5  # RETRY_MAX_DELAY_SECONDS + max jitter


# ===================================================================
# 3. WorkerClient retry + circuit breaker integration
# ===================================================================

class TestWorkerClientRetry:
    """Tests for WorkerClient._post_with_retry and circuit breaker integration."""

    def test_successful_request_returns_immediately(self):
        client = _build_worker_client()
        mock_response = MagicMock()
        mock_response.ok = True
        client._http_session.post.return_value = mock_response

        result = client._post_with_retry("https://test.com/endpoint", timeout=10)
        assert result == mock_response
        assert client._http_session.post.call_count == 1

    def test_retries_on_503(self):
        client = _build_worker_client()

        fail_response = MagicMock()
        fail_response.ok = False
        fail_response.status_code = 503
        fail_response.text = "Service Unavailable"

        success_response = MagicMock()
        success_response.ok = True

        client._http_session.post.side_effect = [fail_response, success_response]

        result = client._post_with_retry(
            "https://test.com/endpoint", max_attempts=3, timeout=10
        )
        assert result == success_response
        assert client._http_session.post.call_count == 2

    def test_retries_on_429(self):
        client = _build_worker_client()

        fail_response = MagicMock()
        fail_response.ok = False
        fail_response.status_code = 429
        fail_response.text = "Too Many Requests"

        success_response = MagicMock()
        success_response.ok = True

        client._http_session.post.side_effect = [fail_response, success_response]

        result = client._post_with_retry(
            "https://test.com/endpoint", max_attempts=3, timeout=10
        )
        assert result == success_response

    def test_does_not_retry_on_400(self):
        client = _build_worker_client()

        bad_request_response = MagicMock()
        bad_request_response.ok = False
        bad_request_response.status_code = 400
        bad_request_response.text = "Bad Request"

        client._http_session.post.return_value = bad_request_response

        result = client._post_with_retry(
            "https://test.com/endpoint", max_attempts=3, timeout=10
        )
        assert result == bad_request_response
        # Should NOT retry — 400 is not retryable.
        assert client._http_session.post.call_count == 1

    def test_retries_on_network_error(self):
        client = _build_worker_client()

        success_response = MagicMock()
        success_response.ok = True

        client._http_session.post.side_effect = [
            ConnectionError("Connection refused"),
            success_response,
        ]

        result = client._post_with_retry(
            "https://test.com/endpoint", max_attempts=3, timeout=10
        )
        assert result == success_response

    def test_all_attempts_exhausted_raises(self):
        client = _build_worker_client()
        client._http_session.post.side_effect = ConnectionError("Connection refused")

        try:
            client._post_with_retry(
                "https://test.com/endpoint", max_attempts=2, timeout=10
            )
            assert False, "Should have raised RuntimeError"
        except RuntimeError as error:
            assert "retry attempts failed" in str(error).lower()

    def test_circuit_breaker_opens_after_exhausted_retries(self):
        client = _build_worker_client()
        client._http_session.post.side_effect = ConnectionError("Connection refused")

        # Exhaust retries multiple times to trip the circuit breaker.
        for _ in range(CIRCUIT_BREAKER_FAILURE_THRESHOLD):
            try:
                client._post_with_retry(
                    "https://test.com/endpoint", max_attempts=1, timeout=10
                )
            except RuntimeError:
                pass

        assert client._circuit_breaker.is_open

    def test_circuit_breaker_fast_fails(self):
        client = _build_worker_client()
        # Manually open the circuit breaker.
        for _ in range(CIRCUIT_BREAKER_FAILURE_THRESHOLD):
            client._circuit_breaker.record_failure()

        assert client._circuit_breaker.is_open

        try:
            client._post_with_retry("https://test.com/endpoint", timeout=10)
            assert False, "Should have raised RuntimeError"
        except RuntimeError as error:
            assert "circuit breaker" in str(error).lower()
        # Should NOT have made any HTTP calls.
        assert client._http_session.post.call_count == 0

    def test_fetch_assemblyai_token_uses_retry(self):
        client = _build_worker_client()

        fail_response = MagicMock()
        fail_response.ok = False
        fail_response.status_code = 503
        fail_response.text = "Service Unavailable"

        success_response = MagicMock()
        success_response.ok = True
        success_response.status_code = 200
        success_response.raise_for_status = MagicMock()
        success_response.json.return_value = {"token": "test-token-123"}

        client._http_session.post.side_effect = [fail_response, success_response]

        token = client.fetch_assemblyai_token()
        assert token == "test-token-123"
        assert client._http_session.post.call_count == 2

    def test_request_tts_audio_uses_retry(self):
        client = _build_worker_client()

        fail_response = MagicMock()
        fail_response.ok = False
        fail_response.status_code = 502
        fail_response.text = "Bad Gateway"

        success_response = MagicMock()
        success_response.ok = True
        success_response.content = b"fake-audio-bytes"

        client._http_session.post.side_effect = [fail_response, success_response]

        audio = client.request_tts_audio("Hello world")
        assert audio == b"fake-audio-bytes"


# ===================================================================
# 4. stream_chat retry
# ===================================================================

class TestStreamChatRetry:
    """Tests for WorkerClient.stream_chat retry behavior."""

    def test_stream_chat_retries_on_503(self):
        client = _build_worker_client()

        fail_response = MagicMock()
        fail_response.ok = False
        fail_response.status_code = 503
        fail_response.text = "Service Unavailable"
        fail_response.__enter__ = MagicMock(return_value=fail_response)
        fail_response.__exit__ = MagicMock(return_value=False)

        success_response = MagicMock()
        success_response.ok = True
        success_response.iter_lines.return_value = [
            'data: {"type":"content_block_delta","delta":{"type":"text_delta","text":"hello"}}',
            "data: [DONE]",
        ]
        success_response.__enter__ = MagicMock(return_value=success_response)
        success_response.__exit__ = MagicMock(return_value=False)

        client._http_session.post.side_effect = [fail_response, success_response]

        collected_text = []
        result = client.stream_chat(
            model="test-model",
            system_prompt="test",
            messages=[],
            on_stream_text=lambda t: collected_text.append(t),
        )
        assert result == "hello"

    def test_stream_chat_circuit_breaker_fast_fail(self):
        client = _build_worker_client()
        for _ in range(CIRCUIT_BREAKER_FAILURE_THRESHOLD):
            client._circuit_breaker.record_failure()

        try:
            client.stream_chat(
                model="test-model",
                system_prompt="test",
                messages=[],
                on_stream_text=lambda t: None,
            )
            assert False, "Should have raised RuntimeError"
        except RuntimeError as error:
            assert "circuit breaker" in str(error).lower()


# ===================================================================
# 5. AssemblyAI WebSocket reconnection
# ===================================================================

class TestAssemblyAIWebSocketReconnection:
    """Tests for AssemblyAI WS open() retry logic."""

    def test_retries_on_connection_failure(self):
        mock_ws_module = MagicMock()

        # First two attempts fail, third succeeds.
        mock_ws_good = MagicMock()
        mock_ws_good.recv.return_value = '{"type": "begin"}'

        mock_ws_module.create_connection.side_effect = [
            ConnectionError("Connection refused"),
            ConnectionError("Connection refused"),
            mock_ws_good,
        ]

        session = AssemblyAIStreamingSession(mock_ws_module)
        session.open("test-token")

        assert mock_ws_module.create_connection.call_count == 3

    def test_raises_after_all_attempts_exhausted(self):
        mock_ws_module = MagicMock()
        mock_ws_module.create_connection.side_effect = ConnectionError("Connection refused")

        session = AssemblyAIStreamingSession(mock_ws_module)
        try:
            session.open("test-token")
            assert False, "Should have raised RuntimeError"
        except RuntimeError as error:
            assert "failed after" in str(error).lower()


# ===================================================================
# 6. Token Prefetcher retry
# ===================================================================

class TestTokenPrefetcherRetry:
    """Tests for AssemblyAITokenPrefetcher retry with backoff."""

    def test_prefetch_retries_on_failure(self):
        mock_worker_client = MagicMock()
        # First call fails, second succeeds.
        mock_worker_client.fetch_assemblyai_token.side_effect = [
            RuntimeError("Network error"),
            "fresh-token-abc",
        ]

        prefetcher = AssemblyAITokenPrefetcher(mock_worker_client)
        # Give the background thread time to prefetch.
        time.sleep(1.5)

        token = prefetcher.get_token()
        assert token == "fresh-token-abc"


# ===================================================================
# 7. TTS max queue depth
# ===================================================================

class TestTTSMaxQueueDepth:
    """Tests for SentenceLevelTTSPlayer queue depth limiting."""

    def test_queue_depth_is_limited(self):
        mock_worker_client = MagicMock()
        mock_worker_client.request_tts_audio.return_value = b"fake-audio"

        player = SentenceLevelTTSPlayer(mock_worker_client, no_tts=False)

        # Feed more sentences than the max queue depth.
        for sentence_index in range(TTS_MAX_QUEUED_SENTENCES + 5):
            player.feed_text_delta(f"This is sentence number {sentence_index}. ")

        # The queued count should not exceed the max.
        with player._queued_sentence_count_lock:
            assert player._queued_sentence_count <= TTS_MAX_QUEUED_SENTENCES

        # Clean up.
        player.interrupt()


# ===================================================================
# 8. TTS single-retry on fetch failure
# ===================================================================

class TestTTSSingleRetry:
    """Tests for SentenceLevelTTSPlayer single-retry on TTS fetch failure."""

    def test_retries_once_on_failure_then_succeeds(self):
        mock_worker_client = MagicMock()
        # First call fails, second succeeds.
        mock_worker_client.request_tts_audio.side_effect = [
            RuntimeError("TTS error"),
            b"audio-bytes",
        ]

        player = SentenceLevelTTSPlayer(mock_worker_client, no_tts=False)
        result = player._fetch_tts_audio_for_text("Hello world")
        assert result == b"audio-bytes"
        assert mock_worker_client.request_tts_audio.call_count == 2

        player.interrupt()

    def test_returns_none_after_both_attempts_fail(self):
        mock_worker_client = MagicMock()
        mock_worker_client.request_tts_audio.side_effect = RuntimeError("TTS error")

        player = SentenceLevelTTSPlayer(mock_worker_client, no_tts=False)
        result = player._fetch_tts_audio_for_text("Hello world")
        assert result is None
        assert mock_worker_client.request_tts_audio.call_count == 2

        player.interrupt()


# ===================================================================
# 9. Nova Sonic silence keepalive constant
# ===================================================================

class TestNovaSonicKeepalive:
    """Tests for Nova Sonic silence keepalive configuration."""

    def test_keepalive_interval_is_under_timeout(self):
        from clicky_desktop_runtime.nova_sonic_provider import (
            NOVA_SONIC_SILENCE_KEEPALIVE_INTERVAL_SECONDS,
        )
        # The keepalive must fire well before the 55-second idle timeout.
        assert NOVA_SONIC_SILENCE_KEEPALIVE_INTERVAL_SECONDS < 55.0
        assert NOVA_SONIC_SILENCE_KEEPALIVE_INTERVAL_SECONDS > 0.0


# ===================================================================
# 10. Nova Sonic interrupt lock
# ===================================================================

class TestNovaSonicInterruptLock:
    """Tests for NovaSonicVoicePipeline interrupt() thread safety."""

    def test_interrupt_has_lock(self):
        from clicky_desktop_runtime.nova_sonic_provider import NovaSonicVoicePipeline

        mock_deps = {
            "sounddevice": MagicMock(),
            "pyaudio": None,
            "aws_sdk_bedrock_runtime": MagicMock(),
            "smithy_aws_core": MagicMock(),
        }

        pipeline = NovaSonicVoicePipeline(
            dependencies=mock_deps,
            system_prompt="test",
        )

        # Verify the interrupt lock exists and is a threading.Lock.
        assert hasattr(pipeline, "_interrupt_lock")
        assert isinstance(pipeline._interrupt_lock, type(threading.Lock()))

        # Verify interrupt() can be called without error.
        pipeline.interrupt()

    def test_concurrent_interrupts_dont_crash(self):
        from clicky_desktop_runtime.nova_sonic_provider import NovaSonicVoicePipeline

        mock_deps = {
            "sounddevice": MagicMock(),
            "pyaudio": None,
            "aws_sdk_bedrock_runtime": MagicMock(),
            "smithy_aws_core": MagicMock(),
        }

        pipeline = NovaSonicVoicePipeline(
            dependencies=mock_deps,
            system_prompt="test",
        )

        # Put some items in the queue to drain.
        for _ in range(10):
            pipeline._audio_playback_queue.put(b"fake-audio")

        errors = []

        def call_interrupt():
            try:
                for _ in range(20):
                    pipeline.interrupt()
            except Exception as error:
                errors.append(error)

        threads = [threading.Thread(target=call_interrupt) for _ in range(4)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()

        assert len(errors) == 0


# ===================================================================
# 11. Retryable status codes
# ===================================================================

class TestRetryableStatusCodes:
    """Verify the set of retryable HTTP status codes."""

    def test_429_is_retryable(self):
        assert 429 in RETRYABLE_HTTP_STATUS_CODES

    def test_503_is_retryable(self):
        assert 503 in RETRYABLE_HTTP_STATUS_CODES

    def test_500_is_retryable(self):
        assert 500 in RETRYABLE_HTTP_STATUS_CODES

    def test_502_is_retryable(self):
        assert 502 in RETRYABLE_HTTP_STATUS_CODES

    def test_504_is_retryable(self):
        assert 504 in RETRYABLE_HTTP_STATUS_CODES

    def test_400_is_not_retryable(self):
        assert 400 not in RETRYABLE_HTTP_STATUS_CODES

    def test_401_is_not_retryable(self):
        assert 401 not in RETRYABLE_HTTP_STATUS_CODES

    def test_404_is_not_retryable(self):
        assert 404 not in RETRYABLE_HTTP_STATUS_CODES


# ===================================================================
# 12. Circuit breaker constants
# ===================================================================

class TestResilienceConstants:
    """Verify resilience constants are sensible."""

    def test_retry_max_attempts_is_reasonable(self):
        assert 1 <= RETRY_MAX_ATTEMPTS <= 10

    def test_retry_base_delay_is_positive(self):
        assert RETRY_BASE_DELAY_SECONDS > 0

    def test_circuit_breaker_threshold_is_reasonable(self):
        assert 2 <= CIRCUIT_BREAKER_FAILURE_THRESHOLD <= 20

    def test_circuit_breaker_cooldown_is_reasonable(self):
        assert 10.0 <= CIRCUIT_BREAKER_COOLDOWN_SECONDS <= 300.0

    def test_tts_max_queued_sentences_is_reasonable(self):
        assert 5 <= TTS_MAX_QUEUED_SENTENCES <= 50
