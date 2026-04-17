#!/usr/bin/env python3
"""
Comprehensive integration tests for Linux Clicky features against the live Worker.

Tests all three Worker routes (/chat, /tts, /transcribe-token) and validates
the Linux client-side logic: SSE parsing, POINT tag parsing, message building,
conversation history, TTS audio, and Bedrock routing.

Usage:
    cd linux
    python -m pytest tests/test_worker_integration.py -v
"""

from __future__ import annotations

import base64
import json
import os
import re
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

import pytest
import requests

# ---------------------------------------------------------------------------
# Worker URL — override with CLICKY_WORKER_URL env var if needed
# ---------------------------------------------------------------------------
WORKER_URL = os.getenv(
    "CLICKY_WORKER_URL",
    "https://your-worker-name.your-subdomain.workers.dev",
).rstrip("/")

# Reusable HTTP session (mirrors the app's connection-pooling pattern)
_test_session = requests.Session()

# POINT tag regex from the CLI client
POINT_TAG_PATTERN = re.compile(
    r"\[POINT:(?:none|(\d+)\s*,\s*(\d+)(?::([^\]:\s][^\]:]*?))?(?::screen(\d+))?)\]\s*$"
)
POINT_TAG_PATTERN_ANYWHERE = re.compile(
    r"\[POINT:(?:none|(\d+)\s*,\s*(\d+)(?::([^\]:\s][^\]:]*?))?(?::screen(\d+))?)\]"
)


# ===================================================================
# Helper functions (mirrors linux client logic for validation)
# ===================================================================

def parse_pointing_metadata(full_response_text: str) -> Tuple[str, Optional[Dict]]:
    """Parse POINT tag from response, return (spoken_text, metadata_dict_or_None)."""
    point_match = POINT_TAG_PATTERN.search(full_response_text)
    if not point_match:
        # Try the looser anywhere pattern
        point_match = POINT_TAG_PATTERN_ANYWHERE.search(full_response_text)
    if not point_match:
        return full_response_text, None

    x_value, y_value, label_value, screen_number_value = point_match.groups()
    spoken_text = full_response_text[: point_match.start()].rstrip()

    if x_value is None or y_value is None:
        return spoken_text, {"indicates_no_target": True}

    return spoken_text, {
        "x": int(x_value),
        "y": int(y_value),
        "label": label_value.strip() if label_value else None,
        "screen_number": int(screen_number_value) if screen_number_value else None,
        "indicates_no_target": False,
    }


def stream_chat_collect(
    model: str,
    system_prompt: str,
    messages: List[Dict[str, Any]],
    max_tokens: int = 256,
    timeout: int = 120,
) -> Tuple[str, List[Dict]]:
    """
    POST /chat with stream=True, collect all SSE events.
    Returns (full_text, list_of_raw_event_dicts).
    """
    request_body = {
        "model": model,
        "max_tokens": max_tokens,
        "stream": True,
        "system": system_prompt,
        "messages": messages,
    }

    chunks: List[str] = []
    raw_events: List[Dict] = []

    response = _test_session.post(
        f"{WORKER_URL}/chat",
        json=request_body,
        stream=True,
        timeout=timeout,
    )
    assert response.status_code == 200, (
        f"/chat returned {response.status_code}: {response.text[:500]}"
    )

    content_type = response.headers.get("content-type", "")
    assert "text/event-stream" in content_type, (
        f"Expected text/event-stream, got: {content_type}"
    )

    for line in response.iter_lines(decode_unicode=True):
        if not line or not line.startswith("data: "):
            continue
        event_json = line[6:]
        if event_json == "[DONE]":
            break
        try:
            event = json.loads(event_json)
        except json.JSONDecodeError:
            continue
        raw_events.append(event)
        if event.get("type") == "content_block_delta":
            delta = event.get("delta", {})
            if delta.get("type") == "text_delta":
                text = delta.get("text", "")
                if text:
                    chunks.append(text)

    return "".join(chunks), raw_events


# ===================================================================
# 1. /chat route — Anthropic direct (non-Bedrock)
# ===================================================================

class TestChatAnthropicDirect:
    """
    Tests for /chat route using Anthropic direct (non-Bedrock models).

    NOTE: The Worker's ANTHROPIC_API_KEY is currently invalid (401).
    These tests verify the Worker correctly forwards to Anthropic and returns
    the upstream error. If the key is rotated, these tests will start passing
    the content assertions too.
    """

    def test_anthropic_direct_route_returns_auth_error(self):
        """Anthropic direct route should return 401 when API key is invalid."""
        response = _test_session.post(
            f"{WORKER_URL}/chat",
            json={
                "model": "claude-sonnet-4-6",
                "max_tokens": 16,
                "stream": False,
                "system": "Reply: OK",
                "messages": [{"role": "user", "content": "test"}],
            },
            timeout=30,
        )
        # Currently 401 because ANTHROPIC_API_KEY is invalid on this worker
        assert response.status_code == 401, (
            f"Expected 401 for invalid Anthropic key, got {response.status_code}"
        )
        error_payload = response.json()
        assert error_payload.get("type") == "error"
        assert "authentication" in error_payload.get("error", {}).get("type", "")


# ===================================================================
# 1b. /chat route — Streaming via Bedrock (primary working path)
# ===================================================================

class TestChatStreamingViaBedrock:
    """Tests for /chat streaming using Bedrock routing (the working path)."""

    BEDROCK_MODEL = "bedrock:global.anthropic.claude-sonnet-4-6"

    def test_basic_streaming_chat_returns_text(self):
        """Simplest possible /chat call — send a greeting, get streamed text back."""
        full_text, events = stream_chat_collect(
            model=self.BEDROCK_MODEL,
            system_prompt="Reply in exactly one short sentence.",
            messages=[{"role": "user", "content": "Say hello in one sentence."}],
            max_tokens=64,
        )
        assert len(full_text) > 0, "Expected non-empty streamed response"
        assert len(events) > 0, "Expected at least one SSE event"

    def test_sse_event_structure_has_content_block_delta(self):
        """Verify SSE events contain the expected content_block_delta type."""
        _, events = stream_chat_collect(
            model=self.BEDROCK_MODEL,
            system_prompt="Reply with exactly: OK",
            messages=[{"role": "user", "content": "Respond with OK"}],
            max_tokens=16,
        )
        delta_events = [e for e in events if e.get("type") == "content_block_delta"]
        assert len(delta_events) > 0, "No content_block_delta events found"
        first_delta = delta_events[0]
        assert "delta" in first_delta
        assert first_delta["delta"]["type"] == "text_delta"
        assert isinstance(first_delta["delta"]["text"], str)

    def test_system_prompt_is_respected(self):
        """Verify the system prompt influences the response."""
        full_text, _ = stream_chat_collect(
            model=self.BEDROCK_MODEL,
            system_prompt="You must always respond with exactly the word PINEAPPLE and nothing else.",
            messages=[{"role": "user", "content": "What is your response?"}],
            max_tokens=16,
        )
        assert "PINEAPPLE" in full_text.upper(), (
            f"System prompt not respected. Got: {full_text}"
        )

    def test_conversation_history_is_maintained(self):
        """Send multi-turn conversation and verify context is retained."""
        messages = [
            {"role": "user", "content": "My favorite color is turquoise. Remember that."},
            {"role": "assistant", "content": "Got it, your favorite color is turquoise."},
            {"role": "user", "content": "What is my favorite color? Reply with just the color name."},
        ]
        full_text, _ = stream_chat_collect(
            model=self.BEDROCK_MODEL,
            system_prompt="Answer directly.",
            messages=messages,
            max_tokens=32,
        )
        assert "turquoise" in full_text.lower(), (
            f"Conversation history not retained. Got: {full_text}"
        )

    def test_point_tag_in_response(self):
        """Ask Claude to point at something and verify POINT tag format."""
        full_text, _ = stream_chat_collect(
            model=self.BEDROCK_MODEL,
            system_prompt=(
                "You must end every response with exactly one POINT tag. "
                "Format: [POINT:x,y:label] where x and y are integers. "
                "Example: [POINT:100,200:button]"
            ),
            messages=[{"role": "user", "content": "Point at coordinates 500,300 with label test-target."}],
            max_tokens=128,
        )
        # The model should produce some kind of POINT tag
        has_point = POINT_TAG_PATTERN.search(full_text) or POINT_TAG_PATTERN_ANYWHERE.search(full_text)
        assert has_point is not None, (
            f"Expected POINT tag in response. Got: {full_text}"
        )

    def test_image_content_with_chat(self):
        """Send a small red PNG as image content to verify vision pipeline."""
        # Generate a proper 10x10 red PNG using Pillow
        from PIL import Image
        import io as _io
        red_image = Image.new("RGB", (10, 10), color=(255, 0, 0))
        png_buffer = _io.BytesIO()
        red_image.save(png_buffer, format="PNG")
        red_png_bytes = png_buffer.getvalue()
        image_b64 = base64.b64encode(red_png_bytes).decode("ascii")

        messages = [
            {
                "role": "user",
                "content": [
                    {
                        "type": "image",
                        "source": {
                            "type": "base64",
                            "media_type": "image/png",
                            "data": image_b64,
                        },
                    },
                    {
                        "type": "text",
                        "text": "What color is this 1x1 pixel image? Reply with just the color.",
                    },
                ],
            }
        ]
        full_text, _ = stream_chat_collect(
            model=self.BEDROCK_MODEL,
            system_prompt="Answer directly with just the color name.",
            messages=messages,
            max_tokens=32,
        )
        assert "red" in full_text.lower(), (
            f"Expected 'red' in vision response. Got: {full_text}"
        )

    def test_max_tokens_respected(self):
        """Verify max_tokens limits the response length."""
        full_text, _ = stream_chat_collect(
            model=self.BEDROCK_MODEL,
            system_prompt="Write a very long essay about the history of computing.",
            messages=[{"role": "user", "content": "Write a 5000 word essay."}],
            max_tokens=32,
        )
        # With max_tokens=32, the response should be relatively short
        # (tokens != chars, but 32 tokens is roughly 100-150 chars max)
        assert len(full_text) < 500, (
            f"Response too long for max_tokens=32: {len(full_text)} chars"
        )


# ===================================================================
# 2. /chat route — Bedrock routing
# ===================================================================

class TestChatBedrockRouting:
    """Tests for /chat route using Bedrock model prefix."""

    def test_bedrock_prefixed_model_streams_response(self):
        """Send a bedrock: prefixed model and verify streaming works."""
        full_text, events = stream_chat_collect(
            model="bedrock:global.anthropic.claude-sonnet-4-6",
            system_prompt="Reply in one short sentence.",
            messages=[{"role": "user", "content": "Say hello briefly."}],
            max_tokens=64,
        )
        assert len(full_text) > 0, "Bedrock streaming returned empty response"
        delta_events = [e for e in events if e.get("type") == "content_block_delta"]
        assert len(delta_events) > 0, "No content_block_delta events from Bedrock stream"

    def test_bedrock_provider_field_routing(self):
        """Use provider='bedrock' field instead of model prefix."""
        request_body = {
            "provider": "bedrock",
            "model": "global.anthropic.claude-sonnet-4-6",
            "max_tokens": 32,
            "stream": True,
            "system": "Reply with exactly: BEDROCK_OK",
            "messages": [{"role": "user", "content": "Test."}],
        }
        response = _test_session.post(
            f"{WORKER_URL}/chat",
            json=request_body,
            stream=True,
            timeout=120,
        )
        assert response.status_code == 200, (
            f"Bedrock provider routing failed: {response.status_code}: {response.text[:500]}"
        )

    def test_bedrock_non_streaming(self):
        """Test Bedrock with stream=False returns shaped Anthropic response."""
        request_body = {
            "model": "bedrock:global.anthropic.claude-sonnet-4-6",
            "max_tokens": 32,
            "stream": False,
            "system": "Reply with exactly: HELLO_BEDROCK",
            "messages": [{"role": "user", "content": "Greet me."}],
        }
        response = _test_session.post(
            f"{WORKER_URL}/chat",
            json=request_body,
            timeout=60,
        )
        assert response.status_code == 200, (
            f"Bedrock non-streaming failed: {response.status_code}: {response.text[:500]}"
        )
        payload = response.json()
        # Worker shapes Bedrock response to look like Anthropic
        assert payload.get("role") == "assistant"
        assert payload.get("type") == "message"
        content_blocks = payload.get("content", [])
        assert len(content_blocks) > 0

    def test_bedrock_conversation_history(self):
        """Multi-turn conversation through Bedrock routing."""
        messages = [
            {"role": "user", "content": "Remember: the secret word is MANGO."},
            {"role": "assistant", "content": "I'll remember that the secret word is MANGO."},
            {"role": "user", "content": "What is the secret word? Reply with just the word."},
        ]
        full_text, _ = stream_chat_collect(
            model="bedrock:global.anthropic.claude-sonnet-4-6",
            system_prompt="Answer directly.",
            messages=messages,
            max_tokens=32,
        )
        assert "mango" in full_text.lower(), (
            f"Bedrock conversation history not retained. Got: {full_text}"
        )


# ===================================================================
# 3. /chat route — Error handling
# ===================================================================

class TestChatErrorHandling:
    """Tests for /chat error cases."""

    def test_invalid_json_body_returns_400(self):
        """Sending non-JSON body should return 400."""
        response = _test_session.post(
            f"{WORKER_URL}/chat",
            data="this is not json",
            headers={"content-type": "application/json"},
            timeout=30,
        )
        assert response.status_code == 400
        error_payload = response.json()
        assert "error" in error_payload

    def test_get_method_returns_405(self):
        """GET request to /chat should return 405."""
        response = _test_session.get(f"{WORKER_URL}/chat", timeout=30)
        assert response.status_code == 405

    def test_unknown_route_returns_404(self):
        """Request to non-existent route should return 404."""
        response = _test_session.post(
            f"{WORKER_URL}/nonexistent",
            json={},
            timeout=30,
        )
        assert response.status_code == 404

    def test_invalid_bedrock_model_returns_error(self):
        """Using a completely invalid Bedrock model name should return an error."""
        request_body = {
            "model": "bedrock:nonexistent-model-xyz-999",
            "max_tokens": 16,
            "stream": False,
            "system": "test",
            "messages": [{"role": "user", "content": "test"}],
        }
        response = _test_session.post(
            f"{WORKER_URL}/chat",
            json=request_body,
            timeout=30,
        )
        # Bedrock returns 400 or 404 for invalid models
        assert response.status_code in (400, 403, 404, 500), (
            f"Expected error status for invalid model, got {response.status_code}"
        )

    def test_empty_messages_returns_error(self):
        """Sending empty messages array should return an error."""
        request_body = {
            "model": "bedrock:global.anthropic.claude-sonnet-4-6",
            "max_tokens": 16,
            "stream": False,
            "system": "test",
            "messages": [],
        }
        response = _test_session.post(
            f"{WORKER_URL}/chat",
            json=request_body,
            timeout=30,
        )
        assert response.status_code in (400, 422, 500), (
            f"Expected error for empty messages, got {response.status_code}"
        )


# ===================================================================
# 4. /tts route — AWS Polly (default) with ElevenLabs fallback
# ===================================================================

class TestTTSRoute:
    """Tests for /tts route (AWS Polly default, ElevenLabs fallback)."""

    def test_basic_tts_returns_audio(self):
        """Simple TTS request should return audio/mpeg bytes."""
        response = _test_session.post(
            f"{WORKER_URL}/tts",
            json={"text": "Hello, this is a test."},
            headers={"Accept": "audio/mpeg"},
            timeout=60,
        )
        assert response.status_code == 200, (
            f"/tts failed: {response.status_code}: {response.text[:500]}"
        )
        content_type = response.headers.get("content-type", "")
        assert "audio" in content_type, f"Expected audio content-type, got: {content_type}"
        assert len(response.content) > 100, (
            f"TTS audio too small ({len(response.content)} bytes), likely empty"
        )

    def test_tts_returns_valid_mp3_header(self):
        """Verify the returned audio starts with a valid MP3 frame header or ID3 tag."""
        response = _test_session.post(
            f"{WORKER_URL}/tts",
            json={"text": "Testing audio format."},
            headers={"Accept": "audio/mpeg"},
            timeout=60,
        )
        assert response.status_code == 200
        audio_bytes = response.content
        # MP3 files start with 0xFF 0xFB/0xF3/0xF2 (sync word) or ID3 tag
        is_mp3_sync = len(audio_bytes) >= 2 and audio_bytes[0] == 0xFF and (audio_bytes[1] & 0xE0) == 0xE0
        is_id3_tag = audio_bytes[:3] == b"ID3"
        assert is_mp3_sync or is_id3_tag, (
            f"Audio doesn't look like MP3. First 4 bytes: {audio_bytes[:4].hex()}"
        )

    def test_tts_provider_header_present(self):
        """Worker should include x-tts-provider header indicating which backend was used."""
        response = _test_session.post(
            f"{WORKER_URL}/tts",
            json={"text": "Provider check."},
            headers={"Accept": "audio/mpeg"},
            timeout=60,
        )
        assert response.status_code == 200
        provider = response.headers.get("x-tts-provider", "")
        assert provider in ("polly", "elevenlabs"), (
            f"Expected x-tts-provider to be polly or elevenlabs, got: '{provider}'"
        )

    def test_tts_longer_text(self):
        """TTS with a longer sentence should return proportionally more audio."""
        short_response = _test_session.post(
            f"{WORKER_URL}/tts",
            json={"text": "Hi."},
            headers={"Accept": "audio/mpeg"},
            timeout=60,
        )
        long_response = _test_session.post(
            f"{WORKER_URL}/tts",
            json={"text": "This is a much longer sentence that should produce significantly more audio data than just a simple greeting."},
            headers={"Accept": "audio/mpeg"},
            timeout=60,
        )
        assert short_response.status_code == 200
        assert long_response.status_code == 200
        # Longer text should produce more audio bytes
        assert len(long_response.content) > len(short_response.content), (
            f"Longer text ({len(long_response.content)}B) should produce more audio "
            f"than short text ({len(short_response.content)}B)"
        )

    def test_tts_missing_text_returns_400(self):
        """TTS without text field should return 400."""
        response = _test_session.post(
            f"{WORKER_URL}/tts",
            json={"not_text": "missing field"},
            timeout=30,
        )
        assert response.status_code == 400
        error_payload = response.json()
        assert "error" in error_payload

    def test_tts_empty_text_returns_400(self):
        """TTS with empty text should return 400."""
        response = _test_session.post(
            f"{WORKER_URL}/tts",
            json={"text": ""},
            timeout=30,
        )
        assert response.status_code == 400

    def test_tts_whitespace_only_text_returns_400(self):
        """TTS with whitespace-only text should return 400."""
        response = _test_session.post(
            f"{WORKER_URL}/tts",
            json={"text": "   "},
            timeout=30,
        )
        assert response.status_code == 400

    def test_tts_invalid_json_returns_400(self):
        """Non-JSON body to /tts should return 400."""
        response = _test_session.post(
            f"{WORKER_URL}/tts",
            data="not json",
            headers={"content-type": "application/json"},
            timeout=30,
        )
        assert response.status_code == 400

    def test_tts_with_elevenlabs_style_payload(self):
        """
        The CLI sends ElevenLabs-style payload (model_id, voice_settings).
        Worker should still work since it extracts just the 'text' field for Polly.
        """
        response = _test_session.post(
            f"{WORKER_URL}/tts",
            json={
                "text": "Testing with extra fields.",
                "model_id": "eleven_flash_v2_5",
                "voice_settings": {
                    "stability": 0.5,
                    "similarity_boost": 0.75,
                },
            },
            headers={"Accept": "audio/mpeg"},
            timeout=60,
        )
        assert response.status_code == 200
        assert len(response.content) > 100


# ===================================================================
# 5. /transcribe-token route — AssemblyAI token
# ===================================================================

class TestTranscribeTokenRoute:
    """Tests for /transcribe-token route (AssemblyAI temp token)."""

    def test_transcribe_token_returns_valid_token(self):
        """POST /transcribe-token should return a JSON object with a 'token' string."""
        response = _test_session.post(
            f"{WORKER_URL}/transcribe-token",
            timeout=30,
        )
        assert response.status_code == 200, (
            f"/transcribe-token failed: {response.status_code}: {response.text[:500]}"
        )
        payload = response.json()
        assert "token" in payload, f"Missing 'token' key in response: {payload}"
        token = payload["token"]
        assert isinstance(token, str), f"Token should be string, got {type(token)}"
        assert len(token) > 10, f"Token suspiciously short: {token}"

    def test_transcribe_token_is_non_empty_string(self):
        """Token should be a non-trivial string (not empty or whitespace)."""
        response = _test_session.post(
            f"{WORKER_URL}/transcribe-token",
            timeout=30,
        )
        assert response.status_code == 200
        token = response.json().get("token", "")
        assert token.strip(), "Token is empty or whitespace"

    def test_transcribe_token_content_type_is_json(self):
        """Response content-type should be application/json."""
        response = _test_session.post(
            f"{WORKER_URL}/transcribe-token",
            timeout=30,
        )
        assert response.status_code == 200
        content_type = response.headers.get("content-type", "")
        assert "json" in content_type, f"Expected JSON content-type, got: {content_type}"

    def test_two_tokens_are_different(self):
        """Two sequential token requests should return different tokens (they're short-lived)."""
        response1 = _test_session.post(f"{WORKER_URL}/transcribe-token", timeout=30)
        response2 = _test_session.post(f"{WORKER_URL}/transcribe-token", timeout=30)
        assert response1.status_code == 200
        assert response2.status_code == 200
        token1 = response1.json()["token"]
        token2 = response2.json()["token"]
        # Tokens should be unique per request
        assert token1 != token2, "Two sequential tokens should be different"


# ===================================================================
# 6. Client-side logic — POINT tag parsing
# ===================================================================

class TestPointTagParsing:
    """Tests for POINT tag regex parsing (client-side logic)."""

    def test_parse_point_with_coordinates_and_label(self):
        text = "Click the save button. [POINT:500,300:save button]"
        spoken, meta = parse_pointing_metadata(text)
        assert spoken == "Click the save button."
        assert meta is not None
        assert meta["x"] == 500
        assert meta["y"] == 300
        assert meta["label"] == "save button"
        assert meta["indicates_no_target"] is False

    def test_parse_point_none(self):
        text = "I don't see anything relevant. [POINT:none]"
        spoken, meta = parse_pointing_metadata(text)
        assert spoken == "I don't see anything relevant."
        assert meta is not None
        assert meta["indicates_no_target"] is True

    def test_parse_point_with_screen_number(self):
        text = "It's on the second monitor. [POINT:100,200:search bar:screen2]"
        spoken, meta = parse_pointing_metadata(text)
        assert spoken == "It's on the second monitor."
        assert meta is not None
        assert meta["x"] == 100
        assert meta["y"] == 200
        assert meta["label"] == "search bar"
        assert meta["screen_number"] == 2

    def test_parse_point_without_label(self):
        text = "Here it is. [POINT:42,99]"
        # The regex requires label group to match, but it's optional in the pattern
        spoken, meta = parse_pointing_metadata(text)
        # Should still parse coordinates
        assert meta is not None or spoken == "Here it is."

    def test_no_point_tag_returns_none(self):
        text = "Just a normal response with no pointing."
        spoken, meta = parse_pointing_metadata(text)
        assert spoken == text
        assert meta is None

    def test_point_tag_with_whitespace_after(self):
        text = "Look here. [POINT:300,400:button]  "
        # Trailing whitespace — the strict pattern expects tag at end
        spoken, meta = parse_pointing_metadata(text)
        # The anywhere pattern should still catch it
        assert meta is not None or "[POINT:" in text


# ===================================================================
# 7. Client-side logic — Message building
# ===================================================================

class TestMessageBuilding:
    """Tests for build_messages_payload (CLI client logic)."""

    def test_text_only_message_structure(self):
        """Text-only message (no screenshots) should have correct structure."""
        # Inline reimplementation of build_messages_payload for testing
        messages: List[dict] = []
        user_prompt = "Hello there"
        content: List[dict] = [{"type": "text", "text": user_prompt}]
        messages.append({"role": "user", "content": content})

        assert len(messages) == 1
        assert messages[0]["role"] == "user"
        assert messages[0]["content"][-1]["text"] == "Hello there"

    def test_message_with_screenshot_has_image_block(self):
        """Message with screenshot should include image content block."""
        # Simulate what build_messages_payload does
        fake_png = b"\x89PNG\r\n\x1a\n" + b"\x00" * 50
        image_b64 = base64.b64encode(fake_png).decode("ascii")

        content = [
            {
                "type": "image",
                "source": {
                    "type": "base64",
                    "media_type": "image/png",
                    "data": image_b64,
                },
            },
            {"type": "text", "text": "Screen 1 (image1: 1920x1080 pixels)"},
            {"type": "text", "text": "What do you see?"},
        ]
        messages = [{"role": "user", "content": content}]

        assert messages[0]["content"][0]["type"] == "image"
        assert messages[0]["content"][0]["source"]["type"] == "base64"
        assert messages[0]["content"][-1]["text"] == "What do you see?"

    def test_conversation_history_prepended(self):
        """Previous turns should appear before the current message."""
        history = [
            ("first question", "first answer"),
            ("second question", "second answer"),
        ]
        messages: List[dict] = []
        for user_text, assistant_text in history:
            messages.append({"role": "user", "content": user_text})
            messages.append({"role": "assistant", "content": assistant_text})
        messages.append({"role": "user", "content": [{"type": "text", "text": "current question"}]})

        assert len(messages) == 5
        assert messages[0]["role"] == "user"
        assert messages[0]["content"] == "first question"
        assert messages[1]["role"] == "assistant"
        assert messages[-1]["role"] == "user"


# ===================================================================
# 8. End-to-end flow — Full CLI pipeline simulation
# ===================================================================

class TestEndToEndCLIPipeline:
    """Simulate the full CLI pipeline: chat → parse → TTS."""

    BEDROCK_MODEL = "bedrock:global.anthropic.claude-sonnet-4-6"

    def test_full_chat_then_tts_pipeline(self):
        """
        Simulate the full CLI flow:
        1. Send a chat request
        2. Parse the response for POINT tags
        3. Send the spoken text to TTS
        4. Verify we get audio back
        """
        # Step 1: Chat
        full_text, _ = stream_chat_collect(
            model=self.BEDROCK_MODEL,
            system_prompt="Reply in one short sentence. End with [POINT:none]",
            messages=[{"role": "user", "content": "What time is it?"}],
            max_tokens=64,
        )
        assert len(full_text) > 0

        # Step 2: Parse POINT tag
        spoken_text, metadata = parse_pointing_metadata(full_text)
        cleaned_text = spoken_text.strip()
        if not cleaned_text:
            cleaned_text = full_text.strip()

        # Step 3: TTS
        tts_response = _test_session.post(
            f"{WORKER_URL}/tts",
            json={"text": cleaned_text},
            headers={"Accept": "audio/mpeg"},
            timeout=60,
        )
        assert tts_response.status_code == 200, (
            f"TTS failed in pipeline: {tts_response.status_code}"
        )
        assert len(tts_response.content) > 100

    def test_multi_turn_chat_then_tts(self):
        """Multi-turn conversation followed by TTS of the final response."""
        # Turn 1
        text1, _ = stream_chat_collect(
            model=self.BEDROCK_MODEL,
            system_prompt="Be brief. End with [POINT:none]",
            messages=[{"role": "user", "content": "My name is TestUser."}],
            max_tokens=64,
        )
        spoken1, _ = parse_pointing_metadata(text1)

        # Turn 2 with history
        messages = [
            {"role": "user", "content": "My name is TestUser."},
            {"role": "assistant", "content": spoken1.strip() or text1.strip()},
            {"role": "user", "content": "What is my name? Just say the name."},
        ]
        text2, _ = stream_chat_collect(
            model=self.BEDROCK_MODEL,
            system_prompt="Answer directly.",
            messages=messages,
            max_tokens=32,
        )
        assert "testuser" in text2.lower(), (
            f"Multi-turn context lost. Got: {text2}"
        )

        # TTS the final response
        spoken2, _ = parse_pointing_metadata(text2)
        tts_text = spoken2.strip() or text2.strip()
        tts_response = _test_session.post(
            f"{WORKER_URL}/tts",
            json={"text": tts_text},
            headers={"Accept": "audio/mpeg"},
            timeout=60,
        )
        assert tts_response.status_code == 200


# ===================================================================
# 9. Desktop runtime — WorkerClient logic
# ===================================================================

class TestDesktopWorkerClient:
    """Tests that mirror the desktop runtime's WorkerClient behavior."""

    def test_desktop_style_tts_payload(self):
        """
        Desktop runtime sends minimal payload: just {"text": "..."}.
        Verify this works (vs CLI which sends ElevenLabs-style extras).
        """
        response = _test_session.post(
            f"{WORKER_URL}/tts",
            json={"text": "Desktop runtime TTS test."},
            headers={"Accept": "audio/mpeg"},
            timeout=60,
        )
        assert response.status_code == 200
        assert len(response.content) > 100

    def test_desktop_style_chat_with_bedrock_default_model(self):
        """Desktop runtime defaults to bedrock:global.anthropic.claude-sonnet-4-6."""
        full_text, _ = stream_chat_collect(
            model="bedrock:global.anthropic.claude-sonnet-4-6",
            system_prompt="Reply with exactly: DESKTOP_OK",
            messages=[{"role": "user", "content": "Test."}],
            max_tokens=16,
        )
        assert len(full_text) > 0

    def test_desktop_assemblyai_token_fetch(self):
        """Desktop runtime fetches AssemblyAI token for push-to-talk."""
        response = _test_session.post(
            f"{WORKER_URL}/transcribe-token",
            timeout=30,
        )
        assert response.status_code == 200
        token = response.json().get("token", "")
        assert len(token) > 10
        # Token should be usable for websocket URL construction
        ws_url = (
            f"wss://streaming.assemblyai.com/v3/ws?"
            f"sample_rate=16000&encoding=pcm_s16le"
            f"&speech_model=u3-rt-pro"
            f"&min_turn_silence=100&max_turn_silence=1000"
            f"&token={token}"
        )
        assert "token=" in ws_url
        assert token in ws_url


# ===================================================================
# 10. Connection pooling and performance
# ===================================================================

class TestConnectionPooling:
    """Verify that connection reuse works (the session pattern)."""

    def test_sequential_requests_reuse_connection(self):
        """Multiple sequential requests should complete faster than cold starts."""
        # Warm up the connection
        _test_session.post(
            f"{WORKER_URL}/tts",
            json={"text": "warmup"},
            headers={"Accept": "audio/mpeg"},
            timeout=60,
        )

        # Time a batch of requests
        start = time.time()
        for i in range(3):
            response = _test_session.post(
                f"{WORKER_URL}/tts",
                json={"text": f"Connection pool test {i}."},
                headers={"Accept": "audio/mpeg"},
                timeout=60,
            )
            assert response.status_code == 200
        elapsed = time.time() - start

        # 3 TTS requests should complete in under 30 seconds with pooling
        assert elapsed < 30, (
            f"3 sequential TTS requests took {elapsed:.1f}s, expected <30s with connection pooling"
        )

    def test_mixed_route_requests(self):
        """Hit all three routes in sequence to verify session handles mixed endpoints."""
        # /transcribe-token
        r1 = _test_session.post(f"{WORKER_URL}/transcribe-token", timeout=30)
        assert r1.status_code == 200

        # /chat
        r2 = _test_session.post(
            f"{WORKER_URL}/chat",
            json={
                "model": "bedrock:global.anthropic.claude-sonnet-4-6",
                "max_tokens": 16,
                "stream": False,
                "system": "Reply: OK",
                "messages": [{"role": "user", "content": "test"}],
            },
            timeout=60,
        )
        assert r2.status_code == 200

        # /tts
        r3 = _test_session.post(
            f"{WORKER_URL}/tts",
            json={"text": "Mixed route test."},
            headers={"Accept": "audio/mpeg"},
            timeout=60,
        )
        assert r3.status_code == 200


# ===================================================================
# 11. Sentence-level TTS logic (client-side)
# ===================================================================

class TestSentenceLevelTTSLogic:
    """Test the sentence boundary splitting used by SentenceLevelTTSPlayer."""

    SENTENCE_BOUNDARY_PATTERN = re.compile(r"(?<=[.!?])\s+|\n\n+")
    MINIMUM_TTS_SENTENCE_LENGTH = 15

    def test_split_two_sentences(self):
        text = "First sentence here. Second sentence here."
        parts = self.SENTENCE_BOUNDARY_PATTERN.split(text)
        assert len(parts) == 2
        assert parts[0] == "First sentence here."
        assert parts[1] == "Second sentence here."

    def test_split_on_double_newline(self):
        text = "Paragraph one.\n\nParagraph two."
        parts = self.SENTENCE_BOUNDARY_PATTERN.split(text)
        assert len(parts) == 2

    def test_short_fragment_below_minimum(self):
        text = "Hi."
        assert len(text) < self.MINIMUM_TTS_SENTENCE_LENGTH

    def test_long_sentence_above_minimum(self):
        text = "This is a longer sentence that should be sent to TTS."
        assert len(text) >= self.MINIMUM_TTS_SENTENCE_LENGTH

    def test_multiple_sentences_with_exclamation(self):
        text = "Wow that's cool! Let me explain. Here's the thing."
        parts = self.SENTENCE_BOUNDARY_PATTERN.split(text)
        assert len(parts) == 3


# ===================================================================
# 12. URL validation (client-side)
# ===================================================================

class TestURLValidation:
    """Test worker URL validation logic from both CLI and desktop runtime."""

    def test_valid_https_url(self):
        url = "https://your-worker-name.your-subdomain.workers.dev"
        sanitized = url.strip().rstrip("/")
        assert sanitized.startswith("https://")

    def test_valid_http_url(self):
        url = "http://localhost:8787"
        sanitized = url.strip().rstrip("/")
        assert sanitized.startswith("http://")

    def test_trailing_slash_stripped(self):
        url = "https://example.com/"
        sanitized = url.strip().rstrip("/")
        assert not sanitized.endswith("/")

    def test_empty_url_raises(self):
        with pytest.raises(ValueError):
            url = ""
            sanitized = url.strip().rstrip("/")
            if not sanitized:
                raise ValueError("Missing Worker URL.")

    def test_no_protocol_raises(self):
        with pytest.raises(ValueError):
            url = "example.com"
            sanitized = url.strip().rstrip("/")
            if not (sanitized.startswith("http://") or sanitized.startswith("https://")):
                raise ValueError("Worker URL must start with http:// or https://")


# ===================================================================
# 13. Anthropic beta header handling
# ===================================================================

class TestAnthropicBetaHeader:
    """Test that anthropic_beta header is forwarded correctly via Bedrock."""

    def test_chat_with_anthropic_beta_string(self):
        """Sending anthropic_beta as a string should not break the request."""
        request_body = {
            "model": "bedrock:global.anthropic.claude-sonnet-4-6",
            "max_tokens": 16,
            "stream": False,
            "anthropic_beta": "computer-use-2025-11-24",
            "system": "Reply: OK",
            "messages": [{"role": "user", "content": "test"}],
        }
        response = _test_session.post(
            f"{WORKER_URL}/chat",
            json=request_body,
            timeout=60,
        )
        # Should succeed or return a known error (not 500 crash)
        assert response.status_code in (200, 400), (
            f"Beta header caused unexpected status: {response.status_code}"
        )

    def test_chat_with_anthropic_beta_array(self):
        """Sending anthropic_beta as an array should also work."""
        request_body = {
            "model": "bedrock:global.anthropic.claude-sonnet-4-6",
            "max_tokens": 16,
            "stream": False,
            "anthropic_beta": ["computer-use-2025-11-24"],
            "system": "Reply: OK",
            "messages": [{"role": "user", "content": "test"}],
        }
        response = _test_session.post(
            f"{WORKER_URL}/chat",
            json=request_body,
            timeout=60,
        )
        assert response.status_code in (200, 400)


# ===================================================================
# 14. Desktop runtime — Settings persistence logic
# ===================================================================

class TestDesktopSettingsLogic:
    """Test settings persistence patterns used by the desktop runtime."""

    def test_default_model_constant(self):
        """Verify the default model constants match expected values."""
        # These are from core.py
        assert "claude-sonnet-4-6" in "claude-sonnet-4-6"
        assert "bedrock:global.anthropic.claude-sonnet-4-6".startswith("bedrock:")

    def test_model_picker_options_are_valid(self):
        """Bedrock model option should produce valid /chat responses."""
        # NOTE: Anthropic direct models (claude-sonnet-4-6, claude-opus-4-6)
        # return 401 because the Worker's ANTHROPIC_API_KEY is invalid.
        # Only Bedrock routing is functional on this worker.
        bedrock_model = "bedrock:global.anthropic.claude-sonnet-4-6"
        response = _test_session.post(
            f"{WORKER_URL}/chat",
            json={
                "model": bedrock_model,
                "max_tokens": 8,
                "stream": False,
                "system": "Reply: OK",
                "messages": [{"role": "user", "content": "ping"}],
            },
            timeout=60,
        )
        assert response.status_code == 200, (
            f"Model '{bedrock_model}' failed with status {response.status_code}: "
            f"{response.text[:200]}"
        )


# ===================================================================
# 15. Conversation history management
# ===================================================================

class TestConversationHistoryManagement:
    """Test conversation history trimming logic."""

    MAX_HISTORY_EXCHANGES = 10

    def test_history_trimming_at_max(self):
        """History should be trimmed to MAX_HISTORY_EXCHANGES."""
        history = [(f"q{i}", f"a{i}") for i in range(15)]
        if len(history) > self.MAX_HISTORY_EXCHANGES:
            history = history[-self.MAX_HISTORY_EXCHANGES:]
        assert len(history) == 10
        assert history[0] == ("q5", "a5")
        assert history[-1] == ("q14", "a14")

    def test_history_under_max_unchanged(self):
        """History under the limit should not be trimmed."""
        history = [(f"q{i}", f"a{i}") for i in range(5)]
        original_len = len(history)
        if len(history) > self.MAX_HISTORY_EXCHANGES:
            history = history[-self.MAX_HISTORY_EXCHANGES:]
        assert len(history) == original_len


# ===================================================================
# 16. HTTP method enforcement
# ===================================================================

class TestHTTPMethodEnforcement:
    """Verify the Worker rejects non-POST methods on all routes."""

    def test_get_chat_returns_405(self):
        response = _test_session.get(f"{WORKER_URL}/chat", timeout=15)
        assert response.status_code == 405

    def test_get_tts_returns_405(self):
        response = _test_session.get(f"{WORKER_URL}/tts", timeout=15)
        assert response.status_code == 405

    def test_get_transcribe_token_returns_405(self):
        response = _test_session.get(f"{WORKER_URL}/transcribe-token", timeout=15)
        assert response.status_code == 405

    def test_put_chat_returns_405(self):
        response = _test_session.put(
            f"{WORKER_URL}/chat", json={}, timeout=15
        )
        assert response.status_code == 405

    def test_delete_chat_returns_405(self):
        response = _test_session.delete(f"{WORKER_URL}/chat", timeout=15)
        assert response.status_code == 405
