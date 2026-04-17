#!/usr/bin/env python3
"""
Unit tests for the nova_sonic_provider module.

Tests the NovaSonicSession, NovaSonicVoicePipeline, and availability checks
with mocked AWS SDK dependencies (no real Bedrock calls).

Usage:
    cd linux
    python -m pytest tests/test_nova_sonic_provider.py -v
"""

from __future__ import annotations

import os
import sys
import threading
import time
from unittest.mock import MagicMock, patch, AsyncMock
from typing import Any, Dict

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from clicky_desktop_runtime.nova_sonic_provider import (
    NOVA_SONIC_CHUNK_SIZE,
    NOVA_SONIC_INPUT_SAMPLE_RATE,
    NOVA_SONIC_MODEL_ID,
    NOVA_SONIC_OUTPUT_SAMPLE_RATE,
    NovaSonicSession,
    NovaSonicVoicePipeline,
    is_nova_sonic_available,
)


# ===================================================================
# 1. is_nova_sonic_available()
# ===================================================================

class TestNovaSonicAvailability:
    """Tests for the SDK availability check."""

    def test_available_when_both_sdks_present(self):
        deps = {
            "aws_sdk_bedrock_runtime": MagicMock(),
            "smithy_aws_core": MagicMock(),
        }
        assert is_nova_sonic_available(deps) is True

    def test_unavailable_when_bedrock_missing(self):
        deps = {
            "aws_sdk_bedrock_runtime": None,
            "smithy_aws_core": MagicMock(),
        }
        assert is_nova_sonic_available(deps) is False

    def test_unavailable_when_smithy_missing(self):
        deps = {
            "aws_sdk_bedrock_runtime": MagicMock(),
            "smithy_aws_core": None,
        }
        assert is_nova_sonic_available(deps) is False

    def test_unavailable_when_both_missing(self):
        deps = {
            "aws_sdk_bedrock_runtime": None,
            "smithy_aws_core": None,
        }
        assert is_nova_sonic_available(deps) is False

    def test_unavailable_when_keys_absent(self):
        deps = {}
        assert is_nova_sonic_available(deps) is False


# ===================================================================
# 2. NovaSonicSession — construction and config
# ===================================================================

class TestNovaSonicSessionConstruction:
    """Tests for NovaSonicSession initialization and config resolution."""

    def _make_deps(self) -> Dict[str, Any]:
        return {
            "aws_sdk_bedrock_runtime": MagicMock(),
            "smithy_aws_core": MagicMock(),
        }

    def test_raises_when_sdk_missing(self):
        deps = {"aws_sdk_bedrock_runtime": None, "smithy_aws_core": None}
        with pytest.raises(RuntimeError, match="Nova Sonic requires"):
            NovaSonicSession(deps, system_prompt="test")

    def test_default_region(self):
        with patch.dict(os.environ, {}, clear=True):
            # Remove any AWS region env vars.
            for key in ("AWS_DEFAULT_REGION", "AWS_REGION"):
                os.environ.pop(key, None)
            session = NovaSonicSession(self._make_deps(), system_prompt="test")
            assert session._region == "us-east-1"

    def test_region_from_env(self):
        with patch.dict(os.environ, {"AWS_DEFAULT_REGION": "eu-west-1"}):
            session = NovaSonicSession(self._make_deps(), system_prompt="test")
            assert session._region == "eu-west-1"

    def test_region_from_constructor(self):
        session = NovaSonicSession(
            self._make_deps(), system_prompt="test", aws_region="ap-southeast-1"
        )
        assert session._region == "ap-southeast-1"

    def test_default_model_id(self):
        with patch.dict(os.environ, {}, clear=True):
            os.environ.pop("CLICKY_NOVA_SONIC_MODEL", None)
            session = NovaSonicSession(self._make_deps(), system_prompt="test")
            assert session._model_id == NOVA_SONIC_MODEL_ID

    def test_model_id_from_env(self):
        with patch.dict(os.environ, {"CLICKY_NOVA_SONIC_MODEL": "amazon.nova-sonic-v1:0"}):
            session = NovaSonicSession(self._make_deps(), system_prompt="test")
            assert session._model_id == "amazon.nova-sonic-v1:0"

    def test_model_id_from_constructor(self):
        session = NovaSonicSession(
            self._make_deps(), system_prompt="test", model_id="custom-model"
        )
        assert session._model_id == "custom-model"

    def test_default_voice_id(self):
        with patch.dict(os.environ, {}, clear=True):
            os.environ.pop("CLICKY_NOVA_SONIC_VOICE", None)
            session = NovaSonicSession(self._make_deps(), system_prompt="test")
            assert session._voice_id == "matthew"

    def test_voice_id_from_env(self):
        with patch.dict(os.environ, {"CLICKY_NOVA_SONIC_VOICE": "ruth"}):
            session = NovaSonicSession(self._make_deps(), system_prompt="test")
            assert session._voice_id == "ruth"

    def test_system_prompt_stored(self):
        session = NovaSonicSession(self._make_deps(), system_prompt="Be helpful.")
        assert session._system_prompt == "Be helpful."

    def test_callbacks_stored(self):
        on_text = MagicMock()
        on_transcript = MagicMock()
        on_audio = MagicMock()
        on_error = MagicMock()

        session = NovaSonicSession(
            self._make_deps(),
            system_prompt="test",
            on_assistant_text=on_text,
            on_user_transcript=on_transcript,
            on_audio_output=on_audio,
            on_session_error=on_error,
        )
        assert session._on_assistant_text is on_text
        assert session._on_user_transcript is on_transcript
        assert session._on_audio_output is on_audio
        assert session._on_session_error is on_error

    def test_initial_state(self):
        session = NovaSonicSession(self._make_deps(), system_prompt="test")
        assert session._is_active is False
        assert session._client is None
        assert session._stream is None

    def test_send_audio_chunk_when_inactive_is_noop(self):
        session = NovaSonicSession(self._make_deps(), system_prompt="test")
        # Should not raise even when session is not active.
        session.send_audio_chunk(b"\x00" * 100)

    def test_stop_when_not_started_is_safe(self):
        session = NovaSonicSession(self._make_deps(), system_prompt="test")
        # Should not raise.
        session.stop()


# ===================================================================
# 3. NovaSonicVoicePipeline — construction and state
# ===================================================================

class TestNovaSonicVoicePipeline:
    """Tests for the high-level voice pipeline."""

    def _make_deps(self) -> Dict[str, Any]:
        return {
            "aws_sdk_bedrock_runtime": MagicMock(),
            "smithy_aws_core": MagicMock(),
            "sounddevice": MagicMock(),
            "pyaudio": None,
        }

    def test_pipeline_initial_state(self):
        pipeline = NovaSonicVoicePipeline(
            self._make_deps(), system_prompt="test"
        )
        assert pipeline._session is None
        assert pipeline._mic_stream is None
        assert pipeline._accumulated_user_transcript == ""
        assert pipeline._accumulated_assistant_text == ""

    def test_pipeline_callbacks_stored(self):
        on_user = MagicMock()
        on_assistant = MagicMock()
        on_status = MagicMock()
        on_complete = MagicMock()

        pipeline = NovaSonicVoicePipeline(
            self._make_deps(),
            system_prompt="test",
            on_user_transcript=on_user,
            on_assistant_text=on_assistant,
            on_status_update=on_status,
            on_interaction_complete=on_complete,
        )
        assert pipeline._on_user_transcript is on_user
        assert pipeline._on_assistant_text is on_assistant
        assert pipeline._on_status_update is on_status
        assert pipeline._on_interaction_complete is on_complete

    def test_handle_user_transcript_accumulates(self):
        on_user = MagicMock()
        pipeline = NovaSonicVoicePipeline(
            self._make_deps(),
            system_prompt="test",
            on_user_transcript=on_user,
        )
        pipeline._handle_user_transcript("hello world")
        assert pipeline._accumulated_user_transcript == "hello world"
        on_user.assert_called_once_with("hello world")

    def test_handle_assistant_text_accumulates(self):
        on_assistant = MagicMock()
        pipeline = NovaSonicVoicePipeline(
            self._make_deps(),
            system_prompt="test",
            on_assistant_text=on_assistant,
        )
        pipeline._handle_assistant_text("first ")
        pipeline._handle_assistant_text("second")
        assert pipeline._accumulated_assistant_text == "first second"
        assert on_assistant.call_count == 2

    def test_handle_audio_output_queues_bytes(self):
        pipeline = NovaSonicVoicePipeline(
            self._make_deps(), system_prompt="test"
        )
        audio_data = b"\x00\x01\x02\x03"
        pipeline._handle_audio_output(audio_data)
        assert not pipeline._audio_playback_queue.empty()
        queued = pipeline._audio_playback_queue.get_nowait()
        assert queued == audio_data

    def test_interrupt_clears_playback_queue(self):
        pipeline = NovaSonicVoicePipeline(
            self._make_deps(), system_prompt="test"
        )
        # Fill the queue.
        for _ in range(5):
            pipeline._audio_playback_queue.put(b"\x00" * 10)
        assert not pipeline._audio_playback_queue.empty()

        pipeline.interrupt()
        assert pipeline._audio_playback_queue.empty()
        # After interrupt, stop_playback is CLEARED (not set) so the playback
        # loop can resume for the next response after barge-in.
        assert not pipeline._stop_playback.is_set()

    def test_stop_session_fires_completion_callback(self):
        on_complete = MagicMock()
        pipeline = NovaSonicVoicePipeline(
            self._make_deps(),
            system_prompt="test",
            on_interaction_complete=on_complete,
        )
        pipeline._accumulated_user_transcript = "hello"
        pipeline._accumulated_assistant_text = "hi there"
        pipeline._stop_playback.set()  # Prevent playback thread from blocking.

        pipeline.stop_session()
        on_complete.assert_called_once_with("hello", "hi there")

    def test_stop_listening_without_start_is_safe(self):
        pipeline = NovaSonicVoicePipeline(
            self._make_deps(), system_prompt="test"
        )
        # Should not raise.
        pipeline.stop_listening()

    def test_handle_session_error_calls_status(self):
        on_status = MagicMock()
        pipeline = NovaSonicVoicePipeline(
            self._make_deps(),
            system_prompt="test",
            on_status_update=on_status,
        )
        pipeline._handle_session_error("connection lost")
        on_status.assert_called_once()
        call_arg = on_status.call_args[0][0]
        assert "connection lost" in call_arg


# ===================================================================
# 4. Audio constants
# ===================================================================

class TestNovaSonicConstants:
    """Verify audio configuration constants are correct for Nova Sonic API."""

    def test_input_sample_rate(self):
        assert NOVA_SONIC_INPUT_SAMPLE_RATE == 16000

    def test_output_sample_rate(self):
        assert NOVA_SONIC_OUTPUT_SAMPLE_RATE == 24000

    def test_chunk_size(self):
        assert NOVA_SONIC_CHUNK_SIZE == 1024

    def test_model_id_format(self):
        assert "nova" in NOVA_SONIC_MODEL_ID.lower()
        assert "sonic" in NOVA_SONIC_MODEL_ID.lower()
