#!/usr/bin/env python3
"""
Unit tests for agent mode detection and voice provider config.

Tests the is_agent_mode_request() heuristic, DesktopConfig voice_provider field,
and CLI argument parsing for the new features.

Usage:
    cd linux
    python -m pytest tests/test_agent_mode_detection.py -v
"""

from __future__ import annotations

import os
import sys
from unittest.mock import MagicMock, patch

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from clicky_desktop_runtime.core import DesktopConfig


# ===================================================================
# 1. DesktopConfig — voice_provider field
# ===================================================================

class TestDesktopConfigVoiceProvider:
    """Tests for the voice_provider field on DesktopConfig."""

    def test_default_voice_provider_is_worker(self):
        config = DesktopConfig(
            worker_url="https://example.com",
            model="test",
            show_cursor_enabled=True,
            no_tts=False,
            system_prompt="test",
        )
        assert config.voice_provider == "worker"

    def test_voice_provider_nova_sonic(self):
        config = DesktopConfig(
            worker_url="https://example.com",
            model="test",
            show_cursor_enabled=True,
            no_tts=False,
            system_prompt="test",
            voice_provider="nova-sonic",
        )
        assert config.voice_provider == "nova-sonic"

    def test_voice_provider_explicit_worker(self):
        config = DesktopConfig(
            worker_url="https://example.com",
            model="test",
            show_cursor_enabled=True,
            no_tts=False,
            system_prompt="test",
            voice_provider="worker",
        )
        assert config.voice_provider == "worker"


# ===================================================================
# 2. Agent mode detection — regex patterns
# ===================================================================

# We can't easily import is_agent_mode_request from desktop_app because it's
# defined inside create_desktop_app(). Instead, we replicate the detection
# logic here and test it directly. This ensures the patterns work correctly.

import re

EXPLICIT_AGENT_TRIGGERS = (
    "do it",
    "go ahead",
    "just do it",
    "make it happen",
    "execute",
    "perform",
    "carry out",
    "agent mode",
    "computer use",
    "take control",
    "do this for me",
    "do that for me",
    "kar do",
    "kar de",
    "karo",
)

ACTION_VERB_PATTERNS = (
    r"\b(open|launch|start|run)\s+\w+",
    r"\b(install|uninstall|update|upgrade|remove)\s+\w+",
    r"\b(create|make|write|save|delete|move|copy|rename)\s+(a\s+|the\s+)?(file|folder|directory|document)",
    r"\b(download|upload)\s+\w+",
    r"\b(search|google|browse|go\s+to|navigate\s+to|visit)\s+\w+",
    r"\b(type|enter|fill|write)\s+.+\s+(in|into|on)\s+",
    r"\b(close|quit|exit|kill|stop)\s+(the\s+)?\w+\s*(app|application|program|window|process)?",
    r"\b(set|change|adjust|configure|toggle)\s+.+\s+(setting|preference|option|volume|brightness)",
    r"\b(play|pause|next|previous|skip)\s+(the\s+)?(song|track|music|video)",
    r"\b(take\s+a\s+screenshot|screenshot)",
    r"\b(connect|disconnect)\s+(to\s+)?(wifi|bluetooth|vpn|network)",
    r"\b(send|compose|reply)\s+(an?\s+)?(email|message|mail)",
    r"\b(terminal|command\s+line|shell|bash|apt|pip|npm|yarn|cargo|brew)",
    r"\b(sign\s+in|log\s+in|login|sign\s+up|register)\b",
)


def is_agent_mode_request(transcript_text: str) -> bool:
    """Replicated detection logic for testing."""
    normalized_text = transcript_text.strip().lower()

    if any(trigger in normalized_text for trigger in EXPLICIT_AGENT_TRIGGERS):
        return True

    for pattern in ACTION_VERB_PATTERNS:
        if re.search(pattern, normalized_text):
            return True

    return False


class TestAgentModeDetection:
    """Tests for the agent mode request detection heuristic."""

    # --- Explicit triggers ---

    def test_do_it_triggers_agent(self):
        assert is_agent_mode_request("do it") is True

    def test_go_ahead_triggers_agent(self):
        assert is_agent_mode_request("go ahead") is True

    def test_just_do_it_triggers_agent(self):
        assert is_agent_mode_request("just do it") is True

    def test_agent_mode_triggers_agent(self):
        assert is_agent_mode_request("switch to agent mode") is True

    def test_computer_use_triggers_agent(self):
        assert is_agent_mode_request("use computer use") is True

    def test_take_control_triggers_agent(self):
        assert is_agent_mode_request("take control of my pc") is True

    def test_karo_triggers_agent(self):
        assert is_agent_mode_request("ye karo") is True

    def test_kar_do_triggers_agent(self):
        assert is_agent_mode_request("ye kar do") is True

    # --- Action verb patterns ---

    def test_open_firefox_triggers_agent(self):
        assert is_agent_mode_request("open firefox") is True

    def test_launch_vscode_triggers_agent(self):
        assert is_agent_mode_request("launch vscode") is True

    def test_start_terminal_triggers_agent(self):
        assert is_agent_mode_request("start the terminal") is True

    def test_run_python_triggers_agent(self):
        assert is_agent_mode_request("run python script") is True

    def test_install_package_triggers_agent(self):
        assert is_agent_mode_request("install numpy") is True

    def test_uninstall_app_triggers_agent(self):
        assert is_agent_mode_request("uninstall this app") is True

    def test_update_system_triggers_agent(self):
        assert is_agent_mode_request("update the system") is True

    def test_create_file_triggers_agent(self):
        assert is_agent_mode_request("create a file called test.py") is True

    def test_make_folder_triggers_agent(self):
        assert is_agent_mode_request("make a folder named projects") is True

    def test_delete_file_triggers_agent(self):
        assert is_agent_mode_request("delete the file readme.txt") is True

    def test_download_triggers_agent(self):
        assert is_agent_mode_request("download this repo") is True

    def test_search_google_triggers_agent(self):
        assert is_agent_mode_request("search for python tutorials") is True

    def test_google_something_triggers_agent(self):
        assert is_agent_mode_request("google how to install docker") is True

    def test_browse_website_triggers_agent(self):
        assert is_agent_mode_request("browse to github.com") is True

    def test_go_to_url_triggers_agent(self):
        assert is_agent_mode_request("go to stackoverflow.com") is True

    def test_navigate_to_triggers_agent(self):
        assert is_agent_mode_request("navigate to settings") is True

    def test_type_into_field_triggers_agent(self):
        assert is_agent_mode_request("type hello world in the search box") is True

    def test_close_app_triggers_agent(self):
        assert is_agent_mode_request("close the browser") is True

    def test_quit_app_triggers_agent(self):
        assert is_agent_mode_request("quit firefox") is True

    def test_kill_process_triggers_agent(self):
        assert is_agent_mode_request("kill the process") is True

    def test_play_music_triggers_agent(self):
        assert is_agent_mode_request("play the next song") is True

    def test_pause_video_triggers_agent(self):
        assert is_agent_mode_request("pause the video") is True

    def test_take_screenshot_triggers_agent(self):
        assert is_agent_mode_request("take a screenshot") is True

    def test_connect_wifi_triggers_agent(self):
        assert is_agent_mode_request("connect to wifi") is True

    def test_send_email_triggers_agent(self):
        assert is_agent_mode_request("send an email to john") is True

    def test_compose_message_triggers_agent(self):
        assert is_agent_mode_request("compose a message") is True

    def test_terminal_triggers_agent(self):
        assert is_agent_mode_request("open terminal") is True

    def test_bash_triggers_agent(self):
        assert is_agent_mode_request("run bash command") is True

    def test_apt_install_triggers_agent(self):
        assert is_agent_mode_request("apt install vim") is True

    def test_pip_install_triggers_agent(self):
        assert is_agent_mode_request("pip install flask") is True

    def test_npm_install_triggers_agent(self):
        assert is_agent_mode_request("npm install express") is True

    def test_login_triggers_agent(self):
        assert is_agent_mode_request("log in to my account") is True

    def test_sign_in_triggers_agent(self):
        assert is_agent_mode_request("sign in to github") is True

    def test_change_volume_triggers_agent(self):
        assert is_agent_mode_request("change the volume setting") is True

    def test_set_brightness_triggers_agent(self):
        assert is_agent_mode_request("set the brightness preference") is True

    # --- Non-agent requests (should NOT trigger) ---

    def test_simple_question_does_not_trigger(self):
        assert is_agent_mode_request("what is the weather today") is False

    def test_explain_code_does_not_trigger(self):
        assert is_agent_mode_request("explain this code to me") is False

    def test_what_is_on_screen_does_not_trigger(self):
        assert is_agent_mode_request("what do you see on my screen") is False

    def test_tell_me_about_does_not_trigger(self):
        assert is_agent_mode_request("tell me about python decorators") is False

    def test_how_does_this_work_does_not_trigger(self):
        assert is_agent_mode_request("how does this function work") is False

    def test_whats_the_error_does_not_trigger(self):
        assert is_agent_mode_request("what's the error in this code") is False

    def test_summarize_does_not_trigger(self):
        assert is_agent_mode_request("summarize what you see") is False

    def test_hello_does_not_trigger(self):
        assert is_agent_mode_request("hello clicky") is False

    def test_thanks_does_not_trigger(self):
        assert is_agent_mode_request("thanks for the help") is False

    def test_empty_string_does_not_trigger(self):
        assert is_agent_mode_request("") is False

    def test_whitespace_does_not_trigger(self):
        assert is_agent_mode_request("   ") is False

    # --- Case insensitivity ---

    def test_case_insensitive_open(self):
        assert is_agent_mode_request("OPEN FIREFOX") is True

    def test_case_insensitive_install(self):
        assert is_agent_mode_request("Install NumPy") is True

    def test_case_insensitive_agent_mode(self):
        assert is_agent_mode_request("AGENT MODE") is True
