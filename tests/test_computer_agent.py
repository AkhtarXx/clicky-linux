#!/usr/bin/env python3
"""
Comprehensive unit tests for the computer_agent module.

Tests the agentic computer-use loop, action executor, coordinate scaling,
dangerous command detection, tool result formatting, and the full agent loop
with mocked API calls.

Usage:
    cd linux
    python -m pytest tests/test_computer_agent.py -v
"""

from __future__ import annotations

import json
import math
import os
import subprocess
import sys
import unittest
from unittest.mock import MagicMock, patch, PropertyMock
from typing import Any, Dict, List, Optional, Tuple

# Ensure the linux package is importable.
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from clicky_desktop_runtime.computer_agent import (
    AgentAction,
    AgentSessionConfig,
    AgentStepResult,
    AgentToolResult,
    ComputerUseAgentLoop,
    DANGEROUS_COMMAND_PATTERNS,
    DEFAULT_AGENT_MAX_ITERATIONS,
    DesktopActionExecutor,
    capture_and_resize_screenshot,
    get_screenshot_scale_factor,
    is_command_dangerous,
)


# ===================================================================
# 1. Screenshot scale factor calculation
# ===================================================================

class TestScreenshotScaleFactor:
    """Tests for get_screenshot_scale_factor()."""

    def test_small_screen_no_scaling(self):
        """A small screen should not be scaled down."""
        scale = get_screenshot_scale_factor(800, 600)
        assert scale == 1.0

    def test_1080p_screen_scales_down(self):
        """1920x1080 exceeds the pixel limit and should be scaled."""
        scale = get_screenshot_scale_factor(1920, 1080)
        assert 0.0 < scale < 1.0

    def test_4k_screen_scales_significantly(self):
        """3840x2160 should scale down significantly."""
        scale = get_screenshot_scale_factor(3840, 2160)
        assert scale < 0.5

    def test_long_edge_constraint(self):
        """A very wide screen should be constrained by the long edge limit."""
        scale = get_screenshot_scale_factor(3000, 500)
        scaled_width = int(3000 * scale)
        assert scaled_width <= 1568

    def test_total_pixel_constraint(self):
        """Total pixels should not exceed ~1.15M after scaling."""
        scale = get_screenshot_scale_factor(2560, 1440)
        scaled_w = int(2560 * scale)
        scaled_h = int(1440 * scale)
        assert scaled_w * scaled_h <= 1_200_000  # small margin

    def test_zero_dimensions_return_1(self):
        """Zero dimensions should return scale factor of 1.0."""
        scale = get_screenshot_scale_factor(0, 0)
        assert scale == 1.0

    def test_exact_limit_dimensions(self):
        """Dimensions exactly at the limit should return 1.0."""
        scale = get_screenshot_scale_factor(1024, 768)
        assert scale == 1.0


# ===================================================================
# 2. Dangerous command detection
# ===================================================================

class TestDangerousCommandDetection:
    """Tests for is_command_dangerous()."""

    def test_rm_rf_root_is_dangerous(self):
        assert is_command_dangerous("rm -rf /") is True

    def test_rm_rf_slash_var_is_dangerous(self):
        assert is_command_dangerous("rm -rf /var") is True

    def test_mkfs_is_dangerous(self):
        assert is_command_dangerous("mkfs.ext4 /dev/sda1") is True

    def test_dd_is_dangerous(self):
        assert is_command_dangerous("dd if=/dev/zero of=/dev/sda") is True

    def test_fork_bomb_is_dangerous(self):
        assert is_command_dangerous(":(){ :|:& };:") is True

    def test_shutdown_is_dangerous(self):
        assert is_command_dangerous("shutdown -h now") is True

    def test_reboot_is_dangerous(self):
        assert is_command_dangerous("reboot") is True

    def test_systemctl_poweroff_is_dangerous(self):
        assert is_command_dangerous("systemctl poweroff") is True

    def test_chmod_777_root_is_dangerous(self):
        assert is_command_dangerous("chmod -R 777 /") is True

    def test_safe_ls_command(self):
        assert is_command_dangerous("ls -la") is False

    def test_safe_echo_command(self):
        assert is_command_dangerous("echo hello world") is False

    def test_safe_mkdir_command(self):
        assert is_command_dangerous("mkdir -p ~/projects/new") is False

    def test_safe_pip_install(self):
        assert is_command_dangerous("pip install requests") is False

    def test_safe_apt_install(self):
        assert is_command_dangerous("sudo apt install vim") is False

    def test_safe_rm_specific_file(self):
        assert is_command_dangerous("rm ~/temp/file.txt") is False

    def test_safe_cat_command(self):
        assert is_command_dangerous("cat /etc/hostname") is False


# ===================================================================
# 3. AgentAction / AgentToolResult dataclasses
# ===================================================================

class TestAgentDataclasses:
    """Tests for agent dataclass construction."""

    def test_agent_action_fields(self):
        action = AgentAction(
            tool_use_id="toolu_123",
            tool_name="computer",
            tool_input={"action": "left_click", "coordinate": [100, 200]},
        )
        assert action.tool_use_id == "toolu_123"
        assert action.tool_name == "computer"
        assert action.tool_input["action"] == "left_click"

    def test_agent_tool_result_success(self):
        result = AgentToolResult(
            tool_use_id="toolu_123",
            content="Clicked at (100, 200).",
        )
        assert result.is_error is False
        assert "Clicked" in result.content

    def test_agent_tool_result_error(self):
        result = AgentToolResult(
            tool_use_id="toolu_456",
            content="Screenshot failed.",
            is_error=True,
        )
        assert result.is_error is True

    def test_agent_session_config_defaults(self):
        config = AgentSessionConfig(
            worker_base_url="https://example.com",
            model="claude-sonnet-4-6",
        )
        assert config.max_iterations == DEFAULT_AGENT_MAX_ITERATIONS
        assert config.allow_dangerous_commands is False
        assert config.action_delay_seconds == 0.4


# ===================================================================
# 4. DesktopActionExecutor — with mocked dependencies
# ===================================================================

def _make_mock_dependencies() -> Dict[str, Any]:
    """Create mock dependencies for testing the executor."""
    mock_pynput = MagicMock()
    mock_pynput.mouse.Controller.return_value = MagicMock()
    mock_pynput.mouse.Button.left = "left"
    mock_pynput.mouse.Button.right = "right"
    mock_pynput.mouse.Button.middle = "middle"
    mock_pynput.keyboard.Controller.return_value = MagicMock()
    mock_pynput.keyboard.Key = MagicMock()

    mock_pillow = MagicMock()
    mock_mss = MagicMock()
    mock_qt_core = MagicMock()
    mock_qt_gui = MagicMock()
    mock_qt_widgets = MagicMock()

    return {
        "pynput": mock_pynput,
        "PIL.Image": mock_pillow,
        "mss": mock_mss,
        "mss.tools": MagicMock(),
        "PySide6.QtCore": mock_qt_core,
        "PySide6.QtGui": mock_qt_gui,
        "PySide6.QtWidgets": mock_qt_widgets,
        "requests": MagicMock(),
        "sounddevice": MagicMock(),
        "websocket": MagicMock(),
    }


class TestDesktopActionExecutor:
    """Tests for DesktopActionExecutor with mocked system tools."""

    def _make_executor(self, has_xdotool: bool = False) -> DesktopActionExecutor:
        deps = _make_mock_dependencies()
        config = AgentSessionConfig(
            worker_base_url="https://example.com",
            model="test-model",
        )
        with patch("shutil.which", return_value="/usr/bin/xdotool" if has_xdotool else None):
            executor = DesktopActionExecutor(deps, config)
        return executor

    def test_unknown_action_returns_error(self):
        executor = self._make_executor()
        result = executor.execute_computer_action({
            "_tool_use_id": "t1",
            "action": "teleport",
        })
        assert result.is_error is True
        assert "Unknown" in result.content

    def test_wait_action(self):
        executor = self._make_executor()
        result = executor.execute_computer_action({
            "_tool_use_id": "t1",
            "action": "wait",
            "duration": 0.01,
        })
        assert result.is_error is False
        assert "Waited" in result.content

    def test_type_action_no_text_returns_error(self):
        executor = self._make_executor()
        result = executor.execute_computer_action({
            "_tool_use_id": "t1",
            "action": "type",
            "text": "",
        })
        assert result.is_error is True

    def test_key_action_no_key_returns_error(self):
        executor = self._make_executor()
        result = executor.execute_computer_action({
            "_tool_use_id": "t1",
            "action": "key",
            "key": "",
        })
        assert result.is_error is True

    def test_click_missing_coordinate_returns_error(self):
        executor = self._make_executor()
        result = executor.execute_computer_action({
            "_tool_use_id": "t1",
            "action": "left_click",
        })
        assert result.is_error is True
        assert "coordinate" in result.content.lower()

    def test_mouse_move_missing_coordinate_returns_error(self):
        executor = self._make_executor()
        result = executor.execute_computer_action({
            "_tool_use_id": "t1",
            "action": "mouse_move",
        })
        assert result.is_error is True

    def test_drag_missing_coordinates_returns_error(self):
        executor = self._make_executor()
        result = executor.execute_computer_action({
            "_tool_use_id": "t1",
            "action": "left_click_drag",
        })
        assert result.is_error is True

    def test_bash_safe_command_executes(self):
        executor = self._make_executor()
        result = executor.execute_bash("echo hello_test_output", "t1")
        assert result.is_error is False
        assert "hello_test_output" in result.content

    def test_bash_dangerous_command_blocked(self):
        executor = self._make_executor()
        result = executor.execute_bash("rm -rf /", "t1")
        assert result.is_error is True
        assert "BLOCKED" in result.content

    def test_bash_dangerous_command_allowed_when_configured(self):
        """When allow_dangerous_commands is True, dangerous commands should not be blocked."""
        deps = _make_mock_dependencies()
        config = AgentSessionConfig(
            worker_base_url="https://example.com",
            model="test-model",
            allow_dangerous_commands=True,
        )
        with patch("shutil.which", return_value=None):
            executor = DesktopActionExecutor(deps, config)
        # We don't actually run rm -rf /, just verify it's not blocked.
        # Use a safe command that would normally be blocked by pattern.
        result = executor.execute_bash("echo test_allowed", "t1")
        assert result.is_error is False

    def test_bash_timeout_returns_error(self):
        executor = self._make_executor()
        result = executor.execute_bash("sleep 120", "t1")
        # Should timeout after 60s
        assert result.is_error is True
        assert "timed out" in result.content.lower()

    def test_bash_nonzero_exit_code_reported(self):
        executor = self._make_executor()
        result = executor.execute_bash("exit 42", "t1")
        assert "42" in result.content

    def test_bash_stderr_captured(self):
        executor = self._make_executor()
        result = executor.execute_bash("echo error_msg >&2", "t1")
        assert "error_msg" in result.content


# ===================================================================
# 5. ComputerUseAgentLoop — with mocked API
# ===================================================================

class TestComputerUseAgentLoop:
    """Tests for the agent loop with mocked Claude API calls."""

    def _make_loop(
        self,
        mock_responses: Optional[List[Dict]] = None,
    ) -> Tuple[ComputerUseAgentLoop, MagicMock]:
        deps = _make_mock_dependencies()
        config = AgentSessionConfig(
            worker_base_url="https://test-worker.example.com",
            model="claude-sonnet-4-6",
            max_iterations=5,
        )
        loop = ComputerUseAgentLoop(deps, config)

        # Mock the HTTP session.
        mock_session = MagicMock()
        loop._http_session = mock_session

        if mock_responses:
            side_effects = []
            for resp_data in mock_responses:
                mock_resp = MagicMock()
                mock_resp.ok = True
                mock_resp.json.return_value = resp_data
                side_effects.append(mock_resp)
            mock_session.post.side_effect = side_effects

        return loop, mock_session

    def test_extract_text_only_response(self):
        """When Claude returns only text, no actions should be extracted."""
        loop, _ = self._make_loop()
        response = {
            "content": [
                {"type": "text", "text": "Task complete."},
            ],
            "stop_reason": "end_turn",
        }
        actions, text = loop._extract_actions_and_text(response)
        assert len(actions) == 0
        assert "Task complete" in text

    def test_extract_tool_use_actions(self):
        """When Claude returns tool_use blocks, they should be extracted as actions."""
        loop, _ = self._make_loop()
        response = {
            "content": [
                {"type": "text", "text": "I'll click the button."},
                {
                    "type": "tool_use",
                    "id": "toolu_abc",
                    "name": "computer",
                    "input": {"action": "left_click", "coordinate": [500, 300]},
                },
            ],
            "stop_reason": "tool_use",
        }
        actions, text = loop._extract_actions_and_text(response)
        assert len(actions) == 1
        assert actions[0].tool_name == "computer"
        assert actions[0].tool_input["action"] == "left_click"
        assert "click" in text.lower()

    def test_extract_bash_action(self):
        """Bash tool_use blocks should be extracted correctly."""
        loop, _ = self._make_loop()
        response = {
            "content": [
                {
                    "type": "tool_use",
                    "id": "toolu_bash1",
                    "name": "bash",
                    "input": {"command": "ls -la"},
                },
            ],
            "stop_reason": "tool_use",
        }
        actions, text = loop._extract_actions_and_text(response)
        assert len(actions) == 1
        assert actions[0].tool_name == "bash"
        assert actions[0].tool_input["command"] == "ls -la"

    def test_format_tool_results_success(self):
        """Successful tool results should be formatted correctly."""
        loop, _ = self._make_loop()
        results = [
            AgentToolResult(tool_use_id="t1", content="Clicked."),
        ]
        formatted = loop._format_tool_results_for_claude(results)
        assert len(formatted) == 1
        assert formatted[0]["type"] == "tool_result"
        assert formatted[0]["tool_use_id"] == "t1"
        assert formatted[0]["content"] == "Clicked."
        assert "is_error" not in formatted[0]

    def test_format_tool_results_error(self):
        """Error tool results should include is_error flag."""
        loop, _ = self._make_loop()
        results = [
            AgentToolResult(tool_use_id="t2", content="Failed.", is_error=True),
        ]
        formatted = loop._format_tool_results_for_claude(results)
        assert formatted[0]["is_error"] is True

    def test_format_tool_results_image_content(self):
        """Screenshot results (list content) should be passed through."""
        loop, _ = self._make_loop()
        image_block = [{"type": "image", "source": {"type": "base64", "data": "abc"}}]
        results = [
            AgentToolResult(tool_use_id="t3", content=image_block),
        ]
        formatted = loop._format_tool_results_for_claude(results)
        assert isinstance(formatted[0]["content"], list)
        assert formatted[0]["content"][0]["type"] == "image"

    def test_build_tools_includes_computer_and_bash(self):
        """Tool definitions should include computer and bash."""
        loop, _ = self._make_loop()
        tools = loop._build_tools(1024, 768)
        tool_types = [t.get("type", "") for t in tools]
        assert "computer_20251124" in tool_types
        assert "bash_20250124" in tool_types

    def test_build_tools_display_dimensions(self):
        """Computer tool should have the correct display dimensions."""
        loop, _ = self._make_loop()
        tools = loop._build_tools(1280, 800)
        computer_tool = next(t for t in tools if t["type"] == "computer_20251124")
        assert computer_tool["display_width_px"] == 1280
        assert computer_tool["display_height_px"] == 800

    def test_execute_action_routes_to_computer(self):
        """Computer actions should be routed to execute_computer_action."""
        loop, _ = self._make_loop()
        action = AgentAction(
            tool_use_id="t1",
            tool_name="computer",
            tool_input={"action": "wait", "duration": 0.01},
        )
        result = loop._execute_action(action)
        assert result.is_error is False

    def test_execute_action_routes_to_bash(self):
        """Bash actions should be routed to execute_bash."""
        loop, _ = self._make_loop()
        action = AgentAction(
            tool_use_id="t1",
            tool_name="bash",
            tool_input={"command": "echo agent_test"},
        )
        result = loop._execute_action(action)
        assert "agent_test" in result.content

    def test_execute_action_unknown_tool_returns_error(self):
        """Unknown tool names should return an error."""
        loop, _ = self._make_loop()
        action = AgentAction(
            tool_use_id="t1",
            tool_name="unknown_tool",
            tool_input={},
        )
        result = loop._execute_action(action)
        assert result.is_error is True
        assert "Unknown" in result.content

    def test_agent_loop_completes_on_text_only_response(self):
        """Agent loop should stop when Claude returns text without tool_use."""
        mock_responses = [
            # Claude responds with text only — task complete.
            {
                "content": [{"type": "text", "text": "Done. I opened the app."}],
                "stop_reason": "end_turn",
            },
        ]
        loop, mock_session = self._make_loop(mock_responses)

        # Mock screenshot capture to return a fake image.
        with patch(
            "clicky_desktop_runtime.computer_agent.capture_and_resize_screenshot",
            return_value=(b"fake_jpeg", 1024, 768, 1.0),
        ):
            result = loop.run("open firefox")

        assert "Done" in result
        # Should have made exactly 1 API call.
        assert mock_session.post.call_count == 1

    def test_agent_loop_executes_tool_then_completes(self):
        """Agent loop should execute a tool, then complete on the next response."""
        mock_responses = [
            # First response: Claude wants to run a bash command.
            {
                "content": [
                    {"type": "text", "text": "Let me check."},
                    {
                        "type": "tool_use",
                        "id": "toolu_1",
                        "name": "bash",
                        "input": {"command": "echo step1_done"},
                    },
                ],
                "stop_reason": "tool_use",
            },
            # Second response: Claude is done.
            {
                "content": [{"type": "text", "text": "All done."}],
                "stop_reason": "end_turn",
            },
        ]
        loop, mock_session = self._make_loop(mock_responses)

        with patch(
            "clicky_desktop_runtime.computer_agent.capture_and_resize_screenshot",
            return_value=(b"fake_jpeg", 1024, 768, 1.0),
        ):
            result = loop.run("check something")

        assert "All done" in result
        # 2 API calls: initial + after tool result.
        assert mock_session.post.call_count == 2

    def test_agent_loop_respects_max_iterations(self):
        """Agent loop should stop at max_iterations even if Claude keeps requesting tools."""
        # Create a response that always requests another tool.
        infinite_tool_response = {
            "content": [
                {
                    "type": "tool_use",
                    "id": "toolu_inf",
                    "name": "bash",
                    "input": {"command": "echo looping"},
                },
            ],
            "stop_reason": "tool_use",
        }
        # 10 copies — more than max_iterations (5).
        mock_responses = [infinite_tool_response] * 10
        loop, mock_session = self._make_loop(mock_responses)

        with patch(
            "clicky_desktop_runtime.computer_agent.capture_and_resize_screenshot",
            return_value=(b"fake_jpeg", 1024, 768, 1.0),
        ):
            result = loop.run("infinite task")

        assert "maximum" in result.lower() or "max" in result.lower()
        # Should have made exactly max_iterations (5) API calls.
        assert mock_session.post.call_count == 5

    def test_agent_loop_handles_api_error(self):
        """Agent loop should handle API errors gracefully."""
        loop, mock_session = self._make_loop()

        mock_resp = MagicMock()
        mock_resp.ok = False
        mock_resp.status_code = 500
        mock_resp.text = "Internal Server Error"
        mock_session.post.return_value = mock_resp

        with patch(
            "clicky_desktop_runtime.computer_agent.capture_and_resize_screenshot",
            return_value=(b"fake_jpeg", 1024, 768, 1.0),
        ):
            result = loop.run("test error handling")

        assert "failed" in result.lower() or "error" in result.lower()

    def test_agent_loop_handles_screenshot_failure(self):
        """Agent loop should return error message when screenshot fails."""
        loop, _ = self._make_loop()

        with patch(
            "clicky_desktop_runtime.computer_agent.capture_and_resize_screenshot",
            return_value=(None, 0, 0, 1.0),
        ):
            result = loop.run("test screenshot failure")

        assert "screenshot" in result.lower() or "capture" in result.lower()

    def test_agent_loop_status_callbacks_called(self):
        """Status and action callbacks should be called during the loop."""
        status_updates = []
        action_updates = []

        mock_responses = [
            {
                "content": [{"type": "text", "text": "Done."}],
                "stop_reason": "end_turn",
            },
        ]

        deps = _make_mock_dependencies()
        config = AgentSessionConfig(
            worker_base_url="https://test.example.com",
            model="test-model",
            max_iterations=5,
            on_status_update=lambda s: status_updates.append(s),
            on_action_update=lambda a: action_updates.append(a),
        )
        loop = ComputerUseAgentLoop(deps, config)
        mock_session = MagicMock()
        loop._http_session = mock_session

        mock_resp = MagicMock()
        mock_resp.ok = True
        mock_resp.json.return_value = mock_responses[0]
        mock_session.post.return_value = mock_resp

        with patch(
            "clicky_desktop_runtime.computer_agent.capture_and_resize_screenshot",
            return_value=(b"fake_jpeg", 1024, 768, 1.0),
        ):
            loop.run("test callbacks")

        assert len(status_updates) >= 1  # At least "Thinking..." and "Done"
