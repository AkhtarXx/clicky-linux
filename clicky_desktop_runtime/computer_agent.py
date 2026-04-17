"""
Agentic computer-use loop for Clicky Linux.

Implements the full screenshot → Claude decides action → execute → screenshot → repeat
cycle using Claude's computer_20251124 tool, plus bash and custom tools for OS-level
control. This turns Clicky from a voice assistant into a JARVIS-like agent that can
actually DO things on your PC.

Two execution modes:
  1. GUI mode (computer use): screenshot-based click/type/scroll/drag via xdotool/pynput
  2. Direct mode (no computer use): bash commands, file ops, app launching, pkg management

Claude picks the right tool for each step. The agent loop runs until Claude says it's
done or hits the iteration limit.
"""

from __future__ import annotations

import base64
import io
import json
import math
import os
import re
import shutil
import subprocess
import sys
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from .core import MonitorCapture, capture_all_monitors

COMPUTER_USE_BETA_HEADER = "computer-use-2025-11-24"

# Maximum pixels on the longest edge for the API (avoids automatic downsampling).
MAX_SCREENSHOT_LONG_EDGE = 1568
MAX_SCREENSHOT_TOTAL_PIXELS = 1_150_000

# Safety: commands that should never be run without explicit user confirmation.
DANGEROUS_COMMAND_PATTERNS = [
    r"\brm\s+-rf\s+/",       # rm -rf /
    r"\bmkfs\b",              # format filesystem
    r"\bdd\s+if=",            # raw disk write
    r":\(\)\{",               # fork bomb
    r"\bshutdown\b",          # shutdown
    r"\breboot\b",            # reboot
    r"\bsystemctl\s+(halt|poweroff|reboot)",
    r"\bchmod\s+-R\s+777\s+/",
]

DEFAULT_AGENT_MAX_ITERATIONS = 25
DEFAULT_ACTION_DELAY_SECONDS = 0.4


@dataclass
class AgentAction:
    """A single action returned by Claude in the agent loop."""
    tool_use_id: str
    tool_name: str
    tool_input: Dict[str, Any]


@dataclass
class AgentToolResult:
    """Result of executing an agent action, sent back to Claude."""
    tool_use_id: str
    content: Any  # str, list of content blocks, or error
    is_error: bool = False


@dataclass
class AgentStepResult:
    """What happened in one iteration of the agent loop."""
    actions_taken: List[AgentAction] = field(default_factory=list)
    results: List[AgentToolResult] = field(default_factory=list)
    assistant_text: str = ""
    is_done: bool = False


@dataclass
class AgentSessionConfig:
    """Configuration for an agent session."""
    worker_base_url: str
    model: str
    max_iterations: int = DEFAULT_AGENT_MAX_ITERATIONS
    action_delay_seconds: float = DEFAULT_ACTION_DELAY_SECONDS
    allow_dangerous_commands: bool = False
    # Maximum seconds for a single Claude API call within the agent loop.
    # Prevents a hung API call from blocking the agent (and the app) indefinitely.
    per_iteration_timeout_seconds: float = 120.0
    # Callback for live status updates to the overlay
    on_status_update: Optional[Callable[[str], None]] = None
    on_action_update: Optional[Callable[[str], None]] = None



def get_screenshot_scale_factor(width: int, height: int) -> float:
    """Calculate scale factor to meet Anthropic API image constraints."""
    long_edge = max(width, height)
    total_pixels = width * height

    long_edge_scale = MAX_SCREENSHOT_LONG_EDGE / long_edge if long_edge > 0 else 1.0
    total_pixels_scale = math.sqrt(MAX_SCREENSHOT_TOTAL_PIXELS / total_pixels) if total_pixels > 0 else 1.0

    return min(1.0, long_edge_scale, total_pixels_scale)


def capture_and_resize_screenshot(
    dependencies: Dict[str, Any],
) -> Tuple[Optional[bytes], int, int, float]:
    """
    Capture the primary monitor and resize to fit API constraints.
    Returns (jpeg_bytes, display_width, display_height, scale_factor).
    """
    pillow_image = dependencies.get("PIL.Image")
    if pillow_image is None:
        return None, 0, 0, 1.0

    captured_monitors = capture_all_monitors(dependencies)
    if not captured_monitors:
        return None, 0, 0, 1.0

    # Use the primary (first) monitor for the agent loop.
    primary_monitor = captured_monitors[0]
    original_width = primary_monitor.screenshot_width
    original_height = primary_monitor.screenshot_height

    scale_factor = get_screenshot_scale_factor(original_width, original_height)
    scaled_width = max(1, int(original_width * scale_factor))
    scaled_height = max(1, int(original_height * scale_factor))

    try:
        with io.BytesIO(primary_monitor.png_bytes) as source_buffer:
            source_image = pillow_image.open(source_buffer).convert("RGB")

        if hasattr(pillow_image, "Resampling"):
            resampling_filter = pillow_image.Resampling.LANCZOS
        else:
            resampling_filter = pillow_image.LANCZOS

        resized_image = source_image.resize((scaled_width, scaled_height), resampling_filter)
        output_buffer = io.BytesIO()
        resized_image.save(output_buffer, format="JPEG", quality=85)
        jpeg_bytes = output_buffer.getvalue()
    except Exception as resize_error:
        print(f"[agent] Screenshot resize failed: {resize_error}", file=sys.stderr)
        return None, 0, 0, 1.0

    return jpeg_bytes, scaled_width, scaled_height, scale_factor


def is_command_dangerous(command: str) -> bool:
    """Check if a shell command matches known dangerous patterns."""
    for pattern in DANGEROUS_COMMAND_PATTERNS:
        if re.search(pattern, command):
            return True
    return False


class DesktopActionExecutor:
    """
    Executes desktop actions (mouse, keyboard, shell, file ops) on the local machine.

    Uses xdotool when available (works on X11), falls back to pynput for mouse/keyboard.
    Uses subprocess for shell commands and xdg-open for launching apps.
    """

    def __init__(self, dependencies: Dict[str, Any], config: AgentSessionConfig) -> None:
        self._dependencies = dependencies
        self._config = config
        self._pynput = dependencies.get("pynput")
        self._mouse_controller = None
        self._keyboard_controller = None

        if self._pynput:
            self._mouse_controller = self._pynput.mouse.Controller()
            self._keyboard_controller = self._pynput.keyboard.Controller()

        # Check for xdotool availability (preferred for X11 — more reliable than pynput
        # for typing and key combos, and works even when the app doesn't have focus).
        self._has_xdotool = shutil.which("xdotool") is not None
        self._has_xclip = shutil.which("xclip") is not None

    def take_screenshot(self) -> Optional[Dict[str, Any]]:
        """Capture a screenshot and return it as a tool_result content block."""
        jpeg_bytes, width, height, scale = capture_and_resize_screenshot(self._dependencies)
        if jpeg_bytes is None:
            return None

        return {
            "type": "image",
            "source": {
                "type": "base64",
                "media_type": "image/jpeg",
                "data": base64.b64encode(jpeg_bytes).decode("ascii"),
            },
        }

    def execute_computer_action(self, action_input: Dict[str, Any]) -> AgentToolResult:
        """Execute a computer_20251124 tool action."""
        tool_use_id = action_input.get("_tool_use_id", "")
        action_type = action_input.get("action", "")

        try:
            if action_type == "screenshot":
                screenshot_content = self.take_screenshot()
                if screenshot_content is None:
                    return AgentToolResult(
                        tool_use_id=tool_use_id,
                        content="Screenshot capture failed.",
                        is_error=True,
                    )
                return AgentToolResult(
                    tool_use_id=tool_use_id,
                    content=[screenshot_content],
                )

            elif action_type == "left_click":
                return self._handle_click(action_input, tool_use_id, button="left", count=1)

            elif action_type == "right_click":
                return self._handle_click(action_input, tool_use_id, button="right", count=1)

            elif action_type == "middle_click":
                return self._handle_click(action_input, tool_use_id, button="middle", count=1)

            elif action_type == "double_click":
                return self._handle_click(action_input, tool_use_id, button="left", count=2)

            elif action_type == "triple_click":
                return self._handle_click(action_input, tool_use_id, button="left", count=3)

            elif action_type == "mouse_move":
                return self._handle_mouse_move(action_input, tool_use_id)

            elif action_type == "left_click_drag":
                return self._handle_drag(action_input, tool_use_id)

            elif action_type == "type":
                return self._handle_type(action_input, tool_use_id)

            elif action_type == "key":
                return self._handle_key(action_input, tool_use_id)

            elif action_type == "scroll":
                return self._handle_scroll(action_input, tool_use_id)

            elif action_type == "wait":
                wait_seconds = action_input.get("duration", 1)
                time.sleep(min(float(wait_seconds), 10.0))
                return AgentToolResult(tool_use_id=tool_use_id, content="Waited.")

            else:
                return AgentToolResult(
                    tool_use_id=tool_use_id,
                    content=f"Unknown computer action: {action_type}",
                    is_error=True,
                )

        except Exception as action_error:
            return AgentToolResult(
                tool_use_id=tool_use_id,
                content=f"Action '{action_type}' failed: {action_error}",
                is_error=True,
            )

    def _scale_coordinates(self, coordinate: Any) -> Tuple[int, int]:
        """Scale Claude's coordinates back to actual screen coordinates."""
        if not isinstance(coordinate, (list, tuple)) or len(coordinate) < 2:
            raise ValueError(f"Invalid coordinate: {coordinate}")

        # The coordinates Claude returns are in the scaled screenshot space.
        # We need to map them back to actual screen pixels.
        captured_monitors = capture_all_monitors(self._dependencies)
        if not captured_monitors:
            return int(coordinate[0]), int(coordinate[1])

        primary = captured_monitors[0]
        scale = get_screenshot_scale_factor(
            primary.screenshot_width, primary.screenshot_height
        )
        if scale <= 0:
            scale = 1.0

        screen_x = int(coordinate[0] / scale) + primary.monitor_left
        screen_y = int(coordinate[1] / scale) + primary.monitor_top
        return screen_x, screen_y

    def _handle_click(
        self, action_input: Dict[str, Any], tool_use_id: str, button: str, count: int
    ) -> AgentToolResult:
        coordinate = action_input.get("coordinate")
        if coordinate is None:
            return AgentToolResult(tool_use_id=tool_use_id, content="Missing coordinate.", is_error=True)

        screen_x, screen_y = self._scale_coordinates(coordinate)

        if self._has_xdotool:
            button_map = {"left": "1", "middle": "2", "right": "3"}
            xdotool_button = button_map.get(button, "1")
            subprocess.run(
                ["xdotool", "mousemove", "--sync", str(screen_x), str(screen_y)],
                timeout=5,
            )
            for _ in range(count):
                subprocess.run(
                    ["xdotool", "click", xdotool_button],
                    timeout=5,
                )
                time.sleep(0.05)
        elif self._mouse_controller:
            self._mouse_controller.position = (screen_x, screen_y)
            time.sleep(0.05)
            pynput_button = getattr(self._pynput.mouse.Button, button, self._pynput.mouse.Button.left)
            self._mouse_controller.click(pynput_button, count)
        else:
            return AgentToolResult(tool_use_id=tool_use_id, content="No mouse controller available.", is_error=True)

        return AgentToolResult(
            tool_use_id=tool_use_id,
            content=f"Clicked {button} x{count} at ({screen_x}, {screen_y}).",
        )

    def _handle_mouse_move(self, action_input: Dict[str, Any], tool_use_id: str) -> AgentToolResult:
        coordinate = action_input.get("coordinate")
        if coordinate is None:
            return AgentToolResult(tool_use_id=tool_use_id, content="Missing coordinate.", is_error=True)

        screen_x, screen_y = self._scale_coordinates(coordinate)

        if self._has_xdotool:
            subprocess.run(
                ["xdotool", "mousemove", "--sync", str(screen_x), str(screen_y)],
                timeout=5,
            )
        elif self._mouse_controller:
            self._mouse_controller.position = (screen_x, screen_y)
        else:
            return AgentToolResult(tool_use_id=tool_use_id, content="No mouse controller.", is_error=True)

        return AgentToolResult(tool_use_id=tool_use_id, content=f"Moved mouse to ({screen_x}, {screen_y}).")

    def _handle_drag(self, action_input: Dict[str, Any], tool_use_id: str) -> AgentToolResult:
        start_coordinate = action_input.get("start_coordinate") or action_input.get("coordinate")
        end_coordinate = action_input.get("end_coordinate")
        if not start_coordinate or not end_coordinate:
            return AgentToolResult(tool_use_id=tool_use_id, content="Missing drag coordinates.", is_error=True)

        start_x, start_y = self._scale_coordinates(start_coordinate)
        end_x, end_y = self._scale_coordinates(end_coordinate)

        if self._has_xdotool:
            subprocess.run(["xdotool", "mousemove", "--sync", str(start_x), str(start_y)], timeout=5)
            subprocess.run(["xdotool", "mousedown", "1"], timeout=5)
            time.sleep(0.1)
            subprocess.run(["xdotool", "mousemove", "--sync", str(end_x), str(end_y)], timeout=5)
            subprocess.run(["xdotool", "mouseup", "1"], timeout=5)
        elif self._mouse_controller:
            self._mouse_controller.position = (start_x, start_y)
            time.sleep(0.05)
            self._mouse_controller.press(self._pynput.mouse.Button.left)
            time.sleep(0.1)
            self._mouse_controller.position = (end_x, end_y)
            time.sleep(0.05)
            self._mouse_controller.release(self._pynput.mouse.Button.left)

        return AgentToolResult(
            tool_use_id=tool_use_id,
            content=f"Dragged from ({start_x},{start_y}) to ({end_x},{end_y}).",
        )

    def _handle_type(self, action_input: Dict[str, Any], tool_use_id: str) -> AgentToolResult:
        text = action_input.get("text", "")
        if not text:
            return AgentToolResult(tool_use_id=tool_use_id, content="No text to type.", is_error=True)

        # xdotool type is more reliable than pynput for special characters and
        # works regardless of which window has focus.
        if self._has_xdotool:
            # For long text, use xclip + Ctrl+V to avoid xdotool's slow character-by-character typing.
            if len(text) > 50 and self._has_xclip:
                process = subprocess.run(
                    ["xclip", "-selection", "clipboard"],
                    input=text.encode("utf-8"),
                    timeout=5,
                )
                time.sleep(0.05)
                subprocess.run(["xdotool", "key", "ctrl+v"], timeout=5)
            else:
                subprocess.run(
                    ["xdotool", "type", "--clearmodifiers", "--delay", "12", text],
                    timeout=30,
                )
        elif self._keyboard_controller:
            self._keyboard_controller.type(text)
        else:
            return AgentToolResult(tool_use_id=tool_use_id, content="No keyboard controller.", is_error=True)

        return AgentToolResult(tool_use_id=tool_use_id, content=f"Typed {len(text)} characters.")

    def _handle_key(self, action_input: Dict[str, Any], tool_use_id: str) -> AgentToolResult:
        key_combo = action_input.get("key", "")
        if not key_combo:
            return AgentToolResult(tool_use_id=tool_use_id, content="No key specified.", is_error=True)

        # xdotool uses "+" as separator: "ctrl+c", "alt+F4", "Return", "space"
        if self._has_xdotool:
            # Claude sends combos like "ctrl+s", "Return", "space" — xdotool handles these natively.
            subprocess.run(["xdotool", "key", "--clearmodifiers", key_combo], timeout=5)
        elif self._keyboard_controller:
            self._type_key_combo_pynput(key_combo)
        else:
            return AgentToolResult(tool_use_id=tool_use_id, content="No keyboard controller.", is_error=True)

        return AgentToolResult(tool_use_id=tool_use_id, content=f"Pressed key: {key_combo}")

    def _type_key_combo_pynput(self, key_combo: str) -> None:
        """Parse a key combo string like 'ctrl+shift+s' and execute via pynput."""
        key_module = self._pynput.keyboard.Key
        key_map = {
            "ctrl": key_module.ctrl, "control": key_module.ctrl,
            "alt": key_module.alt, "shift": key_module.shift,
            "super": key_module.cmd, "meta": key_module.cmd,
            "return": key_module.enter, "enter": key_module.enter,
            "tab": key_module.tab, "escape": key_module.esc, "esc": key_module.esc,
            "backspace": key_module.backspace, "delete": key_module.delete,
            "space": key_module.space, "up": key_module.up, "down": key_module.down,
            "left": key_module.left, "right": key_module.right,
            "home": key_module.home, "end": key_module.end,
            "page_up": key_module.page_up, "page_down": key_module.page_down,
        }
        for i in range(1, 13):
            key_map[f"f{i}"] = getattr(key_module, f"f{i}", None)

        parts = key_combo.split("+")
        modifiers = []
        final_key = None

        for part in parts:
            normalized = part.strip().lower()
            if normalized in key_map and key_map[normalized] is not None:
                if normalized in ("ctrl", "control", "alt", "shift", "super", "meta"):
                    modifiers.append(key_map[normalized])
                else:
                    final_key = key_map[normalized]
            elif len(normalized) == 1:
                final_key = normalized
            else:
                mapped = key_map.get(normalized)
                if mapped:
                    final_key = mapped
                else:
                    final_key = normalized

        for mod in modifiers:
            self._keyboard_controller.press(mod)
        if final_key is not None:
            self._keyboard_controller.press(final_key)
            self._keyboard_controller.release(final_key)
        for mod in reversed(modifiers):
            self._keyboard_controller.release(mod)

    def _handle_scroll(self, action_input: Dict[str, Any], tool_use_id: str) -> AgentToolResult:
        coordinate = action_input.get("coordinate")
        direction = action_input.get("direction", "down")
        amount = action_input.get("amount", 3)

        if coordinate:
            screen_x, screen_y = self._scale_coordinates(coordinate)
            if self._has_xdotool:
                subprocess.run(["xdotool", "mousemove", "--sync", str(screen_x), str(screen_y)], timeout=5)
            elif self._mouse_controller:
                self._mouse_controller.position = (screen_x, screen_y)

        scroll_amount = int(amount)
        if self._has_xdotool:
            # xdotool: button 4 = scroll up, button 5 = scroll down
            # button 6 = scroll left, button 7 = scroll right
            button_map = {"up": "4", "down": "5", "left": "6", "right": "7"}
            xdotool_button = button_map.get(direction, "5")
            for _ in range(scroll_amount):
                subprocess.run(["xdotool", "click", xdotool_button], timeout=5)
                time.sleep(0.02)
        elif self._mouse_controller:
            scroll_dy = -scroll_amount if direction == "up" else scroll_amount if direction == "down" else 0
            scroll_dx = -scroll_amount if direction == "left" else scroll_amount if direction == "right" else 0
            self._mouse_controller.scroll(scroll_dx, scroll_dy)

        return AgentToolResult(
            tool_use_id=tool_use_id,
            content=f"Scrolled {direction} by {scroll_amount}.",
        )

    def execute_bash(self, command: str, tool_use_id: str) -> AgentToolResult:
        """Execute a shell command and return stdout/stderr."""
        if is_command_dangerous(command) and not self._config.allow_dangerous_commands:
            return AgentToolResult(
                tool_use_id=tool_use_id,
                content=f"BLOCKED: Command matches a dangerous pattern and was not executed: {command}",
                is_error=True,
            )

        try:
            result = subprocess.run(
                ["bash", "-c", command],
                capture_output=True,
                text=True,
                timeout=60,
                cwd=os.path.expanduser("~"),
            )
            output_parts = []
            if result.stdout:
                output_parts.append(result.stdout[-4000:])  # Truncate long output
            if result.stderr:
                output_parts.append(f"STDERR: {result.stderr[-2000:]}")
            if result.returncode != 0:
                output_parts.append(f"Exit code: {result.returncode}")

            output = "\n".join(output_parts) if output_parts else "(no output)"
            return AgentToolResult(tool_use_id=tool_use_id, content=output)

        except subprocess.TimeoutExpired:
            return AgentToolResult(
                tool_use_id=tool_use_id,
                content="Command timed out after 60 seconds.",
                is_error=True,
            )
        except Exception as bash_error:
            return AgentToolResult(
                tool_use_id=tool_use_id,
                content=f"Bash execution failed: {bash_error}",
                is_error=True,
            )


class ComputerUseAgentLoop:
    """
    The core agentic loop: screenshot → Claude decides action → execute → repeat.

    This is the JARVIS brain. Given a user request, it:
    1. Takes a screenshot of the current screen
    2. Sends it to Claude with the computer_use tool + bash tool
    3. Claude returns tool_use actions (click, type, scroll, bash, etc.)
    4. We execute those actions on the real desktop
    5. Take a new screenshot and send results back to Claude
    6. Repeat until Claude responds with text only (task complete) or max iterations hit

    The loop runs on a background thread. Status updates are pushed to the overlay
    via callbacks so the user sees what's happening in real time.
    """

    def __init__(
        self,
        dependencies: Dict[str, Any],
        config: AgentSessionConfig,
    ) -> None:
        self._dependencies = dependencies
        self._config = config
        self._executor = DesktopActionExecutor(dependencies, config)
        self._requests = dependencies["requests"]
        self._http_session = self._requests.Session()

    def _build_tools(self, display_width: int, display_height: int) -> List[Dict[str, Any]]:
        """Build the tool definitions sent to Claude."""
        return [
            {
                "type": "computer_20251124",
                "name": "computer",
                "display_width_px": display_width,
                "display_height_px": display_height,
            },
            {
                "type": "bash_20250124",
                "name": "bash",
            },
        ]

    def _call_claude(
        self,
        model: str,
        system_prompt: str,
        messages: List[Dict[str, Any]],
        tools: List[Dict[str, Any]],
    ) -> Dict[str, Any]:
        """Make a non-streaming /chat call to the Worker and return the full response."""
        is_bedrock = model.startswith("bedrock:")

        anthropic_beta_value: Any = (
            [COMPUTER_USE_BETA_HEADER] if is_bedrock else COMPUTER_USE_BETA_HEADER
        )

        request_body: Dict[str, Any] = {
            "model": model,
            "max_tokens": 4096,
            "stream": False,
            "system": system_prompt,
            "messages": messages,
            "tools": tools,
            "anthropic_beta": anthropic_beta_value,
        }

        if is_bedrock:
            request_body["provider"] = "bedrock"

        response = self._http_session.post(
            f"{self._config.worker_base_url}/chat",
            json=request_body,
            timeout=self._config.per_iteration_timeout_seconds,
        )

        if not response.ok:
            raise RuntimeError(f"Agent /chat failed ({response.status_code}): {response.text[:500]}")

        return response.json()

    def _extract_actions_and_text(
        self, response: Dict[str, Any]
    ) -> Tuple[List[AgentAction], str]:
        """Parse Claude's response into actions and text."""
        content_blocks = response.get("content", [])
        actions: List[AgentAction] = []
        text_parts: List[str] = []

        for block in content_blocks:
            if not isinstance(block, dict):
                continue

            block_type = block.get("type", "")

            if block_type == "tool_use":
                actions.append(AgentAction(
                    tool_use_id=block.get("id", ""),
                    tool_name=block.get("name", ""),
                    tool_input=block.get("input", {}),
                ))

            elif block_type == "text":
                text_content = block.get("text", "")
                if text_content:
                    text_parts.append(text_content)

        return actions, "\n".join(text_parts)

    def _execute_action(self, action: AgentAction) -> AgentToolResult:
        """Route an action to the right executor."""
        if action.tool_name == "computer":
            # Inject the tool_use_id so the executor can reference it.
            action_input = dict(action.tool_input)
            action_input["_tool_use_id"] = action.tool_use_id
            return self._executor.execute_computer_action(action_input)

        elif action.tool_name == "bash":
            command = action.tool_input.get("command", "")
            return self._executor.execute_bash(command, action.tool_use_id)

        else:
            return AgentToolResult(
                tool_use_id=action.tool_use_id,
                content=f"Unknown tool: {action.tool_name}",
                is_error=True,
            )

    def _format_tool_results_for_claude(
        self, results: List[AgentToolResult]
    ) -> List[Dict[str, Any]]:
        """Format tool results as Claude expects them in the messages array."""
        formatted_results = []
        for result in results:
            result_entry: Dict[str, Any] = {
                "type": "tool_result",
                "tool_use_id": result.tool_use_id,
            }

            if result.is_error:
                result_entry["is_error"] = True
                result_entry["content"] = str(result.content)
            elif isinstance(result.content, list):
                # Image content blocks (screenshots)
                result_entry["content"] = result.content
            else:
                result_entry["content"] = str(result.content)

            formatted_results.append(result_entry)
        return formatted_results

    def run(
        self,
        user_request: str,
        initial_screenshot_bytes: Optional[bytes] = None,
    ) -> str:
        """
        Run the full agent loop for a user request.

        Returns the final text response from Claude when the task is complete.
        """
        # Take initial screenshot to establish display dimensions.
        jpeg_bytes, display_width, display_height, scale = capture_and_resize_screenshot(
            self._dependencies
        )
        if jpeg_bytes is None or display_width == 0:
            return "Could not capture screen. Make sure screenshot permissions are granted."

        tools = self._build_tools(display_width, display_height)

        system_prompt = (
            "You are Clicky, a JARVIS-like desktop assistant that can control the user's Linux computer. "
            "You can see the screen, click, type, scroll, drag, and run shell commands. "
            "Complete the user's request step by step.\n\n"
            "Rules:\n"
            "- After each action, take a screenshot to verify the result before proceeding.\n"
            "- Be precise with coordinates. Click the center of buttons and text fields.\n"
            "- For text input, click the field first, then type.\n"
            "- Use keyboard shortcuts when they're faster (ctrl+c, ctrl+v, ctrl+s, etc.).\n"
            "- Use bash for file operations, installing packages, and system commands.\n"
            "- If something fails, try an alternative approach.\n"
            "- When the task is complete, respond with a brief summary of what you did.\n"
            "- Be efficient. Don't take unnecessary screenshots between simple actions.\n"
            "- For opening apps, prefer: bash command first, then xdg-open, then GUI search.\n"
        )

        # Build initial message with screenshot.
        initial_content: List[Dict[str, Any]] = [
            {
                "type": "image",
                "source": {
                    "type": "base64",
                    "media_type": "image/jpeg",
                    "data": base64.b64encode(jpeg_bytes).decode("ascii"),
                },
            },
            {
                "type": "text",
                "text": user_request,
            },
        ]

        messages: List[Dict[str, Any]] = [
            {"role": "user", "content": initial_content},
        ]

        final_text_parts: List[str] = []

        for iteration_index in range(self._config.max_iterations):
            iteration_label = f"Step {iteration_index + 1}/{self._config.max_iterations}"

            if self._config.on_status_update:
                self._config.on_status_update(f"Thinking... ({iteration_label})")

            # Call Claude.
            try:
                response = self._call_claude(
                    model=self._config.model,
                    system_prompt=system_prompt,
                    messages=messages,
                    tools=tools,
                )
            except Exception as api_error:
                error_message = f"API call failed at {iteration_label}: {api_error}"
                print(f"[agent] {error_message}", file=sys.stderr)
                if self._config.on_status_update:
                    self._config.on_status_update("Error")
                return error_message

            # Parse response.
            actions, response_text = self._extract_actions_and_text(response)

            if response_text:
                final_text_parts.append(response_text)

            # Add Claude's full response to conversation history.
            messages.append({"role": "assistant", "content": response.get("content", [])})

            # If no tool_use blocks, Claude is done.
            stop_reason = response.get("stop_reason", "")
            if not actions or stop_reason == "end_turn":
                if self._config.on_status_update:
                    self._config.on_status_update("Done")
                break

            # Execute each action.
            results: List[AgentToolResult] = []
            for action_index, action in enumerate(actions):
                action_description = f"{action.tool_name}"
                if action.tool_name == "computer":
                    action_type = action.tool_input.get("action", "?")
                    action_description = action_type
                    coordinate = action.tool_input.get("coordinate")
                    if coordinate:
                        action_description += f" at {coordinate}"
                elif action.tool_name == "bash":
                    cmd = action.tool_input.get("command", "")
                    action_description = f"bash: {cmd[:60]}"

                if self._config.on_action_update:
                    self._config.on_action_update(f"{iteration_label}: {action_description}")

                print(f"[agent] {iteration_label} action: {action_description}", file=sys.stderr)

                result = self._execute_action(action)
                results.append(result)

                # Small delay between actions to let the UI settle.
                if action.tool_input.get("action") != "screenshot":
                    time.sleep(self._config.action_delay_seconds)

            # Send tool results back to Claude.
            formatted_results = self._format_tool_results_for_claude(results)
            messages.append({"role": "user", "content": formatted_results})

        else:
            # Hit max iterations without Claude finishing.
            if self._config.on_status_update:
                self._config.on_status_update("Max steps reached")
            final_text_parts.append(
                f"(Reached maximum of {self._config.max_iterations} steps. "
                "The task may not be fully complete.)"
            )

        return "\n".join(final_text_parts) if final_text_parts else "(Agent completed with no text response.)"
