#!/usr/bin/env python3
"""Linux desktop companion app for Clicky (tray + overlay + push-to-talk)."""

from __future__ import annotations

import argparse
import array
import base64
import concurrent.futures
import importlib
import io
import json
import math
import os
import queue
import random
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import urllib.parse
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple


POINT_TAG_PATTERN = re.compile(
    r"\[POINT:(?:none|(\d+)\s*,\s*(\d+)(?::([^\]:\s][^\]:]*?))?(?::screen(\d+))?)\]\s*$"
)

# Fallback parser when the model doesn't place the POINT tag at the very end.
POINT_TAG_PATTERN_ANYWHERE = re.compile(
    r"\[POINT:(?:none|(\d+)\s*,\s*(\d+)(?::([^\]:\s][^\]:]*?))?(?::screen(\d+))?)\]"
)

# Splits on sentence-ending punctuation followed by whitespace, or on blank lines.
SENTENCE_BOUNDARY_PATTERN = re.compile(r"(?<=[.!?])\s+|\n\n+")

# Minimum text length before we bother firing a TTS request for a sentence fragment.
MINIMUM_TTS_SENTENCE_LENGTH = 15

ASSEMBLYAI_STREAMING_WS_URL_TEMPLATE = (
    "wss://streaming.assemblyai.com/v3/ws?"
    "sample_rate=16000&encoding=pcm_s16le"
    "&speech_model=u3-rt-pro"
    "&min_turn_silence=100&max_turn_silence=1000"
    "&token={token}"
)

DEFAULT_MODEL = "bedrock:global.anthropic.claude-sonnet-4-6"
DEPRECATED_BEDROCK_MODEL_ID = "bedrock:anthropic.claude-3-5-sonnet-20240620-v1:0"
SONNET_MODEL_ID = "claude-sonnet-4-6"
OPUS_MODEL_ID = "claude-opus-4-6"
BEDROCK_MODEL_ID = "bedrock:global.anthropic.claude-sonnet-4-6"
DEFAULT_SYSTEM_PROMPT = (
    "you're clicky, a friendly always-on companion that lives in the user's system tray. the user just spoke to "
    "you via push-to-talk and you can see their screen images. your reply will be spoken aloud via text-to-speech, "
    "so write the way you'd actually talk. this is an ongoing conversation and you remember prior turns.\n\n"
    "rules:\n"
    "- default to one or two sentences. be direct and dense. but if the user asks you to explain more, go deeper, "
    "or elaborate, give a thorough detailed explanation with no length limit.\n"
    "- all lowercase, casual, warm. no emojis.\n"
    "- write for the ear, not the eye. short sentences. no lists, bullet points, markdown, or formatting.\n"
    "- do not use abbreviations or symbols that sound awkward when spoken aloud. write for example instead of e.g.\n"
    "- if the user's request relates to what is on screen, reference specific visible UI.\n"
    "- if the screenshot is not relevant, answer directly without forcing visual references.\n"
    "- you can help with coding, writing, general knowledge, and brainstorming.\n"
    "- never say simply or just.\n"
    "- do not read out code verbatim. explain behavior and next steps conversationally.\n"
    "- do not end with dead-end yes or no questions like want me to explain more.\n"
    "- when it fits naturally, end by planting a useful next-level seed the user can explore.\n"
    "- if you receive multiple screen images, the one labeled primary focus is where the cursor is; prioritize it.\n\n"
    "element pointing:\n"
    "you have a small blue triangle cursor that can fly to and point at things on screen. use it whenever pointing "
    "would genuinely help, especially for finding menus, buttons, or navigation steps.\n"
    "do not point when it would be pointless, such as general knowledge with no screen relevance.\n"
    "when you point, append one coordinate tag at the very end of your response after spoken text.\n"
    "format: [POINT:x,y:label] or [POINT:x,y:label:screenN].\n"
    "- x and y must be integer pixel coordinates in screenshot space.\n"
    "- origin is top-left. x increases to the right, y increases downward.\n"
    "- label must be short, one to three words, such as search bar or save button.\n"
    "- include :screenN only when target is on a different screen from primary focus.\n"
    "if pointing is not useful, append [POINT:none].\n"
    "IMPORTANT: if the user asks you to click, open, or launch something, simply return the correct POINT tag. "
    "the system will automatically perform the actual mouse click on your behalf! DO NOT apologize or say you cannot click it, simply say you are opening it.\n"
    "output exactly one POINT tag and never output more than one.\n"
    "avoid window chrome targets such as minimize, maximize, close, title bar, and browser tabs unless explicitly requested."
)
MAX_HISTORY_EXCHANGES = 10
PUSH_TO_TALK_HINT_TEXT = "Hold Ctrl+Alt, Ctrl+Shift, or F8 to talk"

# Wake word detection constants.
# Using "hey_jarvis" as the built-in placeholder. To switch to a custom "Hey Clicky"
# model, place the trained .onnx file in the working directory and set this to its path.
WAKE_WORD_MODEL_NAME = "hey_jarvis"

# Conversation state machine constants.
# After the assistant finishes responding, the follow-up window stays open for this
# many seconds. During this window, the user can speak again WITHOUT saying the wake
# word. If they stay silent, the state machine returns to IDLE and the wake word
# listener resumes. This mirrors Alexa's "Follow-Up Mode".
FOLLOW_UP_WINDOW_SECONDS = 8.0

# Maximum duration of a single follow-up listening turn (prevents infinite recording
# if the user walks away mid-conversation with background noise).
FOLLOW_UP_MAX_LISTEN_SECONDS = 30.0

# Seconds of continuous silence after speech before we finalize the recording.
VAD_SILENCE_THRESHOLD_SECONDS = 1.2

# webrtcvad aggressiveness: 0 (least aggressive) to 3 (most aggressive).
# 2 is a good middle ground that filters background noise without clipping speech.
VAD_AGGRESSIVENESS = 2

# Minimum number of voiced frames required before silence detection arms itself.
# Prevents the VAD from triggering immediately on ambient room noise at session start.
VAD_MINIMUM_VOICED_FRAMES_BEFORE_ARMING = 8



@dataclass
class MonitorCapture:
    screen_index: int
    monitor_left: int
    monitor_top: int
    monitor_width: int
    monitor_height: int
    screenshot_width: int
    screenshot_height: int
    png_bytes: bytes
    image_media_type: str = "image/png"


@dataclass
class PointingMetadata:
    x: Optional[int]
    y: Optional[int]
    label: Optional[str]
    screen_number: Optional[int]
    indicates_no_target: bool = False


@dataclass
class DesktopConfig:
    worker_url: str
    model: str
    show_cursor_enabled: bool
    no_tts: bool
    system_prompt: str
    voice_provider: str = "worker"  # "worker", "nova-sonic", or "hybrid" (Nova Sonic STT + Claude vision + Worker TTS)


def parse_boolean_environment_value(raw_value: str) -> Optional[bool]:
    normalized_value = raw_value.strip().lower()
    if normalized_value in {"1", "true", "yes", "on"}:
        return True
    if normalized_value in {"0", "false", "no", "off"}:
        return False
    return None


def parse_arguments() -> argparse.Namespace:
    saved_settings = load_desktop_settings()
    saved_model = saved_settings.get("selected_model")
    configured_model = os.getenv("CLICKY_MODEL", "").strip()
    default_model = configured_model or (saved_model if isinstance(saved_model, str) else "") or DEFAULT_MODEL

    configured_show_cursor = parse_boolean_environment_value(os.getenv("CLICKY_SHOW_CURSOR", ""))
    saved_show_cursor = saved_settings.get("show_cursor_enabled")
    if configured_show_cursor is not None:
        default_show_cursor_enabled = configured_show_cursor
    elif isinstance(saved_show_cursor, bool):
        default_show_cursor_enabled = saved_show_cursor
    else:
        default_show_cursor_enabled = True

    parser = argparse.ArgumentParser(
        description="Run Clicky Linux desktop companion (tray + overlay + push-to-talk)."
    )
    parser.add_argument(
        "--worker-url",
        default=os.getenv("CLICKY_WORKER_URL", "").strip(),
        help="Cloudflare Worker base URL, e.g. https://your-worker.workers.dev",
    )
    parser.add_argument(
        "--model",
        default=default_model,
        help=f"Chat model ID (default: {DEFAULT_MODEL})",
    )
    parser.add_argument(
        "--show-cursor",
        dest="show_cursor_enabled",
        action="store_true",
        default=default_show_cursor_enabled,
        help="Keep Clicky cursor overlay visible between interactions.",
    )
    parser.add_argument(
        "--hide-cursor",
        dest="show_cursor_enabled",
        action="store_false",
        help="Use transient cursor mode (show only during interactions).",
    )
    parser.add_argument(
        "--system-prompt",
        default=os.getenv("CLICKY_SYSTEM_PROMPT", "").strip() or DEFAULT_SYSTEM_PROMPT,
        help="System prompt sent to /chat",
    )
    parser.add_argument(
        "--no-tts",
        action="store_true",
        help="Disable TTS playback.",
    )
    parser.add_argument(
        "--voice-provider",
        default=os.getenv("CLICKY_VOICE_PROVIDER", "").strip().lower() or "worker",
        choices=["worker", "nova-sonic", "hybrid"],
        help=(
            "Voice pipeline provider. "
            "'worker' uses AssemblyAI STT + Claude vision + Polly TTS via Cloudflare Worker (default). "
            "'nova-sonic' uses Amazon Nova 2 Sonic speech-to-speech via Bedrock direct "
            "(fast voice but no screen vision). "
            "'hybrid' uses Nova Sonic for fast STT, then sends transcript + screenshot to Claude "
            "for vision + tool use, then plays response via Worker TTS. Best of both worlds."
        ),
    )
    parsed_arguments = parser.parse_args()
    selected_model = parsed_arguments.model.strip() or DEFAULT_MODEL

    if selected_model == DEPRECATED_BEDROCK_MODEL_ID:
        print(
            "[warning] Deprecated Bedrock model requested. Switching to bedrock:global.anthropic.claude-sonnet-4-6.",
            file=sys.stderr,
        )
        parsed_arguments.model = DEFAULT_MODEL
    else:
        parsed_arguments.model = selected_model

    return parsed_arguments


def validate_worker_url(worker_url: str) -> str:
    normalized_worker_url = worker_url.strip().rstrip("/")
    if not normalized_worker_url:
        raise ValueError("Missing Worker URL. Pass --worker-url or set CLICKY_WORKER_URL.")
    if not (
        normalized_worker_url.startswith("http://")
        or normalized_worker_url.startswith("https://")
    ):
        raise ValueError("Worker URL must start with http:// or https://")
    return normalized_worker_url


def load_runtime_dependencies() -> Dict[str, Any]:
    required_modules = {
        "requests": "requests",
        "mss": "mss",
        "mss.tools": "mss",
        "sounddevice": "sounddevice",
        "websocket": "websocket-client",
        "PIL.Image": "Pillow",
        "pynput": "pynput",
        "PySide6.QtCore": "PySide6",
        "PySide6.QtGui": "PySide6",
        "PySide6.QtWidgets": "PySide6",
    }
    
    optional_modules = {
        "evdev": "evdev",
        "aws_sdk_bedrock_runtime": "aws-sdk-bedrock-runtime",
        "smithy_aws_core": "smithy-aws-core",
        "pyaudio": "PyAudio",
    }

    loaded_modules: Dict[str, Any] = {}
    missing_pip_packages: List[str] = []
    missing_system_libraries_messages: List[str] = []

    for module_name, pip_package_name in required_modules.items():
        try:
            loaded_modules[module_name] = importlib.import_module(module_name)
        except ModuleNotFoundError:
            if pip_package_name not in missing_pip_packages:
                missing_pip_packages.append(pip_package_name)
        except OSError as import_error:
            if (
                module_name == "sounddevice"
                and "PortAudio library not found" in str(import_error)
            ):
                missing_system_libraries_messages.append(
                    "sounddevice requires PortAudio system libraries.\n"
                    "  Ubuntu/Debian: sudo apt install libportaudio2 portaudio19-dev\n"
                    "  Fedora: sudo dnf install portaudio portaudio-devel"
                )
            else:
                missing_system_libraries_messages.append(
                    f"{module_name} failed to load: {import_error}"
                )

    for module_name, pip_package_name in optional_modules.items():
        try:
            loaded_modules[module_name] = importlib.import_module(module_name)
        except Exception as fallback_error:
            print(f"[info] Optional module {module_name} not available: {fallback_error}", file=sys.stderr)

    if missing_pip_packages:
        missing_text = " ".join(sorted(missing_pip_packages))
        raise RuntimeError(
            "Missing dependencies. Install with:\n"
            f"  pip install {missing_text}"
        )

    if missing_system_libraries_messages:
        raise RuntimeError("\n\n".join(missing_system_libraries_messages))

    return loaded_modules


def parse_pointing_metadata(full_response_text: str) -> Tuple[str, Optional[PointingMetadata]]:
    point_match = POINT_TAG_PATTERN.search(full_response_text)
    if point_match is None:
        all_point_matches = list(POINT_TAG_PATTERN_ANYWHERE.finditer(full_response_text))
        if all_point_matches:
            # Use the last POINT tag if multiple are present.
            point_match = all_point_matches[-1]

    if not point_match:
        return full_response_text, None

    x_value, y_value, label_value, screen_number_value = point_match.groups()
    spoken_response_text = full_response_text[: point_match.start()].rstrip()

    if x_value is None or y_value is None:
        return spoken_response_text, PointingMetadata(
            x=None,
            y=None,
            label=None,
            screen_number=None,
            indicates_no_target=True,
        )

    cleaned_label = label_value.strip() if label_value else None
    return spoken_response_text, PointingMetadata(
        x=int(x_value),
        y=int(y_value),
        label=cleaned_label,
        screen_number=int(screen_number_value) if screen_number_value else None,
    )


def compute_pcm16_audio_stats(pcm_audio_bytes: bytes) -> Tuple[float, int]:
    """Return RMS and peak for 16-bit PCM mono audio bytes."""
    if not pcm_audio_bytes:
        return 0.0, 0

    try:
        pcm_samples = array.array("h")
        pcm_samples.frombytes(pcm_audio_bytes)
    except Exception:
        return 0.0, 0

    if len(pcm_samples) == 0:
        return 0.0, 0

    square_sum = 0
    peak_value = 0
    for pcm_sample in pcm_samples:
        sample_value = int(pcm_sample)
        absolute_sample = abs(sample_value)
        if absolute_sample > peak_value:
            peak_value = absolute_sample
        square_sum += sample_value * sample_value

    rms_value = (square_sum / len(pcm_samples)) ** 0.5
    return float(rms_value), int(peak_value)


def apply_pcm16_gain(pcm_audio_bytes: bytes, gain_multiplier: float) -> bytes:
    """Amplify 16-bit PCM mono audio with clipping protection."""
    if not pcm_audio_bytes:
        return pcm_audio_bytes

    pcm_samples = array.array("h")
    pcm_samples.frombytes(pcm_audio_bytes)

    for sample_index, pcm_sample in enumerate(pcm_samples):
        amplified_sample = int(pcm_sample * gain_multiplier)
        if amplified_sample > 32767:
            amplified_sample = 32767
        elif amplified_sample < -32768:
            amplified_sample = -32768
        pcm_samples[sample_index] = amplified_sample

    return pcm_samples.tobytes()


def capture_all_monitors(dependencies: Dict[str, Any]) -> List[MonitorCapture]:
    QtCore = dependencies.get("PySide6.QtCore")
    QtGui = dependencies.get("PySide6.QtGui")
    pillow_image = dependencies.get("PIL.Image")

    captured_monitors: List[MonitorCapture] = []
    
    # Try native PySide6 grabbing first (works seamlessly on many Wayland compositors)
    if QtGui and QtCore:
        try:
            app = QtGui.QGuiApplication.instance()
            if app:
                screens = app.screens()
                if screens:
                    for monitor_index, screen in enumerate(screens, start=1):
                        geometry = screen.geometry()
                        # Fallback grabWindow may fail on some strict Wayland configs, we'll check validity
                        pixmap = screen.grabWindow(0)
                        if pixmap.isNull():
                            # Trigger mss fallback if PySide6 returns empty grab on Wayland
                            raise ValueError("QScreen.grabWindow returned null pixmap")
                        
                        image = pixmap.toImage()
                        buffer = QtCore.QBuffer()
                        buffer.open(QtCore.QIODevice.WriteOnly)
                        # Use JPEG instead of PNG for significantly smaller payloads.
                        # Claude handles JPEG fine and the base64 size drops ~3-5x,
                        # which speeds up the /chat request noticeably on slower connections.
                        image.save(buffer, "JPEG", 80)
                        monitor_jpeg_bytes = buffer.data().data()
                        buffer.close()
                        
                        captured_monitors.append(
                            MonitorCapture(
                                screen_index=monitor_index,
                                monitor_left=geometry.x(),
                                monitor_top=geometry.y(),
                                monitor_width=geometry.width(),
                                monitor_height=geometry.height(),
                                screenshot_width=pixmap.width(),
                                screenshot_height=pixmap.height(),
                                png_bytes=monitor_jpeg_bytes,
                                image_media_type="image/jpeg",
                            )
                        )
                    if captured_monitors:
                        return captured_monitors
        except Exception as qt_err:
            print(f"[warning] Native Qt Screen capture failed, falling back to mss: {qt_err}", file=sys.stderr)

    # Fallback to mss (X11) — convert PNG to JPEG via Pillow for smaller payloads.
    mss_module = dependencies.get("mss")
    mss_tools_module = dependencies.get("mss.tools")
    if mss_module and mss_tools_module:
        with mss_module.mss() as screenshot_session:
            for monitor_index, monitor_info in enumerate(screenshot_session.monitors[1:], start=1):
                monitor_capture = screenshot_session.grab(monitor_info)

                # Convert raw RGB to JPEG via Pillow if available, otherwise fall back to PNG.
                image_bytes: bytes
                media_type: str
                if pillow_image is not None:
                    try:
                        pil_img = pillow_image.frombytes(
                            "RGB",
                            (monitor_capture.width, monitor_capture.height),
                            monitor_capture.rgb,
                        )
                        jpeg_buffer = io.BytesIO()
                        pil_img.save(jpeg_buffer, format="JPEG", quality=80)
                        image_bytes = jpeg_buffer.getvalue()
                        media_type = "image/jpeg"
                    except Exception:
                        image_bytes = mss_tools_module.to_png(
                            monitor_capture.rgb, monitor_capture.size,
                        )
                        media_type = "image/png"
                else:
                    image_bytes = mss_tools_module.to_png(
                        monitor_capture.rgb, monitor_capture.size,
                    )
                    media_type = "image/png"

                captured_monitors.append(
                    MonitorCapture(
                        screen_index=monitor_index,
                        monitor_left=int(monitor_info.get("left", 0)),
                        monitor_top=int(monitor_info.get("top", 0)),
                        monitor_width=int(monitor_info.get("width", monitor_capture.width)),
                        monitor_height=int(monitor_info.get("height", monitor_capture.height)),
                        screenshot_width=int(monitor_capture.width),
                        screenshot_height=int(monitor_capture.height),
                        png_bytes=image_bytes,
                        image_media_type=media_type,
                    )
                )
    return captured_monitors


def build_chat_messages(
    conversation_history: Sequence[Tuple[str, str]],
    user_prompt: str,
    captured_monitors: Sequence[MonitorCapture],
    primary_focus_screen_index: Optional[int] = None,
) -> List[Dict[str, Any]]:
    messages: List[Dict[str, Any]] = []

    for previous_user_text, previous_assistant_text in conversation_history:
        messages.append({"role": "user", "content": previous_user_text})
        messages.append({"role": "assistant", "content": previous_assistant_text})

    ordered_monitors = order_captured_monitors_for_prompt(
        captured_monitors=captured_monitors,
        primary_focus_screen_index=primary_focus_screen_index,
    )

    current_message_content: List[Dict[str, Any]] = []
    for captured_monitor in ordered_monitors:
        image_base64_data = base64.b64encode(captured_monitor.png_bytes).decode("ascii")

        current_message_content.append(
            {
                "type": "image",
                "source": {
                    "type": "base64",
                    "media_type": captured_monitor.image_media_type,
                    "data": image_base64_data,
                },
            }
        )
        current_message_content.append(
            {
                "type": "text",
                "text": build_screen_label_for_prompt(
                    captured_monitor=captured_monitor,
                    total_screen_count=len(ordered_monitors),
                    primary_focus_screen_index=primary_focus_screen_index,
                ),
            }
        )

    current_message_content.append({"type": "text", "text": user_prompt})
    messages.append({"role": "user", "content": current_message_content})
    return messages


def map_point_to_global_coordinates(
    pointing_metadata: PointingMetadata,
    captured_monitors: Sequence[MonitorCapture],
    cursor_global_position: Optional[Tuple[int, int]] = None,
) -> Optional[Tuple[int, int, Optional[str]]]:
    if (
        pointing_metadata.indicates_no_target
        or pointing_metadata.x is None
        or pointing_metadata.y is None
        or not captured_monitors
    ):
        return None

    target_monitor = None
    if pointing_metadata.screen_number is not None:
        target_monitor = next(
            (
                monitor
                for monitor in captured_monitors
                if monitor.screen_index == pointing_metadata.screen_number
            ),
            None,
        )

    if target_monitor is None:
        if cursor_global_position is not None:
            cursor_x_position, cursor_y_position = cursor_global_position
            target_monitor = next(
                (
                    monitor
                    for monitor in captured_monitors
                    if (
                        cursor_x_position >= monitor.monitor_left
                        and cursor_x_position < (monitor.monitor_left + monitor.monitor_width)
                        and cursor_y_position >= monitor.monitor_top
                        and cursor_y_position < (monitor.monitor_top + monitor.monitor_height)
                    )
                ),
                None,
            )

    if target_monitor is None:
        target_monitor = captured_monitors[0]

    x_ratio = target_monitor.monitor_width / max(target_monitor.screenshot_width, 1)
    y_ratio = target_monitor.monitor_height / max(target_monitor.screenshot_height, 1)

    clamped_x = max(0, min(pointing_metadata.x, target_monitor.screenshot_width))
    clamped_y = max(0, min(pointing_metadata.y, target_monitor.screenshot_height))

    global_x = int(target_monitor.monitor_left + clamped_x * x_ratio)
    global_y = int(target_monitor.monitor_top + clamped_y * y_ratio)

    return (global_x, global_y, pointing_metadata.label)


def detect_primary_focus_screen_index(
    captured_monitors: Sequence[MonitorCapture],
    cursor_global_position: Tuple[int, int],
) -> Optional[int]:
    if not captured_monitors:
        return None

    cursor_x_position, cursor_y_position = cursor_global_position
    matching_monitor = next(
        (
            monitor
            for monitor in captured_monitors
            if (
                cursor_x_position >= monitor.monitor_left
                and cursor_x_position < (monitor.monitor_left + monitor.monitor_width)
                and cursor_y_position >= monitor.monitor_top
                and cursor_y_position < (monitor.monitor_top + monitor.monitor_height)
            )
        ),
        None,
    )

    if matching_monitor is not None:
        return matching_monitor.screen_index

    return captured_monitors[0].screen_index


def order_captured_monitors_for_prompt(
    captured_monitors: Sequence[MonitorCapture],
    primary_focus_screen_index: Optional[int],
) -> List[MonitorCapture]:
    if not captured_monitors:
        return []

    if primary_focus_screen_index is None:
        return list(captured_monitors)

    primary_focus_monitor = next(
        (
            monitor
            for monitor in captured_monitors
            if monitor.screen_index == primary_focus_screen_index
        ),
        None,
    )

    if primary_focus_monitor is None:
        return list(captured_monitors)

    remaining_monitors = [
        monitor for monitor in captured_monitors if monitor is not primary_focus_monitor
    ]
    return [primary_focus_monitor, *remaining_monitors]


def build_screen_label_for_prompt(
    captured_monitor: MonitorCapture,
    total_screen_count: int,
    primary_focus_screen_index: Optional[int],
) -> str:
    dimension_suffix = (
        f" (image dimensions: {captured_monitor.screenshot_width}x"
        f"{captured_monitor.screenshot_height} pixels)"
    )

    if total_screen_count <= 1:
        return f"user's screen (cursor is here){dimension_suffix}"

    if (
        primary_focus_screen_index is not None
        and captured_monitor.screen_index == primary_focus_screen_index
    ):
        return (
            f"screen {captured_monitor.screen_index} of {total_screen_count} - "
            f"cursor is on this screen (primary focus){dimension_suffix}"
        )

    return (
        f"screen {captured_monitor.screen_index} of {total_screen_count} - "
        f"secondary screen{dimension_suffix}"
    )


def play_tts_audio_bytes(tts_audio_bytes: bytes) -> None:
    with tempfile.NamedTemporaryFile(prefix="clicky-linux-", suffix=".mp3", delete=False) as temporary_audio_file:
        temporary_audio_file.write(tts_audio_bytes)
        temp_audio_file_path = temporary_audio_file.name

    preferred_player_commands = [
        ["ffplay", "-nodisp", "-autoexit", "-loglevel", "error",
         "-fflags", "nobuffer", "-flags", "low_delay",
         "-analyzeduration", "0", "-probesize", "32",
         temp_audio_file_path],
        ["mpg123", "-q", temp_audio_file_path],
        ["mpv", "--no-video", "--really-quiet",
         "--demuxer-readahead-secs=0", "--audio-buffer=0",
         temp_audio_file_path],
        ["cvlc", "--quiet", "--play-and-exit", temp_audio_file_path],
    ]

    for player_command in preferred_player_commands:
        if shutil.which(player_command[0]) is None:
            continue

        try:
            subprocess.run(
                player_command,
                check=False,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
        finally:
            # Always clean up the temp file, even if subprocess.run throws
            # an unexpected exception (e.g. OSError, KeyboardInterrupt).
            try:
                os.unlink(temp_audio_file_path)
            except OSError:
                pass
        return

    if shutil.which("xdg-open") is not None:
        # xdg-open spawns a background process, so we can't delete the file
        # immediately. Schedule cleanup after a generous delay so the player
        # has time to read the file before it's removed.
        def _delayed_cleanup_of_xdg_open_temp_file(file_path: str) -> None:
            time.sleep(30)
            try:
                os.unlink(file_path)
            except OSError:
                pass

        subprocess.Popen(
            ["xdg-open", temp_audio_file_path],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        threading.Thread(
            target=_delayed_cleanup_of_xdg_open_temp_file,
            args=(temp_audio_file_path,),
            daemon=True,
            name="xdg-open-temp-cleanup",
        ).start()
        return

    fallback_path = os.path.abspath("clicky-last-response.mp3")
    os.replace(temp_audio_file_path, fallback_path)
    print(
        f"[warning] No audio player found. Saved TTS output to {fallback_path}",
        file=sys.stderr,
    )


def get_conversation_history_file_path() -> Path:
    configured_history_path = os.getenv("CLICKY_HISTORY_PATH", "").strip()
    if configured_history_path:
        return Path(configured_history_path)

    return Path.home() / ".clicky" / "conversation_history.json"


def load_conversation_history(
    max_history_exchanges: int = MAX_HISTORY_EXCHANGES,
) -> List[Tuple[str, str]]:
    history_file_path = get_conversation_history_file_path()
    if not history_file_path.exists():
        return []

    try:
        history_payload = json.loads(history_file_path.read_text(encoding="utf-8"))
    except Exception as read_error:
        print(
            f"[warning] Failed to read conversation history: {read_error}",
            file=sys.stderr,
        )
        return []

    if not isinstance(history_payload, list):
        return []

    normalized_history: List[Tuple[str, str]] = []
    for history_entry in history_payload:
        if not isinstance(history_entry, dict):
            continue

        user_text = history_entry.get("user")
        assistant_text = history_entry.get("assistant")
        if not isinstance(user_text, str) or not isinstance(assistant_text, str):
            continue

        normalized_history.append((user_text, assistant_text))

    if max_history_exchanges > 0:
        return normalized_history[-max_history_exchanges:]
    return normalized_history


def _atomic_write_json(file_path: Path, payload: Any) -> None:
    """
    Write JSON to a file atomically via write-to-temp + os.replace().

    If the process is killed mid-write (OOM killer, SIGKILL, power loss), the
    original file is untouched because os.replace() is atomic on Linux. Without
    this, a partial write truncates the file and the next load gets broken JSON.
    """
    try:
        file_path.parent.mkdir(parents=True, exist_ok=True)
        json_text = json.dumps(payload, ensure_ascii=True, indent=2)

        # Write to a temp file in the same directory so os.replace() is a same-
        # filesystem rename (guaranteed atomic on Linux).
        temp_fd, temp_path = tempfile.mkstemp(
            dir=str(file_path.parent),
            prefix=".clicky-tmp-",
            suffix=".json",
        )
        try:
            with os.fdopen(temp_fd, "w", encoding="utf-8") as temp_file:
                temp_file.write(json_text)
                temp_file.flush()
                os.fsync(temp_file.fileno())
            os.replace(temp_path, str(file_path))
        except Exception:
            # Clean up the temp file if the rename failed.
            try:
                os.unlink(temp_path)
            except OSError:
                pass
            raise
    except Exception as write_error:
        print(
            f"[warning] Failed to save {file_path.name}: {write_error}",
            file=sys.stderr,
        )


def save_conversation_history(conversation_history: Sequence[Tuple[str, str]]) -> None:
    history_file_path = get_conversation_history_file_path()

    history_payload: List[Dict[str, str]] = []
    for user_text, assistant_text in conversation_history:
        history_payload.append({"user": user_text, "assistant": assistant_text})

    _atomic_write_json(history_file_path, history_payload)


def get_desktop_settings_file_path() -> Path:
    configured_settings_path = os.getenv("CLICKY_DESKTOP_SETTINGS_PATH", "").strip()
    if configured_settings_path:
        return Path(configured_settings_path)

    return Path.home() / ".clicky" / "desktop_settings.json"


def load_desktop_settings() -> Dict[str, Any]:
    settings_file_path = get_desktop_settings_file_path()
    if not settings_file_path.exists():
        return {}

    try:
        settings_payload = json.loads(settings_file_path.read_text(encoding="utf-8"))
    except Exception as read_error:
        print(
            f"[warning] Failed to read desktop settings: {read_error}",
            file=sys.stderr,
        )
        return {}

    if not isinstance(settings_payload, dict):
        return {}

    normalized_settings: Dict[str, Any] = {}
    selected_model = settings_payload.get("selected_model")
    if isinstance(selected_model, str) and selected_model.strip():
        normalized_settings["selected_model"] = selected_model.strip()

    show_cursor_enabled = settings_payload.get("show_cursor_enabled")
    if isinstance(show_cursor_enabled, bool):
        normalized_settings["show_cursor_enabled"] = show_cursor_enabled

    return normalized_settings


def save_desktop_settings(selected_model: str, show_cursor_enabled: bool) -> None:
    settings_file_path = get_desktop_settings_file_path()

    settings_payload = {
        "selected_model": selected_model,
        "show_cursor_enabled": bool(show_cursor_enabled),
    }

    _atomic_write_json(settings_file_path, settings_payload)


