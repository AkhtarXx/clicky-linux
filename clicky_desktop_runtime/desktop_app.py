from __future__ import annotations

import concurrent.futures
import math
import os
import queue
import random
import re
import sys
import threading
import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from .core import (
    BEDROCK_MODEL_ID,
    DesktopConfig,
    FOLLOW_UP_MAX_LISTEN_SECONDS,
    FOLLOW_UP_WINDOW_SECONDS,
    MAX_HISTORY_EXCHANGES,
    MonitorCapture,
    OPUS_MODEL_ID,
    PointingMetadata,
    PUSH_TO_TALK_HINT_TEXT,
    SONNET_MODEL_ID,
    apply_pcm16_gain,
    build_chat_messages,
    capture_all_monitors,
    compute_pcm16_audio_stats,
    detect_primary_focus_screen_index,
    load_conversation_history,
    map_point_to_global_coordinates,
    order_captured_monitors_for_prompt,
    parse_pointing_metadata,
    save_conversation_history,
    save_desktop_settings,
)
from .services import (
    AssemblyAITokenPrefetcher,
    AssemblyAIStreamingSession,
    PushToTalkAudioRecorder,
    SentenceLevelTTSPlayer,
    VoiceActivityDetector,
    WakeWordListener,
    WorkerClient,
)
from .computer_agent import AgentSessionConfig, ComputerUseAgentLoop
from .nova_sonic_provider import NovaSonicVoicePipeline, is_nova_sonic_available

def create_desktop_app(config: DesktopConfig, dependencies: Dict[str, Any]) -> int:
    QtCore = dependencies["PySide6.QtCore"]
    QtGui = dependencies["PySide6.QtGui"]
    QtWidgets = dependencies["PySide6.QtWidgets"]
    pynput_module = dependencies["pynput"]
    websocket_module = dependencies["websocket"]

    class CursorOverlayWidget(QtWidgets.QWidget):
        NAVIGATION_MODE_FOLLOWING_CURSOR = "following_cursor"
        NAVIGATION_MODE_NAVIGATING_TO_TARGET = "navigating_to_target"
        NAVIGATION_MODE_POINTING_AT_TARGET = "pointing_at_target"

        def __init__(self) -> None:
            super().__init__()
            self.setWindowFlags(
                QtCore.Qt.Tool
                | QtCore.Qt.FramelessWindowHint
                | QtCore.Qt.WindowStaysOnTopHint
                | QtCore.Qt.WindowTransparentForInput
                | QtCore.Qt.WindowDoesNotAcceptFocus
            )
            self.setAttribute(QtCore.Qt.WA_TranslucentBackground, True)
            self.setAttribute(QtCore.Qt.WA_ShowWithoutActivating, True)
            self.setAttribute(QtCore.Qt.WA_TransparentForMouseEvents, True)
            self.resize(280, 72)

            self.status_text = "Idle"
            self.response_preview_text = ""
            self.follow_cursor_enabled = True
            self.pointer_label_for_navigation: Optional[str] = None
            self.current_overlay_position = QtCore.QPointF(0.0, 0.0)
            self.navigation_timer: Optional[Any] = None

            self.cursor_follow_offset_x = 35
            self.cursor_follow_offset_y = 25
            self.target_offset_x = 8
            self.target_offset_y = 12

            self.navigation_mode = self.NAVIGATION_MODE_FOLLOWING_CURSOR
            self.is_returning_to_cursor = False
            self.cursor_position_when_navigation_started = QtCore.QPointF(0.0, 0.0)
            self.triangle_rotation_degrees = -35.0
            self.flight_scale = 1.0
            self.navigation_animation_token = 0

            self.navigation_bubble_text = ""
            self.navigation_bubble_opacity = 0.0
            self.navigation_bubble_scale = 1.0
            self.navigation_bubble_fade_timer: Optional[Any] = None

            self.navigation_pointer_phrases = [
                "right here!",
                "this one!",
                "over here!",
                "click this!",
                "here it is!",
                "found it!",
            ]

            self.current_audio_power_level = 0.0
            self.waveform_profile = [0.4, 0.7, 1.0, 0.7, 0.4]
            self.spinner_rotation_degrees = 0.0

            self.spinner_timer = QtCore.QTimer(self)
            self.spinner_timer.timeout.connect(self.tick_spinner)
            self.spinner_timer.start(16)

            self.cursor_follow_timer = QtCore.QTimer(self)
            self.cursor_follow_timer.timeout.connect(self.follow_cursor)
            self.cursor_follow_timer.start(16)

            self.show()
            self.follow_cursor()

        def follow_cursor(self) -> None:
            if not self.follow_cursor_enabled:
                return

            cursor_position = QtGui.QCursor.pos()
            cursor_with_follow_offset = QtCore.QPointF(
                float(cursor_position.x() + self.cursor_follow_offset_x),
                float(cursor_position.y() + self.cursor_follow_offset_y),
            )

            if (
                self.navigation_mode == self.NAVIGATION_MODE_NAVIGATING_TO_TARGET
                and self.is_returning_to_cursor
            ):
                movement_since_return_started = math.hypot(
                    cursor_with_follow_offset.x() - self.cursor_position_when_navigation_started.x(),
                    cursor_with_follow_offset.y() - self.cursor_position_when_navigation_started.y(),
                )
                if movement_since_return_started > 100.0:
                    self.cancel_navigation_and_resume_following()
                return

            if self.navigation_mode != self.NAVIGATION_MODE_FOLLOWING_CURSOR:
                return

            self.current_overlay_position = QtCore.QPointF(
                cursor_with_follow_offset.x(),
                cursor_with_follow_offset.y(),
            )
            self.move(int(self.current_overlay_position.x()), int(self.current_overlay_position.y()))

        def set_status(self, status_text: str) -> None:
            self.status_text = status_text
            if status_text.strip().lower() != "listening":
                self.current_audio_power_level = 0.0
            self.update()

        def set_response_preview(self, response_preview_text: str) -> None:
            self.response_preview_text = response_preview_text[-1200:]
            self.update()

        def set_audio_power_level(self, audio_power_level: float) -> None:
            self.current_audio_power_level = max(0.0, min(audio_power_level, 1.0))
            if self.status_text.strip().lower() == "listening":
                self.update()

        def is_navigation_in_progress(self) -> bool:
            return self.navigation_mode != self.NAVIGATION_MODE_FOLLOWING_CURSOR

        def tick_spinner(self) -> None:
            self.spinner_rotation_degrees = (self.spinner_rotation_degrees + 8.0) % 360.0
            if self.status_text.strip().lower() == "processing":
                self.update()

        def point_to(self, x_coordinate: int, y_coordinate: int, label: Optional[str]) -> None:
            self.navigation_animation_token += 1
            self.follow_cursor_enabled = False
            self.navigation_mode = self.NAVIGATION_MODE_NAVIGATING_TO_TARGET
            self.is_returning_to_cursor = False
            self.pointer_label_for_navigation = label
            current_cursor_position = QtGui.QCursor.pos()
            self.cursor_position_when_navigation_started = QtCore.QPointF(
                float(current_cursor_position.x() + self.cursor_follow_offset_x),
                float(current_cursor_position.y() + self.cursor_follow_offset_y),
            )
            navigation_target = QtCore.QPointF(
                float(x_coordinate + self.target_offset_x),
                float(y_coordinate + self.target_offset_y),
            )
            self.start_bezier_navigation(navigation_target, self.start_pointing_hold)

        def start_bezier_navigation(
            self,
            navigation_target: Any,
            on_complete: Callable[[], None],
        ) -> None:
            if self.navigation_timer is not None:
                self.navigation_timer.stop()

            start_position = QtCore.QPointF(self.current_overlay_position)
            target_position = QtCore.QPointF(navigation_target)

            delta_x = target_position.x() - start_position.x()
            delta_y = target_position.y() - start_position.y()
            travel_distance = (delta_x * delta_x + delta_y * delta_y) ** 0.5

            animation_duration_seconds = min(max(travel_distance / 800.0, 0.6), 1.4)
            total_frames = max(24, int(animation_duration_seconds * 60.0))
            frame_counter = {"index": 0}
            animation_token = self.navigation_animation_token

            midpoint = QtCore.QPointF(
                (start_position.x() + target_position.x()) / 2.0,
                (start_position.y() + target_position.y()) / 2.0,
            )
            arc_height = min(travel_distance * 0.2, 80.0)
            control_point = QtCore.QPointF(midpoint.x(), midpoint.y() - arc_height)

            self.navigation_timer = QtCore.QTimer(self)

            def animation_step() -> None:
                if animation_token != self.navigation_animation_token:
                    if self.navigation_timer is not None:
                        self.navigation_timer.stop()
                    return

                frame_counter["index"] += 1
                if frame_counter["index"] >= total_frames:
                    self.navigation_timer.stop()
                    self.current_overlay_position = QtCore.QPointF(target_position)
                    self.move(int(target_position.x()), int(target_position.y()))
                    self.flight_scale = 1.0
                    self.update()
                    on_complete()
                    return

                linear_progress = frame_counter["index"] / total_frames
                smooth_progress = linear_progress * linear_progress * (3.0 - 2.0 * linear_progress)
                one_minus_t = 1.0 - smooth_progress

                bezier_x = (
                    one_minus_t * one_minus_t * start_position.x()
                    + 2.0 * one_minus_t * smooth_progress * control_point.x()
                    + smooth_progress * smooth_progress * target_position.x()
                )
                bezier_y = (
                    one_minus_t * one_minus_t * start_position.y()
                    + 2.0 * one_minus_t * smooth_progress * control_point.y()
                    + smooth_progress * smooth_progress * target_position.y()
                )

                tangent_x = (
                    2.0 * one_minus_t * (control_point.x() - start_position.x())
                    + 2.0 * smooth_progress * (target_position.x() - control_point.x())
                )
                tangent_y = (
                    2.0 * one_minus_t * (control_point.y() - start_position.y())
                    + 2.0 * smooth_progress * (target_position.y() - control_point.y())
                )

                self.triangle_rotation_degrees = (
                    math.degrees(math.atan2(tangent_y, tangent_x)) + 90.0
                )
                scale_pulse = math.sin(linear_progress * math.pi)
                self.flight_scale = 1.0 + scale_pulse * 0.3

                self.current_overlay_position = QtCore.QPointF(bezier_x, bezier_y)
                self.move(int(bezier_x), int(bezier_y))
                self.update()

            self.navigation_timer.timeout.connect(animation_step)
            self.navigation_timer.start(16)

        def start_pointing_hold(self) -> None:
            self.navigation_mode = self.NAVIGATION_MODE_POINTING_AT_TARGET
            self.triangle_rotation_degrees = -35.0
            self.flight_scale = 1.0
            self.navigation_bubble_text = ""
            self.navigation_bubble_opacity = 1.0
            self.navigation_bubble_scale = 0.5

            if self.pointer_label_for_navigation:
                pointer_phrase = self.pointer_label_for_navigation
            else:
                pointer_phrase = random.choice(self.navigation_pointer_phrases)

            active_navigation_token = self.navigation_animation_token
            self.stream_navigation_bubble_character(
                phrase=pointer_phrase,
                character_index=0,
                navigation_token=active_navigation_token,
            )
            self.update()

        def stream_navigation_bubble_character(
            self,
            phrase: str,
            character_index: int,
            navigation_token: int,
        ) -> None:
            if navigation_token != self.navigation_animation_token:
                return
            if self.navigation_mode != self.NAVIGATION_MODE_POINTING_AT_TARGET:
                return
            if character_index >= len(phrase):
                QtCore.QTimer.singleShot(
                    3000,
                    lambda token=navigation_token: self.start_navigation_bubble_fade(token),
                )
                return

            self.navigation_bubble_text += phrase[character_index]
            if character_index == 0:
                self.navigation_bubble_scale = 1.0
            self.update()

            delay_milliseconds = random.randint(30, 60)
            QtCore.QTimer.singleShot(
                delay_milliseconds,
                lambda token=navigation_token, next_index=character_index + 1: self.stream_navigation_bubble_character(
                    phrase,
                    next_index,
                    token,
                ),
            )

        def start_navigation_bubble_fade(self, navigation_token: int) -> None:
            if navigation_token != self.navigation_animation_token:
                return
            if self.navigation_mode != self.NAVIGATION_MODE_POINTING_AT_TARGET:
                return

            if self.navigation_bubble_fade_timer is not None:
                self.navigation_bubble_fade_timer.stop()

            fade_duration_milliseconds = 500
            total_fade_steps = max(1, int(fade_duration_milliseconds / 16))
            fade_step_index = {"value": 0}

            self.navigation_bubble_fade_timer = QtCore.QTimer(self)

            def fade_step() -> None:
                if navigation_token != self.navigation_animation_token:
                    if self.navigation_bubble_fade_timer is not None:
                        self.navigation_bubble_fade_timer.stop()
                    return

                fade_step_index["value"] += 1
                fade_progress = fade_step_index["value"] / total_fade_steps
                self.navigation_bubble_opacity = max(0.0, 1.0 - fade_progress)
                self.update()

                if fade_step_index["value"] >= total_fade_steps:
                    if self.navigation_bubble_fade_timer is not None:
                        self.navigation_bubble_fade_timer.stop()
                    self.navigation_bubble_opacity = 0.0
                    self.start_fly_back_to_cursor()

            self.navigation_bubble_fade_timer.timeout.connect(fade_step)
            self.navigation_bubble_fade_timer.start(16)

        def start_fly_back_to_cursor(self) -> None:
            self.navigation_animation_token += 1
            cursor_position = QtGui.QCursor.pos()
            return_target = QtCore.QPointF(
                float(cursor_position.x() + self.cursor_follow_offset_x),
                float(cursor_position.y() + self.cursor_follow_offset_y),
            )
            self.cursor_position_when_navigation_started = QtCore.QPointF(return_target)
            self.navigation_mode = self.NAVIGATION_MODE_NAVIGATING_TO_TARGET
            self.is_returning_to_cursor = True
            self.start_bezier_navigation(return_target, self.resume_cursor_follow)

        def cancel_navigation_and_resume_following(self) -> None:
            self.navigation_animation_token += 1
            if self.navigation_timer is not None:
                self.navigation_timer.stop()
                self.navigation_timer = None
            if self.navigation_bubble_fade_timer is not None:
                self.navigation_bubble_fade_timer.stop()
                self.navigation_bubble_fade_timer = None

            self.navigation_bubble_text = ""
            self.navigation_bubble_opacity = 0.0
            self.navigation_bubble_scale = 1.0
            self.flight_scale = 1.0
            self.resume_cursor_follow()

        def resume_cursor_follow(self) -> None:
            self.pointer_label_for_navigation = None
            self.follow_cursor_enabled = True
            self.navigation_mode = self.NAVIGATION_MODE_FOLLOWING_CURSOR
            self.is_returning_to_cursor = False
            self.triangle_rotation_degrees = -35.0
            self.flight_scale = 1.0
            self.navigation_bubble_text = ""
            self.navigation_bubble_opacity = 0.0
            self.navigation_bubble_scale = 1.0
            self.update()

        def paintEvent(self, event: Any) -> None:
            painter = QtGui.QPainter(self)
            painter.setRenderHint(QtGui.QPainter.Antialiasing)

            bubble_rectangle = QtCore.QRectF(0, 0, self.width(), self.height())
            painter.setPen(QtGui.QPen(QtGui.QColor(80, 130, 255, 180), 1.5))
            painter.setBrush(QtGui.QColor(16, 21, 34, 230))
            painter.drawRoundedRect(bubble_rectangle, 14, 14)

            current_status = self.status_text.strip().lower()

            if current_status == "listening":
                painter.setPen(QtCore.Qt.NoPen)
                painter.setBrush(QtGui.QColor(110, 170, 255))
                normalized_audio_power = min(max(self.current_audio_power_level * 2.8, 0.0), 1.0)
                bar_spacing = 5.0
                bar_width = 3.0
                base_x = 18.0
                base_y = 18.0
                total_waveform_width = bar_spacing * (len(self.waveform_profile) - 1)
                waveform_left = base_x - (total_waveform_width / 2.0)

                for bar_index, bar_profile in enumerate(self.waveform_profile):
                    bar_height = 4.0 + normalized_audio_power * 12.0 * bar_profile
                    bar_left = waveform_left + bar_index * bar_spacing
                    painter.drawRoundedRect(
                        QtCore.QRectF(
                            bar_left,
                            base_y - (bar_height / 2.0),
                            bar_width,
                            bar_height,
                        ),
                        1.4,
                        1.4,
                    )
            elif current_status == "processing":
                painter.save()
                painter.translate(18.0, 18.0)
                painter.rotate(self.spinner_rotation_degrees)
                spinner_pen = QtGui.QPen(QtGui.QColor(110, 170, 255), 2.3)
                spinner_pen.setCapStyle(QtCore.Qt.RoundCap)
                painter.setPen(spinner_pen)
                painter.setBrush(QtCore.Qt.NoBrush)
                painter.drawArc(QtCore.QRectF(-6.5, -6.5, 13.0, 13.0), 35 * 16, 290 * 16)
                painter.restore()
            else:
                glow_radius = 8.0 + max(0.0, (self.flight_scale - 1.0) * 20.0)
                painter.setPen(QtCore.Qt.NoPen)
                painter.setBrush(QtGui.QColor(87, 165, 255, 75))
                painter.drawEllipse(QtCore.QPointF(18.0, 18.0), glow_radius, glow_radius)

                triangle_path = QtGui.QPainterPath()
                triangle_path.moveTo(0.0, -8.0)
                triangle_path.lineTo(-6.0, 6.0)
                triangle_path.lineTo(6.0, 6.0)
                triangle_path.closeSubpath()

                painter.save()
                painter.translate(18.0, 18.0)
                painter.rotate(self.triangle_rotation_degrees)
                painter.scale(self.flight_scale, self.flight_scale)
                painter.setPen(QtCore.Qt.NoPen)
                painter.setBrush(QtGui.QColor(110, 170, 255))
                painter.drawPath(triangle_path)
                painter.restore()

            status_font = QtGui.QFont("Sans Serif", 10)
            status_font.setBold(True)

            if current_status == "listening":
                status_dot_color = QtGui.QColor(95, 170, 255)
            elif current_status == "processing":
                status_dot_color = QtGui.QColor(255, 186, 82)
            elif current_status == "responding":
                status_dot_color = QtGui.QColor(88, 210, 164)
            elif current_status == "error":
                status_dot_color = QtGui.QColor(255, 108, 108)
            else:
                status_dot_color = QtGui.QColor(170, 184, 212)

            painter.setPen(QtCore.Qt.NoPen)
            painter.setBrush(status_dot_color)
            painter.drawEllipse(QtCore.QRectF(32.0, 14.0, 7.0, 7.0))

            painter.setFont(status_font)
            painter.setPen(QtGui.QColor(231, 236, 255))
            painter.drawText(QtCore.QRectF(44, 8, self.width() - 50, 20), self.status_text)

            preview_font = QtGui.QFont("Sans Serif", 9)
            painter.setFont(preview_font)
            painter.setPen(QtGui.QColor(177, 190, 225))
            painter.drawText(
                QtCore.QRectF(12, 30, self.width() - 24, 34),
                QtCore.Qt.TextWordWrap,
                self.response_preview_text or PUSH_TO_TALK_HINT_TEXT,
            )

            if (
                self.navigation_mode == self.NAVIGATION_MODE_POINTING_AT_TARGET
                and self.navigation_bubble_text
                and self.navigation_bubble_opacity > 0.0
            ):
                bubble_font = QtGui.QFont("Sans Serif", 9)
                bubble_font.setBold(True)
                painter.setFont(bubble_font)

                text_metrics = QtGui.QFontMetrics(bubble_font)
                text_width = text_metrics.horizontalAdvance(self.navigation_bubble_text)
                bubble_padding_horizontal = 8
                bubble_padding_vertical = 5
                bubble_width = text_width + (bubble_padding_horizontal * 2)
                bubble_height = text_metrics.height() + (bubble_padding_vertical * 2)

                bubble_left = 38
                bubble_top = 8
                bubble_rect = QtCore.QRectF(
                    float(bubble_left),
                    float(bubble_top),
                    float(bubble_width),
                    float(bubble_height),
                )

                bubble_center = bubble_rect.center()
                painter.save()
                painter.translate(bubble_center)
                painter.scale(self.navigation_bubble_scale, self.navigation_bubble_scale)
                painter.translate(-bubble_center)

                background_alpha = int(230 * self.navigation_bubble_opacity)
                border_alpha = int(200 * self.navigation_bubble_opacity)
                text_alpha = int(245 * self.navigation_bubble_opacity)

                painter.setPen(QtGui.QPen(QtGui.QColor(88, 150, 255, border_alpha), 1.0))
                painter.setBrush(QtGui.QColor(28, 40, 62, background_alpha))
                painter.drawRoundedRect(bubble_rect, 7, 7)

                painter.setPen(QtGui.QColor(225, 240, 255, text_alpha))
                painter.drawText(
                    QtCore.QPointF(
                        float(bubble_left + bubble_padding_horizontal),
                        float(bubble_top + bubble_padding_vertical + text_metrics.ascent()),
                    ),
                    self.navigation_bubble_text,
                )
                painter.restore()

    class PointingHighlightWidget(QtWidgets.QWidget):
        def __init__(self) -> None:
            super().__init__()
            self.setWindowFlags(
                QtCore.Qt.Tool
                | QtCore.Qt.FramelessWindowHint
                | QtCore.Qt.WindowStaysOnTopHint
                | QtCore.Qt.WindowTransparentForInput
                | QtCore.Qt.WindowDoesNotAcceptFocus
            )
            self.setAttribute(QtCore.Qt.WA_TranslucentBackground, True)
            self.setAttribute(QtCore.Qt.WA_ShowWithoutActivating, True)
            self.setAttribute(QtCore.Qt.WA_TransparentForMouseEvents, True)

            self._virtual_desktop_geometry = QtCore.QRect(0, 0, 1, 1)
            self._highlight_global_x: Optional[int] = None
            self._highlight_global_y: Optional[int] = None
            self._highlight_label: Optional[str] = None
            self._highlight_started_at_monotonic: float = 0.0
            self._highlight_token: int = 0

            self._paint_timer = QtCore.QTimer(self)
            self._paint_timer.timeout.connect(self._on_paint_timer_tick)
            self._paint_timer.start(16)

            self.refresh_virtual_desktop_geometry()
            self.hide()

        def refresh_virtual_desktop_geometry(self) -> None:
            available_screens = QtGui.QGuiApplication.screens()
            if not available_screens:
                return

            merged_geometry = available_screens[0].geometry()
            for available_screen in available_screens[1:]:
                merged_geometry = merged_geometry.united(available_screen.geometry())

            self._virtual_desktop_geometry = merged_geometry
            self.setGeometry(merged_geometry)

        def show_highlight(self, global_x: int, global_y: int, label: Optional[str]) -> None:
            self.refresh_virtual_desktop_geometry()
            self._highlight_global_x = int(global_x)
            self._highlight_global_y = int(global_y)
            self._highlight_label = label
            self._highlight_started_at_monotonic = time.monotonic()
            self._highlight_token += 1
            highlight_token = self._highlight_token
            self.show()
            self.raise_()
            self.update()

            QtCore.QTimer.singleShot(
                3600,
                lambda token=highlight_token: self._clear_if_token_matches(token),
            )

        def _clear_if_token_matches(self, expected_token: int) -> None:
            if expected_token != self._highlight_token:
                return
            self.clear_highlight()

        def clear_highlight(self) -> None:
            self._highlight_global_x = None
            self._highlight_global_y = None
            self._highlight_label = None
            self.hide()

        def _on_paint_timer_tick(self) -> None:
            if self._highlight_global_x is None or self._highlight_global_y is None:
                return
            self.update()

        def paintEvent(self, event: Any) -> None:
            if self._highlight_global_x is None or self._highlight_global_y is None:
                return

            painter = QtGui.QPainter(self)
            painter.setRenderHint(QtGui.QPainter.Antialiasing)

            local_x = float(self._highlight_global_x - self._virtual_desktop_geometry.x())
            local_y = float(self._highlight_global_y - self._virtual_desktop_geometry.y())

            elapsed_seconds = max(0.0, time.monotonic() - self._highlight_started_at_monotonic)
            pulse_value = (math.sin(elapsed_seconds * 6.0) + 1.0) / 2.0

            outer_radius = 28.0 + pulse_value * 10.0
            inner_radius = 14.0 + pulse_value * 5.0

            outer_pen = QtGui.QPen(QtGui.QColor(85, 160, 255, 230), 3)
            inner_pen = QtGui.QPen(QtGui.QColor(173, 214, 255, 245), 2)
            painter.setPen(outer_pen)
            painter.setBrush(QtCore.Qt.NoBrush)
            painter.drawEllipse(QtCore.QPointF(local_x, local_y), outer_radius, outer_radius)

            painter.setPen(inner_pen)
            painter.drawEllipse(QtCore.QPointF(local_x, local_y), inner_radius, inner_radius)

            cross_pen = QtGui.QPen(QtGui.QColor(173, 214, 255, 240), 2)
            painter.setPen(cross_pen)
            painter.drawLine(int(local_x - 8), int(local_y), int(local_x + 8), int(local_y))
            painter.drawLine(int(local_x), int(local_y - 8), int(local_x), int(local_y + 8))

            if self._highlight_label:
                label_text = f"Target: {self._highlight_label}"
            else:
                label_text = "Target"

            label_font = QtGui.QFont("Sans Serif", 9)
            label_font.setBold(True)
            painter.setFont(label_font)

            label_metrics = QtGui.QFontMetrics(label_font)
            label_padding_horizontal = 10
            label_padding_vertical = 6
            label_width = label_metrics.horizontalAdvance(label_text) + (label_padding_horizontal * 2)
            label_height = label_metrics.height() + (label_padding_vertical * 2)
            label_left = int(local_x + 16)
            label_top = int(local_y - 36)

            painter.setPen(QtGui.QPen(QtGui.QColor(80, 130, 255, 210), 1))
            painter.setBrush(QtGui.QColor(16, 24, 38, 230))
            painter.drawRoundedRect(label_left, label_top, label_width, label_height, 8, 8)

            painter.setPen(QtGui.QColor(220, 236, 255))
            painter.drawText(
                label_left + label_padding_horizontal,
                label_top + label_padding_vertical + label_metrics.ascent(),
                label_text,
            )

    class EvdevGlobalMonitor(threading.Thread):
        def __init__(self, on_press: Callable[[Any], None], on_release: Callable[[Any], None]) -> None:
            super().__init__(daemon=True)
            self.on_press = on_press
            self.on_release = on_release
            self.running = True
            
            evdev_module = dependencies.get("evdev")
            if not evdev_module:
                raise ImportError("evdev module not loaded (probably not installed)")
                
            self.evdev_module = evdev_module
            self.devices = []
            
            # Simple permission check
            try:
                device_paths = [path for path in self.evdev_module.list_devices()]
                for path in device_paths:
                    device = self.evdev_module.InputDevice(path)
                    # Check if device has keys
                    if self.evdev_module.ecodes.EV_KEY in device.capabilities():
                        self.devices.append(device)
            except Exception as e:
                raise PermissionError(f"Evdev permission denied: {e}")
                
            if not self.devices:
                raise ValueError("No input devices found via evdev")

        def run(self) -> None:
            import select
            
            # Key mappings (we only care about hotkeys)
            ecodes = self.evdev_module.ecodes
            
            # Map evdev standard keycodes to pynput-like attributes so ClickyDesktopController doesn't break
            key_map = {
                ecodes.KEY_LEFTCTRL: pynput_module.keyboard.Key.ctrl,
                ecodes.KEY_RIGHTCTRL: pynput_module.keyboard.Key.ctrl_r,
                ecodes.KEY_LEFTALT: pynput_module.keyboard.Key.alt,
                ecodes.KEY_RIGHTALT: pynput_module.keyboard.Key.alt_gr,
                ecodes.KEY_LEFTSHIFT: pynput_module.keyboard.Key.shift,
                ecodes.KEY_RIGHTSHIFT: pynput_module.keyboard.Key.shift_r,
                ecodes.KEY_F8: pynput_module.keyboard.Key.f8,
            }

            while self.running:
                try:
                    r, _, _ = select.select(self.devices, [], [], 0.5)
                    for device in r:
                        for event in device.read():
                            if event.type == ecodes.EV_KEY:
                                mapped_key = key_map.get(event.code)
                                if mapped_key:
                                    if event.value == 1: # Key down
                                        self.on_press(mapped_key)
                                    elif event.value == 0: # Key up
                                        self.on_release(mapped_key)
                except OSError as device_error:
                    # Device disconnected (USB keyboard unplugged, Bluetooth lost).
                    # Remove the dead device and log it. Without this, select()
                    # would throw on every iteration in a tight CPU-burning loop.
                    print(
                        f"[warning] Evdev device error: {device_error}. "
                        f"Removing dead devices and retrying.",
                        file=sys.stderr,
                    )
                    surviving_devices = []
                    for device in self.devices:
                        try:
                            device.fd  # Accessing fd on a closed device raises OSError
                            surviving_devices.append(device)
                        except Exception:
                            pass
                    self.devices = surviving_devices
                    if not self.devices:
                        print(
                            "[warning] All evdev devices lost. Hotkeys disabled until restart.",
                            file=sys.stderr,
                        )
                        break
                    time.sleep(1.0)  # Backoff before retrying with remaining devices
                except Exception as unexpected_error:
                    print(
                        f"[warning] Evdev unexpected error: {unexpected_error}",
                        file=sys.stderr,
                    )
                    time.sleep(1.0)  # Backoff to prevent CPU spin

    class ClickyDesktopController(QtCore.QObject):
        def __init__(self) -> None:
            super().__init__()
            self.overlay_widget = CursorOverlayWidget()
            self.pointing_highlight_widget = PointingHighlightWidget()

            self.worker_client = WorkerClient(dependencies, config.worker_url)
            self.selected_model = config.model
            self.audio_recorder = PushToTalkAudioRecorder(dependencies)
            self.mouse_controller = pynput_module.mouse.Controller()
            self.mouse_button_left = pynput_module.mouse.Button.left
            self.keyboard_controller = pynput_module.keyboard.Controller()
            self.keyboard_key = pynput_module.keyboard.Key
            self.is_teacher_cursor_guidance_enabled = (
                os.getenv("CLICKY_ENABLE_TEACHER_CURSOR_GUIDANCE", "1").strip().lower()
                not in {"0", "false", "no"}
            )
            self.is_force_pointing_fallback_enabled = (
                os.getenv("CLICKY_FORCE_POINTING_FALLBACK", "1").strip().lower()
                not in {"0", "false", "no"}
            )
            self.is_teacher_auto_click_enabled = (
                os.getenv("CLICKY_ENABLE_TEACHER_AUTO_CLICK", "1").strip().lower()
                not in {"0", "false", "no"}
            )
            self.is_clicky_cursor_enabled = bool(config.show_cursor_enabled)
            self.is_agent_mode_enabled = (
                os.getenv("CLICKY_AGENT_MODE", "1").strip().lower()
                not in {"0", "false", "no"}
            )
            self.transient_hide_timer: Optional[Any] = None
            self.is_overlay_visible = True
            self.show_clicky_cursor_action: Optional[Any] = None
            self.model_action_by_model_id: Dict[str, Any] = {}

            self.disallowed_pointing_label_keywords = (
                "minimize",
                "maximize",
                "close",
                "traffic light",
                "title bar",
                "window control",
                "tab bar",
                "browser tab",
            )

            # Keeps a warm token ready so there is no HTTP round-trip at key-press time.
            self.token_prefetcher = AssemblyAITokenPrefetcher(self.worker_client)

            # The active streaming session, opened at key-press and finalized at key-release.
            self.current_streaming_session: Optional[AssemblyAIStreamingSession] = None

            # The active TTS player. Interrupted if the user presses PTT mid-response
            # so the assistant stops talking immediately and starts listening.
            self.current_tts_player: Optional[SentenceLevelTTSPlayer] = None

            self.conversation_history = load_conversation_history(MAX_HISTORY_EXCHANGES)
            # Lock protecting conversation_history from concurrent mutation.
            # Multiple background threads (voice pipeline, agent mode, Nova Sonic
            # callback) append to and trim this list simultaneously.
            self.conversation_history_lock = threading.Lock()
            self.is_recording = False
            self.recording_started_at_monotonic: Optional[float] = None

            # Conversation state machine for wake word mode.
            # States: "idle", "listening", "processing", "responding", "follow_up"
            #
            # IDLE: wake word listener is active, waiting for "Hey Jarvis".
            # LISTENING: mic is open, user is speaking.
            # PROCESSING: user finished speaking, Claude/Nova Sonic is thinking.
            # RESPONDING: assistant is speaking (TTS playing).
            # FOLLOW_UP: assistant finished, waiting for user to speak again
            #            WITHOUT needing the wake word. Times out to IDLE.
            #
            # Transitions:
            #   IDLE → LISTENING (wake word detected OR PTT pressed)
            #   LISTENING → PROCESSING (VAD silence detected OR PTT released)
            #   PROCESSING → RESPONDING (first TTS audio plays)
            #   RESPONDING → LISTENING (user barges in with speech or wake word)
            #   RESPONDING → FOLLOW_UP (TTS finishes playing)
            #   FOLLOW_UP → LISTENING (user speaks within window, no wake word needed)
            #   FOLLOW_UP → IDLE (silence timeout, no speech detected)
            self.conversation_state = "idle"
            self._watchdog_last_state_change_monotonic = time.monotonic()
            self._watchdog_last_known_state = "idle"
            self.follow_up_timer: Optional[Any] = None
            self.follow_up_vad_thread: Optional[threading.Thread] = None
            self.ctrl_pressed = False
            self.alt_pressed = False
            self.shift_pressed = False
            self.f8_pressed = False
            self.pending_main_thread_callbacks: queue.Queue = queue.Queue()

            self.main_thread_callback_timer = QtCore.QTimer(self)
            self.main_thread_callback_timer.timeout.connect(self.flush_pending_main_thread_callbacks)
            self.main_thread_callback_timer.start(16)

            self.hotkey_listener = None
            try:
                self.hotkey_listener = EvdevGlobalMonitor(
                    on_press=self.on_key_press,
                    on_release=self.on_key_release
                )
                self.hotkey_listener.start()
                print("[info] Using evdev for Wayland-compatible global hotkeys", file=sys.stderr)
            except Exception as e:
                print(f"[warning] Evdev unavailable ({e}), falling back to pynput", file=sys.stderr)
                self.hotkey_listener = pynput_module.keyboard.Listener(
                    on_press=self.on_key_press,
                    on_release=self.on_key_release,
                )
                self.hotkey_listener.start()

            # Voice provider must be initialized before build_tray_icon() because
            # the tray menu reads self.active_voice_provider for checkbox state.
            self.active_voice_provider = config.voice_provider
            self.is_nova_sonic_available = is_nova_sonic_available(dependencies)
            self.nova_sonic_pipeline: Optional[NovaSonicVoicePipeline] = None

            if self.active_voice_provider == "nova-sonic" and not self.is_nova_sonic_available:
                print(
                    "[warning] Nova Sonic requested but SDK not installed. "
                    "Falling back to Worker provider. "
                    "Install with: pip install aws-sdk-bedrock-runtime smithy-aws-core",
                    file=sys.stderr,
                )
                self.active_voice_provider = "worker"

            self.tray_icon = self.build_tray_icon()
            self.tray_icon.show()
            self.update_tray_tooltip()

            if not self.is_clicky_cursor_enabled:
                self.overlay_widget.hide()
                self.is_overlay_visible = False

            QtCore.QTimer.singleShot(400, self.run_startup_diagnostics)

            # ── State machine watchdog ────────────────────────────────────────
            # If any state persists longer than 60 seconds, force-reset to IDLE.
            # This prevents zombie states where a hung network call or crashed
            # thread leaves the app permanently deaf. Inspired by Siri and Alexa
            # which both have per-state timeout guards.
            # Listening state gets a longer timeout because wake word mode records
            # for up to 30s, plus Nova Sonic processing can take additional time.
            self._watchdog_max_state_duration_seconds = 120.0
            self._watchdog_last_state_change_monotonic = time.monotonic()
            self._watchdog_last_known_state = "idle"

            self._watchdog_timer = QtCore.QTimer(self)
            self._watchdog_timer.timeout.connect(self._watchdog_check_state_timeout)
            self._watchdog_timer.start(5000)  # Check every 5 seconds

            # Wake word detection — start always-on "Hey Jarvis" listener.
            # The listener runs on a background thread and shares the mic with PTT
            # by pausing itself whenever a PTT or wake word session is active.
            self.wake_word_listener: Optional[WakeWordListener] = None
            self.voice_activity_detector: Optional[VoiceActivityDetector] = None

            self.is_wake_word_mode_enabled = (
                os.getenv("CLICKY_WAKE_WORD_ENABLED", "1").strip().lower()
                not in {"0", "false", "no"}
            )
            if self.is_wake_word_mode_enabled:
                sounddevice_module = dependencies.get("sounddevice")
                if sounddevice_module is not None:
                    self.wake_word_listener = WakeWordListener(
                        sounddevice_module=sounddevice_module,
                        on_wake_word_detected=self._on_wake_word_detected,
                    )
                    self.voice_activity_detector = VoiceActivityDetector()
                    listener_started = self.wake_word_listener.start()
                    if listener_started:
                        print(
                            "[wakeword] Wake word mode active \u2014 say 'Hey Jarvis' to activate.",
                            file=sys.stderr,
                        )
                    else:
                        self.wake_word_listener = None

        def _on_wake_word_detected(self) -> None:
            """
            Called on a background thread when the wake word is detected.

            Behavior depends on conversation state:
              - IDLE: Start a new recording session (normal activation).
              - FOLLOW_UP: Cancel the follow-up timer and start recording immediately
                (user said "Jarvis" to continue the conversation).
              - RESPONDING: Interrupt the assistant (barge-in) and start recording.
              - LISTENING/PROCESSING: Ignore (already active).
            """
            current_state = self.conversation_state

            if current_state in ("listening", "processing"):
                # Already active — ignore this wake word trigger.
                if self.wake_word_listener is not None:
                    self.wake_word_listener.resume()
                return

            if current_state == "follow_up":
                # User said "Jarvis" during follow-up — cancel timeout and listen.
                print("[wakeword] Wake word during follow-up — continuing conversation.", file=sys.stderr)
                if self.follow_up_timer is not None:
                    self.run_on_main_thread(lambda: self.follow_up_timer.stop() if self.follow_up_timer else None)
                self.conversation_state = "listening"
                self._watchdog_record_state_change("listening")

            if current_state == "responding":
                # Barge-in — interrupt the assistant.
                print("[wakeword] Wake word during response — barge-in.", file=sys.stderr)

            # Start recording (same flow for idle, follow-up, and barge-in).
            if self.is_recording:
                if self.wake_word_listener is not None:
                    self.wake_word_listener.resume()
                return

            self.conversation_state = "listening"
            self._watchdog_record_state_change("listening")

            # Kick off the start_recording() on the main thread (it touches Qt widgets).
            self.run_on_main_thread(self.start_recording)

            # Give start_recording() a moment to set is_recording = True and open the mic.
            deadline = time.monotonic() + 3.0
            while not self.is_recording and time.monotonic() < deadline:
                time.sleep(0.05)

            if not self.is_recording:
                print("[wakeword] Recording did not start in time, aborting.", file=sys.stderr)
                if self.wake_word_listener is not None:
                    self.wake_word_listener.resume()
                return

            # VAD loop — poll incoming audio until silence is detected.
            vad = self.voice_activity_detector
            if vad is not None:
                vad.reset()

            max_recording_duration_seconds = 30.0
            recording_start_time = time.monotonic()
            # Track how many chunks we've already fed to the VAD so we only
            # process new audio, not the same chunk repeatedly.
            vad_chunks_processed_count = 0

            while self.is_recording:
                elapsed = time.monotonic() - recording_start_time
                if elapsed >= max_recording_duration_seconds:
                    print("[wakeword] Max recording duration reached, auto-stopping.", file=sys.stderr)
                    break

                if vad is not None and vad.detected_end_of_speech():
                    print("[wakeword] VAD detected end of speech, auto-stopping.", file=sys.stderr)
                    break

                # Feed ALL new audio chunks to the VAD, not just the latest one.
                # The old code only peeked at audio_chunks[-1] which meant the VAD
                # missed chunks between polls, causing it to never arm on quiet speech
                # and letting recordings run for 10-30 seconds unnecessarily.
                if vad is not None and self.audio_recorder.stream is not None:
                    with self.audio_recorder.lock:
                        new_chunks = self.audio_recorder.audio_chunks[vad_chunks_processed_count:]
                        vad_chunks_processed_count = len(self.audio_recorder.audio_chunks)
                    for chunk in new_chunks:
                        vad.process_chunk(chunk)

                time.sleep(0.03)

            # Trigger stop exactly like a PTT key release would.
            if self.is_recording:
                self.run_on_main_thread(self.stop_recording)

            # Resume the wake word listener after the pipeline finishes.
            # We wait briefly so the mic is fully released before the listener
            # tries to re-open its own stream on the same device.
            def resume_wake_word_listener_after_delay() -> None:
                time.sleep(2.0)
                if self.wake_word_listener is not None:
                    self.wake_word_listener.resume()
                    print("[wakeword] Listener resumed \u2014 ready for next wake word.", file=sys.stderr)

            threading.Thread(
                target=resume_wake_word_listener_after_delay,
                daemon=True,
                name="wakeword-resume",
            ).start()

        def guide_system_cursor_to_target(self, target_x: int, target_y: int) -> None:
            if not self.is_teacher_cursor_guidance_enabled:
                return

            def animate_cursor() -> None:
                try:
                    start_x, start_y = self.mouse_controller.position
                except Exception:
                    return

                total_steps = 28
                total_duration_seconds = 0.45
                sleep_per_step = total_duration_seconds / total_steps

                for step_index in range(1, total_steps + 1):
                    interpolation = step_index / total_steps
                    eased_progress = interpolation * interpolation * (3.0 - 2.0 * interpolation)
                    interpolated_x = int(start_x + (target_x - start_x) * eased_progress)
                    interpolated_y = int(start_y + (target_y - start_y) * eased_progress)
                    try:
                        self.mouse_controller.position = (interpolated_x, interpolated_y)
                    except Exception as mouse_error:
                        print(f"[warning] Cursor guidance failed: {mouse_error}", file=sys.stderr)
                        return
                    time.sleep(sleep_per_step)

            threading.Thread(
                target=animate_cursor,
                daemon=True,
                name="teacher-cursor-guide",
            ).start()

        def maybe_perform_teacher_click(
            self,
            transcript_text: str,
            target_label: Optional[str],
            is_click_safe_target: bool,
        ) -> None:
            if not self.is_teacher_auto_click_enabled:
                return

            if not is_click_safe_target:
                print(
                    "[pointing] Auto-click skipped: target not safe/actionable.",
                    file=sys.stderr,
                )
                return

            normalized_transcript_text = transcript_text.strip().lower()
            normalized_target_label = (target_label or "").strip().lower()

            # Never auto-click generic fallback hints; those are guidance-only targets.
            if normalized_target_label in {"here", "target", "center"}:
                print(
                    "[pointing] Auto-click skipped: generic fallback label.",
                    file=sys.stderr,
                )
                return

            action_keywords = (
                "click",
                "press",
                "select",
                "open",
                "tap",
                "double click",
                "double-click",
                "double tap",
                "click karo",
                "open karo",
                "select karo",
                "press karo",
                "khol",
                "kholo",
                "dabao",
                "dbao",
            )
            transcript_requests_click = any(
                keyword in normalized_transcript_text
                for keyword in action_keywords
            )

            # Computer Use may already decide a click action even when transcript wording
            # is not in English. Honor that as explicit click intent.
            model_requests_click = any(
                keyword in normalized_target_label
                for keyword in (
                    "left_click",
                    "left click",
                    "double_click",
                    "double click",
                    "double-click",
                )
            )

            should_click = transcript_requests_click or model_requests_click
            if not should_click:
                print(
                    "[pointing] Auto-click skipped: no explicit click intent.",
                    file=sys.stderr,
                )
                return

            should_double_click = (
                "double click" in normalized_transcript_text
                or "double-click" in normalized_transcript_text
                or "double tap" in normalized_transcript_text
                or "double_click" in normalized_target_label
                or "double click" in normalized_target_label
                or "double-click" in normalized_target_label
            )

            def click_after_short_delay() -> None:
                time.sleep(0.55)
                try:
                    click_count = 2 if should_double_click else 1
                    self.mouse_controller.click(self.mouse_button_left, click_count)
                    print(
                        f"[pointing] Auto-click executed x{click_count} on target label={target_label}",
                        file=sys.stderr,
                    )
                except Exception as click_error:
                    print(f"[warning] Auto-click failed: {click_error}", file=sys.stderr)

            threading.Thread(
                target=click_after_short_delay,
                daemon=True,
                name="teacher-auto-click",
            ).start()

        def extract_requested_folder_name(self, transcript_text: str) -> Optional[str]:
            candidate_patterns = (
                r"(?:named|name|called|ka\s+naam|naam)\s+['\"]?([A-Za-z0-9][A-Za-z0-9 _.-]{0,63}?)['\"]?(?:\s+(?:on|in|inside|under|mein|me|par)\b|$)",
                r"(?:create|make|new|banao|bana|banado)\s+(?:a\s+)?folder\s+['\"]?([A-Za-z0-9][A-Za-z0-9 _.-]{0,63})['\"]?",
            )

            for candidate_pattern in candidate_patterns:
                matched_value = re.search(candidate_pattern, transcript_text, flags=re.IGNORECASE)
                if matched_value is None:
                    continue

                extracted_name = matched_value.group(1).strip().strip("._-")
                if extracted_name:
                    return extracted_name

            return None

        def maybe_perform_folder_creation_shortcut(
            self,
            transcript_text: str,
            target_label: Optional[str],
            is_click_safe_target: bool,
        ) -> bool:
            normalized_transcript_text = transcript_text.strip().lower()
            folder_intent_keywords = (
                "create folder",
                "make folder",
                "new folder",
                "folder banao",
                "folder bana",
                "folder banado",
                "folder create",
                "naya folder",
            )

            has_folder_create_intent = any(
                keyword in normalized_transcript_text
                for keyword in folder_intent_keywords
            )
            if not has_folder_create_intent:
                return False

            if not is_click_safe_target:
                print(
                    "[action] Folder creation skipped: target is not safe/actionable.",
                    file=sys.stderr,
                )
                return False

            requested_folder_name = self.extract_requested_folder_name(transcript_text)

            def create_folder_after_short_delay() -> None:
                time.sleep(0.60)
                try:
                    # Focus the intended location before issuing the new-folder shortcut.
                    self.mouse_controller.click(self.mouse_button_left, 1)
                    time.sleep(0.12)

                    self.keyboard_controller.press(self.keyboard_key.ctrl)
                    self.keyboard_controller.press(self.keyboard_key.shift)
                    self.keyboard_controller.press("n")
                    self.keyboard_controller.release("n")
                    self.keyboard_controller.release(self.keyboard_key.shift)
                    self.keyboard_controller.release(self.keyboard_key.ctrl)

                    if requested_folder_name:
                        time.sleep(0.15)
                        self.keyboard_controller.type(requested_folder_name)
                        time.sleep(0.05)

                    self.keyboard_controller.press(self.keyboard_key.enter)
                    self.keyboard_controller.release(self.keyboard_key.enter)

                    print(
                        (
                            "[action] Folder creation shortcut executed label={} folder_name={}"
                        ).format(target_label, requested_folder_name),
                        file=sys.stderr,
                    )
                except Exception as folder_action_error:
                    print(f"[warning] Folder creation shortcut failed: {folder_action_error}", file=sys.stderr)

            threading.Thread(
                target=create_folder_after_short_delay,
                daemon=True,
                name="teacher-folder-create",
            ).start()
            return True

        def is_explicit_window_control_request(self, transcript_text: str) -> bool:
            normalized_transcript_text = transcript_text.strip().lower()
            explicit_window_keywords = (
                "minimize",
                "maximize",
                "close window",
                "window controls",
                "title bar",
                "open",
                "click",
                "launch",
            )
            return any(keyword in normalized_transcript_text for keyword in explicit_window_keywords)

        def is_pointing_target_safe_and_actionable(
            self,
            pointing_metadata: PointingMetadata,
            captured_monitors: Sequence[MonitorCapture],
            transcript_text: str,
            cursor_global_position: Tuple[int, int],
        ) -> Tuple[bool, str]:
            if pointing_metadata.x is None or pointing_metadata.y is None:
                return False, "missing coordinates"

            normalized_label_text = (pointing_metadata.label or "").strip().lower()
            explicitly_requested_window_controls = self.is_explicit_window_control_request(transcript_text)
            is_computer_use_action_label = normalized_label_text in {
                "left_click",
                "left click",
                "double_click",
                "double click",
                "double-click",
                "right_click",
                "right click",
                "middle_click",
                "middle click",
                "click",
                "tap",
            }

            if (
                not explicitly_requested_window_controls
                and not is_computer_use_action_label
                and normalized_label_text
                and any(
                    keyword in normalized_label_text
                    for keyword in self.disallowed_pointing_label_keywords
                )
            ):
                return False, f"disallowed label '{normalized_label_text}'"

            mapped_point = map_point_to_global_coordinates(
                pointing_metadata,
                captured_monitors,
                cursor_global_position=cursor_global_position,
            )
            if mapped_point is None:
                return False, "failed to map coordinates"

            target_monitor: Optional[MonitorCapture] = None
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
                    captured_monitors[0] if captured_monitors else None,
                )

            if target_monitor is None:
                return False, "no monitor context"

            normalized_x = pointing_metadata.x / max(target_monitor.screenshot_width, 1)
            normalized_y = pointing_metadata.y / max(target_monitor.screenshot_height, 1)

            if not explicitly_requested_window_controls and not is_computer_use_action_label:
                if normalized_y < 0.03:
                    return False, f"target in top chrome region (y={normalized_y:.2f})"
                if normalized_x < 0.03 or normalized_x > 0.97:
                    return False, f"target on side edge (x={normalized_x:.2f})"

            return True, "ok"

        def build_pointing_fallback_metadata(
            self,
            captured_monitors: Sequence[MonitorCapture],
        ) -> Optional[PointingMetadata]:
            if not captured_monitors:
                return None

            current_cursor_position = QtGui.QCursor.pos()
            cursor_x_position = int(current_cursor_position.x())
            cursor_y_position = int(current_cursor_position.y())

            cursor_monitor = next(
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
                captured_monitors[0],
            )

            # Point to the center area as a deterministic teacher-mode fallback.
            center_x = int(cursor_monitor.screenshot_width * 0.5)
            center_y = int(cursor_monitor.screenshot_height * 0.5)

            return PointingMetadata(
                x=center_x,
                y=center_y,
                label="here",
                screen_number=cursor_monitor.screen_index,
                indicates_no_target=False,
            )

        def resolve_pointing_metadata_with_locator_pass(
            self,
            transcript_text: str,
            assistant_response_text: str,
            captured_monitors: Sequence[MonitorCapture],
            primary_focus_screen_index: Optional[int],
        ) -> Optional[PointingMetadata]:
            if not captured_monitors:
                return None

            primary_focus_monitor = None
            if primary_focus_screen_index is not None:
                primary_focus_monitor = next(
                    (
                        monitor
                        for monitor in captured_monitors
                        if monitor.screen_index == primary_focus_screen_index
                    ),
                    None,
                )
            if primary_focus_monitor is None:
                primary_focus_monitor = captured_monitors[0]

            # Use Bedrock Computer Use first when the selected model is Bedrock.
            # If Bedrock cannot return coordinates, fall back to Anthropic Sonnet.
            computer_use_models_to_try: List[str] = [self.selected_model]
            if (
                self.selected_model.startswith("bedrock:")
                and self.worker_client.is_anthropic_computer_use_available
            ):
                computer_use_models_to_try.append(SONNET_MODEL_ID)

            attempted_models: set[str] = set()
            for computer_use_model in computer_use_models_to_try:
                if computer_use_model in attempted_models:
                    continue
                attempted_models.add(computer_use_model)

                computer_use_detection = self.worker_client.detect_element_location_with_computer_use(
                    model=computer_use_model,
                    user_question=transcript_text,
                    screenshot_png_bytes=primary_focus_monitor.png_bytes,
                    screenshot_width=primary_focus_monitor.screenshot_width,
                    screenshot_height=primary_focus_monitor.screenshot_height,
                )
                if computer_use_detection is not None:
                    detected_x_coordinate, detected_y_coordinate, detected_label = computer_use_detection
                    print(
                        (
                            "[pointing] Computer Use resolved x={} y={} label={} screen={} model={}"
                        ).format(
                            detected_x_coordinate,
                            detected_y_coordinate,
                            detected_label,
                            primary_focus_monitor.screen_index,
                            computer_use_model,
                        ),
                        file=sys.stderr,
                    )
                    return PointingMetadata(
                        x=detected_x_coordinate,
                        y=detected_y_coordinate,
                        label=detected_label,
                        screen_number=primary_focus_monitor.screen_index,
                        indicates_no_target=False,
                    )

                print(
                    f"[pointing] Computer Use returned no target for model={computer_use_model}.",
                    file=sys.stderr,
                )

            locator_system_prompt = (
                "You are a UI coordinate locator. Return only one tag in this format: "
                "[POINT:x,y:label:screenN]. "
                "Use screenshot pixel coordinates, top-left origin. "
                "Pick the most relevant actionable UI element for the user request. "
                "Never choose title bar controls (minimize, maximize, close), browser tabs, "
                "or window chrome. Prefer the center area of the app content. "
                "Avoid top 15% and side 10% edges unless user explicitly asks for those controls. "
                "If unsure, return [POINT:none]."
            )

            locator_messages = build_chat_messages(
                conversation_history=[],
                user_prompt=(
                    "User asked: "
                    + transcript_text
                    + "\nAssistant response: "
                    + assistant_response_text
                    + "\nReturn only the POINT tag."
                ),
                captured_monitors=captured_monitors,
                primary_focus_screen_index=primary_focus_screen_index,
            )

            try:
                locator_response_text = self.worker_client.stream_chat(
                    model=self.selected_model,
                    system_prompt=locator_system_prompt,
                    messages=locator_messages,
                    on_stream_text=lambda _text: None,
                )
            except Exception as locator_error:
                print(f"[pointing] Locator pass failed: {locator_error}", file=sys.stderr)
                return None

            _, locator_pointing_metadata = parse_pointing_metadata(locator_response_text)
            if (
                locator_pointing_metadata is not None
                and not locator_pointing_metadata.indicates_no_target
            ):
                print(
                    (
                        "[pointing] Locator pass resolved x={} y={} label={} screen={}"
                    ).format(
                        locator_pointing_metadata.x,
                        locator_pointing_metadata.y,
                        locator_pointing_metadata.label,
                        locator_pointing_metadata.screen_number,
                    ),
                    file=sys.stderr,
                )
                return locator_pointing_metadata

            print("[pointing] Locator pass returned no actionable point.", file=sys.stderr)
            return None

        def run_on_main_thread(self, callback: Callable[[], None]) -> None:
            self.pending_main_thread_callbacks.put(callback)

        def flush_pending_main_thread_callbacks(self) -> None:
            while not self.pending_main_thread_callbacks.empty():
                try:
                    callback = self.pending_main_thread_callbacks.get_nowait()
                except queue.Empty:
                    return

                try:
                    callback()
                except Exception as error:
                    print(f"[warning] Main-thread callback failed: {error}", file=sys.stderr)

        def cancel_transient_hide_timer(self) -> None:
            if self.transient_hide_timer is None:
                return

            self.transient_hide_timer.stop()
            self.transient_hide_timer.deleteLater()
            self.transient_hide_timer = None

        def ensure_overlay_visible_for_interaction(self) -> None:
            if self.is_overlay_visible:
                return

            self.overlay_widget.show()
            self.is_overlay_visible = True

        def schedule_transient_hide_if_needed(self) -> None:
            if self.is_clicky_cursor_enabled:
                return

            if self.is_recording:
                return

            if self.current_tts_player is not None and self.current_tts_player.is_playing:
                return

            if self.overlay_widget.is_navigation_in_progress():
                return

            self.cancel_transient_hide_timer()
            self.transient_hide_timer = QtCore.QTimer(self)
            self.transient_hide_timer.setSingleShot(True)

            def attempt_hide_overlay() -> None:
                if self.is_clicky_cursor_enabled:
                    return

                if self.is_recording:
                    return

                if self.current_tts_player is not None and self.current_tts_player.is_playing:
                    self.schedule_transient_hide_if_needed()
                    return

                if self.overlay_widget.is_navigation_in_progress():
                    self.schedule_transient_hide_if_needed()
                    return

                self.overlay_widget.hide()
                self.pointing_highlight_widget.hide()
                self.is_overlay_visible = False

            self.transient_hide_timer.timeout.connect(attempt_hide_overlay)
            self.transient_hide_timer.start(1000)

        def is_push_to_talk_active(self) -> bool:
            return (self.ctrl_pressed and (self.alt_pressed or self.shift_pressed)) or self.f8_pressed

        def on_key_press(self, key: Any) -> None:
            try:
                keyboard_key = pynput_module.keyboard.Key

                if key in (keyboard_key.ctrl, keyboard_key.ctrl_l, keyboard_key.ctrl_r):
                    self.ctrl_pressed = True
                if key in (keyboard_key.alt, keyboard_key.alt_l, keyboard_key.alt_r, keyboard_key.alt_gr):
                    self.alt_pressed = True
                if key in (keyboard_key.shift, keyboard_key.shift_l, keyboard_key.shift_r):
                    self.shift_pressed = True
                if key == keyboard_key.f8:
                    self.f8_pressed = True

                if self.is_push_to_talk_active() and not self.is_recording:
                    self.run_on_main_thread(self.start_recording)
                    print("[hotkey] push-to-talk start requested", file=sys.stderr)
            except Exception as error:
                print(f"[warning] on_key_press failed: {error}", file=sys.stderr)

        def on_key_release(self, key: Any) -> None:
            try:
                keyboard_key = pynput_module.keyboard.Key

                if key in (keyboard_key.ctrl, keyboard_key.ctrl_l, keyboard_key.ctrl_r):
                    self.ctrl_pressed = False
                if key in (keyboard_key.alt, keyboard_key.alt_l, keyboard_key.alt_r, keyboard_key.alt_gr):
                    self.alt_pressed = False
                if key in (keyboard_key.shift, keyboard_key.shift_l, keyboard_key.shift_r):
                    self.shift_pressed = False
                if key == keyboard_key.f8:
                    self.f8_pressed = False

                if self.is_recording and not self.is_push_to_talk_active():
                    self.run_on_main_thread(self.stop_recording)
                    print("[hotkey] push-to-talk stop requested", file=sys.stderr)
            except Exception as error:
                print(f"[warning] on_key_release failed: {error}", file=sys.stderr)

        def start_recording(self) -> None:
            if self.is_recording:
                return

            self.cancel_transient_hide_timer()
            if not self.is_clicky_cursor_enabled:
                self.ensure_overlay_visible_for_interaction()

            # If the assistant is currently speaking, interrupt it immediately so
            # the user does not have to wait for the current response to finish.
            if self.current_tts_player is not None:
                was_playing = self.current_tts_player.is_playing
                self.current_tts_player.interrupt()
                self.current_tts_player = None

                # Mark the last conversation entry as interrupted so Claude knows
                # the user cut off the previous response mid-sentence.
                if was_playing and self.conversation_history:
                    last_user_text, last_assistant_text = self.conversation_history[-1]
                    self.conversation_history[-1] = (
                        last_user_text,
                        last_assistant_text + " [user interrupted]",
                    )

            # Interrupt any active Nova Sonic pipeline too.
            # Nova Sonic handles barge-in natively — the mic stays open and Nova
            # Sonic detects the user speaking, so it stops generating on its own.
            if self.nova_sonic_pipeline is not None:
                self.nova_sonic_pipeline.interrupt()

            self.is_recording = True
            self.recording_started_at_monotonic = time.monotonic()
            print("[state] Listening", file=sys.stderr)
            self.overlay_widget.set_status("Listening")
            self.overlay_widget.set_response_preview("Speak now...")

            # Pause the wake word listener while the mic is in use for PTT so that
            # the two sounddevice streams don't conflict on ALSA/PulseAudio.
            if self.wake_word_listener is not None:
                self.wake_word_listener.pause()

            # ── Nova Sonic path: single bidirectional stream handles everything ────
            if self.active_voice_provider == "nova-sonic":
                self._start_recording_nova_sonic()
                return

            # ── Hybrid path: Nova Sonic STT + Claude vision + Worker TTS ──────────
            if self.active_voice_provider == "hybrid":
                self._start_recording_hybrid()
                return

            # ── Worker path: AssemblyAI STT + Polly TTS via Cloudflare Worker ─────
            if self.wake_word_listener is not None:
                self.wake_word_listener.pause()

            # Open the AssemblyAI WebSocket now (before audio starts) using the
            # pre-fetched token. Audio will be streamed to it live as the user speaks,
            # so transcription is largely done by the time they release the key.
            new_streaming_session: Optional[AssemblyAIStreamingSession] = None
            try:
                warm_token = self.token_prefetcher.get_token()
                new_streaming_session = AssemblyAIStreamingSession(websocket_module)
                new_streaming_session.open(warm_token)
                self.current_streaming_session = new_streaming_session
            except Exception as session_open_error:
                print(
                    f"[warning] Failed to open streaming session, will batch-transcribe: {session_open_error}",
                    file=sys.stderr,
                )
                self.current_streaming_session = None

            active_session = self.current_streaming_session

            def cleanup_streaming_session_after_mic_failure(
                failed_streaming_session: AssemblyAIStreamingSession,
            ) -> None:
                try:
                    failed_streaming_session.finalize()
                except Exception:
                    pass

            def stream_audio_chunk_to_assemblyai(pcm_bytes: bytes) -> None:
                if active_session is not None:
                    active_session.send_audio_chunk(pcm_bytes)

                audio_rms_value, _ = compute_pcm16_audio_stats(pcm_bytes)
                normalized_audio_power = min(max(audio_rms_value / 3500.0, 0.0), 1.0)
                self.run_on_main_thread(
                    lambda power=normalized_audio_power: self.overlay_widget.set_audio_power_level(power)
                )

            try:
                self.audio_recorder.start(
                    on_audio_chunk_received=(
                        stream_audio_chunk_to_assemblyai if active_session is not None else None
                    )
                )
            except Exception as mic_error:
                self.is_recording = False
                self.recording_started_at_monotonic = None
                self.current_streaming_session = None
                if active_session is not None:
                    threading.Thread(
                        target=cleanup_streaming_session_after_mic_failure,
                        args=(active_session,),
                        daemon=True,
                        name="aai-session-cleanup",
                    ).start()
                self.overlay_widget.set_status("Error")
                self.overlay_widget.set_response_preview(f"Mic start failed: {mic_error}")

        def stop_recording(self) -> None:
            if not self.is_recording:
                return

            self.is_recording = False
            print("[state] Processing", file=sys.stderr)
            self.overlay_widget.set_status("Processing")
            self.overlay_widget.set_response_preview("Transcribing...")
            self.overlay_widget.set_audio_power_level(0.0)

            # ── Nova Sonic path: stop mic, let Nova Sonic finish responding ────────
            if self.active_voice_provider == "nova-sonic" and self.nova_sonic_pipeline is not None:
                self._stop_recording_nova_sonic()
                return

            # ── Hybrid path: stop Nova Sonic mic, wait for transcript, then Claude ─
            if self.active_voice_provider == "hybrid" and self.nova_sonic_pipeline is not None:
                self._stop_recording_hybrid()
                return

            # ── Worker path: finalize AssemblyAI + Claude + Polly pipeline ─────────
            # Stop the microphone. The locally buffered PCM is only used as fallback
            # if the streaming session failed to open.
            locally_buffered_pcm_bytes = self.audio_recorder.stop()

            recording_duration_seconds: Optional[float] = None
            if self.recording_started_at_monotonic is not None:
                recording_duration_seconds = max(
                    0.0,
                    time.monotonic() - self.recording_started_at_monotonic,
                )
            self.recording_started_at_monotonic = None

            if recording_duration_seconds is not None:
                print(
                    (
                        "[audio] Captured {} bytes over {:.2f}s"
                    ).format(len(locally_buffered_pcm_bytes), recording_duration_seconds),
                    file=sys.stderr,
                )
            else:
                print(
                    "[audio] Captured {} bytes".format(len(locally_buffered_pcm_bytes)),
                    file=sys.stderr,
                )

            # Hand off the active session reference before clearing it, so the
            # background thread owns it exclusively from this point forward.
            active_streaming_session = self.current_streaming_session
            self.current_streaming_session = None

            processing_thread = threading.Thread(
                target=self.process_voice_interaction,
                args=(locally_buffered_pcm_bytes, active_streaming_session),
                daemon=True,
            )
            processing_thread.start()

        def process_voice_interaction(
            self,
            locally_buffered_pcm_bytes: bytes,
            active_streaming_session: Optional[AssemblyAIStreamingSession],
        ) -> None:
            """
            Core pipeline for a single push-to-talk interaction. Runs on a background thread.

            Step 1: Finalize transcript + capture screenshot IN PARALLEL.
                    Both submitted to a thread pool at the same time, so screenshot
                    capture (~100ms) overlaps with the last bit of transcript collection (~300ms).

            Step 2: Send transcript + screenshot to Claude and stream the response.
                    A SentenceLevelTTSPlayer is attached to the stream so TTS audio
                    starts playing on the first complete sentence (~0.5s into the response)
                    rather than after the full response arrives.
            """

            # ── Step 1: Parallel transcript finalization + screenshot capture ──────────

            with concurrent.futures.ThreadPoolExecutor(max_workers=2) as parallel_executor:
                if active_streaming_session is not None:
                    # Fast path: WS has been streaming audio live this whole time.
                    # finalize() sends ForceEndpoint and waits ~300ms for the final turn.
                    transcript_future = parallel_executor.submit(
                        self._finalize_streaming_session_with_batch_fallback,
                        active_streaming_session,
                        locally_buffered_pcm_bytes,
                    )
                else:
                    # Fallback: upload all buffered audio at once (e.g. WS failed to open).
                    transcript_future = parallel_executor.submit(
                        self._batch_transcribe_audio, locally_buffered_pcm_bytes
                    )

                # Screenshot fires at the same time — no waiting for transcription.
                screenshot_future = parallel_executor.submit(
                    capture_all_monitors, dependencies
                )

                # ThreadPoolExecutor.__exit__ waits for both futures to complete.

            # Extract results now that both futures are done.
            try:
                transcript_text = transcript_future.result()
            except Exception as transcription_error:
                error_message = f"Transcription failed: {transcription_error}"
                self.run_on_main_thread(lambda msg=error_message: self.show_error(msg))
                return

            try:
                captured_monitors = screenshot_future.result()
            except Exception as screenshot_error:
                print(f"[warning] Screenshot failed: {screenshot_error}", file=sys.stderr)
                captured_monitors = []

            if not transcript_text:
                self.run_on_main_thread(lambda: self.set_idle("No speech detected"))
                return

            self.run_on_main_thread(
                lambda: self.overlay_widget.set_response_preview(f"You: {transcript_text}")
            )

            # ── Route to agent mode if the request needs PC control ───────────────
            if self.is_agent_mode_enabled and self.is_agent_mode_request(transcript_text):
                print(
                    f"[agent] Routing to agent mode for: {transcript_text}",
                    file=sys.stderr,
                )
                self.process_agent_interaction(transcript_text)
                return

            # ── Step 2: Claude streaming + sentence-level TTS ────────────────────────

            current_cursor_position = QtGui.QCursor.pos()
            current_cursor_global = (
                int(current_cursor_position.x()),
                int(current_cursor_position.y()),
            )
            primary_focus_screen_index = detect_primary_focus_screen_index(
                captured_monitors,
                current_cursor_global,
            )

            prompt_monitors = order_captured_monitors_for_prompt(
                captured_monitors=captured_monitors,
                primary_focus_screen_index=primary_focus_screen_index,
            )

            chat_messages = build_chat_messages(
                conversation_history=self.conversation_history,
                user_prompt=transcript_text,
                captured_monitors=prompt_monitors,
                primary_focus_screen_index=primary_focus_screen_index,
            )

            # SentenceLevelTTSPlayer fires a TTS request on each complete sentence
            # while Claude is still generating the rest of the response.
            tts_player = SentenceLevelTTSPlayer(self.worker_client, config.no_tts)
            self.run_on_main_thread(lambda p=tts_player: setattr(self, "current_tts_player", p))

            # Track how many characters we have already fed to the TTS player so we
            # extract only the new delta on each streaming callback, not the full text.
            previously_fed_to_tts_char_count = [0]

            def handle_accumulated_stream_text(accumulated_response_text: str) -> None:
                # Update the overlay display with the full accumulated response.
                self.run_on_main_thread(
                    lambda t=accumulated_response_text: self.overlay_widget.set_response_preview(t)
                )
                # Feed only the newly arrived characters to the TTS player.
                new_text_delta = accumulated_response_text[previously_fed_to_tts_char_count[0]:]
                previously_fed_to_tts_char_count[0] = len(accumulated_response_text)
                tts_player.feed_text_delta(new_text_delta)

            try:
                full_response_text = self.worker_client.stream_chat(
                    model=self.selected_model,
                    system_prompt=config.system_prompt,
                    messages=chat_messages,
                    on_stream_text=handle_accumulated_stream_text,
                )
            except Exception as chat_error:
                chat_error_message = f"Chat failed: {chat_error}"
                self.run_on_main_thread(
                    lambda msg=chat_error_message: self.show_error(msg)
                )
                tts_player.interrupt()
                return

            spoken_response_text, pointing_metadata = parse_pointing_metadata(full_response_text)
            final_spoken_response_text = spoken_response_text.strip() or "(empty response)"

            if pointing_metadata is None:
                print(
                    "[pointing] No POINT tag parsed from response.",
                    file=sys.stderr,
                )
            elif pointing_metadata.indicates_no_target:
                print(
                    "[pointing] Model returned POINT:none.",
                    file=sys.stderr,
                )
            else:
                print(
                    (
                        "[pointing] Parsed POINT tag x={} y={} label={} screen={}"
                    ).format(
                        pointing_metadata.x,
                        pointing_metadata.y,
                        pointing_metadata.label,
                        pointing_metadata.screen_number,
                    ),
                    file=sys.stderr,
                )

            should_use_pointing_fallback = (
                self.is_force_pointing_fallback_enabled
                and (
                    pointing_metadata is None
                    or pointing_metadata.indicates_no_target
                )
            )
            if should_use_pointing_fallback:
                fallback_pointing_metadata = self.resolve_pointing_metadata_with_locator_pass(
                    transcript_text=transcript_text,
                    assistant_response_text=final_spoken_response_text,
                    captured_monitors=captured_monitors,
                    primary_focus_screen_index=primary_focus_screen_index,
                )
                if fallback_pointing_metadata is None:
                    fallback_pointing_metadata = self.build_pointing_fallback_metadata(captured_monitors)
                if fallback_pointing_metadata is not None:
                    fallback_label = (fallback_pointing_metadata.label or "").strip().lower()
                    if fallback_label == "here":
                        print(
                            "[pointing] Generic center fallback suppressed to avoid incorrect pointing.",
                            file=sys.stderr,
                        )
                    else:
                        pointing_metadata = fallback_pointing_metadata
                        print(
                            (
                                "[pointing] Using fallback target x={} y={} screen={}"
                            ).format(
                                pointing_metadata.x,
                                pointing_metadata.y,
                                pointing_metadata.screen_number,
                            ),
                            file=sys.stderr,
                        )

            with self.conversation_history_lock:
                self.conversation_history.append((transcript_text, final_spoken_response_text))
                if len(self.conversation_history) > MAX_HISTORY_EXCHANGES:
                    self.conversation_history[:] = self.conversation_history[-MAX_HISTORY_EXCHANGES:]
                save_conversation_history(self.conversation_history)

            # Cursor pointing — animate the overlay cursor to the element Claude identified.
            if pointing_metadata and not pointing_metadata.indicates_no_target:
                is_safe_target, target_validation_reason = self.is_pointing_target_safe_and_actionable(
                    pointing_metadata=pointing_metadata,
                    captured_monitors=captured_monitors,
                    transcript_text=transcript_text,
                    cursor_global_position=current_cursor_global,
                )

                if not is_safe_target and self.is_force_pointing_fallback_enabled:
                    print(
                        f"[pointing] Rejected target: {target_validation_reason}",
                        file=sys.stderr,
                    )

                    corrected_target = self.resolve_pointing_metadata_with_locator_pass(
                        transcript_text=transcript_text,
                        assistant_response_text=final_spoken_response_text,
                        captured_monitors=captured_monitors,
                        primary_focus_screen_index=primary_focus_screen_index,
                    )
                    if corrected_target is not None:
                        corrected_is_safe, corrected_reason = self.is_pointing_target_safe_and_actionable(
                            pointing_metadata=corrected_target,
                            captured_monitors=captured_monitors,
                            transcript_text=transcript_text,
                            cursor_global_position=current_cursor_global,
                        )
                        pointing_metadata = corrected_target
                        is_safe_target = corrected_is_safe
                        print(
                            (
                                "[pointing] Using locator-corrected target after rejection "
                                "(safe={} reason={})."
                            ).format(corrected_is_safe, corrected_reason),
                            file=sys.stderr,
                        )
                    else:
                        print(
                            "[pointing] Keeping original target for guidance; auto-click remains disabled.",
                            file=sys.stderr,
                        )

                mapped_point = map_point_to_global_coordinates(
                    pointing_metadata,
                    captured_monitors,
                    cursor_global_position=current_cursor_global,
                )
                if mapped_point is not None:
                    point_x, point_y, point_label = mapped_point
                    print(
                        (
                            "[pointing] Triggering overlay/cursor guidance at global x={} y={} label={}"
                        ).format(point_x, point_y, point_label),
                        file=sys.stderr,
                    )
                    self.run_on_main_thread(
                        lambda x=point_x, y=point_y, label=point_label: self.pointing_highlight_widget.show_highlight(x, y, label)
                    )
                    self.guide_system_cursor_to_target(point_x, point_y)
                    folder_creation_scheduled = self.maybe_perform_folder_creation_shortcut(
                        transcript_text=transcript_text,
                        target_label=point_label,
                        is_click_safe_target=is_safe_target,
                    )
                    if not folder_creation_scheduled:
                        self.maybe_perform_teacher_click(
                            transcript_text=transcript_text,
                            target_label=point_label,
                            is_click_safe_target=is_safe_target,
                        )
                    self.run_on_main_thread(
                        lambda x=point_x, y=point_y, label=point_label: self.overlay_widget.point_to(x, y, label)
                    )
                else:
                    print("[pointing] Failed to map point to global coordinates.", file=sys.stderr)

            # Flush any remaining text to TTS and wait for all sentences to finish playing.
            self.run_on_main_thread(lambda: self.overlay_widget.set_status("Responding"))
            self.conversation_state = "responding"
            self._watchdog_record_state_change("responding")
            tts_player.flush_and_wait()

            # Transition to follow-up mode if wake word is active, otherwise go idle.
            if self.is_wake_word_mode_enabled and self.wake_word_listener is not None:
                self.run_on_main_thread(
                    lambda t=final_spoken_response_text: self._enter_follow_up_mode(t)
                )
            else:
                self.run_on_main_thread(lambda: self.set_idle(final_spoken_response_text))

            # Resume the wake word listener now that mic + TTS pipeline is fully done.
            # A short delay avoids opening the mic stream before the audio device is released.
            def resume_wake_word_listener_after_ptt_pipeline() -> None:
                time.sleep(1.5)
                if self.wake_word_listener is not None:
                    self.wake_word_listener.resume()

            threading.Thread(
                target=resume_wake_word_listener_after_ptt_pipeline,
                daemon=True,
                name="wakeword-resume-ptt",
            ).start()

        def _finalize_streaming_session_with_batch_fallback(
            self,
            active_streaming_session: AssemblyAIStreamingSession,
            locally_buffered_pcm_bytes: bytes,
        ) -> str:
            """
            Finalize the live session first. If it returns no transcript despite captured
            local audio, fall back to batch upload of the same PCM to recover text.
            """
            streaming_finalize_error: Optional[Exception] = None
            try:
                streaming_transcript_text = active_streaming_session.finalize().strip()
            except Exception as finalize_error:
                streaming_finalize_error = finalize_error
                streaming_transcript_text = ""
                print(
                    f"[warning] Streaming finalize failed: {finalize_error}",
                    file=sys.stderr,
                )

            if streaming_transcript_text:
                return streaming_transcript_text

            if not locally_buffered_pcm_bytes:
                if streaming_finalize_error is not None:
                    raise streaming_finalize_error
                return ""

            try:
                recovered_batch_transcript_text = self._batch_transcribe_audio(
                    locally_buffered_pcm_bytes
                ).strip()
            except Exception as batch_transcription_error:
                if streaming_finalize_error is not None:
                    raise RuntimeError(
                        (
                            "Streaming finalize failed ({}) and batch fallback failed ({})"
                        ).format(streaming_finalize_error, batch_transcription_error)
                    )
                raise

            if recovered_batch_transcript_text:
                print(
                    "[info] Recovered transcript via batch fallback.",
                    file=sys.stderr,
                )
                return recovered_batch_transcript_text

            audio_rms_value, audio_peak_value = compute_pcm16_audio_stats(
                locally_buffered_pcm_bytes
            )
            print(
                (
                    "[warning] Empty transcript after batch fallback. "
                    "rms={:.1f} peak={}"
                ).format(audio_rms_value, audio_peak_value),
                file=sys.stderr,
            )

            if audio_peak_value > 0 and audio_peak_value < 1800:
                boosted_pcm_audio_bytes = apply_pcm16_gain(
                    locally_buffered_pcm_bytes,
                    gain_multiplier=3.0,
                )
                try:
                    boosted_batch_transcript_text = self._batch_transcribe_audio(
                        boosted_pcm_audio_bytes
                    ).strip()
                except Exception as boosted_batch_error:
                    print(
                        f"[warning] Gain-boosted batch fallback failed: {boosted_batch_error}",
                        file=sys.stderr,
                    )
                else:
                    if boosted_batch_transcript_text:
                        print(
                            "[info] Recovered transcript via gain-boosted batch fallback.",
                            file=sys.stderr,
                        )
                        return boosted_batch_transcript_text

            return recovered_batch_transcript_text

        def _batch_transcribe_audio(self, pcm_audio_bytes: bytes) -> str:
            """
            Fallback transcription path: upload all buffered audio at once.
            Used only when the real-time streaming session failed to open at key-press time
            (e.g. network error). Reuses AssemblyAIStreamingSession to avoid duplicate code.
            """
            if not pcm_audio_bytes:
                return ""

            token = self.token_prefetcher.get_token()
            batch_session = AssemblyAIStreamingSession(websocket_module)
            batch_session.open(token)

            # Send the entire recording buffer in 3200-byte PCM chunks directly.
            # Queueing then immediately finalizing can race with the stop flag and
            # drop unsent chunks, so batch mode uses deterministic direct sends.
            try:
                chunk_size = 3200
                for chunk_start in range(0, len(pcm_audio_bytes), chunk_size):
                    batch_session.send_audio_chunk_immediately(
                        pcm_audio_bytes[chunk_start: chunk_start + chunk_size]
                    )
                    # 3200 bytes at 16kHz PCM16 mono ~= 100ms audio.
                    # Near-real-time pacing makes fallback transcription more reliable.
                    time.sleep(0.1)

                return batch_session.finalize(transcript_wait_timeout_seconds=12.0)
            except Exception:
                # If chunk sending or finalize fails, make sure the WebSocket is
                # closed so we don't leak the recv/send threads as zombies.
                try:
                    batch_session.finalize(transcript_wait_timeout_seconds=1.0)
                except Exception:
                    pass
                raise

        def _start_recording_nova_sonic(self) -> None:
            """Start or reuse a Nova Sonic bidirectional session for PTT."""

            # If a session is already open (from a previous PTT turn), reuse it.
            # The mic is still streaming audio, so Nova Sonic already detected
            # the barge-in. Just update the overlay status.
            if self.nova_sonic_pipeline is not None and self.nova_sonic_pipeline._session is not None:
                print("[nova-sonic] Reusing existing session (barge-in)", file=sys.stderr)
                self.overlay_widget.set_status("Listening (Nova Sonic)")
                return

            def on_nova_user_transcript(text: str) -> None:
                self.run_on_main_thread(
                    lambda t=text: self.overlay_widget.set_response_preview(f"You: {t}")
                )

            def on_nova_assistant_text(text: str) -> None:
                self.run_on_main_thread(
                    lambda t=text: self.overlay_widget.set_response_preview(t)
                )
                self.run_on_main_thread(
                    lambda: self.overlay_widget.set_status("Responding")
                )

            def on_nova_status_update(status: str) -> None:
                self.run_on_main_thread(
                    lambda s=status: self.overlay_widget.set_status(s)
                )

            def on_nova_interaction_complete(user_text: str, assistant_text: str) -> None:
                if user_text or assistant_text:
                    with self.conversation_history_lock:
                        self.conversation_history.append((user_text, assistant_text))
                        if len(self.conversation_history) > MAX_HISTORY_EXCHANGES:
                            self.conversation_history[:] = self.conversation_history[-MAX_HISTORY_EXCHANGES:]
                        save_conversation_history(self.conversation_history)

                self.run_on_main_thread(
                    lambda: self.set_idle(assistant_text or "Done.")
                )

                # Resume wake word listener.
                def resume_wake_word_after_nova() -> None:
                    time.sleep(1.5)
                    if self.wake_word_listener is not None:
                        self.wake_word_listener.resume()

                threading.Thread(
                    target=resume_wake_word_after_nova,
                    daemon=True,
                    name="wakeword-resume-nova",
                ).start()

            try:
                self.nova_sonic_pipeline = NovaSonicVoicePipeline(
                    dependencies=dependencies,
                    system_prompt=config.system_prompt,
                    on_user_transcript=on_nova_user_transcript,
                    on_assistant_text=on_nova_assistant_text,
                    on_status_update=on_nova_status_update,
                    on_interaction_complete=on_nova_interaction_complete,
                )
                self.nova_sonic_pipeline.start_listening()
            except Exception as nova_error:
                self.is_recording = False
                self.nova_sonic_pipeline = None
                error_msg = f"Nova Sonic failed: {nova_error}"
                print(f"[nova-sonic] {error_msg}", file=sys.stderr)
                self.overlay_widget.set_status("Error")
                self.overlay_widget.set_response_preview(error_msg)

        def _stop_recording_nova_sonic(self) -> None:
            """
            Signal end of user's PTT turn for Nova Sonic.

            Does NOT close the session or mic. The bidirectional stream stays open
            so Nova Sonic can:
              1. Finish generating the response for this turn
              2. Keep receiving mic audio for barge-in detection
              3. Handle the next PTT press without a new session

            The session is only fully closed when:
              - The user switches voice providers
              - The user quits the app
              - The 8-minute Bedrock connection limit is reached
            """
            pipeline = self.nova_sonic_pipeline
            if pipeline is not None:
                pipeline.stop_listening()
                print("[nova-sonic] PTT released — session stays open for barge-in", file=sys.stderr)

        # ── Hybrid mode: Nova Sonic STT → Claude vision + tools → Worker TTS ──

        def _start_recording_hybrid(self) -> None:
            """
            Start a Nova Sonic session in STT-only mode for hybrid pipeline.

            Nova Sonic handles the mic and transcription (fast, sub-700ms).
            When a user transcript arrives, we intercept it and route to Claude
            with a screenshot for vision + tool use, then play the response via
            Worker TTS. Nova Sonic's own assistant response is suppressed.
            """
            # Track the transcript that Nova Sonic produces. We'll grab it when
            # the user stops speaking.
            self._hybrid_pending_transcript = ""
            self._hybrid_transcript_ready = threading.Event()

            def on_hybrid_user_transcript(text: str) -> None:
                """Called by Nova Sonic when it transcribes the user's speech."""
                self._hybrid_pending_transcript = text
                self.run_on_main_thread(
                    lambda t=text: self.overlay_widget.set_response_preview(f"You: {t}")
                )

            def on_hybrid_assistant_text(text: str) -> None:
                # Suppress Nova Sonic's own assistant response in hybrid mode —
                # we'll use Claude's response instead. But mark transcript as ready
                # because Nova Sonic only generates assistant text after it has
                # finished processing the user's speech.
                if not self._hybrid_transcript_ready.is_set():
                    self._hybrid_transcript_ready.set()

            def on_hybrid_status_update(status: str) -> None:
                self.run_on_main_thread(
                    lambda s=status: self.overlay_widget.set_status(s)
                )

            def on_hybrid_interaction_complete(user_text: str, assistant_text: str) -> None:
                # In hybrid mode, we handle completion ourselves after Claude responds.
                # Just make sure the transcript is available.
                if not self._hybrid_transcript_ready.is_set():
                    self._hybrid_pending_transcript = user_text
                    self._hybrid_transcript_ready.set()

            try:
                self.nova_sonic_pipeline = NovaSonicVoicePipeline(
                    dependencies=dependencies,
                    system_prompt="You are a speech transcription assistant. Just listen and transcribe.",
                    on_user_transcript=on_hybrid_user_transcript,
                    on_assistant_text=on_hybrid_assistant_text,
                    on_status_update=on_hybrid_status_update,
                    on_interaction_complete=on_hybrid_interaction_complete,
                )
                self.nova_sonic_pipeline.start_listening()
                print("[hybrid] Nova Sonic STT session started.", file=sys.stderr)
            except Exception as nova_error:
                self.is_recording = False
                self.nova_sonic_pipeline = None
                error_msg = f"Hybrid Nova Sonic STT failed: {nova_error}"
                print(f"[hybrid] {error_msg}", file=sys.stderr)
                self.overlay_widget.set_status("Error")
                self.overlay_widget.set_response_preview(error_msg)

        def _stop_recording_hybrid(self) -> None:
            """
            Stop the Nova Sonic STT session and route the transcript through
            the Claude vision + tools pipeline with Worker TTS.
            """
            pipeline = self.nova_sonic_pipeline
            if pipeline is not None:
                pipeline.stop_listening()
                print("[hybrid] Nova Sonic STT stopped, waiting for transcript...", file=sys.stderr)

            # Wait for Nova Sonic to produce a transcript (up to 5 seconds).
            # Nova Sonic signals readiness when it starts generating assistant text,
            # which means it has finished processing the user's speech.
            transcript_arrived = self._hybrid_transcript_ready.wait(timeout=5.0)

            # Grab the transcript and clean up the Nova Sonic session.
            transcript_text = self._hybrid_pending_transcript.strip()

            # Stop the Nova Sonic session fully — we don't need it anymore for this
            # turn. Unlike pure nova-sonic mode, hybrid doesn't keep the session open
            # because we're switching to Claude for the response.
            if pipeline is not None:
                threading.Thread(
                    target=lambda: pipeline.stop_session(),
                    daemon=True,
                    name="hybrid-nova-cleanup",
                ).start()
                self.nova_sonic_pipeline = None

            if not transcript_text:
                print("[hybrid] No transcript from Nova Sonic.", file=sys.stderr)
                self.run_on_main_thread(lambda: self.set_idle("No speech detected"))
                # Resume wake word listener.
                if self.wake_word_listener is not None:
                    def resume_wakeword_after_hybrid_empty() -> None:
                        time.sleep(1.5)
                        if self.wake_word_listener is not None:
                            self.wake_word_listener.resume()
                    threading.Thread(target=resume_wakeword_after_hybrid_empty, daemon=True).start()
                return

            print(f"[hybrid] Got transcript: {transcript_text}", file=sys.stderr)

            # Now run the Claude vision pipeline on a background thread — same as
            # the Worker path's process_voice_interaction but with the transcript
            # already in hand (no AssemblyAI needed).
            processing_thread = threading.Thread(
                target=self._process_hybrid_interaction,
                args=(transcript_text,),
                daemon=True,
                name="hybrid-claude-pipeline",
            )
            processing_thread.start()

        def _process_hybrid_interaction(self, transcript_text: str) -> None:
            """
            Hybrid pipeline: transcript (from Nova Sonic) + screenshot → Claude → TTS.

            This is the same as process_voice_interaction but skips the transcription
            step since Nova Sonic already provided the transcript.
            """
            self.run_on_main_thread(
                lambda: self.overlay_widget.set_response_preview(f"You: {transcript_text}")
            )
            self.run_on_main_thread(
                lambda: self.overlay_widget.set_status("Processing")
            )

            # ── Capture screenshot ────────────────────────────────────────────
            try:
                captured_monitors = capture_all_monitors(dependencies)
            except Exception as screenshot_error:
                print(f"[hybrid] Screenshot failed: {screenshot_error}", file=sys.stderr)
                captured_monitors = []

            # ── Route to agent mode if needed ─────────────────────────────────
            if self.is_agent_mode_enabled and self.is_agent_mode_request(transcript_text):
                print(f"[hybrid] Routing to agent mode: {transcript_text}", file=sys.stderr)
                self.process_agent_interaction(transcript_text)
                return

            # ── Send to Claude with screenshot ────────────────────────────────
            current_cursor_position = QtGui.QCursor.pos()
            current_cursor_global = (
                int(current_cursor_position.x()),
                int(current_cursor_position.y()),
            )
            primary_focus_screen_index = detect_primary_focus_screen_index(
                captured_monitors, current_cursor_global,
            )
            prompt_monitors = order_captured_monitors_for_prompt(
                captured_monitors=captured_monitors,
                primary_focus_screen_index=primary_focus_screen_index,
            )
            chat_messages = build_chat_messages(
                conversation_history=self.conversation_history,
                user_prompt=transcript_text,
                captured_monitors=prompt_monitors,
                primary_focus_screen_index=primary_focus_screen_index,
            )

            # Sentence-level TTS via Worker (Polly).
            tts_player = SentenceLevelTTSPlayer(self.worker_client, config.no_tts)
            self.run_on_main_thread(lambda p=tts_player: setattr(self, "current_tts_player", p))

            previously_fed_to_tts_char_count = [0]

            def handle_hybrid_stream_text(accumulated_response_text: str) -> None:
                self.run_on_main_thread(
                    lambda t=accumulated_response_text: self.overlay_widget.set_response_preview(t)
                )
                new_text_delta = accumulated_response_text[previously_fed_to_tts_char_count[0]:]
                previously_fed_to_tts_char_count[0] = len(accumulated_response_text)
                tts_player.feed_text_delta(new_text_delta)

            try:
                full_response_text = self.worker_client.stream_chat(
                    model=self.selected_model,
                    system_prompt=config.system_prompt,
                    messages=chat_messages,
                    on_stream_text=handle_hybrid_stream_text,
                )
            except Exception as chat_error:
                error_msg = f"Chat failed: {chat_error}"
                self.run_on_main_thread(lambda msg=error_msg: self.show_error(msg))
                tts_player.interrupt()
                self._resume_wake_word_after_hybrid()
                return

            spoken_response_text, pointing_metadata = parse_pointing_metadata(full_response_text)
            final_spoken_response_text = spoken_response_text.strip() or "(empty response)"

            # ── Pointing (same as Worker path) ────────────────────────────────
            if pointing_metadata and not pointing_metadata.indicates_no_target:
                mapped_point = map_point_to_global_coordinates(
                    pointing_metadata, captured_monitors,
                    cursor_global_position=current_cursor_global,
                )
                if mapped_point is not None:
                    point_x, point_y, point_label = mapped_point
                    print(
                        f"[hybrid] Pointing at x={point_x} y={point_y} label={point_label}",
                        file=sys.stderr,
                    )
                    self.run_on_main_thread(
                        lambda x=point_x, y=point_y, label=point_label: self.pointing_highlight_widget.show_highlight(x, y, label)
                    )
                    self.guide_system_cursor_to_target(point_x, point_y)
                    self.run_on_main_thread(
                        lambda x=point_x, y=point_y, label=point_label: self.overlay_widget.point_to(x, y, label)
                    )

            # ── Save history ──────────────────────────────────────────────────
            with self.conversation_history_lock:
                self.conversation_history.append((transcript_text, final_spoken_response_text))
                if len(self.conversation_history) > MAX_HISTORY_EXCHANGES:
                    self.conversation_history[:] = self.conversation_history[-MAX_HISTORY_EXCHANGES:]
                save_conversation_history(self.conversation_history)

            # ── TTS flush + idle ──────────────────────────────────────────────
            self.run_on_main_thread(lambda: self.overlay_widget.set_status("Responding"))
            self.conversation_state = "responding"
            self._watchdog_record_state_change("responding")
            tts_player.flush_and_wait()

            self.run_on_main_thread(
                lambda: self.set_idle(final_spoken_response_text)
            )
            self._resume_wake_word_after_hybrid()

        def _resume_wake_word_after_hybrid(self) -> None:
            """Resume wake word listener after hybrid pipeline completes."""
            if self.wake_word_listener is not None:
                def resume_after_delay() -> None:
                    time.sleep(1.5)
                    if self.wake_word_listener is not None:
                        self.wake_word_listener.resume()
                        print("[hybrid] Wake word listener resumed.", file=sys.stderr)
                threading.Thread(target=resume_after_delay, daemon=True, name="wakeword-resume-hybrid").start()

        def _enter_follow_up_mode(self, last_response_text: str) -> None:
            """
            Transition to follow-up mode after the assistant finishes responding.

            During follow-up, the wake word listener stays paused and the mic stays
            sensitive. If the user speaks within FOLLOW_UP_WINDOW_SECONDS, we start
            a new recording WITHOUT requiring the wake word — just like Alexa's
            Follow-Up Mode. If they stay silent, we return to IDLE and resume the
            wake word listener.

            For Nova Sonic: the session stays open, so follow-up is natural — Nova
            Sonic's own turn detection handles it. We just need to not close the session.

            For Worker path: we start a background VAD listener that monitors the mic
            for speech onset during the follow-up window.
            """
            self.conversation_state = "follow_up"
            self._watchdog_record_state_change("follow_up")
            self.overlay_widget.set_status("Listening...")
            self.overlay_widget.set_response_preview(last_response_text)
            print(
                f"[conversation] Entering follow-up mode ({FOLLOW_UP_WINDOW_SECONDS}s window)",
                file=sys.stderr,
            )

            # For Nova Sonic, the session is already open and the mic is streaming.
            # Nova Sonic will detect new speech automatically. We just set a timeout
            # to close the session if the user stays silent.
            if self.active_voice_provider == "nova-sonic" and self.nova_sonic_pipeline is not None:
                self._schedule_follow_up_timeout(last_response_text)
                return

            # For Worker path, start a background thread that listens for speech
            # onset via VAD during the follow-up window.
            self.follow_up_vad_thread = threading.Thread(
                target=self._follow_up_vad_listener,
                args=(last_response_text,),
                daemon=True,
                name="follow-up-vad",
            )
            self.follow_up_vad_thread.start()

        def _schedule_follow_up_timeout(self, last_response_text: str) -> None:
            """Schedule a timer that exits follow-up mode after the window expires."""
            if self.follow_up_timer is not None:
                self.follow_up_timer.stop()

            self.follow_up_timer = QtCore.QTimer(self)
            self.follow_up_timer.setSingleShot(True)
            self.follow_up_timer.timeout.connect(
                lambda: self._exit_follow_up_to_idle(last_response_text)
            )
            self.follow_up_timer.start(int(FOLLOW_UP_WINDOW_SECONDS * 1000))

        def _exit_follow_up_to_idle(self, last_response_text: str) -> None:
            """Exit follow-up mode and return to idle. Resume wake word listener."""
            if self.conversation_state != "follow_up":
                return  # Already transitioned (user spoke during window).

            self.conversation_state = "idle"
            print("[conversation] Follow-up window expired, returning to idle.", file=sys.stderr)
            self.set_idle(last_response_text)

            # For Nova Sonic, close the session since the conversation is over.
            if self.active_voice_provider == "nova-sonic" and self.nova_sonic_pipeline is not None:
                pipeline = self.nova_sonic_pipeline
                self.nova_sonic_pipeline = None
                threading.Thread(
                    target=lambda: pipeline.stop_session(),
                    daemon=True,
                    name="nova-sonic-cleanup",
                ).start()

            # Resume wake word listener.
            if self.wake_word_listener is not None:
                def resume_after_follow_up() -> None:
                    time.sleep(0.5)
                    if self.wake_word_listener is not None:
                        self.wake_word_listener.resume()
                        print("[wakeword] Listener resumed after follow-up timeout.", file=sys.stderr)

                threading.Thread(target=resume_after_follow_up, daemon=True, name="wakeword-resume-followup").start()

        def _follow_up_vad_listener(self, last_response_text: str) -> None:
            """
            Background thread for Worker path follow-up mode.

            Opens the mic and runs VAD to detect if the user starts speaking within
            the follow-up window. If speech is detected, triggers a new recording
            session (without wake word). If silence persists, exits to idle.
            """
            sounddevice_module = dependencies.get("sounddevice")
            if sounddevice_module is None:
                self.run_on_main_thread(lambda: self._exit_follow_up_to_idle(last_response_text))
                return

            vad = VoiceActivityDetector()
            vad.reset()

            speech_detected = False
            audio_chunks_for_vad: List[bytes] = []

            # Open a temporary mic stream just for VAD during the follow-up window.
            try:
                mic_stream = sounddevice_module.RawInputStream(
                    samplerate=16000, channels=1, dtype="int16", blocksize=512,
                    callback=lambda indata, frames, time_info, status: audio_chunks_for_vad.append(bytes(indata)),
                )
                mic_stream.start()
            except Exception as mic_error:
                print(f"[follow-up] Mic open failed: {mic_error}", file=sys.stderr)
                self.run_on_main_thread(lambda: self._exit_follow_up_to_idle(last_response_text))
                return

            deadline = time.monotonic() + FOLLOW_UP_WINDOW_SECONDS

            try:
                while time.monotonic() < deadline and self.conversation_state == "follow_up":
                    # Process any queued audio chunks through VAD.
                    while audio_chunks_for_vad:
                        chunk = audio_chunks_for_vad.pop(0)
                        vad.process_chunk(chunk)

                    # Check if VAD detected speech (enough voiced frames to arm).
                    if vad._armed:
                        speech_detected = True
                        print("[follow-up] Speech detected during follow-up window.", file=sys.stderr)
                        break

                    time.sleep(0.03)
            finally:
                try:
                    mic_stream.stop()
                    mic_stream.close()
                except Exception:
                    pass

            if speech_detected and self.conversation_state == "follow_up":
                # User spoke during follow-up — start a new recording without wake word.
                self.conversation_state = "listening"
                self._watchdog_record_state_change("listening")
                print("[follow-up] Starting new recording (no wake word needed).", file=sys.stderr)
                self.run_on_main_thread(self.start_recording)

                # Run VAD to detect end of speech, then stop recording.
                vad_for_recording = self.voice_activity_detector
                if vad_for_recording is not None:
                    vad_for_recording.reset()

                recording_start = time.monotonic()
                while self.is_recording:
                    elapsed = time.monotonic() - recording_start
                    if elapsed >= FOLLOW_UP_MAX_LISTEN_SECONDS:
                        break
                    if vad_for_recording is not None and vad_for_recording.detected_end_of_speech():
                        print("[follow-up] VAD detected end of speech.", file=sys.stderr)
                        break
                    if vad_for_recording is not None and self.audio_recorder.stream is not None:
                        with self.audio_recorder.lock:
                            if self.audio_recorder.audio_chunks:
                                vad_for_recording.process_chunk(self.audio_recorder.audio_chunks[-1])
                    time.sleep(0.03)

                if self.is_recording:
                    self.run_on_main_thread(self.stop_recording)
            else:
                # No speech during follow-up window — return to idle.
                self.run_on_main_thread(lambda: self._exit_follow_up_to_idle(last_response_text))

        def set_idle(self, preview_text: str) -> None:
            self.conversation_state = "idle"
            self._watchdog_record_state_change("idle")
            self.overlay_widget.set_status("Idle")
            self.overlay_widget.set_response_preview(preview_text)
            self.schedule_transient_hide_if_needed()

        def show_error(self, error_text: str) -> None:
            self.overlay_widget.set_status("Error")
            self.overlay_widget.set_response_preview(error_text)
            self._watchdog_record_state_change("error")
            QtCore.QTimer.singleShot(2200, lambda: self.set_idle(PUSH_TO_TALK_HINT_TEXT))

        def _watchdog_record_state_change(self, new_state: str) -> None:
            """Record a state transition for the watchdog timer."""
            self._watchdog_last_state_change_monotonic = time.monotonic()
            self._watchdog_last_known_state = new_state

        def _watchdog_check_state_timeout(self) -> None:
            """
            Periodic check: if the current state has persisted longer than the
            maximum allowed duration, force-reset to IDLE.

            This catches zombie states caused by:
              - Hung network calls (Worker down, AssemblyAI timeout)
              - Crashed background threads (mic failure, TTS thread death)
              - Race conditions in state transitions

            Only non-idle states are subject to the timeout. IDLE is the resting
            state and can persist indefinitely.
            """
            current_state = self.conversation_state
            if current_state == "idle":
                self._watchdog_record_state_change("idle")
                return

            elapsed_in_current_state = time.monotonic() - self._watchdog_last_state_change_monotonic
            if elapsed_in_current_state < self._watchdog_max_state_duration_seconds:
                return

            print(
                f"[watchdog] State '{current_state}' has persisted for "
                f"{elapsed_in_current_state:.1f}s (max {self._watchdog_max_state_duration_seconds}s). "
                f"Force-resetting to IDLE.",
                file=sys.stderr,
            )

            # Force-stop any active recording.
            if self.is_recording:
                self.is_recording = False
                try:
                    self.audio_recorder.stop()
                except Exception:
                    pass

            # Interrupt any active TTS.
            if self.current_tts_player is not None:
                try:
                    self.current_tts_player.interrupt()
                except Exception:
                    pass
                self.current_tts_player = None

            # Stop any active Nova Sonic pipeline.
            if self.nova_sonic_pipeline is not None:
                try:
                    self.nova_sonic_pipeline.stop_session()
                except Exception:
                    pass
                self.nova_sonic_pipeline = None

            # Resume wake word listener if it was paused.
            if self.wake_word_listener is not None:
                try:
                    self.wake_word_listener.resume()
                except Exception:
                    pass

            self.set_idle("Recovered from timeout — ready.")

        def is_agent_mode_request(self, transcript_text: str) -> bool:
            """
            Detect whether the user's request needs the full agentic computer-use loop
            rather than a simple voice Q&A response.

            Agent mode triggers on requests that require DOING something on the PC:
            opening apps, installing packages, creating files, browsing the web,
            filling forms, multi-step workflows, etc.

            Simple questions about what's on screen stay in normal chat mode.
            """
            normalized_text = transcript_text.strip().lower()

            # Explicit agent mode trigger phrases.
            explicit_agent_triggers = (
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
            if any(trigger in normalized_text for trigger in explicit_agent_triggers):
                return True

            # Action verbs that imply the user wants Clicky to DO something on the PC.
            action_verb_patterns = (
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
            for pattern in action_verb_patterns:
                if re.search(pattern, normalized_text):
                    return True

            return False

        def process_agent_interaction(
            self,
            transcript_text: str,
        ) -> None:
            """
            Run the full agentic computer-use loop for a user request.
            Called on a background thread when is_agent_mode_request() returns True.
            """
            self.run_on_main_thread(
                lambda: self.overlay_widget.set_status("Agent")
            )
            self.run_on_main_thread(
                lambda: self.overlay_widget.set_response_preview(f"Agent mode: {transcript_text}")
            )

            def on_agent_status_update(status_text: str) -> None:
                self.run_on_main_thread(
                    lambda s=status_text: self.overlay_widget.set_status(f"Agent: {s}")
                )

            def on_agent_action_update(action_text: str) -> None:
                self.run_on_main_thread(
                    lambda a=action_text: self.overlay_widget.set_response_preview(a)
                )

            agent_config = AgentSessionConfig(
                worker_base_url=config.worker_url,
                model=self.selected_model,
                on_status_update=on_agent_status_update,
                on_action_update=on_agent_action_update,
            )

            agent_loop = ComputerUseAgentLoop(
                dependencies=dependencies,
                config=agent_config,
            )

            try:
                agent_response_text = agent_loop.run(user_request=transcript_text)
            except Exception as agent_error:
                error_message = f"Agent failed: {agent_error}"
                print(f"[agent] {error_message}", file=sys.stderr)
                self.run_on_main_thread(lambda msg=error_message: self.show_error(msg))
                return

            # Save to conversation history.
            with self.conversation_history_lock:
                self.conversation_history.append((transcript_text, agent_response_text))
                if len(self.conversation_history) > MAX_HISTORY_EXCHANGES:
                    self.conversation_history[:] = self.conversation_history[-MAX_HISTORY_EXCHANGES:]
                save_conversation_history(self.conversation_history)

            # Speak the final summary via TTS.
            if not config.no_tts and agent_response_text:
                tts_player = SentenceLevelTTSPlayer(self.worker_client, config.no_tts)
                self.run_on_main_thread(lambda p=tts_player: setattr(self, "current_tts_player", p))
                tts_player.feed_text_delta(agent_response_text)
                self.run_on_main_thread(lambda: self.overlay_widget.set_status("Responding"))
                tts_player.flush_and_wait()

            self.run_on_main_thread(
                lambda: self.set_idle(agent_response_text or "Agent task complete.")
            )

            # Resume wake word listener.
            def resume_wake_word_after_agent() -> None:
                time.sleep(1.5)
                if self.wake_word_listener is not None:
                    self.wake_word_listener.resume()

            threading.Thread(
                target=resume_wake_word_after_agent,
                daemon=True,
                name="wakeword-resume-agent",
            ).start()

        def get_available_models(self) -> List[Tuple[str, str]]:
            return [
                ("Sonnet", SONNET_MODEL_ID),
                ("Opus", OPUS_MODEL_ID),
                ("Bedrock", BEDROCK_MODEL_ID),
            ]

        def get_display_name_for_model(self, model_id: str) -> str:
            for display_name, available_model_id in self.get_available_models():
                if model_id == available_model_id:
                    return display_name

            if model_id.startswith("bedrock:"):
                return "Bedrock Custom"

            return model_id

        def persist_desktop_settings(self) -> None:
            save_desktop_settings(
                selected_model=self.selected_model,
                show_cursor_enabled=self.is_clicky_cursor_enabled,
            )

        def update_tray_tooltip(self) -> None:
            selected_model_display_name = self.get_display_name_for_model(self.selected_model)
            self.tray_icon.setToolTip(f"Clicky Linux Desktop ({selected_model_display_name})")

        def sync_model_action_checks(self) -> None:
            for candidate_model_id, model_action in self.model_action_by_model_id.items():
                should_be_checked = candidate_model_id == self.selected_model
                if model_action.isChecked() == should_be_checked:
                    continue

                model_action.blockSignals(True)
                model_action.setChecked(should_be_checked)
                model_action.blockSignals(False)

        def set_selected_model(self, selected_model_id: str) -> None:
            normalized_selected_model_id = selected_model_id.strip()
            if not normalized_selected_model_id:
                return

            self.selected_model = normalized_selected_model_id
            self.sync_model_action_checks()
            self.update_tray_tooltip()
            self.persist_desktop_settings()

            selected_model_display_name = self.get_display_name_for_model(self.selected_model)
            self.overlay_widget.set_response_preview(f"Model switched to {selected_model_display_name}")
            self.tray_icon.showMessage(
                "Clicky model",
                f"Using {selected_model_display_name} for chat requests.",
                QtWidgets.QSystemTrayIcon.Information,
                1800,
            )

        def set_clicky_cursor_enabled(self, is_enabled: bool, persist_setting: bool = True) -> None:
            self.is_clicky_cursor_enabled = bool(is_enabled)

            if self.show_clicky_cursor_action is not None and self.show_clicky_cursor_action.isChecked() != self.is_clicky_cursor_enabled:
                self.show_clicky_cursor_action.blockSignals(True)
                self.show_clicky_cursor_action.setChecked(self.is_clicky_cursor_enabled)
                self.show_clicky_cursor_action.blockSignals(False)

            if self.is_clicky_cursor_enabled:
                self.cancel_transient_hide_timer()
                self.ensure_overlay_visible_for_interaction()
            else:
                should_hide_immediately = (
                    not self.is_recording
                    and (self.current_tts_player is None or not self.current_tts_player.is_playing)
                    and not self.overlay_widget.is_navigation_in_progress()
                )

                if should_hide_immediately:
                    self.overlay_widget.hide()
                    self.pointing_highlight_widget.hide()
                    self.is_overlay_visible = False
                else:
                    self.schedule_transient_hide_if_needed()

            if persist_setting:
                self.persist_desktop_settings()

        def toggle_clicky_cursor_enabled(self, is_enabled: bool) -> None:
            self.set_clicky_cursor_enabled(is_enabled=is_enabled, persist_setting=True)

        def show_hotkey_help(self) -> None:
            self.tray_icon.showMessage(
                "Clicky hotkeys",
                "Hold Ctrl+Alt to talk. Ctrl+Shift and F8 are fallback push-to-talk shortcuts.",
                QtWidgets.QSystemTrayIcon.Information,
                5000,
            )

        def open_feedback_link(self) -> None:
            QtGui.QDesktopServices.openUrl(QtCore.QUrl("https://x.com/farzatv"))

        def run_startup_diagnostics(self) -> None:
            def collect_runtime_diagnostics() -> None:
                warning_messages: List[str] = []
                session_type = os.getenv("XDG_SESSION_TYPE", "").strip().lower()
                if session_type == "wayland":
                    warning_messages.append(
                        "Wayland session detected. Global hotkeys and cursor guidance may be limited by compositor permissions."
                    )

                try:
                    captured_monitors = capture_all_monitors(dependencies)
                    if not captured_monitors:
                        warning_messages.append(
                            "No displays captured during startup checks. Screenshot context may be unavailable."
                        )
                except Exception as screenshot_error:
                    warning_messages.append(f"Screenshot capture test failed: {screenshot_error}")

                def publish_runtime_diagnostics() -> None:
                    if warning_messages:
                        self.overlay_widget.set_response_preview(warning_messages[0])
                        self.tray_icon.showMessage(
                            "Clicky diagnostics",
                            "\n".join(warning_messages),
                            QtWidgets.QSystemTrayIcon.Warning,
                            12000,
                        )
                    else:
                        self.overlay_widget.set_response_preview(PUSH_TO_TALK_HINT_TEXT)

                self.run_on_main_thread(publish_runtime_diagnostics)

            threading.Thread(
                target=collect_runtime_diagnostics,
                daemon=True,
                name="clicky-startup-diagnostics",
            ).start()

        def build_tray_icon(self) -> Any:
            icon_pixmap = QtGui.QPixmap(24, 24)
            icon_pixmap.fill(QtCore.Qt.transparent)

            painter = QtGui.QPainter(icon_pixmap)
            painter.setRenderHint(QtGui.QPainter.Antialiasing)
            painter.setPen(QtCore.Qt.NoPen)
            painter.setBrush(QtGui.QColor(96, 164, 255))
            painter.drawEllipse(2, 2, 20, 20)
            painter.end()

            tray_icon = QtWidgets.QSystemTrayIcon(QtGui.QIcon(icon_pixmap))
            tray_icon.setToolTip("Clicky Linux Desktop")

            tray_menu = QtWidgets.QMenu()

            self.show_clicky_cursor_action = tray_menu.addAction("Show Clicky Cursor")
            self.show_clicky_cursor_action.setCheckable(True)
            self.show_clicky_cursor_action.setChecked(self.is_clicky_cursor_enabled)
            self.show_clicky_cursor_action.toggled.connect(self.toggle_clicky_cursor_enabled)

            toggle_overlay_action = tray_menu.addAction("Toggle Overlay")
            toggle_overlay_action.triggered.connect(self.toggle_overlay)

            self.agent_mode_action = tray_menu.addAction("Agent Mode (JARVIS)")
            self.agent_mode_action.setCheckable(True)
            self.agent_mode_action.setChecked(self.is_agent_mode_enabled)
            self.agent_mode_action.toggled.connect(self.toggle_agent_mode)

            voice_provider_menu = tray_menu.addMenu("Voice Provider")
            voice_provider_group = QtGui.QActionGroup(voice_provider_menu)
            voice_provider_group.setExclusive(True)

            worker_voice_action = voice_provider_menu.addAction("Worker (AssemblyAI + Polly)")
            worker_voice_action.setCheckable(True)
            worker_voice_action.setChecked(self.active_voice_provider == "worker")
            worker_voice_action.triggered.connect(
                lambda: self.set_voice_provider("worker")
            )
            voice_provider_group.addAction(worker_voice_action)

            nova_sonic_voice_action = voice_provider_menu.addAction("Nova 2 Sonic (Bedrock)")
            nova_sonic_voice_action.setCheckable(True)
            nova_sonic_voice_action.setChecked(self.active_voice_provider == "nova-sonic")
            nova_sonic_voice_action.setEnabled(self.is_nova_sonic_available)
            nova_sonic_voice_action.triggered.connect(
                lambda: self.set_voice_provider("nova-sonic")
            )
            voice_provider_group.addAction(nova_sonic_voice_action)

            if not self.is_nova_sonic_available:
                nova_sonic_voice_action.setText("Nova 2 Sonic (not installed)")

            hybrid_voice_action = voice_provider_menu.addAction("Hybrid (Nova Sonic STT + Claude Vision)")
            hybrid_voice_action.setCheckable(True)
            hybrid_voice_action.setChecked(self.active_voice_provider == "hybrid")
            hybrid_voice_action.setEnabled(self.is_nova_sonic_available)
            hybrid_voice_action.triggered.connect(
                lambda: self.set_voice_provider("hybrid")
            )
            voice_provider_group.addAction(hybrid_voice_action)

            if not self.is_nova_sonic_available:
                hybrid_voice_action.setText("Hybrid (Nova Sonic not installed)")

            model_menu = tray_menu.addMenu("Model")
            model_action_group = QtGui.QActionGroup(model_menu)
            model_action_group.setExclusive(True)

            for display_name, model_id in self.get_available_models():
                model_action = model_menu.addAction(display_name)
                model_action.setCheckable(True)
                model_action.setChecked(model_id == self.selected_model)
                model_action.triggered.connect(
                    lambda _checked=False, candidate_model_id=model_id: self.set_selected_model(candidate_model_id)
                )
                model_action_group.addAction(model_action)
                self.model_action_by_model_id[model_id] = model_action

            if self.selected_model not in self.model_action_by_model_id:
                custom_model_action = model_menu.addAction(f"Custom ({self.selected_model})")
                custom_model_action.setCheckable(True)
                custom_model_action.setChecked(True)
                model_action_group.addAction(custom_model_action)
                self.model_action_by_model_id[self.selected_model] = custom_model_action

            start_recording_action = tray_menu.addAction("Start Recording")
            start_recording_action.triggered.connect(self.start_recording)

            stop_recording_action = tray_menu.addAction("Stop Recording")
            stop_recording_action.triggered.connect(self.stop_recording)

            tray_menu.addSeparator()

            diagnostics_action = tray_menu.addAction("Run Diagnostics")
            diagnostics_action.triggered.connect(self.run_startup_diagnostics)

            hotkey_help_action = tray_menu.addAction("Hotkey Help")
            hotkey_help_action.triggered.connect(self.show_hotkey_help)

            feedback_action = tray_menu.addAction("Send Feedback")
            feedback_action.triggered.connect(self.open_feedback_link)

            tray_menu.addSeparator()

            quit_action = tray_menu.addAction("Quit")
            quit_action.triggered.connect(self.quit_app)

            tray_icon.setContextMenu(tray_menu)
            return tray_icon

        def toggle_overlay(self) -> None:
            if self.overlay_widget.isVisible():
                self.cancel_transient_hide_timer()
                self.overlay_widget.hide()
                self.pointing_highlight_widget.hide()
                self.is_overlay_visible = False
            else:
                self.overlay_widget.show()
                self.is_overlay_visible = True

        def toggle_agent_mode(self, is_enabled: bool) -> None:
            self.is_agent_mode_enabled = is_enabled
            mode_label = "enabled" if is_enabled else "disabled"
            print(f"[agent] Agent mode {mode_label}", file=sys.stderr)
            self.overlay_widget.set_response_preview(f"Agent mode {mode_label}")

        def set_voice_provider(self, provider: str) -> None:
            if provider in ("nova-sonic", "hybrid") and not self.is_nova_sonic_available:
                self.overlay_widget.set_response_preview(
                    "Nova Sonic SDK not installed. pip install aws-sdk-bedrock-runtime smithy-aws-core"
                )
                return

            # Clean up the old Nova Sonic session when switching away from any
            # provider that uses Nova Sonic (nova-sonic or hybrid).
            if self.active_voice_provider in ("nova-sonic", "hybrid") and provider not in ("nova-sonic", "hybrid"):
                if self.nova_sonic_pipeline is not None:
                    self.nova_sonic_pipeline.stop_session()
                    self.nova_sonic_pipeline = None

            self.active_voice_provider = provider
            provider_labels = {
                "worker": "Worker (AssemblyAI + Polly)",
                "nova-sonic": "Nova 2 Sonic (Bedrock)",
                "hybrid": "Hybrid (Nova Sonic STT + Claude Vision)",
            }
            provider_label = provider_labels.get(provider, provider)
            print(f"[voice] Switched to {provider_label}", file=sys.stderr)
            self.overlay_widget.set_response_preview(f"Voice: {provider_label}")

        def quit_app(self) -> None:
            # Clean up all owned resources before quitting. Without this,
            # mic streams stay open (blocking ALSA/PulseAudio for other apps),
            # Nova Sonic Bedrock sessions stay billed, and daemon threads
            # keep running until the OS kills the process.
            try:
                self.hotkey_listener.stop()
            except Exception:
                pass

            if self.wake_word_listener is not None:
                try:
                    self.wake_word_listener.stop()
                except Exception:
                    pass

            if self.nova_sonic_pipeline is not None:
                try:
                    self.nova_sonic_pipeline.stop_session()
                except Exception:
                    pass
                self.nova_sonic_pipeline = None

            if self.current_tts_player is not None:
                try:
                    self.current_tts_player.interrupt()
                except Exception:
                    pass
                self.current_tts_player = None

            if self.is_recording:
                try:
                    self.audio_recorder.stop()
                except Exception:
                    pass
                self.is_recording = False

            if self.current_streaming_session is not None:
                try:
                    self.current_streaming_session.finalize()
                except Exception:
                    pass
                self.current_streaming_session = None

            QtWidgets.QApplication.quit()

    qt_application = QtWidgets.QApplication(sys.argv)
    qt_application.setQuitOnLastWindowClosed(False)

    controller = ClickyDesktopController()
    controller.overlay_widget.set_status("Ready")
    controller.overlay_widget.set_response_preview(PUSH_TO_TALK_HINT_TEXT)

    print(
        "[info] Push-to-talk hotkeys: hold Ctrl+Alt (primary), Ctrl+Shift (fallback), or F8.",
        file=sys.stderr,
    )

    return qt_application.exec()


