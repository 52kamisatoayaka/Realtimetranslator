# -*- coding: utf-8 -*-
"""
Floating Bilingual Subtitle Overlay Window (v2 — Dynamic Auto-Expanding & Adaptive Font Scaling).
Features:
- Automatically expands subtitle height (anchoring bottom edge when near bottom of screen so subtitles
  grow upward and never hide under the taskbar) when sentences are long.
- Automatically scales font size down smoothly when text is very dense, and restores base font size on short lines.
- Retains the preceding finalized utterance briefly ("上句保留") during rapid continuous speech so earlier
  translated content never disappears before the viewer finishes reading it.
- Frameless, translucent dark glass card, always-on-top, zero-flicker Win32 click-through toggle (Alt+T).
"""
from __future__ import annotations

import ctypes
import time
from collections import deque
from dataclasses import dataclass
from typing import Deque, Optional

from PySide6.QtCore import QPoint, QRect, Qt, QTimer, Signal
from PySide6.QtGui import (
    QColor,
    QFont,
    QFontMetrics,
    QGuiApplication,
    QPainter,
    QPainterPath,
    QPen,
)
from PySide6.QtWidgets import (
    QFrame,
    QGraphicsDropShadowEffect,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QScrollArea,
    QSizeGrip,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)

from config_manager import ConfigManager, TARGET_LANGUAGES
from pipeline_worker import SubtitleEvent

GWL_EXSTYLE = -20
WS_EX_LAYERED = 0x00080000
WS_EX_TRANSPARENT = 0x00000020


@dataclass
class _HistoryLine:
    record_key: str
    src_text: str
    tgt_text: str
    finalized_at: float


def _weighted_char_len(text: str) -> int:
    """Estimate visual width weight: CJK/fullwidth = 2 units, ASCII/Latin = 1 unit."""
    total = 0
    for ch in text:
        total += 2 if ord(ch) > 255 else 1
    return total


class SubtitleOverlayWindow(QWidget):
    sig_request_show_console = Signal()
    sig_request_toggle_run = Signal()
    sig_click_through_changed = Signal(bool)

    def __init__(self, config_mgr: ConfigManager) -> None:
        super().__init__()
        self.config_mgr = config_mgr
        self._drag_offset: Optional[QPoint] = None
        self._audio_level: float = 0.0
        self._internal_resizing: bool = False

        self._recent_finals: Deque[_HistoryLine] = deque(maxlen=2)
        self._current_key: str = ""
        self._current_src: str = "正在准备监听影视/蓝牙音频或麦克风对话…"
        self._current_tgt: str = "播放视频或开始说话，长句将自动扩容字幕区并智能调节字号"
        self._current_is_partial: bool = False
        self._active_font_size: int = self.config_mgr.settings.overlay_font_size

        self.setWindowTitle("灵译 · 实时悬浮字幕")
        self.setWindowFlags(
            Qt.WindowType.FramelessWindowHint
            | Qt.WindowType.WindowStaysOnTopHint
            | Qt.WindowType.Tool
        )
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
        self.setMinimumSize(480, 128)

        self._build_ui()
        self._restore_geometry()
        self.apply_visual_settings()

        # Timer to gently expire old previous-line context after 11s of silence so overlay stays clean
        self._expire_timer = QTimer(self)
        self._expire_timer.setInterval(2000)
        self._expire_timer.timeout.connect(self._check_prev_line_expiry)
        self._expire_timer.start()

    def _build_ui(self) -> None:
        outer = QVBoxLayout(self)
        outer.setContentsMargins(10, 10, 10, 10)
        outer.setSpacing(0)

        self.card = QWidget(self)
        self.card.setObjectName("OverlayCard")
        card_layout = QVBoxLayout(self.card)
        card_layout.setContentsMargins(18, 10, 18, 10)
        card_layout.setSpacing(5)

        # ---------------- Top Status & Mini-Toolbar ----------------
        top_row = QHBoxLayout()
        top_row.setContentsMargins(0, 0, 0, 0)
        top_row.setSpacing(8)

        self.lbl_pulse = QLabel("●")
        self.lbl_pulse.setStyleSheet("color: #38BDF8; font-size: 13px; font-weight: bold;")
        top_row.addWidget(self.lbl_pulse)

        self.lbl_channel_lang = QLabel("🌐 等待音频输入 · 自动识别多语种")
        self.lbl_channel_lang.setStyleSheet(
            "color: #BAE6FD; background: rgba(56, 189, 248, 0.16); "
            "border: 1px solid rgba(56, 189, 248, 0.32); border-radius: 9px; "
            "padding: 2px 9px; font-size: 12px; font-weight: 600;"
        )
        top_row.addWidget(self.lbl_channel_lang)

        self.lbl_tone = QLabel("🎭 语气感知就绪")
        self.lbl_tone.setStyleSheet(
            "color: #FDE68A; background: rgba(245, 158, 11, 0.16); "
            "border: 1px solid rgba(245, 158, 11, 0.32); border-radius: 9px; "
            "padding: 2px 9px; font-size: 12px; font-weight: 600;"
        )
        top_row.addWidget(self.lbl_tone)

        self.lbl_note = QLabel("")
        self.lbl_note.setStyleSheet(
            "color: #C4B5FD; background: rgba(139, 92, 246, 0.18); "
            "border: 1px solid rgba(139, 92, 246, 0.35); border-radius: 9px; "
            "padding: 2px 9px; font-size: 11px;"
        )
        self.lbl_note.hide()
        top_row.addWidget(self.lbl_note)

        self.lbl_scale_hint = QLabel("")
        self.lbl_scale_hint.setStyleSheet(
            "color: #6EE7B7; background: rgba(16, 185, 129, 0.14); "
            "border: 1px solid rgba(16, 185, 129, 0.28); border-radius: 8px; "
            "padding: 1px 7px; font-size: 11px;"
        )
        self.lbl_scale_hint.hide()
        top_row.addWidget(self.lbl_scale_hint)

        top_row.addStretch(1)

        btn_style = (
            "QPushButton { color: #E2E8F0; background: rgba(255,255,255,0.09); "
            "border: 1px solid rgba(255,255,255,0.16); border-radius: 6px; "
            "padding: 2px 8px; font-size: 12px; font-weight: 600; } "
            "QPushButton:hover { background: rgba(56, 189, 248, 0.30); border-color: #38BDF8; }"
        )

        self.btn_font_down = QPushButton("A-")
        self.btn_font_down.setToolTip("减小基准字幕字号")
        self.btn_font_down.setStyleSheet(btn_style)
        self.btn_font_down.clicked.connect(lambda: self._adjust_font(-2))
        top_row.addWidget(self.btn_font_down)

        self.btn_font_up = QPushButton("A+")
        self.btn_font_up.setToolTip("增大基准字幕字号")
        self.btn_font_up.setStyleSheet(btn_style)
        self.btn_font_up.clicked.connect(lambda: self._adjust_font(2))
        top_row.addWidget(self.btn_font_up)

        self.btn_lock = QPushButton("🖱️ 穿透(Alt+T)")
        self.btn_lock.setToolTip("开启鼠标穿透后可直接点击下方视频窗口，按 Alt+T 随时解锁")
        self.btn_lock.setStyleSheet(btn_style)
        self.btn_lock.clicked.connect(
            lambda: self.set_click_through(not self.config_mgr.settings.overlay_click_through)
        )
        top_row.addWidget(self.btn_lock)

        self.btn_run = QPushButton("⏸ 暂停")
        self.btn_run.setStyleSheet(btn_style)
        self.btn_run.clicked.connect(self.sig_request_toggle_run.emit)
        top_row.addWidget(self.btn_run)

        self.btn_console = QPushButton("🎛️ 主控台")
        self.btn_console.setStyleSheet(btn_style)
        self.btn_console.clicked.connect(self.sig_request_show_console.emit)
        top_row.addWidget(self.btn_console)

        self.btn_hide = QPushButton("✕")
        self.btn_hide.setToolTip("隐藏悬浮字幕窗（可在主控台或托盘重新打开）")
        self.btn_hide.setStyleSheet(btn_style)
        self.btn_hide.clicked.connect(self._hide_overlay)
        top_row.addWidget(self.btn_hide)

        card_layout.addLayout(top_row)

        # ---------------- Scrollable/Expandable Subtitle Content Area ----------------
        self.scroll = QScrollArea(self.card)
        self.scroll.setWidgetResizable(True)
        self.scroll.setFrameShape(QFrame.Shape.NoFrame)
        self.scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.scroll.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        self.scroll.setStyleSheet(
            "QScrollArea { background: transparent; border: none; } "
            "QScrollBar:vertical { background: rgba(255,255,255,0.05); width: 6px; border-radius: 3px; } "
            "QScrollBar::handle:vertical { background: rgba(56,189,248,0.45); border-radius: 3px; min-height: 18px; } "
            "QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical { height: 0px; }"
        )

        self.content_box = QWidget()
        self.content_box.setStyleSheet("background: transparent;")
        self.content_vbox = QVBoxLayout(self.content_box)
        self.content_vbox.setContentsMargins(2, 2, 2, 2)
        self.content_vbox.setSpacing(4)

        # Previous utterance retention block (prevents fast consecutive sentences from wiping unread translations)
        self.prev_container = QWidget(self.content_box)
        prev_lay = QVBoxLayout(self.prev_container)
        prev_lay.setContentsMargins(4, 0, 4, 4)
        prev_lay.setSpacing(2)

        self.lbl_prev_src = QLabel("")
        self.lbl_prev_src.setWordWrap(True)
        self.lbl_prev_src.setAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)
        prev_lay.addWidget(self.lbl_prev_src)

        self.lbl_prev_tgt = QLabel("")
        self.lbl_prev_tgt.setWordWrap(True)
        self.lbl_prev_tgt.setAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)
        prev_lay.addWidget(self.lbl_prev_tgt)

        self.prev_divider = QFrame()
        self.prev_divider.setFrameShape(QFrame.Shape.HLine)
        self.prev_divider.setFixedHeight(1)
        self.prev_divider.setStyleSheet("background-color: rgba(148, 163, 184, 0.22); border: none;")
        prev_lay.addWidget(self.prev_divider)

        self.prev_container.hide()
        self.content_vbox.addWidget(self.prev_container)

        # Current active source speech line
        self.lbl_source = QLabel(self._current_src)
        self.lbl_source.setWordWrap(True)
        self.lbl_source.setAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)
        self.lbl_source.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Minimum)
        src_shadow = QGraphicsDropShadowEffect(self)
        src_shadow.setBlurRadius(8)
        src_shadow.setOffset(0, 1)
        src_shadow.setColor(QColor(0, 0, 0, 225))
        self.lbl_source.setGraphicsEffect(src_shadow)
        self.content_vbox.addWidget(self.lbl_source)

        # Current active translated subtitle line
        self.lbl_target = QLabel(self._current_tgt)
        self.lbl_target.setWordWrap(True)
        self.lbl_target.setAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)
        self.lbl_target.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Minimum)
        tgt_shadow = QGraphicsDropShadowEffect(self)
        tgt_shadow.setBlurRadius(12)
        tgt_shadow.setOffset(0, 2)
        tgt_shadow.setColor(QColor(0, 0, 0, 245))
        self.lbl_target.setGraphicsEffect(tgt_shadow)
        self.content_vbox.addWidget(self.lbl_target)

        self.scroll.setWidget(self.content_box)
        card_layout.addWidget(self.scroll, 1)

        # ---------------- Bottom Lock Hint & Resize Grip ----------------
        grip_row = QHBoxLayout()
        grip_row.setContentsMargins(0, 0, 0, 0)
        self.lbl_lock_hint = QLabel("")
        self.lbl_lock_hint.setStyleSheet("color: rgba(148, 163, 184, 0.85); font-size: 11px;")
        grip_row.addWidget(self.lbl_lock_hint)
        grip_row.addStretch(1)
        self.size_grip = QSizeGrip(self.card)
        self.size_grip.setFixedSize(14, 14)
        grip_row.addWidget(self.size_grip, 0, Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignBottom)
        card_layout.addLayout(grip_row)

        outer.addWidget(self.card)

    def _restore_geometry(self) -> None:
        cfg = self.config_mgr.settings
        screen = QGuiApplication.primaryScreen()
        avail = screen.availableGeometry() if screen else None
        width = max(560, cfg.overlay_width)
        height = 156
        if avail:
            x = cfg.overlay_x if cfg.overlay_x >= 0 else avail.x() + (avail.width() - width) // 2
            y = cfg.overlay_y if cfg.overlay_y >= 0 else avail.y() + avail.height() - height - 42
            self.setGeometry(x, y, width, height)
        else:
            self.resize(width, height)

    def _get_prev_display_line(self) -> Optional[_HistoryLine]:
        cfg = self.config_mgr.settings
        if not cfg.overlay_keep_prev_line or not self._recent_finals:
            return None
        # Find most recent finalized utterance distinct from _current_key
        now = time.time()
        for item in reversed(self._recent_finals):
            if item.record_key != self._current_key and (now - item.finalized_at) <= 11.0:
                return item
        return None

    def _check_prev_line_expiry(self) -> None:
        if (not self.prev_container.isHidden()) and self._get_prev_display_line() is None:
            self._refresh_text_and_adaptive_geometry()

    @staticmethod
    def _measure_wrapped_height(text: str, font: QFont, avail_width: int) -> int:
        if not text:
            return 0
        fm = QFontMetrics(font)
        rect = fm.boundingRect(
            QRect(0, 0, max(200, avail_width), 8000),
            int(Qt.TextFlag.TextWordWrap),
            text,
        )
        return rect.height() + 8

    def _apply_font_stylesheets(self, tgt_size: int) -> None:
        cfg = self.config_mgr.settings
        src_size = max(11, int(round(tgt_size * 0.72)))
        prev_tgt_size = max(12, int(round(tgt_size * 0.82)))
        prev_src_size = max(10, int(round(src_size * 0.88)))

        # Center short single-line captions, left-align multi-line long paragraphs for natural reading!
        is_long = (_weighted_char_len(self._current_tgt) > 56) or (
            "\n" in self._current_tgt
        ) or (not self.prev_container.isHidden())
        align = (
            Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter
            if is_long
            else Qt.AlignmentFlag.AlignCenter
        )
        self.lbl_source.setAlignment(align)
        self.lbl_target.setAlignment(align)

        self.lbl_source.setVisible(cfg.overlay_bilingual)
        self.lbl_prev_src.setVisible(cfg.overlay_bilingual)
        self.lbl_tone.setVisible(cfg.overlay_show_tone_badge)

        self.lbl_source.setStyleSheet(
            f"color: #CBD5E1; font-family: 'Microsoft YaHei UI', 'Segoe UI'; "
            f"font-size: {src_size}px; font-weight: 500; padding: 1px 4px;"
        )
        self.lbl_target.setStyleSheet(
            f"color: #F8FAFC; font-family: 'Microsoft YaHei UI', 'Segoe UI'; "
            f"font-size: {tgt_size}px; font-weight: 700; padding: 2px 4px;"
        )
        self.lbl_prev_src.setStyleSheet(
            f"color: rgba(148, 163, 184, 0.85); font-family: 'Microsoft YaHei UI', 'Segoe UI'; "
            f"font-size: {prev_src_size}px; font-weight: 400; padding: 0px 4px;"
        )
        self.lbl_prev_tgt.setStyleSheet(
            f"color: rgba(226, 232, 240, 0.88); font-family: 'Microsoft YaHei UI', 'Segoe UI'; "
            f"font-size: {prev_tgt_size}px; font-weight: 600; padding: 1px 4px;"
        )

    def _compute_optimal_font_and_height(self) -> tuple[int, int]:
        """
        Calculate optimal font size and window height so ALL text (previous retained line +
        current source + current translation) fits cleanly without folding or clipping.
        """
        cfg = self.config_mgr.settings
        base_size = max(13, min(38, cfg.overlay_font_size))

        screen = QGuiApplication.screenAt(self.geometry().center()) or QGuiApplication.primaryScreen()
        avail_screen = screen.availableGeometry() if screen else QRect(0, 0, 1920, 1040)
        max_pct = max(25, min(70, getattr(cfg, "overlay_max_height_pct", 45)))
        max_win_h = max(190, int(avail_screen.height() * (max_pct / 100.0)))
        min_win_h = 136

        # Available text wrapping width inside outer margins (20) + card margins (36) + padding (20)
        text_width = max(320, self.width() - 82)
        chrome_h = 78  # Top bar + card paddings + bottom grip row

        if not getattr(cfg, "overlay_auto_expand_and_scale", True):
            return base_size, max(min_win_h, self.height())

        # Step 1: Gentle density pre-scaling for long paragraphs so fonts look balanced
        total_weight = _weighted_char_len(self._current_tgt)
        if cfg.overlay_bilingual:
            total_weight += int(_weighted_char_len(self._current_src) * 0.55)
        if not self.prev_container.isHidden():
            total_weight += int(_weighted_char_len(self.lbl_prev_tgt.text()) * 0.65)

        start_size = base_size
        if total_weight > 260:
            start_size = max(13, int(round(base_size * 0.78)))
        elif total_weight > 175:
            start_size = max(14, int(round(base_size * 0.86)))
        elif total_weight > 115:
            start_size = max(14, int(round(base_size * 0.93)))

        min_floor_size = max(12, min(14, base_size - 8))

        chosen_size = start_size
        needed_win_h = min_win_h

        for cand_size in range(start_size, min_floor_size - 1, -1):
            src_sz = max(11, int(round(cand_size * 0.72)))
            prev_tgt_sz = max(12, int(round(cand_size * 0.82)))
            prev_src_sz = max(10, int(round(src_sz * 0.88)))

            f_tgt = QFont("Microsoft YaHei UI")
            f_tgt.setPixelSize(cand_size)
            f_tgt.setBold(True)

            f_src = QFont("Microsoft YaHei UI")
            f_src.setPixelSize(src_sz)

            content_h = self._measure_wrapped_height(self.lbl_target.text(), f_tgt, text_width)
            if cfg.overlay_bilingual:
                content_h += self._measure_wrapped_height(self.lbl_source.text(), f_src, text_width) + 4

            if not self.prev_container.isHidden():
                f_pt = QFont("Microsoft YaHei UI")
                f_pt.setPixelSize(prev_tgt_sz)
                f_pt.setBold(True)
                content_h += self._measure_wrapped_height(self.lbl_prev_tgt.text(), f_pt, text_width) + 10
                if cfg.overlay_bilingual:
                    f_ps = QFont("Microsoft YaHei UI")
                    f_ps.setPixelSize(prev_src_sz)
                    content_h += self._measure_wrapped_height(self.lbl_prev_src.text(), f_ps, text_width) + 2

            cand_win_h = max(min_win_h, content_h + chrome_h)
            chosen_size = cand_size
            needed_win_h = cand_win_h
            if cand_win_h <= max_win_h:
                break

        final_win_h = min(max_win_h, max(min_win_h, needed_win_h))
        return chosen_size, final_win_h

    def _refresh_text_and_adaptive_geometry(self) -> None:
        cfg = self.config_mgr.settings

        # Update previous-utterance block
        prev_item = self._get_prev_display_line()
        if prev_item is not None:
            self.lbl_prev_src.setText(f"上句: {prev_item.src_text}")
            self.lbl_prev_tgt.setText(prev_item.tgt_text)
            self.prev_container.show()
        else:
            self.prev_container.hide()

        # Update current active labels
        if self._current_is_partial:
            self.lbl_source.setText(f"{self._current_src} ▍")
            self.lbl_target.setText(f"{self._current_tgt} …")
        else:
            self.lbl_source.setText(self._current_src)
            self.lbl_target.setText(self._current_tgt)

        opt_font_size, target_h = self._compute_optimal_font_and_height()
        self._active_font_size = opt_font_size
        self._apply_font_stylesheets(opt_font_size)

        if opt_font_size < cfg.overlay_font_size:
            self.lbl_scale_hint.setText(f"🔍 长句自适应 {opt_font_size}px")
            self.lbl_scale_hint.show()
        else:
            self.lbl_scale_hint.hide()

        # Resize window height smoothly, anchoring bottom edge when positioned in lower half of screen!
        if getattr(cfg, "overlay_auto_expand_and_scale", True) and abs(self.height() - target_h) >= 4:
            geo = self.geometry()
            screen = QGuiApplication.screenAt(geo.center()) or QGuiApplication.primaryScreen()
            avail = screen.availableGeometry() if screen else QRect(0, 0, 1920, 1040)

            anchor_bottom = geo.center().y() > (avail.y() + avail.height() * 0.42)
            if anchor_bottom:
                bottom_y = geo.y() + geo.height()
                new_y = max(avail.y() + 8, bottom_y - target_h)
            else:
                new_y = min(avail.y() + avail.height() - target_h - 8, geo.y())

            self._internal_resizing = True
            try:
                self.setGeometry(geo.x(), new_y, geo.width(), target_h)
            finally:
                self._internal_resizing = False

        # Ensure scroll area always shows latest bottom lines if ultra-long monologue exceeds max_win_h
        QTimer.singleShot(
            10,
            lambda: self.scroll.verticalScrollBar().setValue(
                self.scroll.verticalScrollBar().maximum()
            ),
        )
        self.update()

    def apply_visual_settings(self) -> None:
        self._refresh_text_and_adaptive_geometry()

    def set_running_state(self, running: bool) -> None:
        if running:
            self.btn_run.setText("⏸ 暂停")
            self.lbl_pulse.setStyleSheet("color: #22C55E; font-size: 13px; font-weight: bold;")
        else:
            self.btn_run.setText("▶ 继续")
            self.lbl_pulse.setStyleSheet("color: #94A3B8; font-size: 13px; font-weight: bold;")

    def update_audio_level(self, channel: str, level: float) -> None:
        self._audio_level = level
        if level > 0.16:
            self.lbl_pulse.setStyleSheet("color: #38BDF8; font-size: 14px; font-weight: bold;")
        elif level > 0.04:
            self.lbl_pulse.setStyleSheet("color: #22C55E; font-size: 13px; font-weight: bold;")

    def update_subtitle(self, ev: SubtitleEvent) -> None:
        cfg = self.config_mgr.settings
        ch_icon = "🎬 影视/内录" if ev.channel == "media" else "🎙️ 麦克风"
        tgt_label = TARGET_LANGUAGES.get(cfg.target_lang, cfg.target_lang).split(" ")[0]
        self.lbl_channel_lang.setText(f"{ch_icon} · {ev.lang_label} → {tgt_label}")

        self.lbl_tone.setText(f"🎭 {ev.tone_badge}")
        if ev.refinement_note:
            self.lbl_note.setText(ev.refinement_note)
            self.lbl_note.show()
        else:
            self.lbl_note.hide()

        display_src = ev.corrected_src_text or ev.source_text
        if ev.corrected_src_text and ev.is_final:
            src_formatted = f"{ev.corrected_src_text}  (同音纠偏)"
        else:
            src_formatted = display_src

        self._current_key = ev.record_key
        self._current_src = src_formatted
        self._current_tgt = ev.translated_text
        self._current_is_partial = not ev.is_final

        if ev.is_final:
            # Update or append into _recent_finals buffer
            updated_existing = False
            for item in self._recent_finals:
                if item.record_key == ev.record_key:
                    item.src_text = display_src
                    item.tgt_text = ev.translated_text
                    item.finalized_at = time.time()
                    updated_existing = True
                    break
            if not updated_existing:
                self._recent_finals.append(
                    _HistoryLine(
                        record_key=ev.record_key,
                        src_text=display_src,
                        tgt_text=ev.translated_text,
                        finalized_at=time.time(),
                    )
                )

        self._refresh_text_and_adaptive_geometry()

    def set_click_through(self, enabled: bool) -> None:
        self.config_mgr.settings.overlay_click_through = enabled
        self.config_mgr.save()
        self._apply_win32_click_through(enabled)

        for btn in (
            self.btn_font_down,
            self.btn_font_up,
            self.btn_lock,
            self.btn_run,
            self.btn_console,
            self.btn_hide,
        ):
            btn.setVisible(not enabled)
        self.size_grip.setVisible(not enabled)

        if enabled:
            self.lbl_lock_hint.setText("🔒 鼠标穿透已开启（按 Alt+T 或在主控台解锁）")
        else:
            self.lbl_lock_hint.setText("")
        self.sig_click_through_changed.emit(enabled)
        self.update()

    def _apply_win32_click_through(self, enabled: bool) -> None:
        try:
            hwnd = int(self.winId())
            user32 = ctypes.windll.user32
            ex_style = user32.GetWindowLongW(hwnd, GWL_EXSTYLE)
            if enabled:
                new_style = ex_style | WS_EX_LAYERED | WS_EX_TRANSPARENT
            else:
                new_style = (ex_style | WS_EX_LAYERED) & (~WS_EX_TRANSPARENT)
            user32.SetWindowLongW(hwnd, GWL_EXSTYLE, new_style)
        except Exception:
            pass

    def showEvent(self, event) -> None:
        super().showEvent(event)
        if self.config_mgr.settings.overlay_click_through:
            self._apply_win32_click_through(True)
        self._refresh_text_and_adaptive_geometry()

    def _adjust_font(self, delta: int) -> None:
        cfg = self.config_mgr.settings
        cfg.overlay_font_size = max(13, min(38, cfg.overlay_font_size + delta))
        self.config_mgr.save()
        self.apply_visual_settings()

    def _hide_overlay(self) -> None:
        self.config_mgr.settings.show_overlay = False
        self.config_mgr.save()
        self.hide()

    def paintEvent(self, event) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        rect = self.card.geometry()
        alpha = int(max(0.25, min(0.98, self.config_mgr.settings.overlay_opacity)) * 255)

        path = QPainterPath()
        path.addRoundedRect(rect, 16, 16)
        painter.fillPath(path, QColor(11, 16, 28, alpha))

        border_color = (
            QColor(56, 189, 248, 70)
            if self.config_mgr.settings.overlay_click_through
            else QColor(56, 189, 248, 145)
        )
        pen = QPen(border_color, 1.4)
        painter.setPen(pen)
        painter.drawPath(path)

    def mousePressEvent(self, event) -> None:
        if event.button() == Qt.MouseButton.LeftButton and not self.config_mgr.settings.overlay_click_through:
            self._drag_offset = event.globalPosition().toPoint() - self.frameGeometry().topLeft()
            event.accept()

    def mouseMoveEvent(self, event) -> None:
        if self._drag_offset is not None and (event.buttons() & Qt.MouseButton.LeftButton):
            self.move(event.globalPosition().toPoint() - self._drag_offset)
            event.accept()

    def mouseReleaseEvent(self, event) -> None:
        if self._drag_offset is not None:
            self._drag_offset = None
            geo = self.geometry()
            self.config_mgr.settings.overlay_x = geo.x()
            self.config_mgr.settings.overlay_y = geo.y()
            self.config_mgr.settings.overlay_width = geo.width()
            self.config_mgr.save()

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        if self.isVisible() and not self._internal_resizing:
            if event.size().width() != event.oldSize().width():
                self.config_mgr.settings.overlay_width = self.width()
                self._refresh_text_and_adaptive_geometry()
