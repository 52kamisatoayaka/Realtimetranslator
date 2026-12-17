# -*- coding: utf-8 -*-
"""
Main Control Console Window, System Tray Manager, Global Hotkey Filter, and Transcript Exporter.
"""
from __future__ import annotations

import ctypes
from ctypes import wintypes
import datetime
import html
import threading
from pathlib import Path
from typing import Dict, List, Optional

from PySide6.QtCore import QAbstractNativeEventFilter, QByteArray, Qt, Signal
from PySide6.QtGui import QAction, QColor, QFont, QGuiApplication, QIcon, QPainter, QPixmap
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QFileDialog,
    QFormLayout,
    QFrame,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMainWindow,
    QMenu,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QSlider,
    QSplitter,
    QSystemTrayIcon,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from audio_capture import AudioCaptureManager, AudioDeviceItem
from config_manager import ConfigManager, LLM_PRESETS, SOURCE_LANGUAGES, TARGET_LANGUAGES
from paths import APP_ROOT, ASSETS_DIR, EXPORTS_DIR
from pipeline_worker import SubtitleEvent, TranslationPipelineController
from ui_overlay import SubtitleOverlayWindow

WM_HOTKEY = 0x0312
MOD_ALT = 0x0001
MOD_NOREPEAT = 0x4000
HOTKEY_ID_CLICK_THROUGH = 9101   # Alt + T
HOTKEY_ID_TOGGLE_RUN = 9102      # Alt + R
VK_T = 0x54
VK_R = 0x52


def create_app_icon() -> QIcon:
    """Load assets/app_icon.ico if present, otherwise render a crisp vector icon dynamically."""
    ico_path = ASSETS_DIR / "app_icon.ico"
    if ico_path.exists():
        return QIcon(str(ico_path))
    pix = QPixmap(64, 64)
    pix.fill(Qt.GlobalColor.transparent)
    p = QPainter(pix)
    p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
    p.setBrush(QColor("#0EA5E9"))
    p.setPen(Qt.PenStyle.NoPen)
    p.drawRoundedRect(4, 4, 56, 56, 16, 16)
    p.setPen(QColor("#FFFFFF"))
    font = QFont("Microsoft YaHei UI", 22, QFont.Weight.Bold)
    p.setFont(font)
    p.drawText(pix.rect(), Qt.AlignmentFlag.AlignCenter, "译")
    p.end()
    return QIcon(pix)


def _format_srt_timestamp(seconds: float) -> str:
    ms_total = max(0, int(round(seconds * 1000)))
    hrs = ms_total // 3600000
    ms_total %= 3600000
    mins = ms_total // 60000
    ms_total %= 60000
    secs = ms_total // 1000
    ms = ms_total % 1000
    return f"{hrs:02d}:{mins:02d}:{secs:02d},{ms:03d}"


class WinGlobalHotkeyFilter(QAbstractNativeEventFilter):
    """Listens for system-wide Alt+T (click-through toggle) and Alt+R (start/stop capture)."""

    def __init__(self, on_toggle_click_through, on_toggle_run) -> None:
        super().__init__()
        self.on_toggle_click_through = on_toggle_click_through
        self.on_toggle_run = on_toggle_run

    def nativeEventFilter(self, eventType: QByteArray | bytes, message: int):
        if eventType in (b"windows_generic_MSG", b"windows_dispatcher_MSG"):
            try:
                msg = wintypes.MSG.from_address(int(message))
                if msg.message == WM_HOTKEY:
                    if msg.wParam == HOTKEY_ID_CLICK_THROUGH:
                        self.on_toggle_click_through()
                        return True, 0
                    if msg.wParam == HOTKEY_ID_TOGGLE_RUN:
                        self.on_toggle_run()
                        return True, 0
            except Exception:
                pass
        return False, 0


class UtteranceCardWidget(QFrame):
    """Single bilingual dialogue / movie subtitle card in the rolling timeline."""

    def __init__(self, ev: SubtitleEvent, parent=None) -> None:
        super().__init__(parent)
        self.event_data = ev
        self.setObjectName("UtteranceCard")
        layout = QVBoxLayout(self)
        layout.setContentsMargins(14, 10, 14, 10)
        layout.setSpacing(5)

        header = QHBoxLayout()
        header.setSpacing(8)
        self.lbl_meta = QLabel()
        self.lbl_meta.setStyleSheet("color: #94A3B8; font-size: 12px;")
        header.addWidget(self.lbl_meta)

        self.lbl_tone = QLabel()
        self.lbl_tone.setStyleSheet(
            "color: #FDE68A; background: rgba(245, 158, 11, 0.14); "
            "border: 1px solid rgba(245, 158, 11, 0.30); border-radius: 6px; "
            "padding: 1px 7px; font-size: 11px; font-weight: 600;"
        )
        header.addWidget(self.lbl_tone)

        self.lbl_note = QLabel()
        self.lbl_note.setStyleSheet(
            "color: #C4B5FD; background: rgba(139, 92, 246, 0.16); "
            "border: 1px solid rgba(139, 92, 246, 0.32); border-radius: 6px; "
            "padding: 1px 7px; font-size: 11px;"
        )
        header.addWidget(self.lbl_note)
        header.addStretch(1)

        self.lbl_perf = QLabel()
        self.lbl_perf.setStyleSheet("color: #64748B; font-size: 11px;")
        header.addWidget(self.lbl_perf)
        layout.addLayout(header)

        self.lbl_src = QLabel()
        self.lbl_src.setWordWrap(True)
        self.lbl_src.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self.lbl_src.setStyleSheet("color: #CBD5E1; font-size: 13px;")
        layout.addWidget(self.lbl_src)

        self.lbl_tgt = QLabel()
        self.lbl_tgt.setWordWrap(True)
        self.lbl_tgt.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self.lbl_tgt.setStyleSheet("color: #F8FAFC; font-size: 16px; font-weight: 700;")
        layout.addWidget(self.lbl_tgt)

        self.refresh_from_event(ev)

    def refresh_from_event(self, ev: SubtitleEvent) -> None:
        self.event_data = ev
        dt_str = datetime.datetime.fromtimestamp(ev.timestamp).strftime("%H:%M:%S")
        ch_badge = "🎬 影视/蓝牙内录" if ev.channel == "media" else "🎙️ 麦克风对话"
        state_str = "" if ev.is_final else " · 实时听写中…"
        self.lbl_meta.setText(f"[{dt_str}]  {ch_badge}  |  识别语种: {ev.lang_label}{state_str}")
        self.lbl_tone.setText(f"🎭 {ev.tone_badge}")

        if ev.refinement_note:
            self.lbl_note.setText(ev.refinement_note)
            self.lbl_note.show()
        else:
            self.lbl_note.hide()

        self.lbl_perf.setText(ev.engine_summary)

        if ev.corrected_src_text:
            self.lbl_src.setText(
                f"{ev.corrected_src_text}   (原听写: {ev.source_text})"
            )
        else:
            suffix = " ▍" if not ev.is_final else ""
            self.lbl_src.setText(f"{ev.source_text}{suffix}")

        tgt_suffix = " …" if not ev.is_final else ""
        self.lbl_tgt.setText(f"{ev.translated_text}{tgt_suffix}")

        border_col = "#38BDF8" if not ev.is_final else ("#8B5CF6" if ev.is_llm_refined else "#1E293B")
        self.setStyleSheet(
            f"QFrame#UtteranceCard {{ background: #131C31; border: 1px solid {border_col}; border-radius: 10px; }}"
        )


class MainConsoleWindow(QMainWindow):
    sig_llm_test_result = Signal(bool, str)

    def __init__(
        self,
        config_mgr: ConfigManager,
        pipeline: TranslationPipelineController,
        overlay: SubtitleOverlayWindow,
    ) -> None:
        super().__init__()
        self.config_mgr = config_mgr
        self.pipeline = pipeline
        self.overlay = overlay

        self._cards: Dict[str, UtteranceCardWidget] = {}
        self._ordered_keys: List[str] = []
        self._loopback_devs: List[AudioDeviceItem] = []
        self._mic_devs: List[AudioDeviceItem] = []
        self._force_quit = False
        self._session_start_ts: Optional[float] = None

        self.setWindowTitle("灵译 · 实时智能翻译系统 (对话同传 & 影视双语字幕)")
        self.setWindowIcon(create_app_icon())
        self.resize(1160, 740)
        self.setMinimumSize(940, 620)

        self._apply_global_stylesheet()
        self._build_layout()
        self._setup_tray()
        self._register_global_hotkeys()
        self._wire_signals()

        self.refresh_audio_devices(initial=True)
        self._sync_ui_from_settings()

        if self.config_mgr.settings.show_overlay:
            self.overlay.show()

    def _apply_global_stylesheet(self) -> None:
        self.setStyleSheet(
            """
            QMainWindow, QWidget#CentralRoot {
                background-color: #0B1120;
                color: #E2E8F0;
                font-family: 'Microsoft YaHei UI', 'Segoe UI';
                font-size: 13px;
            }
            QGroupBox {
                background-color: #111827;
                border: 1px solid #1E293B;
                border-radius: 10px;
                margin-top: 12px;
                padding: 14px 12px 12px 12px;
                font-weight: 600;
                color: #93C5FD;
            }
            QGroupBox::title {
                subcontrol-origin: margin;
                left: 12px;
                padding: 0 6px;
            }
            QTabWidget::pane {
                border: 1px solid #1E293B;
                border-radius: 10px;
                background-color: #0F172A;
            }
            QTabBar::tab {
                background: #131C31;
                color: #94A3B8;
                padding: 8px 14px;
                margin-right: 4px;
                border-top-left-radius: 8px;
                border-top-right-radius: 8px;
                font-weight: 600;
            }
            QTabBar::tab:selected {
                background: #0284C7;
                color: #FFFFFF;
            }
            QComboBox, QLineEdit {
                background-color: #1E293B;
                color: #F8FAFC;
                border: 1px solid #334155;
                border-radius: 7px;
                padding: 6px 10px;
                min-height: 20px;
            }
            QComboBox:hover, QLineEdit:focus {
                border-color: #38BDF8;
            }
            QComboBox QAbstractItemView {
                background-color: #1E293B;
                color: #F8FAFC;
                selection-background-color: #0284C7;
            }
            QPushButton {
                background-color: #1E293B;
                color: #E2E8F0;
                border: 1px solid #334155;
                border-radius: 7px;
                padding: 7px 13px;
                font-weight: 600;
            }
            QPushButton:hover {
                background-color: #334155;
                border-color: #38BDF8;
            }
            QPushButton#PrimaryStartBtn {
                background-color: #0284C7;
                color: #FFFFFF;
                border: none;
                border-radius: 9px;
                padding: 10px 22px;
                font-size: 15px;
                font-weight: 700;
            }
            QPushButton#PrimaryStartBtn:hover {
                background-color: #0369A1;
            }
            QPushButton#StopActiveBtn {
                background-color: #DC2626;
                color: #FFFFFF;
                border: none;
                border-radius: 9px;
                padding: 10px 22px;
                font-size: 15px;
                font-weight: 700;
            }
            QCheckBox {
                spacing: 8px;
                color: #E2E8F0;
            }
            QProgressBar {
                background-color: #1E293B;
                border: 1px solid #334155;
                border-radius: 5px;
                height: 10px;
                text-align: center;
            }
            QProgressBar::chunk {
                background-color: #38BDF8;
                border-radius: 4px;
            }
            QScrollArea {
                border: none;
                background-color: transparent;
            }
            """
        )

    def _build_layout(self) -> None:
        central = QWidget(self)
        central.setObjectName("CentralRoot")
        self.setCentralWidget(central)
        root_vbox = QVBoxLayout(central)
        root_vbox.setContentsMargins(16, 14, 16, 10)
        root_vbox.setSpacing(12)

        # ---------------- Top Hero Control Bar ----------------
        hero = QFrame()
        hero.setStyleSheet(
            "QFrame { background: #131C31; border: 1px solid #1E293B; border-radius: 12px; }"
        )
        hero_row = QHBoxLayout(hero)
        hero_row.setContentsMargins(16, 12, 16, 12)
        hero_row.setSpacing(14)

        title_col = QVBoxLayout()
        title_col.setSpacing(3)
        lbl_title = QLabel("灵译 · 实时智能翻译系统")
        lbl_title.setStyleSheet("color: #F8FAFC; font-size: 18px; font-weight: 800; border: none;")
        lbl_sub = QLabel("自动语种识别 · 声学语气纠偏 · 上下文语境消歧 · 蓝牙/影视内录与麦克风同传")
        lbl_sub.setStyleSheet("color: #94A3B8; font-size: 12px; border: none;")
        title_col.addWidget(lbl_title)
        title_col.addWidget(lbl_sub)
        hero_row.addLayout(title_col)

        hero_row.addStretch(1)

        # Dual VU Level Meters
        meter_col = QVBoxLayout()
        meter_col.setSpacing(4)
        m1_row = QHBoxLayout()
        lbl_m1 = QLabel("🎬 内录/蓝牙:")
        lbl_m1.setStyleSheet("color: #94A3B8; font-size: 11px; border: none;")
        self.bar_media_level = QProgressBar()
        self.bar_media_level.setRange(0, 100)
        self.bar_media_level.setValue(0)
        self.bar_media_level.setTextVisible(False)
        self.bar_media_level.setFixedWidth(115)
        m1_row.addWidget(lbl_m1)
        m1_row.addWidget(self.bar_media_level)
        meter_col.addLayout(m1_row)

        m2_row = QHBoxLayout()
        lbl_m2 = QLabel("🎙️ 麦克风:    ")
        lbl_m2.setStyleSheet("color: #94A3B8; font-size: 11px; border: none;")
        self.bar_mic_level = QProgressBar()
        self.bar_mic_level.setRange(0, 100)
        self.bar_mic_level.setValue(0)
        self.bar_mic_level.setTextVisible(False)
        self.bar_mic_level.setFixedWidth(115)
        m2_row.addWidget(lbl_m2)
        m2_row.addWidget(self.bar_mic_level)
        meter_col.addLayout(m2_row)
        hero_row.addLayout(meter_col)

        self.btn_toggle_overlay = QPushButton("💬 悬浮字幕窗")
        self.btn_toggle_overlay.clicked.connect(self._toggle_overlay_visibility)
        hero_row.addWidget(self.btn_toggle_overlay)

        self.btn_toggle_lock = QPushButton("🖱️ 鼠标穿透 (Alt+T)")
        self.btn_toggle_lock.clicked.connect(self._toggle_click_through)
        hero_row.addWidget(self.btn_toggle_lock)

        self.btn_start_stop = QPushButton("▶ 开始实时翻译 (Alt+R)")
        self.btn_start_stop.setObjectName("PrimaryStartBtn")
        self.btn_start_stop.clicked.connect(self._toggle_pipeline_running)
        hero_row.addWidget(self.btn_start_stop)

        root_vbox.addWidget(hero)

        # ---------------- Main Splitter: Left Settings + Right Timeline ----------------
        splitter = QSplitter(Qt.Orientation.Horizontal)
        splitter.setHandleWidth(10)

        self.tabs = QTabWidget()
        self.tabs.setMinimumWidth(405)
        self.tabs.setMaximumWidth(490)
        self.tabs.addTab(self._build_tab_audio_lang(), "🎧 音频与语言")
        self.tabs.addTab(self._build_tab_context_tone(), "🧠 语境与语气纠偏")
        self.tabs.addTab(self._build_tab_overlay_style(), "🎨 悬浮字幕外观")
        splitter.addWidget(self.tabs)

        # Right side: Live Dialogue & Movie Subtitle Stream
        right_panel = QFrame()
        right_panel.setStyleSheet(
            "QFrame { background: #0F172A; border: 1px solid #1E293B; border-radius: 12px; }"
        )
        right_vbox = QVBoxLayout(right_panel)
        right_vbox.setContentsMargins(14, 12, 14, 12)
        right_vbox.setSpacing(10)

        stream_bar = QHBoxLayout()
        lbl_stream_title = QLabel("📜 实时对话与影视翻译流（上下文记忆窗口自动滚动）")
        lbl_stream_title.setStyleSheet("color: #BAE6FD; font-weight: 700; font-size: 14px; border: none;")
        stream_bar.addWidget(lbl_stream_title)
        stream_bar.addStretch(1)

        btn_export_txt = QPushButton("💾 导出文本 (.txt)")
        btn_export_txt.clicked.connect(self._export_txt)
        stream_bar.addWidget(btn_export_txt)

        btn_export_srt = QPushButton("🎬 导出字幕 (.srt)")
        btn_export_srt.clicked.connect(self._export_srt)
        stream_bar.addWidget(btn_export_srt)

        btn_copy_all = QPushButton("📋 复制全部")
        btn_copy_all.clicked.connect(self._copy_all_records)
        stream_bar.addWidget(btn_copy_all)

        btn_clear = QPushButton("🧹 清空记录与上文")
        btn_clear.clicked.connect(self._clear_records)
        stream_bar.addWidget(btn_clear)
        right_vbox.addLayout(stream_bar)

        self.scroll_area = QScrollArea()
        self.scroll_area.setWidgetResizable(True)
        self.cards_container = QWidget()
        self.cards_container.setStyleSheet("background: transparent; border: none;")
        self.cards_layout = QVBoxLayout(self.cards_container)
        self.cards_layout.setContentsMargins(4, 4, 8, 4)
        self.cards_layout.setSpacing(10)

        self.lbl_empty_hint = QLabel(
            "💡 使用提示：\n"
            "1. 看电影/刷视频/听外语直播：选择【🎬 影视/系统内录】，蓝牙耳机、外接音响和扬声器均可直接内录识别，支持自动检测设备插拔切换。\n"
            "2. 真人面对面交流：选择【🎙️ 麦克风实时对话】；跨国语音/视频会议：选择【🔄 双向同传 (系统内录+麦克风)】。\n"
            "3. 点击右上角【▶ 开始实时翻译】后，置顶悬浮字幕条将实时展示结合上下文与说话人语气的双语译文。"
        )
        self.lbl_empty_hint.setWordWrap(True)
        self.lbl_empty_hint.setStyleSheet(
            "color: #94A3B8; background: rgba(30, 41, 59, 0.45); "
            "border: 1px dashed #334155; border-radius: 10px; padding: 18px; line-height: 1.6;"
        )
        self.cards_layout.addWidget(self.lbl_empty_hint)
        self.cards_layout.addStretch(1)

        self.scroll_area.setWidget(self.cards_container)
        right_vbox.addWidget(self.scroll_area, 1)

        splitter.addWidget(right_panel)
        splitter.setStretchFactor(0, 0)
        splitter.setStretchFactor(1, 1)
        root_vbox.addWidget(splitter, 1)

        # ---------------- Bottom Status Bar ----------------
        status_row = QHBoxLayout()
        self.lbl_status = QLabel("就绪 · 点击“开始实时翻译”即可启动监听")
        self.lbl_status.setStyleSheet("color: #38BDF8; font-size: 12px;")
        status_row.addWidget(self.lbl_status)
        status_row.addStretch(1)
        lbl_dir = QLabel(f"📁 程序运行目录: {APP_ROOT}")
        lbl_dir.setStyleSheet("color: #64748B; font-size: 11px;")
        status_row.addWidget(lbl_dir)
        root_vbox.addLayout(status_row)

    def _build_tab_audio_lang(self) -> QWidget:
        page = QWidget()
        vbox = QVBoxLayout(page)
        vbox.setContentsMargins(12, 12, 12, 12)
        vbox.setSpacing(10)

        grp_audio = QGroupBox("音频源与蓝牙/外接设备捕获")
        form_a = QFormLayout(grp_audio)
        form_a.setSpacing(9)

        self.cmb_mode = QComboBox()
        self.cmb_mode.addItem("🎬 影视/系统声音 (蓝牙耳机/扬声器内录)", "loopback")
        self.cmb_mode.addItem("🎙️ 麦克风实时对话 (含蓝牙通话麦/外接麦)", "mic")
        self.cmb_mode.addItem("🔄 双向同传 (系统内录 + 麦克风同时识别)", "dual")
        self.cmb_mode.currentIndexChanged.connect(self._on_audio_setting_changed)
        form_a.addRow("监听模式:", self.cmb_mode)

        self.cmb_loopback = QComboBox()
        self.cmb_loopback.currentIndexChanged.connect(self._on_audio_setting_changed)
        form_a.addRow("播放/蓝牙内录:", self.cmb_loopback)

        self.cmb_mic = QComboBox()
        self.cmb_mic.currentIndexChanged.connect(self._on_audio_setting_changed)
        form_a.addRow("麦克风输入:", self.cmb_mic)

        btn_refresh_dev = QPushButton("🔄 刷新蓝牙与外接音频设备列表")
        btn_refresh_dev.clicked.connect(lambda: self.refresh_audio_devices(initial=False))
        form_a.addRow("", btn_refresh_dev)

        sens_row = QHBoxLayout()
        self.sld_vad = QSlider(Qt.Orientation.Horizontal)
        self.sld_vad.setRange(15, 90)
        self.sld_vad.valueChanged.connect(self._on_vad_slider_changed)
        self.lbl_vad_val = QLabel("55%")
        self.lbl_vad_val.setFixedWidth(38)
        sens_row.addWidget(self.sld_vad)
        sens_row.addWidget(self.lbl_vad_val)
        form_a.addRow("拾音灵敏度:", sens_row)

        self.chk_partials = QCheckBox("开启说话中途毫秒级流式预显 (边说边出字幕)")
        self.chk_partials.toggled.connect(self._on_general_setting_changed)
        form_a.addRow("", self.chk_partials)

        vbox.addWidget(grp_audio)

        grp_lang = QGroupBox("多语种自动识别与语音引擎")
        form_l = QFormLayout(grp_lang)
        form_l.setSpacing(9)

        self.cmb_src_lang = QComboBox()
        for code, label in SOURCE_LANGUAGES.items():
            self.cmb_src_lang.addItem(label, code)
        self.cmb_src_lang.currentIndexChanged.connect(self._on_general_setting_changed)
        form_l.addRow("说话/影视语言:", self.cmb_src_lang)

        self.cmb_tgt_lang = QComboBox()
        for code, label in TARGET_LANGUAGES.items():
            self.cmb_tgt_lang.addItem(label, code)
        self.cmb_tgt_lang.currentIndexChanged.connect(self._on_general_setting_changed)
        form_l.addRow("翻译目标语言:", self.cmb_tgt_lang)

        self.cmb_asr_engine = QComboBox()
        self.cmb_asr_engine.addItem("⚡ 智能双擎 (推荐·极速识别+声学语气+99语种路由)", "auto_hybrid")
        self.cmb_asr_engine.addItem("🎭 SenseVoice 极速+原生声学语气引擎 (中/英/日/韩/粤)", "sense_voice")
        self.cmb_asr_engine.addItem("🌍 Whisper 全球99语种引擎 (支持法/德/西/俄/泰/阿等)", "whisper")
        self.cmb_asr_engine.currentIndexChanged.connect(self._on_general_setting_changed)
        form_l.addRow("识别引擎:", self.cmb_asr_engine)

        self.chk_gpu = QCheckBox("启用 NVIDIA RTX GPU 硬件加速 (Faster-Whisper)")
        self.chk_gpu.toggled.connect(self._on_general_setting_changed)
        form_l.addRow("", self.chk_gpu)

        self.btn_dl_whisper = QPushButton("⬇️ 下载 99国小语种高精度 GPU 模型 (ModelScope国内源)")
        self.btn_dl_whisper.clicked.connect(self._on_click_download_99lang)
        form_l.addRow("", self.btn_dl_whisper)
        self._refresh_whisper_btn_state()

        vbox.addWidget(grp_lang)
        vbox.addStretch(1)
        return page

    def _build_tab_context_tone(self) -> QWidget:
        page = QWidget()
        vbox = QVBoxLayout(page)
        vbox.setContentsMargins(12, 12, 12, 12)
        vbox.setSpacing(10)

        grp_smart = QGroupBox("上下文关联与声学语气分析 (免 Key 默认生效)")
        sv = QVBoxLayout(grp_smart)
        sv.setSpacing(8)

        self.chk_ctx_pack = QCheckBox("开启上下文滑动窗口关联 (自动结合上文消解代词、省略主语与多义词)")
        self.chk_ctx_pack.toggled.connect(self._on_general_setting_changed)
        sv.addWidget(self.chk_ctx_pack)

        self.chk_tone = QCheckBox("开启声学语气与语调偏差识别 (识别激动/愉悦/笑声/句末升调疑问/反讽语气)")
        self.chk_tone.toggled.connect(self._on_general_setting_changed)
        sv.addWidget(self.chk_tone)

        lbl_explain = QLabel(
            "说明：即使不配置大模型 API Key，系统也会自动通过人声基频语调 + SenseVoice 声学情绪特征 + "
            "双句上下文打包神经网络翻译，实时修正无问号升调疑问句、反语及代词指代。"
        )
        lbl_explain.setWordWrap(True)
        lbl_explain.setStyleSheet("color: #94A3B8; font-size: 11px;")
        sv.addWidget(lbl_explain)
        vbox.addWidget(grp_smart)

        grp_llm = QGroupBox("大模型深度语境 + 语气偏差 + 同音错词二次精修 (可选增强)")
        form_m = QFormLayout(grp_llm)
        form_m.setSpacing(9)

        self.chk_enable_llm = QCheckBox("启用大模型深度上下文与语气精修")
        self.chk_enable_llm.toggled.connect(self._on_general_setting_changed)
        form_m.addRow("", self.chk_enable_llm)

        self.cmb_llm_preset = QComboBox()
        for preset_name in LLM_PRESETS.keys():
            self.cmb_llm_preset.addItem(preset_name, preset_name)
        self.cmb_llm_preset.currentIndexChanged.connect(self._on_llm_preset_selected)
        form_m.addRow("服务商预设:", self.cmb_llm_preset)

        self.edt_llm_url = QLineEdit()
        self.edt_llm_url.setPlaceholderText("https://api.deepseek.com/v1")
        self.edt_llm_url.editingFinished.connect(self._on_general_setting_changed)
        form_m.addRow("API 地址:", self.edt_llm_url)

        self.edt_llm_model = QLineEdit()
        self.edt_llm_model.setPlaceholderText("deepseek-chat")
        self.edt_llm_model.editingFinished.connect(self._on_general_setting_changed)
        form_m.addRow("模型名称:", self.edt_llm_model)

        key_row = QHBoxLayout()
        self.edt_llm_key = QLineEdit()
        self.edt_llm_key.setEchoMode(QLineEdit.EchoMode.Password)
        self.edt_llm_key.setPlaceholderText("填入对应平台 API Key（本地 Ollama 无需填写）")
        self.edt_llm_key.textChanged.connect(self._on_general_setting_changed)
        btn_show_key = QPushButton("👁")
        btn_show_key.setFixedWidth(36)
        btn_show_key.setCheckable(True)
        btn_show_key.toggled.connect(
            lambda checked: self.edt_llm_key.setEchoMode(
                QLineEdit.EchoMode.Normal if checked else QLineEdit.EchoMode.Password
            )
        )
        key_row.addWidget(self.edt_llm_key)
        key_row.addWidget(btn_show_key)
        form_m.addRow("API Key:", key_row)

        self.btn_test_llm = QPushButton("⚡ 测试大模型连接延迟")
        self.btn_test_llm.clicked.connect(self._on_test_llm)
        form_m.addRow("", self.btn_test_llm)

        vbox.addWidget(grp_llm)
        vbox.addStretch(1)
        return page

    def _build_tab_overlay_style(self) -> QWidget:
        page = QWidget()
        vbox = QVBoxLayout(page)
        vbox.setContentsMargins(12, 12, 12, 12)
        vbox.setSpacing(10)

        grp_ov = QGroupBox("置顶双语悬浮字幕窗设置")
        form_o = QFormLayout(grp_ov)
        form_o.setSpacing(11)

        font_row = QHBoxLayout()
        self.sld_font = QSlider(Qt.Orientation.Horizontal)
        self.sld_font.setRange(14, 36)
        self.sld_font.valueChanged.connect(self._on_overlay_style_changed)
        self.lbl_font_val = QLabel("20px")
        self.lbl_font_val.setFixedWidth(42)
        font_row.addWidget(self.sld_font)
        font_row.addWidget(self.lbl_font_val)
        form_o.addRow("译文字号:", font_row)

        opa_row = QHBoxLayout()
        self.sld_opacity = QSlider(Qt.Orientation.Horizontal)
        self.sld_opacity.setRange(30, 98)
        self.sld_opacity.valueChanged.connect(self._on_overlay_style_changed)
        self.lbl_opa_val = QLabel("86%")
        self.lbl_opa_val.setFixedWidth(42)
        opa_row.addWidget(self.sld_opacity)
        opa_row.addWidget(self.lbl_opa_val)
        form_o.addRow("背景不透明度:", opa_row)

        self.chk_bilingual = QCheckBox("显示双语对照字幕 (上方识别原文 + 下方目标译文)")
        self.chk_bilingual.toggled.connect(self._on_overlay_style_changed)
        form_o.addRow("", self.chk_bilingual)

        self.chk_tone_badge = QCheckBox("在悬浮字幕窗顶部显示实时语气与情绪标签")
        self.chk_tone_badge.toggled.connect(self._on_overlay_style_changed)
        form_o.addRow("", self.chk_tone_badge)

        self.chk_auto_expand = QCheckBox("长句自动扩容字幕区并智能调节字号 (防止长句折叠裁切)")
        self.chk_auto_expand.toggled.connect(self._on_overlay_style_changed)
        form_o.addRow("", self.chk_auto_expand)

        self.chk_keep_prev = QCheckBox("连续说话时保留上一句已译字幕 (防止先译内容被过快刷走)")
        self.chk_keep_prev.toggled.connect(self._on_overlay_style_changed)
        form_o.addRow("", self.chk_keep_prev)

        maxh_row = QHBoxLayout()
        self.sld_max_height = QSlider(Qt.Orientation.Horizontal)
        self.sld_max_height.setRange(25, 65)
        self.sld_max_height.valueChanged.connect(self._on_overlay_style_changed)
        self.lbl_maxh_val = QLabel("45%")
        self.lbl_maxh_val.setFixedWidth(42)
        maxh_row.addWidget(self.sld_max_height)
        maxh_row.addWidget(self.lbl_maxh_val)
        form_o.addRow("最大扩容高度:", maxh_row)

        btn_reset_pos = QPushButton("📍 重置悬浮字幕位置至屏幕底部居中")
        btn_reset_pos.clicked.connect(self._reset_overlay_position)
        form_o.addRow("", btn_reset_pos)

        lbl_hotkey_tip = QLabel(
            "⌨️ 全局快捷键：\n"
            "• Alt + T ：随时开启/关闭悬浮字幕【鼠标穿透】（全屏看剧或打游戏时鼠标可直接点击下方画面）\n"
            "• Alt + R ：随时开始/暂停实时语音识别翻译"
        )
        lbl_hotkey_tip.setWordWrap(True)
        lbl_hotkey_tip.setStyleSheet("color: #93C5FD; font-size: 12px; padding-top: 6px;")
        form_o.addRow(lbl_hotkey_tip)

        vbox.addWidget(grp_ov)
        vbox.addStretch(1)
        return page

    # ------------------------------------------------------------------
    # Tray, Global Hotkeys & Signal Wiring
    # ------------------------------------------------------------------
    def _setup_tray(self) -> None:
        self.tray = QSystemTrayIcon(create_app_icon(), self)
        self.tray.setToolTip("灵译 · 实时智能翻译系统")
        menu = QMenu()
        act_show = QAction("🎛️ 打开主控台", self)
        act_show.triggered.connect(self.bring_to_front)
        menu.addAction(act_show)

        act_ov = QAction("💬 显示/隐藏悬浮字幕", self)
        act_ov.triggered.connect(self._toggle_overlay_visibility)
        menu.addAction(act_ov)

        act_lock = QAction("🖱️ 切换字幕鼠标穿透 (Alt+T)", self)
        act_lock.triggered.connect(self._toggle_click_through)
        menu.addAction(act_lock)

        act_run = QAction("⏯ 开始/暂停翻译 (Alt+R)", self)
        act_run.triggered.connect(self._toggle_pipeline_running)
        menu.addAction(act_run)

        menu.addSeparator()
        act_quit = QAction("🚪 完全退出程序", self)
        act_quit.triggered.connect(self.quit_application)
        menu.addAction(act_quit)

        self.tray.setContextMenu(menu)
        self.tray.activated.connect(self._on_tray_activated)
        self.tray.show()

    def _register_global_hotkeys(self) -> None:
        self._hk_filter = WinGlobalHotkeyFilter(
            on_toggle_click_through=self._toggle_click_through,
            on_toggle_run=self._toggle_pipeline_running,
        )
        app = QApplication.instance()
        if app:
            app.installNativeEventFilter(self._hk_filter)
        try:
            user32 = ctypes.windll.user32
            user32.RegisterHotKey(None, HOTKEY_ID_CLICK_THROUGH, MOD_ALT | MOD_NOREPEAT, VK_T)
            user32.RegisterHotKey(None, HOTKEY_ID_TOGGLE_RUN, MOD_ALT | MOD_NOREPEAT, VK_R)
        except Exception:
            pass

    def _unregister_global_hotkeys(self) -> None:
        try:
            user32 = ctypes.windll.user32
            user32.UnregisterHotKey(None, HOTKEY_ID_CLICK_THROUGH)
            user32.UnregisterHotKey(None, HOTKEY_ID_TOGGLE_RUN)
        except Exception:
            pass

    def _wire_signals(self) -> None:
        self.pipeline.sig_subtitle.connect(self._on_subtitle_event)
        self.pipeline.sig_audio_level.connect(self._on_audio_level)
        self.pipeline.sig_status.connect(self._on_status_message)
        self.pipeline.sig_running_changed.connect(self._on_running_changed)
        self.pipeline.sig_model_dl_done.connect(self._on_model_dl_done)

        self.overlay.sig_request_show_console.connect(self.bring_to_front)
        self.overlay.sig_request_toggle_run.connect(self._toggle_pipeline_running)
        self.overlay.sig_click_through_changed.connect(self._sync_lock_button_text)
        self.sig_llm_test_result.connect(self._show_llm_test_result)

    # ------------------------------------------------------------------
    # Device Enumeration & Settings Synchronization
    # ------------------------------------------------------------------
    def refresh_audio_devices(self, initial: bool = False) -> None:
        self._loopback_devs, self._mic_devs = AudioCaptureManager.list_devices()
        cfg = self.config_mgr.settings

        self.cmb_loopback.blockSignals(True)
        self.cmb_loopback.clear()
        sel_loop_idx = 0
        for idx, item in enumerate(self._loopback_devs):
            self.cmb_loopback.addItem(item.display_name, item.key)
            if item.key == cfg.loopback_device:
                sel_loop_idx = idx
        self.cmb_loopback.setCurrentIndex(sel_loop_idx)
        self.cmb_loopback.blockSignals(False)

        self.cmb_mic.blockSignals(True)
        self.cmb_mic.clear()
        sel_mic_idx = 0
        for idx, item in enumerate(self._mic_devs):
            self.cmb_mic.addItem(item.display_name, item.key)
            if item.key == cfg.mic_device:
                sel_mic_idx = idx
        self.cmb_mic.setCurrentIndex(sel_mic_idx)
        self.cmb_mic.blockSignals(False)

        if not initial:
            bt_count = sum(1 for d in (self._loopback_devs + self._mic_devs) if d.is_bluetooth)
            self.lbl_status.setText(
                f"已刷新音频设备：共发现 {len(self._loopback_devs)-1} 个播放内录通道、"
                f"{len(self._mic_devs)-1} 个麦克风通道（其中含 {bt_count} 个蓝牙通道）"
            )
            self.pipeline.restart_if_running()

    def _sync_ui_from_settings(self) -> None:
        cfg = self.config_mgr.settings
        widgets = (
            self.cmb_mode, self.cmb_src_lang, self.cmb_tgt_lang, self.cmb_asr_engine,
            self.sld_vad, self.chk_partials, self.chk_gpu, self.chk_ctx_pack,
            self.chk_tone, self.chk_enable_llm, self.cmb_llm_preset, self.edt_llm_url,
            self.edt_llm_model, self.edt_llm_key, self.sld_font, self.sld_opacity,
            self.chk_bilingual, self.chk_tone_badge, self.chk_auto_expand,
            self.chk_keep_prev, self.sld_max_height,
        )
        for w in widgets:
            w.blockSignals(True)

        self._set_combo_by_data(self.cmb_mode, cfg.capture_mode)
        self._set_combo_by_data(self.cmb_src_lang, cfg.source_lang)
        self._set_combo_by_data(self.cmb_tgt_lang, cfg.target_lang)
        self._set_combo_by_data(self.cmb_asr_engine, cfg.asr_engine)

        vad_pct = int(round(cfg.vad_sensitivity * 100))
        self.sld_vad.setValue(vad_pct)
        self.lbl_vad_val.setText(f"{vad_pct}%")
        self.chk_partials.setChecked(cfg.enable_streaming_partials)
        self.chk_gpu.setChecked(cfg.use_gpu)

        self.chk_ctx_pack.setChecked(cfg.enable_context_packing)
        self.chk_tone.setChecked(cfg.enable_tone_analysis)
        self.chk_enable_llm.setChecked(cfg.enable_llm_refinement)
        self._set_combo_by_data(self.cmb_llm_preset, cfg.llm_preset)
        self.edt_llm_url.setText(cfg.llm_base_url)
        self.edt_llm_model.setText(cfg.llm_model)
        self.edt_llm_key.setText(cfg.llm_api_key)

        self.sld_font.setValue(cfg.overlay_font_size)
        self.lbl_font_val.setText(f"{cfg.overlay_font_size}px")
        opa_pct = int(round(cfg.overlay_opacity * 100))
        self.sld_opacity.setValue(opa_pct)
        self.lbl_opa_val.setText(f"{opa_pct}%")
        self.chk_bilingual.setChecked(cfg.overlay_bilingual)
        self.chk_tone_badge.setChecked(cfg.overlay_show_tone_badge)
        self.chk_auto_expand.setChecked(cfg.overlay_auto_expand_and_scale)
        self.chk_keep_prev.setChecked(cfg.overlay_keep_prev_line)
        self.sld_max_height.setValue(cfg.overlay_max_height_pct)
        self.lbl_maxh_val.setText(f"{cfg.overlay_max_height_pct}%")
        self._sync_lock_button_text(cfg.overlay_click_through)

        for w in widgets:
            w.blockSignals(False)

    @staticmethod
    def _set_combo_by_data(cmb: QComboBox, val: str) -> None:
        for i in range(cmb.count()):
            if cmb.itemData(i) == val:
                cmb.setCurrentIndex(i)
                return

    # ------------------------------------------------------------------
    # Interactive Handlers
    # ------------------------------------------------------------------
    def _on_audio_setting_changed(self) -> None:
        cfg = self.config_mgr.settings
        cfg.capture_mode = str(self.cmb_mode.currentData() or "loopback")
        cfg.loopback_device = str(self.cmb_loopback.currentData() or "auto_default")
        cfg.mic_device = str(self.cmb_mic.currentData() or "auto_default")
        self.config_mgr.save()
        self.pipeline.restart_if_running()

    def _on_vad_slider_changed(self, value: int) -> None:
        self.lbl_vad_val.setText(f"{value}%")
        self.config_mgr.settings.vad_sensitivity = round(value / 100.0, 2)
        self.config_mgr.save()

    def _on_general_setting_changed(self) -> None:
        cfg = self.config_mgr.settings
        cfg.enable_streaming_partials = self.chk_partials.isChecked()
        cfg.source_lang = str(self.cmb_src_lang.currentData() or "auto")
        cfg.target_lang = str(self.cmb_tgt_lang.currentData() or "zh-CN")
        cfg.asr_engine = str(self.cmb_asr_engine.currentData() or "auto_hybrid")
        cfg.use_gpu = self.chk_gpu.isChecked()
        cfg.enable_context_packing = self.chk_ctx_pack.isChecked()
        cfg.enable_tone_analysis = self.chk_tone.isChecked()
        cfg.enable_llm_refinement = self.chk_enable_llm.isChecked()
        cfg.llm_base_url = self.edt_llm_url.text().strip()
        cfg.llm_model = self.edt_llm_model.text().strip()
        cfg.llm_api_key = self.edt_llm_key.text().strip()
        self.config_mgr.save()

    def _on_llm_preset_selected(self) -> None:
        name = str(self.cmb_llm_preset.currentData() or "")
        preset = LLM_PRESETS.get(name)
        if preset:
            self.config_mgr.settings.llm_preset = name
            self.edt_llm_url.setText(preset["base_url"])
            self.edt_llm_model.setText(preset["model"])
            self._on_general_setting_changed()

    def _on_overlay_style_changed(self) -> None:
        cfg = self.config_mgr.settings
        cfg.overlay_font_size = self.sld_font.value()
        self.lbl_font_val.setText(f"{cfg.overlay_font_size}px")
        cfg.overlay_opacity = round(self.sld_opacity.value() / 100.0, 2)
        self.lbl_opa_val.setText(f"{self.sld_opacity.value()}%")
        cfg.overlay_bilingual = self.chk_bilingual.isChecked()
        cfg.overlay_show_tone_badge = self.chk_tone_badge.isChecked()
        cfg.overlay_auto_expand_and_scale = self.chk_auto_expand.isChecked()
        cfg.overlay_keep_prev_line = self.chk_keep_prev.isChecked()
        cfg.overlay_max_height_pct = self.sld_max_height.value()
        self.lbl_maxh_val.setText(f"{cfg.overlay_max_height_pct}%")
        self.config_mgr.save()
        self.overlay.apply_visual_settings()

    def _reset_overlay_position(self) -> None:
        cfg = self.config_mgr.settings
        cfg.overlay_x = -1
        cfg.overlay_y = -1
        cfg.overlay_width = 920
        cfg.show_overlay = True
        self.config_mgr.save()
        self.overlay._restore_geometry()
        self.overlay.show()
        self.overlay.raise_()

    def _toggle_overlay_visibility(self) -> None:
        if self.overlay.isVisible():
            self.overlay.hide()
            self.config_mgr.settings.show_overlay = False
        else:
            self.overlay.show()
            self.overlay.raise_()
            self.config_mgr.settings.show_overlay = True
        self.config_mgr.save()

    def _toggle_click_through(self) -> None:
        new_state = not self.config_mgr.settings.overlay_click_through
        if not self.overlay.isVisible():
            self.overlay.show()
            self.config_mgr.settings.show_overlay = True
        self.overlay.set_click_through(new_state)

    def _sync_lock_button_text(self, locked: bool) -> None:
        if locked:
            self.btn_toggle_lock.setText("🔓 解锁鼠标穿透 (Alt+T)")
            self.btn_toggle_lock.setStyleSheet(
                "background-color: #D97706; color: #FFFFFF; border: none; border-radius: 7px; padding: 7px 13px;"
            )
        else:
            self.btn_toggle_lock.setText("🖱️ 鼠标穿透 (Alt+T)")
            self.btn_toggle_lock.setStyleSheet("")

    def _toggle_pipeline_running(self) -> None:
        if self.pipeline.is_running:
            self.pipeline.stop_pipeline()
        else:
            if self._session_start_ts is None:
                self._session_start_ts = datetime.datetime.now().timestamp()
            if not self.overlay.isVisible():
                self.config_mgr.settings.show_overlay = True
                self.config_mgr.save()
                self.overlay.show()
            self.pipeline.start_pipeline()

    def _on_running_changed(self, running: bool) -> None:
        self.overlay.set_running_state(running)
        if running:
            self.btn_start_stop.setText("⏹ 停止实时监听 (Alt+R)")
            self.btn_start_stop.setObjectName("StopActiveBtn")
        else:
            self.btn_start_stop.setText("▶ 开始实时翻译 (Alt+R)")
            self.btn_start_stop.setObjectName("PrimaryStartBtn")
        self.btn_start_stop.style().unpolish(self.btn_start_stop)
        self.btn_start_stop.style().polish(self.btn_start_stop)

    def _on_audio_level(self, channel: str, level: float) -> None:
        pct = int(min(100, max(0, round(level * 100))))
        if channel == "media":
            self.bar_media_level.setValue(pct)
        else:
            self.bar_mic_level.setValue(pct)
        self.overlay.update_audio_level(channel, level)

    def _on_status_message(self, msg: str) -> None:
        self.lbl_status.setText(msg)

    def _on_subtitle_event(self, ev: SubtitleEvent) -> None:
        self.overlay.update_subtitle(ev)
        if self.lbl_empty_hint.isVisible():
            self.lbl_empty_hint.hide()

        existing = self._cards.get(ev.record_key)
        if existing is not None:
            existing.refresh_from_event(ev)
        else:
            card = UtteranceCardWidget(ev, self.cards_container)
            # Insert right before bottom stretch
            insert_pos = max(0, self.cards_layout.count() - 1)
            self.cards_layout.insertWidget(insert_pos, card)
            self._cards[ev.record_key] = card
            self._ordered_keys.append(ev.record_key)

            # Cap UI card count at 250 to keep memory light over 3-hour movies
            if len(self._ordered_keys) > 250:
                oldest_key = self._ordered_keys.pop(0)
                old_widget = self._cards.pop(oldest_key, None)
                if old_widget is not None:
                    old_widget.deleteLater()

        # Auto-scroll to bottom
        vbar = self.scroll_area.verticalScrollBar()
        vbar.setValue(vbar.maximum())

    def _refresh_whisper_btn_state(self) -> None:
        if self.pipeline.asr.has_small_whisper_model():
            self.btn_dl_whisper.setText("✅ 99国多语种增强模型已安装 (Faster-Whisper-Small)")
            self.btn_dl_whisper.setEnabled(False)
        else:
            self.btn_dl_whisper.setText("⬇️ 可选升级 99语种高精度包 (已内置 SenseVoice + Whisper-Base)")
            self.btn_dl_whisper.setEnabled(True)

    def _on_click_download_99lang(self) -> None:
        self.btn_dl_whisper.setEnabled(False)
        self.btn_dl_whisper.setText("⏳ 正在从国内高速镜像下载至本地 models 目录...")
        self.pipeline.start_download_99lang_model()

    def _on_model_dl_done(self, ok: bool, msg: str) -> None:
        self.lbl_status.setText(msg)
        self._refresh_whisper_btn_state()
        if ok:
            QMessageBox.information(self, "模型下载完成", msg)
        else:
            QMessageBox.warning(self, "模型下载提示", msg)

    def _on_test_llm(self) -> None:
        self._on_general_setting_changed()
        cfg = self.config_mgr.settings
        self.btn_test_llm.setEnabled(False)
        self.btn_test_llm.setText("⏳ 正在测试连接...")

        def _worker():
            ok, msg = self.pipeline.translator.test_llm_connection(
                base_url=cfg.llm_base_url,
                api_key=cfg.llm_api_key,
                model=cfg.llm_model,
            )
            self.sig_llm_test_result.emit(ok, msg)

        threading.Thread(target=_worker, daemon=True).start()

    def _show_llm_test_result(self, ok: bool, msg: str) -> None:
        self.btn_test_llm.setEnabled(True)
        self.btn_test_llm.setText("⚡ 测试大模型连接延迟")
        if ok:
            QMessageBox.information(self, "大模型连接成功", msg)
        else:
            QMessageBox.warning(self, "大模型连接失败", msg)

    # ------------------------------------------------------------------
    # Export & Clear Transcripts
    # ------------------------------------------------------------------
    def _get_finalized_events(self) -> List[SubtitleEvent]:
        events = []
        for k in self._ordered_keys:
            card = self._cards.get(k)
            if card:
                events.append(card.event_data)
        return events

    def _export_txt(self) -> None:
        records = self._get_finalized_events()
        if not records:
            QMessageBox.information(self, "提示", "当前暂无翻译记录可导出。")
            return
        default_name = f"翻译记录_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}.txt"
        path, _ = QFileDialog.getSaveFileName(
            self, "导出双语记录", str(EXPORTS_DIR / default_name), "Text Files (*.txt)"
        )
        if not path:
            return
        lines = []
        for ev in records:
            ts = datetime.datetime.fromtimestamp(ev.timestamp).strftime("%H:%M:%S")
            ch = "影视/内录" if ev.channel == "media" else "麦克风"
            src = ev.corrected_src_text or ev.source_text
            lines.append(f"[{ts}] [{ch}] [{ev.lang_label}] [{ev.tone_badge}]")
            lines.append(f"原文: {src}")
            lines.append(f"译文: {ev.translated_text}")
            if ev.refinement_note:
                lines.append(f"备注: {ev.refinement_note}")
            lines.append("")
        Path(path).write_text("\n".join(lines), encoding="utf-8")
        self.lbl_status.setText(f"已成功导出双语记录: {path}")

    def _export_srt(self) -> None:
        records = self._get_finalized_events()
        if not records:
            QMessageBox.information(self, "提示", "当前暂无字幕记录可导出。")
            return
        default_name = f"双语字幕_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}.srt"
        path, _ = QFileDialog.getSaveFileName(
            self, "导出 SRT 影视字幕文件", str(EXPORTS_DIR / default_name), "SRT Subtitles (*.srt)"
        )
        if not path:
            return
        base_ts = records[0].timestamp - max(0.5, records[0].duration_sec)
        blocks = []
        for idx, ev in enumerate(records, 1):
            end_rel = max(0.5, ev.timestamp - base_ts)
            start_rel = max(0.0, end_rel - max(0.8, ev.duration_sec))
            src = ev.corrected_src_text or ev.source_text
            blocks.append(
                f"{idx}\n"
                f"{_format_srt_timestamp(start_rel)} --> {_format_srt_timestamp(end_rel)}\n"
                f"{ev.translated_text}\n"
                f"{src}\n"
            )
        Path(path).write_text("\n".join(blocks), encoding="utf-8")
        self.lbl_status.setText(f"已成功导出 SRT 字幕文件: {path}")

    def _copy_all_records(self) -> None:
        records = self._get_finalized_events()
        if not records:
            return
        lines = [
            f"[{datetime.datetime.fromtimestamp(e.timestamp).strftime('%H:%M:%S')}] "
            f"{e.corrected_src_text or e.source_text} -> {e.translated_text}"
            for e in records
        ]
        QGuiApplication.clipboard().setText("\n".join(lines))
        self.lbl_status.setText(f"已复制全部 {len(records)} 条双语记录到剪贴板")

    def _clear_records(self) -> None:
        for k in self._ordered_keys:
            w = self._cards.pop(k, None)
            if w is not None:
                w.deleteLater()
        self._ordered_keys.clear()
        self.lbl_empty_hint.show()
        self.pipeline.clear_context()

    # ------------------------------------------------------------------
    # Window Lifecycle
    # ------------------------------------------------------------------
    def _on_tray_activated(self, reason) -> None:
        if reason in (
            QSystemTrayIcon.ActivationReason.Trigger,
            QSystemTrayIcon.ActivationReason.DoubleClick,
        ):
            self.bring_to_front()

    def bring_to_front(self) -> None:
        self.showNormal()
        self.raise_()
        self.activateWindow()

    def closeEvent(self, event) -> None:
        if not self._force_quit and self.tray.isVisible():
            self.hide()
            self.tray.showMessage(
                "灵译仍在后台/悬浮窗运行",
                "主控台已最小化至系统托盘，悬浮字幕可继续使用。右键托盘图标可完全退出。",
                QSystemTrayIcon.MessageIcon.Information,
                2200,
            )
            event.ignore()
            return
        self._cleanup_before_exit()
        event.accept()

    def quit_application(self) -> None:
        self._force_quit = True
        self._cleanup_before_exit()
        QApplication.quit()

    def _cleanup_before_exit(self) -> None:
        self._unregister_global_hotkeys()
        self.pipeline.stop_pipeline()
        self.config_mgr.save()
        self.overlay.close()
        self.tray.hide()
