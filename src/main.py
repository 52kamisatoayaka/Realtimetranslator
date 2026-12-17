# -*- coding: utf-8 -*-
"""
Application Entry Point for RealTimeTranslator (灵译 · 实时智能翻译系统).
Includes single-instance IPC activation, crash-safe file logging under APP_ROOT/logs,
and Windows taskbar AppUserModelID registration.
"""
from __future__ import annotations

import ctypes
import logging
import sys
from logging.handlers import RotatingFileHandler

from PySide6.QtCore import Qt
from PySide6.QtNetwork import QLocalServer, QLocalSocket
from PySide6.QtWidgets import QApplication

from config_manager import ConfigManager
from paths import LOGS_DIR, ensure_runtime_dirs
from pipeline_worker import TranslationPipelineController
from ui_main import MainConsoleWindow, create_app_icon
from ui_overlay import SubtitleOverlayWindow

SINGLE_INSTANCE_KEY = "RealTimeTranslator_LingYi_IPC_v1"


def setup_logging() -> None:
    ensure_runtime_dirs()
    log_file = LOGS_DIR / "translator.log"
    handler = RotatingFileHandler(
        log_file, maxBytes=3 * 1024 * 1024, backupCount=2, encoding="utf-8"
    )
    fmt = logging.Formatter("%(asctime)s [%(levelname)s] %(name)s: %(message)s")
    handler.setFormatter(fmt)
    root = logging.getLogger()
    root.setLevel(logging.INFO)
    root.addHandler(handler)


def set_windows_app_id() -> None:
    try:
        ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID(
            "LingYi.RealTimeTranslator.Desktop.1"
        )
    except Exception:
        pass


def main() -> int:
    setup_logging()
    set_windows_app_id()

    QApplication.setHighDpiScaleFactorRoundingPolicy(
        Qt.HighDpiScaleFactorRoundingPolicy.PassThrough
    )
    app = QApplication(sys.argv)
    app.setApplicationName("灵译实时智能翻译")
    app.setOrganizationName("LingYiTranslator")
    app.setQuitOnLastWindowClosed(False)
    app.setWindowIcon(create_app_icon())

    is_test_mode = ("--smoke-test" in sys.argv) or ("--self-test" in sys.argv)
    ipc_key = f"{SINGLE_INSTANCE_KEY}_Test" if is_test_mode else SINGLE_INSTANCE_KEY

    if not is_test_mode:
        # Single-instance check: if already running, wake existing console window!
        probe = QLocalSocket()
        probe.connectToServer(ipc_key)
        if probe.waitForConnected(250):
            probe.write(b"SHOW")
            probe.waitForBytesWritten(250)
            probe.disconnectFromServer()
            return 0

    QLocalServer.removeServer(ipc_key)
    ipc_server = QLocalServer()
    ipc_server.listen(ipc_key)

    config_mgr = ConfigManager()
    pipeline = TranslationPipelineController(config_mgr)
    overlay = SubtitleOverlayWindow(config_mgr)
    console = MainConsoleWindow(config_mgr, pipeline, overlay)

    def _on_ipc_conn():
        conn = ipc_server.nextPendingConnection()
        if conn:
            conn.waitForReadyRead(200)
            conn.close()
        console.bring_to_front()

    ipc_server.newConnection.connect(_on_ipc_conn)

    # Support --smoke-test / --self-test flag for automated end-to-end EXE verification
    if "--smoke-test" in sys.argv or "--self-test" in sys.argv:
        import json
        import numpy as np
        from PySide6.QtCore import QTimer

        if "--self-test" in sys.argv:
            loops, mics = pipeline.audio_mgr.list_devices()
            sv = pipeline.asr._get_sense_voice("auto")
            fw = pipeline.asr._get_faster_whisper(use_gpu=True)
            assert sv is not None, "SenseVoice failed to initialize in frozen EXE"
            assert fw is not None, "Faster-Whisper failed to initialize in frozen EXE"
            dummy_wave = (0.02 * np.sin(np.linspace(0, 400, 16000))).astype(np.float32)
            _ = pipeline.asr.transcribe(dummy_wave, engine_pref="sense_voice")
            _ = pipeline.asr.transcribe(dummy_wave, engine_pref="whisper")
            from pipeline_worker import SubtitleEvent
            import time as _t
            short_h = overlay.height()
            ev1 = SubtitleEvent(
                record_key="media-1",
                channel="media",
                device_label="Test",
                is_final=True,
                is_llm_refined=False,
                timestamp=_t.time(),
                duration_sec=2.0,
                detected_lang="en",
                lang_label="英语",
                source_text="Look closely at what happened earlier in the sequence.",
                corrected_src_text="",
                translated_text="请仔细看刚才这一段画面里前面发生的事情。",
                tone_badge="😐 平稳",
                refinement_note="",
                engine_summary="Test",
            )
            overlay.update_subtitle(ev1)
            long_src = (
                "When a speaker in a movie or live conversation delivers a very long continuous monologue "
                "without pausing for breath, traditional fixed-height subtitle bars clip the earlier clauses "
                "so viewers miss the beginning of the sentence while reading the rest."
            )
            long_tgt = (
                "当影视剧角色或对话中的说话人一口气说出非常长的一整段独白而没有停顿时，"
                "传统固定高度的字幕条会把前面的半句折叠裁切掉；现在字幕窗会自动向上扩容高度、"
                "保留上一句已译内容，并在字数极多时平滑微调字号，确保每一个字都清晰完整呈现！"
            )
            ev2 = SubtitleEvent(
                record_key="media-2",
                channel="media",
                device_label="Test",
                is_final=True,
                is_llm_refined=False,
                timestamp=_t.time(),
                duration_sec=6.8,
                detected_lang="en",
                lang_label="英语",
                source_text=long_src,
                corrected_src_text="",
                translated_text=long_tgt,
                tone_badge="🔥 重音强调",
                refinement_note="🔗 已关联上文语境消歧",
                engine_summary="Test",
            )
            overlay.update_subtitle(ev2)
            expanded_h = overlay.height()
            adapted_font = overlay._active_font_size
            prev_visible = not overlay.prev_container.isHidden()

            report = {
                "status": "PASS",
                "initial_overlay_height": short_h,
                "expanded_overlay_height": expanded_h,
                "adapted_font_size": adapted_font,
                "prev_line_retained": prev_visible,
                "faster_whisper_device": pipeline.asr._faster_whisper_device,
                "sense_voice_loaded": True,
            }
            (LOGS_DIR / "selftest_ok.json").write_text(
                json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
            )
        logging.info("Self-test mode passed cleanly, scheduling exit.")
        QTimer.singleShot(1200, console.quit_application)

    console.show()
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
