# -*- coding: utf-8 -*-
"""
Asynchronous Real-Time Translation Pipeline Controller.
Connects AudioCaptureManager -> HybridASREngine -> ContextAwareTranslator -> Qt UI Signals.
Drops stale partial hypotheses automatically so latency never accumulates during fast movie dialogue.
"""
from __future__ import annotations

import logging
import queue
import threading
import time
from dataclasses import dataclass
from typing import Optional

from PySide6.QtCore import QObject, Signal

from asr_engine import HybridASREngine
from audio_capture import AudioCaptureManager, AudioUtterance
from config_manager import ConfigManager
from context_translator import ContextAwareTranslator, ContextTurn, build_tone_profile

logger = logging.getLogger("RealTimeTranslator.Pipeline")


@dataclass
class SubtitleEvent:
    record_key: str             # f"{channel}-{utterance_id}"
    channel: str                # "media" or "mic"
    device_label: str
    is_final: bool
    is_llm_refined: bool
    timestamp: float
    duration_sec: float
    detected_lang: str
    lang_label: str
    source_text: str
    corrected_src_text: str
    translated_text: str
    tone_badge: str
    refinement_note: str
    engine_summary: str         # e.g. "SenseVoice 42ms · Google-Neural 140ms"


class TranslationPipelineController(QObject):
    sig_subtitle = Signal(object)           # Emits SubtitleEvent
    sig_audio_level = Signal(str, float)    # (channel, level 0..1)
    sig_status = Signal(str)                # Human-readable status line
    sig_running_changed = Signal(bool)      # Running state changed
    sig_model_dl_done = Signal(bool, str)   # (ok, message)

    def __init__(self, config_mgr: ConfigManager) -> None:
        super().__init__()
        self.config_mgr = config_mgr
        self.asr = HybridASREngine()
        self.translator = ContextAwareTranslator()

        self._utt_queue: "queue.Queue[Optional[AudioUtterance]]" = queue.Queue(maxsize=32)
        self._llm_queue: "queue.Queue[Optional[tuple]]" = queue.Queue(maxsize=16)
        self._worker_thread: Optional[threading.Thread] = None
        self._llm_thread: Optional[threading.Thread] = None
        self._stop_flag = threading.Event()

        self.audio_mgr = AudioCaptureManager(
            get_settings=lambda: self.config_mgr.settings,
            on_utterance=self._enqueue_utterance,
            on_level=lambda ch, lv: self.sig_audio_level.emit(ch, lv),
            on_status=lambda msg: self.sig_status.emit(msg),
        )

    @property
    def is_running(self) -> bool:
        return self.audio_mgr.is_running

    def start_pipeline(self) -> None:
        if self.is_running:
            return
        self._stop_flag.clear()
        self._drain_queues()

        self._worker_thread = threading.Thread(
            target=self._asr_translate_worker,
            name="ASRTranslateWorker",
            daemon=True,
        )
        self._llm_thread = threading.Thread(
            target=self._llm_refinement_worker,
            name="LLMRefereeWorker",
            daemon=True,
        )
        self._worker_thread.start()
        self._llm_thread.start()
        self.audio_mgr.start()
        self.sig_running_changed.emit(True)

    def stop_pipeline(self) -> None:
        self._stop_flag.set()
        self.audio_mgr.stop()
        try:
            self._utt_queue.put_nowait(None)
        except Exception:
            pass
        try:
            self._llm_queue.put_nowait(None)
        except Exception:
            pass
        self.sig_running_changed.emit(False)
        self.sig_status.emit("已暂停实时监听")

    def restart_if_running(self) -> None:
        if self.is_running:
            self.audio_mgr.start()

    def clear_context(self) -> None:
        self.translator.clear_context()
        self.sig_status.emit("已清空上下文对话记忆")

    def start_download_99lang_model(self) -> None:
        def _dl():
            ok, msg = self.asr.download_whisper_99lang_model(
                progress_cb=lambda s: self.sig_status.emit(s)
            )
            self.sig_model_dl_done.emit(ok, msg)

        threading.Thread(target=_dl, name="ModelDownloader", daemon=True).start()

    def _drain_queues(self) -> None:
        for q in (self._utt_queue, self._llm_queue):
            while not q.empty():
                try:
                    q.get_nowait()
                except Exception:
                    break

    def _enqueue_utterance(self, utt: AudioUtterance) -> None:
        # Never let partials clog finalized utterances!
        if not utt.is_final and self._utt_queue.qsize() >= 2:
            return
        try:
            self._utt_queue.put_nowait(utt)
        except queue.Full:
            try:
                old = self._utt_queue.get_nowait()
                if old is not None and old.is_final and not utt.is_final:
                    # Keep the finalized utterance instead of partial
                    self._utt_queue.put_nowait(old)
                else:
                    self._utt_queue.put_nowait(utt)
            except Exception:
                pass

    def _asr_translate_worker(self) -> None:
        latest_final_id = {"media": -1, "mic": -1}

        while not self._stop_flag.is_set():
            try:
                utt = self._utt_queue.get(timeout=0.3)
            except queue.Empty:
                continue
            if utt is None:
                break

            # Skip stale partial if a newer utterance or final for this ID already arrived
            if not utt.is_final:
                if utt.utterance_id <= latest_final_id.get(utt.channel, -1):
                    continue
                if not self._utt_queue.empty():
                    # If queue already has newer items waiting, skip intermediate partial for zero lag!
                    continue
            else:
                latest_final_id[utt.channel] = utt.utterance_id

            cfg = self.config_mgr.settings
            try:
                asr_res = self.asr.transcribe(
                    samples=utt.samples,
                    engine_pref=cfg.asr_engine,
                    source_lang=cfg.source_lang,
                    use_gpu=cfg.use_gpu,
                    is_partial=not utt.is_final,
                )
                if asr_res is None or not asr_res.text.strip():
                    continue

                tone = build_tone_profile(
                    text=asr_res.text,
                    src_lang=asr_res.detected_lang,
                    acoustic_emotion=asr_res.acoustic_emotion if cfg.enable_tone_analysis else "NEUTRAL",
                    acoustic_event=asr_res.acoustic_event if cfg.enable_tone_analysis else "",
                    prosody=utt.prosody if cfg.enable_tone_analysis else utt.prosody.__class__(),
                )

                fast_out = self.translator.translate_fast_with_context(
                    text=asr_res.text,
                    src_lang=asr_res.detected_lang,
                    target_lang=cfg.target_lang,
                    tone=tone,
                    enable_context_packing=cfg.enable_context_packing,
                    is_partial=not utt.is_final,
                )

                record_key = f"{utt.channel}-{utt.utterance_id}"
                summary = f"{asr_res.engine_used} {asr_res.latency_ms}ms · {fast_out.provider_used} {fast_out.latency_ms}ms"

                event = SubtitleEvent(
                    record_key=record_key,
                    channel=utt.channel,
                    device_label=utt.device_label,
                    is_final=utt.is_final,
                    is_llm_refined=False,
                    timestamp=utt.timestamp,
                    duration_sec=utt.duration_sec,
                    detected_lang=asr_res.detected_lang,
                    lang_label=asr_res.lang_label,
                    source_text=asr_res.text,
                    corrected_src_text="",
                    translated_text=fast_out.translated_text,
                    tone_badge=tone.badge,
                    refinement_note=fast_out.refinement_note,
                    engine_summary=summary,
                )
                self.sig_subtitle.emit(event)

                if utt.is_final:
                    # Save initial context immediately; LLM worker will upgrade if enabled
                    is_local_ollama = "127.0.0.1" in cfg.llm_base_url or "localhost" in cfg.llm_base_url
                    will_run_llm = cfg.enable_llm_refinement and (bool(cfg.llm_api_key.strip()) or is_local_ollama)
                    if will_run_llm:
                        try:
                            self._llm_queue.put_nowait((event, tone, asr_res))
                        except queue.Full:
                            pass
                    else:
                        self.translator.commit_context(
                            ContextTurn(
                                timestamp=utt.timestamp,
                                channel=utt.channel,
                                src_lang=asr_res.detected_lang,
                                src_text=asr_res.text,
                                translated_text=fast_out.translated_text,
                                tone_badge=tone.badge,
                            )
                        )
            except Exception as exc:
                logger.exception("Pipeline worker error: %s", exc)

    def _llm_refinement_worker(self) -> None:
        while not self._stop_flag.is_set():
            try:
                item = self._llm_queue.get(timeout=0.35)
            except queue.Empty:
                continue
            if item is None:
                break

            base_event, tone, asr_res = item
            cfg = self.config_mgr.settings
            refined_out = self.translator.refine_with_llm(
                text=base_event.source_text,
                src_lang=base_event.detected_lang,
                target_lang=cfg.target_lang,
                channel=base_event.channel,
                tone=tone,
                draft_translation=base_event.translated_text,
                base_url=cfg.llm_base_url,
                api_key=cfg.llm_api_key,
                model=cfg.llm_model,
            )

            if refined_out is not None:
                upgraded = SubtitleEvent(
                    record_key=base_event.record_key,
                    channel=base_event.channel,
                    device_label=base_event.device_label,
                    is_final=True,
                    is_llm_refined=True,
                    timestamp=base_event.timestamp,
                    duration_sec=base_event.duration_sec,
                    detected_lang=base_event.detected_lang,
                    lang_label=base_event.lang_label,
                    source_text=base_event.source_text,
                    corrected_src_text=refined_out.corrected_src_text,
                    translated_text=refined_out.translated_text,
                    tone_badge=tone.badge,
                    refinement_note=refined_out.refinement_note,
                    engine_summary=f"{asr_res.engine_used} {asr_res.latency_ms}ms · {refined_out.provider_used} {refined_out.latency_ms}ms",
                )
                self.sig_subtitle.emit(upgraded)
                self.translator.commit_context(
                    ContextTurn(
                        timestamp=base_event.timestamp,
                        channel=base_event.channel,
                        src_lang=base_event.detected_lang,
                        src_text=refined_out.corrected_src_text or base_event.source_text,
                        translated_text=refined_out.translated_text,
                        tone_badge=tone.badge,
                    )
                )
            else:
                self.translator.commit_context(
                    ContextTurn(
                        timestamp=base_event.timestamp,
                        channel=base_event.channel,
                        src_lang=base_event.detected_lang,
                        src_text=base_event.source_text,
                        translated_text=base_event.translated_text,
                        tone_badge=tone.badge,
                    )
                )
