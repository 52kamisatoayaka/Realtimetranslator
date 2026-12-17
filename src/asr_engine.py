# -*- coding: utf-8 -*-
"""
Hybrid Multi-Engine Speech Recognition + Acoustic Emotion/Tone Extraction.
Engines:
1. SenseVoice-Small (ONNX): ~40ms latency, auto language detection (zh/en/ja/ko/yue) + native acoustic emotion & event tags!
2. Faster-Whisper (CUDA GPU / CPU int8) & Sherpa-Whisper (ONNX): 99 world languages auto-detection!
3. Auto-Hybrid Mode: Uses SenseVoice for ultra-fast speech + acoustic emotion tags, and seamlessly routes
   European/SE-Asian/99-language audio or user-selected 99-language targets through Whisper!
"""
from __future__ import annotations

import logging
import os
import re
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Tuple

import numpy as np

from paths import resolve_model_subdir, WRITABLE_MODELS_DIR

logger = logging.getLogger("RealTimeTranslator.ASR")

SENSEVOICE_LANGS = {"auto", "zh", "en", "ja", "ko", "yue"}

TAG_REGEX = re.compile(r"<\|([^|>]+)\|>")

HALLUCINATION_PHRASES = (
    "thank you for watching",
    "thanks for watching",
    "subtitles by",
    "amara.org",
    "字幕由",
    "优优独播剧场",
    "请不吝点赞",
    "订阅我的频道",
    "ご視聴ありがとうございました",
    "MBC뉴스",
)

LANG_DISPLAY_NAMES = {
    "zh": "中文",
    "yue": "粤语",
    "en": "英语",
    "ja": "日语",
    "ko": "韩语",
    "fr": "法语",
    "de": "德语",
    "es": "西班牙语",
    "ru": "俄语",
    "it": "意大利语",
    "pt": "葡萄牙语",
    "th": "泰语",
    "vi": "越南语",
    "ar": "阿拉伯语",
    "id": "印尼语",
    "hi": "印地语",
    "tr": "土耳其语",
    "nl": "荷兰语",
    "pl": "波兰语",
    "uk": "乌克兰语",
}


@dataclass
class ASRResult:
    text: str
    detected_lang: str          # ISO code: "en", "ja", "zh", "fr", etc.
    lang_label: str             # Friendly label: "英语", "日语", etc.
    acoustic_emotion: str       # "NEUTRAL", "HAPPY", "ANGRY", "SAD", "SURPRISED", "FEARFUL", "DISGUSTED"
    acoustic_event: str         # "Speech", "Laughter", "Cry", "Applause", "Sigh", ""
    engine_used: str            # "SenseVoice" | "Whisper-GPU" | "Whisper-ONNX"
    latency_ms: int


def _detect_script_language_fallback(text: str) -> str:
    """Infer language from script characters if model tag is empty."""
    if not text:
        return "en"
    for ch in text:
        code = ord(ch)
        if 0x3040 <= code <= 0x30FF:
            return "ja"
        if 0xAC00 <= code <= 0xD7AF:
            return "ko"
        if 0x0400 <= code <= 0x04FF:
            return "ru"
        if 0x0E00 <= code <= 0x0E7F:
            return "th"
        if 0x0600 <= code <= 0x06FF:
            return "ar"
    cjk_count = sum(1 for ch in text if 0x4E00 <= ord(ch) <= 0x9FFF)
    if cjk_count > 0:
        return "zh"
    return "en"


def _is_hallucination(text: str) -> bool:
    cleaned = text.strip()
    if not cleaned:
        return True
    # Pure punctuation or symbols
    alpha_num = re.sub(r"[\W_]+", "", cleaned, flags=re.UNICODE)
    if not alpha_num:
        return True
    # Single ASCII letter noise
    if len(alpha_num) == 1 and ord(alpha_num[0]) < 128:
        return True
    low = cleaned.lower()
    for phrase in HALLUCINATION_PHRASES:
        if phrase.lower() in low and len(cleaned) <= len(phrase) + 12:
            return True
    # Excessive character repetition (e.g. "啊啊啊啊啊啊")
    if len(alpha_num) >= 6 and len(set(alpha_num)) == 1:
        return True
    return False


class HybridASREngine:
    """Thread-safe multi-model ASR manager with SenseVoice + Faster-Whisper GPU + Sherpa Whisper."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._sense_recognizer = None
        self._sense_loaded_lang: Optional[str] = None
        self._faster_whisper = None
        self._faster_whisper_device = "cpu"
        self._sherpa_whisper = None
        self._sherpa_whisper_lang: Optional[str] = None
        self._cuda_dll_configured = False

    def _ensure_cuda_paths(self) -> None:
        if self._cuda_dll_configured:
            return
        self._cuda_dll_configured = True
        import sys
        candidates = []
        roots = [Path(p) for p in sys.path if p]
        exe_parent = Path(sys.executable).resolve().parent
        roots.extend([exe_parent, exe_parent / "_internal"])
        for root in roots:
            nv_base = root / "nvidia"
            if nv_base.exists():
                for bin_dir in nv_base.rglob("bin"):
                    if bin_dir.is_dir():
                        candidates.append(str(bin_dir))
            if (root / "cublas64_12.dll").exists():
                candidates.append(str(root))
        unique_dirs = list(dict.fromkeys(candidates))
        if unique_dirs:
            os.environ["PATH"] = os.pathsep.join(unique_dirs) + os.pathsep + os.environ.get("PATH", "")
            for c in unique_dirs:
                if hasattr(os, "add_dll_directory") and os.path.isdir(c):
                    try:
                        os.add_dll_directory(c)
                    except Exception:
                        pass

    def _is_cublas_ready(self) -> bool:
        """Explicitly verify cublas64_12.dll can be loaded so CTranslate2 never hangs on lazy CUDA init."""
        self._ensure_cuda_paths()
        import ctypes
        try:
            ctypes.WinDLL("nvcuda.dll")
            ctypes.WinDLL("cublas64_12.dll")
            ctypes.WinDLL("cublasLt64_12.dll")
            return True
        except Exception as exc:
            logger.info("CUDA cuBLAS runtime not available, using CPU INT8 instead: %s", exc)
            return False

    def _get_sense_voice(self, lang: str):
        import sherpa_onnx

        sv_lang = lang if lang in SENSEVOICE_LANGS else "auto"
        if self._sense_recognizer is not None and self._sense_loaded_lang == sv_lang:
            return self._sense_recognizer

        sv_dir = resolve_model_subdir("sense-voice")
        model_path = sv_dir / "model.int8.onnx"
        if not model_path.exists():
            model_path = sv_dir / "model.onnx"
        tokens_path = sv_dir / "tokens.txt"
        if not model_path.exists() or not tokens_path.exists():
            return None

        num_threads = min(6, max(2, (os.cpu_count() or 4) // 2))
        self._sense_recognizer = sherpa_onnx.OfflineRecognizer.from_sense_voice(
            model=str(model_path),
            tokens=str(tokens_path),
            num_threads=num_threads,
            use_itn=True,
            language=sv_lang,
            debug=False,
        )
        self._sense_loaded_lang = sv_lang
        logger.info("Loaded SenseVoice-Small (lang=%s, threads=%d) from %s", sv_lang, num_threads, sv_dir)
        return self._sense_recognizer

    def _get_faster_whisper(self, use_gpu: bool):
        if self._faster_whisper is not None:
            return self._faster_whisper

        # Check for faster-whisper model folder under models/
        fw_dir = None
        for folder_name in ("faster-whisper-small", "faster-whisper-base", "faster-whisper-turbo"):
            cand = resolve_model_subdir(folder_name)
            if (cand / "model.bin").exists():
                fw_dir = cand
                break
        if fw_dir is None:
            return None

        try:
            from faster_whisper import WhisperModel

            if use_gpu and self._is_cublas_ready():
                try:
                    self._faster_whisper = WhisperModel(
                        str(fw_dir),
                        device="cuda",
                        compute_type="int8_float16",
                    )
                    self._faster_whisper_device = "GPU-CUDA"
                    logger.info("Loaded Faster-Whisper on RTX CUDA GPU from %s", fw_dir)
                    return self._faster_whisper
                except Exception as gpu_err:
                    logger.warning("CUDA init fallback to CPU int8 for Faster-Whisper: %s", gpu_err)

            num_threads = min(6, max(2, (os.cpu_count() or 4) // 2))
            self._faster_whisper = WhisperModel(
                str(fw_dir),
                device="cpu",
                compute_type="int8",
                cpu_threads=num_threads,
            )
            self._faster_whisper_device = "CPU-INT8"
            logger.info("Loaded Faster-Whisper on CPU-INT8 from %s", fw_dir)
            return self._faster_whisper
        except Exception as exc:
            logger.warning("Faster-Whisper unavailable: %s", exc)
            return None

    def _get_sherpa_whisper(self, lang: str):
        import sherpa_onnx

        # Sherpa-ONNX whisper language: "" for auto-detect, or 2-letter ISO code
        w_lang = "" if lang == "auto" else ("zh" if lang == "yue" else lang)
        if self._sherpa_whisper is not None and self._sherpa_whisper_lang == w_lang:
            return self._sherpa_whisper

        for subdir_name, prefix in (("whisper-small", "small"), ("whisper-base", "base"), ("whisper-tiny", "tiny")):
            w_dir = resolve_model_subdir(subdir_name)
            enc = w_dir / f"{prefix}-encoder.int8.onnx"
            dec = w_dir / f"{prefix}-decoder.int8.onnx"
            tok = w_dir / f"{prefix}-tokens.txt"
            if enc.exists() and dec.exists() and tok.exists():
                num_threads = min(6, max(2, (os.cpu_count() or 4) // 2))
                self._sherpa_whisper = sherpa_onnx.OfflineRecognizer.from_whisper(
                    encoder=str(enc),
                    decoder=str(dec),
                    tokens=str(tok),
                    language=w_lang,
                    task="transcribe",
                    num_threads=num_threads,
                    debug=False,
                )
                self._sherpa_whisper_lang = w_lang
                logger.info("Loaded Sherpa-Whisper (%s, lang='%s') from %s", subdir_name, w_lang, w_dir)
                return self._sherpa_whisper
        return None

    @staticmethod
    def _parse_sensevoice_output(result_obj) -> Tuple[str, str, str, str]:
        """Extract clean text, language, emotion, and acoustic event from sherpa-onnx SenseVoice result."""
        raw_text = str(getattr(result_obj, "text", "") or "")
        lang = str(getattr(result_obj, "lang", "") or "").strip("<>| ").lower()
        emotion = str(getattr(result_obj, "emotion", "") or "").strip("<>| ").upper()
        event = str(getattr(result_obj, "event", "") or "").strip("<>| ")

        # Also extract any inline <|TAG|> markers if present
        tags = TAG_REGEX.findall(raw_text)
        for t in tags:
            t_low = t.lower()
            t_up = t.upper()
            if t_low in ("zh", "en", "ja", "ko", "yue", "nospeech") and not lang:
                lang = t_low
            elif t_up in ("HAPPY", "SAD", "ANGRY", "NEUTRAL", "FEARFUL", "DISGUSTED", "SURPRISED", "EMO_UNKNOWN"):
                if not emotion or emotion == "EMO_UNKNOWN":
                    emotion = t_up
            elif t in ("Speech", "Laughter", "Cry", "Applause", "BGM", "Breath", "Cough", "Sneeze"):
                if not event or event == "Event_UNK":
                    event = t

        clean_text = TAG_REGEX.sub("", raw_text).strip()
        if not lang or lang == "nospeech":
            lang = _detect_script_language_fallback(clean_text)
        if not emotion or emotion == "EMO_UNKNOWN":
            emotion = "NEUTRAL"
        if event in ("Event_UNK", "Speech", "BGM"):
            event = ""
        return clean_text, lang, emotion, event

    def transcribe(
        self,
        samples: np.ndarray,
        engine_pref: str = "auto_hybrid",
        source_lang: str = "auto",
        use_gpu: bool = True,
        is_partial: bool = False,
    ) -> Optional[ASRResult]:
        """Transcribe 16kHz float32 audio and extract language + acoustic emotion metadata."""
        if samples.size < 3200:
            return None

        t0 = time.perf_counter()
        with self._lock:
            # Decide primary engine:
            # - If source_lang is explicitly a non-SenseVoice language (e.g. French, German, Spanish, Russian, Thai, Vietnamese, Arabic),
            #   automatically use Whisper 99-language engine!
            # - If engine_pref == "whisper", use Faster-Whisper GPU (if installed) or Sherpa-Whisper ONNX.
            # - In "auto_hybrid" or "sense_voice", use SenseVoice for ultra-fast recognition + native acoustic emotion tags!
            must_use_whisper = (engine_pref == "whisper") or (source_lang not in SENSEVOICE_LANGS)

            if not must_use_whisper:
                sv = self._get_sense_voice(source_lang)
                if sv is not None:
                    stream = sv.create_stream()
                    stream.accept_waveform(16000, samples)
                    sv.decode_stream(stream)
                    text, lang, emotion, event = self._parse_sensevoice_output(stream.result)
                    latency_ms = int((time.perf_counter() - t0) * 1000)
                    if _is_hallucination(text):
                        return None
                    return ASRResult(
                        text=text,
                        detected_lang=lang,
                        lang_label=LANG_DISPLAY_NAMES.get(lang, lang.upper()),
                        acoustic_emotion=emotion,
                        acoustic_event=event,
                        engine_used="SenseVoice",
                        latency_ms=latency_ms,
                    )

            # Whisper 99-Language Path (Faster-Whisper GPU first, then Sherpa-Whisper ONNX fallback)
            # For streaming partials on CPU, prefer fast Sherpa-Whisper or skip heavy beam search
            fw = self._get_faster_whisper(use_gpu=use_gpu)
            if fw is not None and (not is_partial or self._faster_whisper_device == "GPU-CUDA"):
                w_lang = None if source_lang == "auto" else ("zh" if source_lang == "yue" else source_lang)
                segments, info = fw.transcribe(
                    samples,
                    language=w_lang,
                    beam_size=1 if is_partial else 2,
                    best_of=1,
                    vad_filter=False,
                    condition_on_previous_text=False,
                )
                pieces = [seg.text.strip() for seg in segments if seg.text.strip()]
                text = " ".join(pieces).strip()
                latency_ms = int((time.perf_counter() - t0) * 1000)
                if _is_hallucination(text):
                    return None
                lang = (getattr(info, "language", None) or source_lang or "en").lower()
                if lang == "auto":
                    lang = _detect_script_language_fallback(text)

                # Even in Whisper mode, quickly extract acoustic emotion from SenseVoice if loaded (<25ms)
                emotion, event = "NEUTRAL", ""
                if not is_partial and self._sense_recognizer is not None:
                    try:
                        sv_stream = self._sense_recognizer.create_stream()
                        sv_stream.accept_waveform(16000, samples)
                        self._sense_recognizer.decode_stream(sv_stream)
                        _, _, emotion, event = self._parse_sensevoice_output(sv_stream.result)
                    except Exception:
                        pass

                return ASRResult(
                    text=text,
                    detected_lang=lang,
                    lang_label=LANG_DISPLAY_NAMES.get(lang, lang.upper()),
                    acoustic_emotion=emotion,
                    acoustic_event=event,
                    engine_used=f"Whisper-{self._faster_whisper_device}",
                    latency_ms=latency_ms,
                )

            # Fallback to Sherpa-Whisper ONNX (99 languages, zero external dependencies)
            sw = self._get_sherpa_whisper(source_lang)
            if sw is not None:
                stream = sw.create_stream()
                stream.accept_waveform(16000, samples)
                sw.decode_stream(stream)
                text = str(getattr(stream.result, "text", "") or "").strip()
                lang = str(getattr(stream.result, "lang", "") or "").strip("<>| ").lower()
                if not lang or lang == "auto":
                    lang = source_lang if source_lang != "auto" else _detect_script_language_fallback(text)
                latency_ms = int((time.perf_counter() - t0) * 1000)
                if _is_hallucination(text):
                    return None
                return ASRResult(
                    text=text,
                    detected_lang=lang,
                    lang_label=LANG_DISPLAY_NAMES.get(lang, lang.upper()),
                    acoustic_emotion="NEUTRAL",
                    acoustic_event="",
                    engine_used="Whisper-ONNX",
                    latency_ms=latency_ms,
                )

        return None

    def has_small_whisper_model(self) -> bool:
        for folder_name in ("faster-whisper-small", "faster-whisper-turbo"):
            if (resolve_model_subdir(folder_name) / "model.bin").exists():
                return True
        return False

    def download_whisper_99lang_model(self, progress_cb=None) -> Tuple[bool, str]:
        """Download Faster-Whisper-Small (99-language high-accuracy CTranslate2 model) via domestic ModelScope mirror onto D: drive!"""
        target_dir = WRITABLE_MODELS_DIR / "faster-whisper-small"
        if (target_dir / "model.bin").exists():
            return True, f"99国语言增强模型已就绪: {target_dir}"
        try:
            if progress_cb:
                progress_cb("正在从国内 ModelScope 高速镜像下载 99 语种 GPU 模型至本地目录...")
            from modelscope.hub.snapshot_download import snapshot_download
            import shutil

            dl_path = snapshot_download(
                "gpustack/faster-whisper-small",
                cache_dir=str(WRITABLE_MODELS_DIR / ".cache" / "modelscope"),
            )
            target_dir.mkdir(parents=True, exist_ok=True)
            for item in Path(dl_path).iterdir():
                if item.is_file():
                    shutil.copy2(item, target_dir / item.name)
            with self._lock:
                self._faster_whisper = None  # Force reload on next utterance
            return True, f"下载成功！99 语种 GPU 加速模型已保存至 {target_dir}"
        except Exception as exc:
            logger.error("ModelScope download failed: %s", exc)
            return False, f"模型下载失败: {exc}"
