# -*- coding: utf-8 -*-
"""
Persistent settings manager for RealTimeTranslator.
"""
import json
import threading
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Dict, Any

from paths import CONFIG_DIR, ensure_runtime_dirs


LLM_PRESETS: Dict[str, Dict[str, str]] = {
    "DeepSeek (推荐·高性价比语境纠偏)": {
        "base_url": "https://api.deepseek.com/v1",
        "model": "deepseek-chat",
    },
    "通义千问 Qwen (阿里云百炼)": {
        "base_url": "https://dashscope.aliyuncs.com/compatible-mode/v1",
        "model": "qwen-plus",
    },
    "智谱 GLM-4-Flash (免费高速)": {
        "base_url": "https://open.bigmodel.cn/api/paas/v4",
        "model": "glm-4-flash",
    },
    "豆包 Doubao (火山方舟)": {
        "base_url": "https://ark.cn-beijing.volces.com/api/v3",
        "model": "doubao-1-5-lite-32k-250115",
    },
    "Moonshot Kimi": {
        "base_url": "https://api.moonshot.cn/v1",
        "model": "moonshot-v1-8k",
    },
    "Google Gemini": {
        "base_url": "https://generativelanguage.googleapis.com/v1beta/openai",
        "model": "gemini-2.5-flash",
    },
    "OpenAI": {
        "base_url": "https://api.openai.com/v1",
        "model": "gpt-4o-mini",
    },
    "本地 Ollama (离线免Key)": {
        "base_url": "http://127.0.0.1:11434/v1",
        "model": "qwen2.5:3b",
    },
}


SOURCE_LANGUAGES: Dict[str, str] = {
    "auto": "🌐 自动识别所说的语言 (Auto)",
    "en": "英语 (English)",
    "ja": "日语 (日本語)",
    "ko": "韩语 (한국어)",
    "yue": "粤语 (广东话)",
    "zh": "中文 (普通话)",
    "fr": "法语 (Français)",
    "de": "德语 (Deutsch)",
    "es": "西班牙语 (Español)",
    "ru": "俄语 (Русский)",
    "it": "意大利语 (Italiano)",
    "pt": "葡萄牙语 (Português)",
    "th": "泰语 (ไทย)",
    "vi": "越南语 (Tiếng Việt)",
    "ar": "阿拉伯语 (العربية)",
    "id": "印尼语 (Bahasa Indonesia)",
}


TARGET_LANGUAGES: Dict[str, str] = {
    "zh-CN": "简体中文",
    "zh-TW": "繁體中文",
    "en": "英语 (English)",
    "ja": "日语 (日本語)",
    "ko": "韩语 (한국어)",
    "fr": "法语 (Français)",
    "de": "德语 (Deutsch)",
    "es": "西班牙语 (Español)",
    "ru": "俄语 (Русский)",
}


@dataclass
class AppSettings:
    # Audio Capture: "loopback" (影视/蓝牙系统内录), "mic" (麦克风对话), "dual" (双向同传)
    capture_mode: str = "loopback"
    loopback_device: str = "auto_default"
    mic_device: str = "auto_default"
    vad_sensitivity: float = 0.55  # 0.1 (strict) ~ 0.9 (sensitive for quiet movies)
    phrase_pause_sec: float = 0.45
    enable_streaming_partials: bool = True

    # ASR Engine: "auto_hybrid" | "sense_voice" | "whisper"
    asr_engine: str = "auto_hybrid"
    source_lang: str = "auto"
    target_lang: str = "zh-CN"
    use_gpu: bool = True

    # Context & Tone Translation
    enable_context_packing: bool = True
    enable_tone_analysis: bool = True
    enable_llm_refinement: bool = False
    llm_preset: str = "DeepSeek (推荐·高性价比语境纠偏)"
    llm_base_url: str = "https://api.deepseek.com/v1"
    llm_model: str = "deepseek-chat"
    llm_api_key: str = ""

    # Floating Overlay UI
    show_overlay: bool = True
    overlay_bilingual: bool = True
    overlay_show_tone_badge: bool = True
    overlay_font_size: int = 20
    overlay_opacity: float = 0.86
    overlay_click_through: bool = False
    overlay_auto_expand_and_scale: bool = True
    overlay_keep_prev_line: bool = True
    overlay_max_height_pct: int = 45  # Max auto-expanded height as % of screen height (25..65)
    overlay_x: int = -1
    overlay_y: int = -1
    overlay_width: int = 940


class ConfigManager:
    def __init__(self) -> None:
        ensure_runtime_dirs()
        self.config_path: Path = CONFIG_DIR / "settings.json"
        self._lock = threading.Lock()
        self.settings: AppSettings = self.load()

    def load(self) -> AppSettings:
        if self.config_path.exists():
            try:
                raw: Dict[str, Any] = json.loads(self.config_path.read_text(encoding="utf-8"))
                valid_fields = {f.name for f in AppSettings.__dataclass_fields__.values()}
                filtered = {k: v for k, v in raw.items() if k in valid_fields}
                return AppSettings(**filtered)
            except Exception:
                pass
        return AppSettings()

    def save(self) -> None:
        with self._lock:
            ensure_runtime_dirs()
            self.config_path.write_text(
                json.dumps(asdict(self.settings), ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
