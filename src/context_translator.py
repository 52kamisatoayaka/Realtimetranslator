# -*- coding: utf-8 -*-
"""
Context-Aware & Tone-Deviation Correction Translation Engine.

Solves two core challenges of live speech & movie dialogue translation:
1. Context Continuity ("结合上下文判断翻译是否合理"):
   - Maintains a rolling scene/conversation context window of recent utterances.
   - In Free Neural Mode (zero API key): packs prior utterance context alongside the current line so the
     neural transformer resolves pronouns (he/she/it/they), omitted subjects (Japanese/Korean/Chinese),
     and domain polysemy consistently with the dialogue scene.
   - In LLM Deep Context Mode (DeepSeek/Qwen/Doubao/Gemini/OpenAI/Ollama): passes the recent dialogue
     history + acoustic tone profile + ASR raw text to simultaneously fix ASR homophone errors and produce
     idiomatic, context-coherent subtitles.

2. Tone & Pragmatic Nuance Correction ("识别因语气所造成的部分偏差"):
   - Fuses SenseVoice acoustic emotion tags (ANGRY, HAPPY, SAD, SURPRISED, FEARFUL, DISGUSTED),
     paralinguistic events (Laughter, Cry, Sigh), waveform prosody (rising question pitch, emphatic loudness,
     hesitant slow cadence), and pragmatic discourse cues (irony/sarcasm triggers, Japanese/English polite
     refusals, rhetorical questions) to prevent flat/misleading literal translations.
"""
from __future__ import annotations

import json
import logging
import re
import threading
import time
import urllib.parse
from collections import deque
from dataclasses import dataclass
from typing import Deque, Dict, List, Optional, Tuple

import requests

from audio_capture import ProsodyMetrics

logger = logging.getLogger("RealTimeTranslator.Translator")

CONTEXT_SEP = " ||| "


@dataclass
class ToneProfile:
    badge: str                  # Short UI badge, e.g. "😠 愤怒/激动", "❓ 升调疑问", "😊 愉悦/笑声", "🤔 委婉迟疑"
    has_nuance: bool            # Whether non-neutral tone/prosody was detected
    llm_instruction: str        # Explicit pragmatic guidance for LLM context referee
    is_rising_question: bool = False
    is_emphatic: bool = False
    is_sarcasm_candidate: bool = False
    is_hesitant_polite: bool = False


@dataclass
class ContextTurn:
    timestamp: float
    channel: str                # "media" or "mic"
    src_lang: str
    src_text: str
    translated_text: str
    tone_badge: str


@dataclass
class TranslationOutput:
    original_text: str
    corrected_src_text: str     # Filled if LLM fixed an ASR homophone slip based on context
    translated_text: str
    tone_badge: str
    refinement_note: str        # Explains how context/tone adjusted the translation
    provider_used: str
    latency_ms: int


EMOTION_MAP: Dict[str, Tuple[str, str]] = {
    "HAPPY": ("😊 愉悦/轻快", "说话人声学情绪愉悦轻快，译文用词应自然明快、富有感染力"),
    "ANGRY": ("😠 激动/不满", "说话人声学情绪愤怒或激动，注意体现强烈语气、质问或抗议感，切忌平淡"),
    "SAD": ("😢 低落/伤感", "说话人声学情绪低落悲伤，译文语气应柔和低沉、贴合伤感语境"),
    "SURPRISED": ("😲 惊讶/意外", "说话人声学情绪充满惊讶，注意使用感叹或反问语气词（如‘竟然/怎么会/不会吧’）"),
    "FEARFUL": ("😨 紧张/不安", "说话人声音紧张急促或害怕，译文应体现慌乱或担忧语气"),
    "DISGUSTED": ("😒 嫌弃/反感", "说话人带有明显嫌弃、不耐烦或反讽情绪，结合上下文判断是否在说反话或吐槽"),
    "NEUTRAL": ("😐 平稳", ""),
}

EVENT_MAP: Dict[str, Tuple[str, str]] = {
    "Laughter": ("😄 伴随笑声", "说话时伴有笑声，可能是开玩笑、调侃或轻松自嘲，请结合上下文避免死板直译"),
    "Cry": ("😭 伴随哭腔", "说话时带有哭腔或哽咽，译文需贴合悲痛或委屈情绪"),
    "Applause": ("👏 现场掌声", "背景有掌声，多为演讲、致谢或祝贺语境"),
}

# Pragmatic phrases notorious for literal-translation distortion when spoken with specific tones
SARCASM_EN_PATTERNS = (
    r"\byeah,?\s*right\b",
    r"\boh,?\s*great\b",
    r"\bjust\s+great\b",
    r"\btell\s+me\s+about\s+it\b",
    r"\bbig\s+deal\b",
    r"\bgood\s+luck\s+with\s+that\b",
    r"\bwhat\s+a\s+surprise\b",
    r"\bsure\s+you\s+(did|are|will)\b",
)

HESITANT_POLITE_PATTERNS = (
    r"ちょっと(難しい|厳しい|考えさせて|それは)",
    r"また今度",
    r"検討(します|させて)",
    r"いいです",  # In Japanese, falling/hesitant "いいです" often means "No thanks", whereas rising/bright means "Sure/Good"!
    r"글쎄요",
    r"좀\s*어려울",
    r"\bi'?m\s+not\s+so\s+sure\b",
    r"\bwe'?ll\s+see\b",
)


def build_tone_profile(
    text: str,
    src_lang: str,
    acoustic_emotion: str,
    acoustic_event: str,
    prosody: ProsodyMetrics,
) -> ToneProfile:
    """Fuse acoustic emotion, vocal prosody, and pragmatic lexical patterns into a unified ToneProfile."""
    badges: List[str] = []
    hints: List[str] = []
    has_nuance = False

    emo_key = (acoustic_emotion or "NEUTRAL").upper()
    if emo_key in EMOTION_MAP and emo_key != "NEUTRAL":
        b, h = EMOTION_MAP[emo_key]
        badges.append(b)
        hints.append(h)
        has_nuance = True

    if acoustic_event in EVENT_MAP:
        b, h = EVENT_MAP[acoustic_event]
        badges.append(b)
        hints.append(h)
        has_nuance = True

    is_rising_q = False
    if prosody.pitch_trend == "rising":
        is_rising_q = True
        has_nuance = True
        if "?" not in text and "？" not in text:
            badges.append("↗ 升调疑问")
            hints.append("声学基频句末明显上扬（升调），即使语音识别未打问号，说话人实际是在发问、确认或反问")
        else:
            badges.append("↗ 升调追问")

    is_emphatic = False
    if prosody.energy_tag == "emphatic" and emo_key == "NEUTRAL":
        is_emphatic = True
        has_nuance = True
        badges.append("🔥 重音强调")
        hints.append("说话人音量与重音明显增强，属于强调或感叹语气")
    elif prosody.energy_tag == "soft" and emo_key == "NEUTRAL":
        badges.append("🔉 轻声低语")
        hints.append("说话人压低声音轻声低语，语气较为私密、谨慎或柔和")

    is_hesitant = False
    if prosody.cadence_tag == "hesitant":
        is_hesitant = True
        has_nuance = True
        badges.append("🤔 语速迟疑")
        hints.append("说话人语速缓慢停顿，带有犹豫、思考或委婉推托的意味")
    elif prosody.cadence_tag == "rapid" and not badges:
        badges.append("⚡ 语速急促")
        hints.append("说话人语速较快，语气紧迫或情绪连贯")

    # Lexical + Tone pragmatic cross-check
    low_text = text.lower()
    is_sarcasm = False
    if src_lang == "en" and any(re.search(p, low_text) for p in SARCASM_EN_PATTERNS):
        if emo_key in ("ANGRY", "DISGUSTED", "SAD") or acoustic_event == "Laughter" or prosody.pitch_trend == "falling":
            is_sarcasm = True
            has_nuance = True
            badges.append("🎭 反语/吐槽")
            hints.append("英文习语结合当前声学语气极可能为反话/讽刺吐槽（例如 'Yeah right'='才怪/得了吧'，'Tell me about it'='可不是嘛/谁说不是呢'），切勿按字面褒义直译")

    if any(re.search(p, low_text) for p in HESITANT_POLITE_PATTERNS):
        if is_hesitant or emo_key in ("SAD", "FEARFUL", "DISGUSTED") or src_lang in ("ja", "ko"):
            is_hesitant = True
            has_nuance = True
            if "🎭 委婉语气" not in badges:
                badges.append("🎭 委婉语境")
            hints.append("包含日语/韩语/英语常见委婉客套表达（如日语‘いいです/ちょっと…’在拒绝语境下意为‘不用了/不太方便’），请结合上文判断是赞同还是委婉拒绝")

    if not badges:
        badge_str = "😐 语气平稳"
    else:
        badge_str = " · ".join(badges[:2])

    return ToneProfile(
        badge=badge_str,
        has_nuance=has_nuance,
        llm_instruction="；".join(hints) if hints else "正常自然口语语气",
        is_rising_question=is_rising_q,
        is_emphatic=is_emphatic,
        is_sarcasm_candidate=is_sarcasm,
        is_hesitant_polite=is_hesitant,
    )


def _normalize_lang_code_for_match(lang: str) -> str:
    l = lang.lower().split("-")[0]
    if l == "yue":
        return "zh"
    return l


class ContextAwareTranslator:
    """Dual-engine real-time translator with rolling context memory and acoustic tone correction."""

    def __init__(self) -> None:
        self._history: Deque[ContextTurn] = deque(maxlen=10)
        self._lock = threading.Lock()
        self._http = requests.Session()
        self._http.headers.update(
            {
                "User-Agent": (
                    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                    "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
                )
            }
        )
        self._edge_jwt: Optional[str] = None
        self._edge_jwt_exp: float = 0.0

    def clear_context(self) -> None:
        with self._lock:
            self._history.clear()

    def get_recent_context(self, limit: int = 6) -> List[ContextTurn]:
        with self._lock:
            return list(self._history)[-limit:]

    def commit_context(self, turn: ContextTurn) -> None:
        with self._lock:
            self._history.append(turn)

    # ------------------------------------------------------------------
    # Free Neural Translation Providers (Out-of-the-Box, Zero API Key)
    # ------------------------------------------------------------------
    def _translate_google_gtx(self, text: str, src_lang: str, target_lang: str) -> Optional[str]:
        sl = "auto" if src_lang in ("auto", "") else ("zh-CN" if src_lang in ("zh", "yue") else src_lang)
        tl = target_lang
        url = (
            "https://translate.googleapis.com/translate_a/single"
            f"?client=gtx&sl={urllib.parse.quote(sl)}&tl={urllib.parse.quote(tl)}&dt=t&q={urllib.parse.quote(text)}"
        )
        resp = self._http.get(url, timeout=3.2)
        if resp.status_code != 200:
            return None
        data = resp.json()
        if isinstance(data, list) and data and isinstance(data[0], list):
            parts = [seg[0] for seg in data[0] if isinstance(seg, list) and seg and seg[0]]
            out = "".join(parts).strip()
            return out or None
        return None

    def _translate_mymemory(self, text: str, src_lang: str, target_lang: str) -> Optional[str]:
        sl = "en" if src_lang in ("auto", "") else ("zh-CN" if src_lang in ("zh", "yue") else src_lang)
        url = (
            "https://api.mymemory.translated.net/get"
            f"?q={urllib.parse.quote(text)}&langpair={urllib.parse.quote(sl)}|{urllib.parse.quote(target_lang)}"
        )
        resp = self._http.get(url, timeout=3.8)
        if resp.status_code != 200:
            return None
        data = resp.json()
        out = str(data.get("responseData", {}).get("translatedText", "")).strip()
        if out and "MYMEMORY WARNING" not in out.upper():
            return out
        return None

    def _translate_bing_web(self, text: str, src_lang: str, target_lang: str) -> Optional[str]:
        # Lightweight dictionary/phrase fallback via Youdao JSON endpoint for EN/JA/KO/FR <-> ZH in Mainland China
        if target_lang.startswith("zh"):
            url = (
                "https://fanyi.youdao.com/translate"
                f"?doctype=json&type=AUTO&i={urllib.parse.quote(text)}"
            )
            resp = self._http.get(url, timeout=3.0)
            if resp.status_code == 200:
                data = resp.json()
                if data.get("errorCode") == 0:
                    rows = data.get("translateResult", [])
                    segs = [item.get("tgt", "") for row in rows for item in row if isinstance(item, dict)]
                    joined = "".join(segs).strip()
                    if joined:
                        return joined
        return None

    def _free_neural_translate_raw(self, text: str, src_lang: str, target_lang: str) -> Tuple[str, str]:
        """Try fastest free neural translation endpoints with automatic Mainland China failover."""
        providers = (
            ("Google-Neural", self._translate_google_gtx),
            ("Youdao-Neural", self._translate_bing_web),
            ("MyMemory-Neural", self._translate_mymemory),
        )
        for name, fn in providers:
            try:
                res = fn(text, src_lang, target_lang)
                if res:
                    return res, name
            except Exception as exc:
                logger.debug("Provider %s skipped: %s", name, exc)
        return text, "Fallback-Original"

    def _apply_free_mode_tone_heuristics(
        self,
        src_text: str,
        src_lang: str,
        target_lang: str,
        draft: str,
        tone: ToneProfile,
        recent_ctx: List[ContextTurn],
    ) -> Tuple[str, str]:
        """
        Apply fast pragmatic tone adjustments when LLM API is not enabled:
        - Rising-intonation unspoken question correction
        - Common English sarcasm & Japanese polite-refusal disambiguation using context & tone
        """
        refined = draft.strip()
        notes: List[str] = []

        # 1. Sarcasm pragmatic lexicon in English -> Chinese
        if target_lang.startswith("zh") and src_lang == "en":
            low = src_text.strip().lower().rstrip(".! ")
            if low in ("yeah right", "yeah, right") and (tone.is_sarcasm_candidate or tone.has_nuance):
                refined = "得了吧，怎么可能。"
                notes.append("检测到反讽语气，已将字面‘是的，对’纠偏为口语反语")
            elif low == "tell me about it":
                refined = "可不是嘛！（谁说不是呢）"
                notes.append("结合口语语境纠偏习语（意为强烈赞同而非‘告诉我’）")
            elif low in ("oh great", "oh, great", "just great") and "😠" in tone.badge or "😒" in tone.badge:
                refined = "哦，那可真是“太妙”了（真是糟透了）。"
                notes.append("检测到不满声学语气，已按反话纠偏")

        # 2. Japanese context-dependent "いいです" (Yes/Good vs No thank you)
        if target_lang.startswith("zh") and src_lang == "ja":
            if re.fullmatch(r"(もう)?いいです[。！!]*", src_text.strip()):
                last_was_offer = any(
                    ("?" in c.src_text or "？" in c.src_text or "ますか" in c.src_text or "いかが" in c.src_text)
                    for c in recent_ctx[-2:]
                )
                if tone.is_hesitant_polite or "😠" in tone.badge or "😢" in tone.badge or last_was_offer:
                    refined = "不用了，谢谢。（够了）"
                    notes.append("结合上文提问与语气，日语‘いいです’此处表委婉拒绝而非‘很好’")

        # 3. Rising pitch intonation question restoration (when ASR omitted '?')
        if (
            tone.is_rising_question
            and "?" not in src_text
            and "？" not in src_text
            and not refined.endswith(("?", "？", "吗", "吗？", "呢？"))
        ):
            if target_lang == "zh-CN":
                core = refined.rstrip("。！!. ")
                if len(core) <= 18 and not any(w in core for w in ("什么", "怎么", "谁", "哪", "为什么", "难道")):
                    refined = f"{core}吗？"
                else:
                    refined = f"{core}？"
                notes.append("检测到句末升调疑问语调，已自动补全疑问语气")
            elif target_lang == "en":
                refined = refined.rstrip(".! ") + "?"
                notes.append("Rising pitch contour detected -> converted to question intonation")

        # 4. Emphatic exclamation restoration
        elif tone.is_emphatic and not refined.endswith(("!", "！", "?", "？")):
            if target_lang.startswith("zh"):
                refined = refined.rstrip("。. ") + "！"
            else:
                refined = refined.rstrip(". ") + "!"

        return refined, "；".join(notes)

    def translate_fast_with_context(
        self,
        text: str,
        src_lang: str,
        target_lang: str,
        tone: ToneProfile,
        enable_context_packing: bool = True,
        is_partial: bool = False,
    ) -> TranslationOutput:
        """
        Stage 1 (<250ms): Instant neural translation with sliding context-anchor packing + tone adaptation.
        """
        t0 = time.perf_counter()

        # If source language already matches target language, skip redundant translation!
        if _normalize_lang_code_for_match(src_lang) == _normalize_lang_code_for_match(target_lang):
            # Handle Cantonese -> Simplified Mandarin smoothing if needed, otherwise direct display
            if not (src_lang == "yue" and target_lang == "zh-CN"):
                return TranslationOutput(
                    original_text=text,
                    corrected_src_text="",
                    translated_text=text,
                    tone_badge=tone.badge,
                    refinement_note="",
                    provider_used="同语种直显",
                    latency_ms=int((time.perf_counter() - t0) * 1000),
                )

        recent = self.get_recent_context(limit=3)
        used_ctx_pack = False
        draft = ""
        provider = ""

        # Pack immediate preceding line (< 18s ago, same language) so Neural MT resolves pronouns & polysemy!
        if enable_context_packing and not is_partial and recent:
            prev = recent[-1]
            if (time.time() - prev.timestamp) <= 18.0 and prev.src_lang == src_lang and len(prev.src_text) <= 90:
                packed_query = f"{prev.src_text}\n{text}"
                packed_res, provider = self._free_neural_translate_raw(packed_query, src_lang, target_lang)
                lines = [ln.strip() for ln in packed_res.splitlines() if ln.strip()]
                if len(lines) >= 2:
                    draft = lines[-1]
                    used_ctx_pack = True

        if not draft:
            draft, provider = self._free_neural_translate_raw(text, src_lang, target_lang)

        if is_partial:
            return TranslationOutput(
                original_text=text,
                corrected_src_text="",
                translated_text=draft,
                tone_badge=tone.badge,
                refinement_note="",
                provider_used=provider,
                latency_ms=int((time.perf_counter() - t0) * 1000),
            )

        refined, note = self._apply_free_mode_tone_heuristics(
            src_text=text,
            src_lang=src_lang,
            target_lang=target_lang,
            draft=draft,
            tone=tone,
            recent_ctx=recent,
        )
        if used_ctx_pack and not note:
            note = "🔗 已关联上文语境消歧"
        elif used_ctx_pack and note:
            note = f"🔗 关联上文 + {note}"

        return TranslationOutput(
            original_text=text,
            corrected_src_text="",
            translated_text=refined,
            tone_badge=tone.badge,
            refinement_note=note,
            provider_used=provider,
            latency_ms=int((time.perf_counter() - t0) * 1000),
        )

    # ------------------------------------------------------------------
    # Stage 2: Deep LLM Context & Tone Deviation Referee
    # ------------------------------------------------------------------
    def refine_with_llm(
        self,
        text: str,
        src_lang: str,
        target_lang: str,
        channel: str,
        tone: ToneProfile,
        draft_translation: str,
        base_url: str,
        api_key: str,
        model: str,
    ) -> Optional[TranslationOutput]:
        """
        Deep Context & Tone Refinement using OpenAI-compatible LLM (DeepSeek / Qwen / Doubao / Gemini / OpenAI / Local Ollama).
        Simultaneously:
        1. Fixes ASR homophone / misrecognition errors using surrounding movie/conversation plot context.
        2. Adjusts translation for speaker emotion, sarcasm, hesitation, rising question intonation, and idioms.
        """
        is_local_ollama = "127.0.0.1" in base_url or "localhost" in base_url
        if not api_key.strip() and not is_local_ollama:
            return None

        t0 = time.perf_counter()
        recent = self.get_recent_context(limit=6)
        history_lines = []
        for idx, item in enumerate(recent, 1):
            role = "影视/对方" if item.channel == "media" else "我方麦克风"
            history_lines.append(
                f"{idx}. [{role}][{item.tone_badge}] 原文: {item.src_text} -> 译文: {item.translated_text}"
            )
        history_block = "\n".join(history_lines) if history_lines else "（当前为对话首句，无前文）"

        scene_type = "影视剧/视频系统音频" if channel == "media" else "实时真人麦克风对话"
        system_prompt = (
            "你是一位顶尖的影视同传与实时对话翻译专家。你的任务是结合【前文对话上下文】与【声学语气/语调特征】，"
            "判断语音识别原文是否存在同音词识别偏差，以及初步直译是否因语气（如反讽、玩笑、愤怒、迟疑委婉、升调疑问、省略主语）而产生偏差，"
            "输出最自然、准确、贴合人物语气的目标语言译文。\n"
            "请严格只输出一行合法的 JSON 对象，格式如下（不要输出 Markdown 代码块）：\n"
            '{"corrected_src": "若原文有明显同音识别错误则给出修正原文否则留空字符串", '
            '"translation": "最终精准译文", '
            '"note": "若结合上下文或语气做了纠偏，用15字以内简述原因（如：结合上文修正代词 / 反讽语气意译），若无特殊纠偏则留空字符串"}'
        )

        user_prompt = (
            f"【场景】: {scene_type}\n"
            f"【源语言】: {src_lang} -> 【目标语言】: {target_lang}\n"
            f"【近期上下文历史】:\n{history_block}\n\n"
            f"【当前句声学语气与语调】: {tone.badge}（提示：{tone.llm_instruction}）\n"
            f"【当前语音识别原文】: {text}\n"
            f"【初步直译参考】: {draft_translation}\n"
            "请结合上下文合理性与说话人语气输出 JSON："
        )

        endpoint = base_url.rstrip("/") + "/chat/completions"
        headers = {"Content-Type": "application/json"}
        if api_key.strip():
            headers["Authorization"] = f"Bearer {api_key.strip()}"

        payload = {
            "model": model.strip(),
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "temperature": 0.2,
            "max_tokens": 260,
        }

        try:
            resp = self._http.post(endpoint, headers=headers, json=payload, timeout=7.5)
            if resp.status_code != 200:
                logger.warning("LLM API HTTP %d: %s", resp.status_code, resp.text[:180])
                return None

            body = resp.json()
            content = (
                body.get("choices", [{}])[0]
                .get("message", {})
                .get("content", "")
                .strip()
            )
            if not content:
                return None

            # Strip optional ```json fences
            cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", content, flags=re.IGNORECASE).strip()
            match = re.search(r"\{.*\}", cleaned, flags=re.DOTALL)
            if match:
                parsed = json.loads(match.group(0))
                final_trans = str(parsed.get("translation", "")).strip() or draft_translation
                corr_src = str(parsed.get("corrected_src", "")).strip()
                if corr_src == text:
                    corr_src = ""
                note = str(parsed.get("note", "")).strip()
                if note:
                    note = f"✨ {note}"
                elif final_trans != draft_translation:
                    note = "✨ 大模型已结合语境润色"
            else:
                final_trans = cleaned
                corr_src = ""
                note = "✨ 大模型语境精译"

            return TranslationOutput(
                original_text=text,
                corrected_src_text=corr_src,
                translated_text=final_trans,
                tone_badge=tone.badge,
                refinement_note=note,
                provider_used=f"LLM ({model})",
                latency_ms=int((time.perf_counter() - t0) * 1000),
            )
        except Exception as exc:
            logger.warning("LLM refinement error: %s", exc)
            return None

    def test_llm_connection(self, base_url: str, api_key: str, model: str) -> Tuple[bool, str]:
        """One-click diagnostic test for user's LLM API configuration."""
        is_local = "127.0.0.1" in base_url or "localhost" in base_url
        if not api_key.strip() and not is_local:
            return False, "请先输入 API Key（或切换至本地 Ollama 免 Key 模式）"
        endpoint = base_url.rstrip("/") + "/chat/completions"
        headers = {"Content-Type": "application/json"}
        if api_key.strip():
            headers["Authorization"] = f"Bearer {api_key.strip()}"
        payload = {
            "model": model.strip(),
            "messages": [{"role": "user", "content": "Reply with OK"}],
            "max_tokens": 12,
        }
        t0 = time.perf_counter()
        try:
            resp = self._http.post(endpoint, headers=headers, json=payload, timeout=8.0)
            ms = int((time.perf_counter() - t0) * 1000)
            if resp.status_code == 200:
                return True, f"连接成功！模型 {model} 响应耗时 {ms}ms"
            return False, f"HTTP {resp.status_code}: {resp.text[:140]}"
        except Exception as exc:
            return False, f"连接失败: {exc}"
