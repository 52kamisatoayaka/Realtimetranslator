# -*- coding: utf-8 -*-
"""
Universal WASAPI Loopback + Microphone Audio Capture Engine.
Supports:
- System Audio / Movie playback via WASAPI Loopback (including Bluetooth A2DP headphones/speakers, HDMI, USB DACs)
- Microphone / Live Dialogue (including Bluetooth Hands-Free HFP headsets, USB mics, laptop array mics)
- Dual Simultaneous Capture (System Audio + Microphone for two-way live calls)
- Automatic Bluetooth / Default Device hot-swap detection & reconnection
- Real-time acoustic prosody extraction (intonation rise/fall, vocal emphasis, cadence) for tone-aware translation
"""
from __future__ import annotations

import logging
import math
import queue
import threading
import time
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np

try:
    import pyaudiowpatch as pyaudio
except ImportError:  # pragma: no cover
    import pyaudio  # type: ignore

logger = logging.getLogger("RealTimeTranslator.Audio")

TARGET_SR = 16000

BLUETOOTH_KEYWORDS = (
    "bluetooth", "airpods", "buds", "hands-free", "handsfree", "bthhfenum",
    "btha2dp", "wh-1000", "wf-1000", "sony", "bose", "jbl", "beats",
    "sennheiser", "edifier", "漫步者", "蓝牙", "无线", "headset", "headphones",
    "earbuds", "耳机", "头戴式", "freebuds", "xiaomi", "redmi", "anker",
    "soundcore", "marshall", "qcy", "haylou",
)

EXTERNAL_KEYWORDS = (
    "usb", "hdmi", "displayport", "nvidia high definition", "external",
    "dac", "focusrite", "scarlett", "hyperx", "razer", "logitech", "外接",
)


@dataclass
class AudioDeviceItem:
    key: str               # "auto_default" or device name signature
    index: int             # PortAudio device index (-1 for auto_default)
    name: str              # Raw device name
    display_name: str      # UI friendly name with [蓝牙]/[外接] badge
    is_loopback: bool
    is_bluetooth: bool
    is_external: bool
    sample_rate: int
    channels: int


@dataclass
class ProsodyMetrics:
    pitch_trend: str = "flat"       # "rising" (升调疑问/反问), "falling" (降调陈述/感叹), "flat" (平稳)
    pitch_hz_mean: float = 0.0
    pitch_delta_hz: float = 0.0
    energy_tag: str = "normal"      # "soft" (轻声/低语), "normal", "emphatic" (激动/重音强调)
    rms_db: float = -40.0
    crest_factor: float = 1.0
    cadence_tag: str = "normal"     # "hesitant" (迟疑缓慢), "normal", "rapid" (急促紧凑)
    syllable_rate: float = 0.0


@dataclass
class AudioUtterance:
    channel: str                    # "media" (影视/系统/蓝牙播放) or "mic" (麦克风对话)
    device_label: str
    samples: np.ndarray             # float32 mono @ 16000Hz
    is_final: bool
    utterance_id: int
    duration_sec: float
    prosody: ProsodyMetrics
    timestamp: float


def classify_device_badge(name: str) -> Tuple[bool, bool, str]:
    low = name.lower()
    is_bt = any(k in low for k in BLUETOOTH_KEYWORDS)
    is_ext = (not is_bt) and any(k in low for k in EXTERNAL_KEYWORDS)
    if is_bt:
        return True, False, "🎧 [蓝牙]"
    if is_ext:
        return False, True, "🔌 [外接]"
    return False, False, "🔊 [内置]"


def downmix_to_mono(frames: np.ndarray, channels: int) -> np.ndarray:
    """Downmix arbitrary channel layouts (mono, stereo, 5.1/7.1 movie surround) to mono."""
    if channels <= 1:
        return frames.astype(np.float32, copy=False)
    reshaped = frames.reshape(-1, channels).astype(np.float32)
    if channels == 2:
        return 0.5 * (reshaped[:, 0] + reshaped[:, 1])
    if channels >= 6:
        # 5.1 / 7.1 Surround layout: [FL, FR, Center, LFE, BL, BR, ...]
        # Emphasize Center dialogue channel (index 2) so movie vocals cut through background effects!
        fl = reshaped[:, 0]
        fr = reshaped[:, 1]
        center = reshaped[:, 2]
        surround = np.mean(reshaped[:, 4:], axis=1) if channels > 4 else 0.0
        mix = (0.55 * fl + 0.55 * fr + 1.15 * center + 0.25 * surround) / 2.0
        return mix.astype(np.float32)
    return np.mean(reshaped, axis=1).astype(np.float32)


def resample_to_16k(mono: np.ndarray, orig_sr: int) -> np.ndarray:
    """Fast anti-aliased resampling to 16000 Hz mono float32."""
    if orig_sr == TARGET_SR or mono.size == 0:
        return mono
    # Simple moving-average low-pass anti-aliasing filter when downsampling >= 2x (e.g. 48kHz -> 16kHz)
    ratio = orig_sr / float(TARGET_SR)
    if orig_sr == 48000 and mono.size >= 3:
        usable = (mono.size // 3) * 3
        return np.mean(mono[:usable].reshape(-1, 3), axis=1).astype(np.float32)
    if orig_sr == 32000 and mono.size >= 2:
        usable = (mono.size // 2) * 2
        return np.mean(mono[:usable].reshape(-1, 2), axis=1).astype(np.float32)

    target_len = max(1, int(round(mono.size / ratio)))
    if ratio > 1.3 and mono.size > 8:
        kernel_size = min(5, max(2, int(round(ratio))))
        kernel = np.ones(kernel_size, dtype=np.float32) / float(kernel_size)
        filtered = np.convolve(mono, kernel, mode="same")
    else:
        filtered = mono
    x_old = np.linspace(0.0, 1.0, num=filtered.size, endpoint=False)
    x_new = np.linspace(0.0, 1.0, num=target_len, endpoint=False)
    return np.interp(x_new, x_old, filtered).astype(np.float32)


def extract_prosody_metrics(samples: np.ndarray, sr: int = TARGET_SR) -> ProsodyMetrics:
    """
    Analyze acoustic prosody directly from 16kHz speech waveform:
    1. Fundamental pitch (F0) contour at utterance start vs utterance tail -> rising question vs falling statement
    2. RMS loudness & peak-to-RMS crest factor -> soft whisper vs emphatic/emotional exclamation
    3. Envelope syllable peak rate -> hesitant/drawn-out vs rapid/urgent cadence
    """
    metrics = ProsodyMetrics()
    if samples.size < int(sr * 0.28):
        return metrics

    rms = float(np.sqrt(np.mean(np.square(samples)) + 1e-10))
    peak = float(np.max(np.abs(samples)) + 1e-8)
    rms_db = 20.0 * math.log10(max(rms, 1e-6))
    metrics.rms_db = round(rms_db, 1)
    metrics.crest_factor = round(peak / max(rms, 1e-5), 2)

    if rms_db > -17.5 or (rms_db > -22.0 and metrics.crest_factor > 5.2):
        metrics.energy_tag = "emphatic"
    elif rms_db < -34.0:
        metrics.energy_tag = "soft"
    else:
        metrics.energy_tag = "normal"

    # Estimate F0 on 32ms voiced frames using normalized autocorrelation in [75Hz, 380Hz]
    frame_len = int(0.032 * sr)  # 512 samples
    hop_len = int(0.016 * sr)    # 256 samples
    min_lag = int(sr / 380.0)    # ~42
    max_lag = int(sr / 75.0)     # ~213

    f0_values: List[Tuple[int, float]] = []
    num_frames = max(0, (samples.size - frame_len) // hop_len)
    energy_floor = max(rms * 0.45, 0.008)

    # Limit frame count for ultra-low CPU cost (< 1.5ms)
    step = max(1, num_frames // 45)
    for idx in range(0, num_frames, step):
        start = idx * hop_len
        frame = samples[start:start + frame_len]
        f_rms = float(np.sqrt(np.mean(frame * frame) + 1e-10))
        if f_rms < energy_floor:
            continue
        centered = frame - np.mean(frame)
        # FFT-based fast autocorrelation
        spec = np.fft.rfft(centered, n=1024)
        acf = np.fft.irfft(spec * np.conj(spec), n=1024)[:max_lag + 1]
        if acf[0] <= 1e-8:
            continue
        acf_norm = acf / acf[0]
        region = acf_norm[min_lag:max_lag + 1]
        if region.size == 0:
            continue
        best_offset = int(np.argmax(region))
        clarity = float(region[best_offset])
        if clarity >= 0.34:
            lag = min_lag + best_offset
            f0 = sr / float(lag)
            f0_values.append((idx, f0))

    if len(f0_values) >= 4:
        pitches = np.array([v[1] for v in f0_values], dtype=np.float32)
        metrics.pitch_hz_mean = round(float(np.median(pitches)), 1)
        k = max(2, len(pitches) // 3)
        head_f0 = float(np.median(pitches[:k]))
        tail_f0 = float(np.median(pitches[-k:]))
        delta = tail_f0 - head_f0
        metrics.pitch_delta_hz = round(delta, 1)
        rel_change = delta / max(head_f0, 80.0)
        if rel_change >= 0.14 and delta >= 18.0:
            metrics.pitch_trend = "rising"
        elif rel_change <= -0.14 and delta <= -18.0:
            metrics.pitch_trend = "falling"
        else:
            metrics.pitch_trend = "flat"

    # Estimate syllable energy peaks per second (envelope modulation)
    env_win = int(0.025 * sr)
    if samples.size > env_win * 4:
        abs_s = np.abs(samples)
        n_bins = samples.size // env_win
        env = np.mean(abs_s[:n_bins * env_win].reshape(n_bins, env_win), axis=1)
        if env.size >= 5:
            smooth = np.convolve(env, np.array([0.25, 0.5, 0.25], dtype=np.float32), mode="same")
            thresh = max(float(np.mean(smooth)) * 0.85, 0.008)
            peaks = 0
            for i in range(1, smooth.size - 1):
                if smooth[i] > thresh and smooth[i] > smooth[i - 1] and smooth[i] >= smooth[i + 1]:
                    peaks += 1
            dur = samples.size / float(sr)
            rate = peaks / max(dur, 0.3)
            metrics.syllable_rate = round(rate, 2)
            if rate >= 5.6:
                metrics.cadence_tag = "rapid"
            elif rate <= 2.1 and dur >= 1.4:
                metrics.cadence_tag = "hesitant"

    return metrics


def normalize_speech_chunk(samples: np.ndarray) -> np.ndarray:
    """Gentle automatic gain normalization so quiet Bluetooth/movie dialogue recognizes accurately."""
    if samples.size == 0:
        return samples
    centered = samples - float(np.mean(samples))
    peak = float(np.max(np.abs(centered)))
    rms = float(np.sqrt(np.mean(np.square(centered)) + 1e-10))
    if peak < 1e-4:
        return centered
    # Boost quiet speech (up to 6x gain) without clipping loud explosions
    target_rms = 0.085
    gain = min(6.0, max(0.8, target_rms / max(rms, 1e-4)))
    if peak * gain > 0.95:
        gain = 0.95 / peak
    return (centered * gain).astype(np.float32)


class _ChannelStreamWorker:
    """Manages one audio stream (either WASAPI Loopback or Microphone Input) with smart VAD & auto-reconnect."""

    def __init__(
        self,
        channel: str,
        get_device_key: Callable[[], str],
        get_vad_sensitivity: Callable[[], float],
        get_pause_sec: Callable[[], float],
        get_enable_partials: Callable[[], bool],
        on_utterance: Callable[[AudioUtterance], None],
        on_level: Callable[[str, float], None],
        on_status: Callable[[str], None],
    ) -> None:
        self.channel = channel  # "media" or "mic"
        self.get_device_key = get_device_key
        self.get_vad_sensitivity = get_vad_sensitivity
        self.get_pause_sec = get_pause_sec
        self.get_enable_partials = get_enable_partials
        self.on_utterance = on_utterance
        self.on_level = on_level
        self.on_status = on_status

        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._utt_counter = 0

    def start(self) -> None:
        if self._thread and self._thread.is_alive():
            return
        self._stop_event.clear()
        self._thread = threading.Thread(
            target=self._run_loop,
            name=f"AudioWorker-{self.channel}",
            daemon=True,
        )
        self._thread.start()

    def stop(self) -> None:
        self._stop_event.set()
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=2.0)
        self._thread = None

    def _resolve_device(self, pa: "pyaudio.PyAudio", desired_key: str) -> Optional[Dict]:
        """Resolve WASAPI Loopback or Input device, supporting Bluetooth A2DP & Hands-Free hotplug."""
        try:
            wasapi_info = pa.get_host_api_info_by_type(pyaudio.paWASAPI)
        except OSError:
            return None

        if self.channel == "media":
            # WASAPI Loopback resolution
            loopbacks = list(pa.get_loopback_device_info_generator())
            if desired_key != "auto_default":
                for dev in loopbacks:
                    if dev.get("name") == desired_key or desired_key in str(dev.get("name", "")):
                        return dev
            # Auto-follow default output device (including newly connected Bluetooth headphones!)
            try:
                return pa.get_default_wasapi_loopback()
            except Exception:
                if loopbacks:
                    return loopbacks[0]
                return None
        else:
            # Microphone resolution (prefer WASAPI, fallback to any input API for Bluetooth HFP compatibility)
            wasapi_idx = wasapi_info["index"]
            candidates = []
            all_inputs = []
            for i in range(pa.get_device_count()):
                info = pa.get_device_info_by_index(i)
                if info.get("maxInputChannels", 0) > 0 and not info.get("isLoopbackDevice", False):
                    all_inputs.append(info)
                    if info.get("hostApi") == wasapi_idx:
                        candidates.append(info)

            pool = candidates if candidates else all_inputs
            if desired_key != "auto_default":
                for dev in pool:
                    if dev.get("name") == desired_key or desired_key in str(dev.get("name", "")):
                        return dev
                for dev in all_inputs:
                    if dev.get("name") == desired_key or desired_key in str(dev.get("name", "")):
                        return dev

            default_in_idx = wasapi_info.get("defaultInputDevice", -1)
            if default_in_idx is not None and default_in_idx >= 0:
                try:
                    info = pa.get_device_info_by_index(default_in_idx)
                    if info.get("maxInputChannels", 0) > 0:
                        return info
                except Exception:
                    pass
            try:
                return pa.get_default_input_device_info()
            except Exception:
                return pool[0] if pool else None

    def _query_default_signature(self, pa: "pyaudio.PyAudio") -> str:
        try:
            if self.channel == "media":
                dev = pa.get_default_wasapi_loopback()
                return str(dev.get("name", ""))
            dev = pa.get_default_input_device_info()
            return str(dev.get("name", ""))
        except Exception:
            return ""

    def _run_loop(self) -> None:
        while not self._stop_event.is_set():
            pa = None
            stream = None
            try:
                pa = pyaudio.PyAudio()
                desired_key = self.get_device_key()
                dev = self._resolve_device(pa, desired_key)
                if not dev:
                    label = "系统播放/蓝牙内录" if self.channel == "media" else "麦克风"
                    self.on_status(f"未检测到可用的{label}设备，正在等待连接...")
                    time.sleep(1.5)
                    continue

                dev_index = int(dev["index"])
                dev_name = str(dev.get("name", "Unknown Device"))
                orig_sr = int(round(float(dev.get("defaultSampleRate", 48000))))
                max_ch = int(dev.get("maxInputChannels", 2))
                channels = min(max(1, max_ch), 8) if self.channel == "media" else min(max(1, max_ch), 2)

                _, _, badge = classify_device_badge(dev_name)
                clean_name = dev_name.replace("[Loopback]", "").strip()
                channel_prefix = "影视/内录" if self.channel == "media" else "麦克风"
                self.on_status(f"正在监听 {channel_prefix}: {badge} {clean_name} ({orig_sr}Hz/{channels}ch)")

                chunk_frames = max(256, int(orig_sr * 0.05))  # 50ms low-latency audio blocks
                pcm_queue: "queue.Queue[bytes]" = queue.Queue(maxsize=120)

                def _audio_cb(in_data, frame_count, time_info, status_flags):
                    if in_data:
                        try:
                            pcm_queue.put_nowait(in_data)
                        except queue.Full:
                            try:
                                pcm_queue.get_nowait()
                                pcm_queue.put_nowait(in_data)
                            except Exception:
                                pass
                    return (None, pyaudio.paContinue)

                stream = pa.open(
                    format=pyaudio.paFloat32,
                    channels=channels,
                    rate=orig_sr,
                    input=True,
                    input_device_index=dev_index,
                    frames_per_buffer=chunk_frames,
                    stream_callback=_audio_cb,
                )
                stream.start_stream()

                self._process_audio_queue(
                    pa=pa,
                    pcm_queue=pcm_queue,
                    orig_sr=orig_sr,
                    channels=channels,
                    active_dev_name=dev_name,
                    clean_label=f"{badge} {clean_name}",
                )

            except Exception as exc:
                logger.warning("Audio stream (%s) error, reconnecting: %s", self.channel, exc)
                self.on_status(f"音频设备切换或重连中 ({self.channel})...")
                time.sleep(1.2)
            finally:
                if stream is not None:
                    try:
                        stream.stop_stream()
                        stream.close()
                    except Exception:
                        pass
                if pa is not None:
                    try:
                        pa.terminate()
                    except Exception:
                        pass

    def _process_audio_queue(
        self,
        pa: "pyaudio.PyAudio",
        pcm_queue: "queue.Queue[bytes]",
        orig_sr: int,
        channels: int,
        active_dev_name: str,
        clean_label: str,
    ) -> None:
        # Adaptive noise floor + speech-band energy detector
        pre_roll: List[np.ndarray] = []
        pre_roll_max_chunks = 6  # 300ms pre-roll so first consonant is never clipped!
        speech_chunks: List[np.ndarray] = []
        in_speech = False
        silence_sec = 0.0
        speech_sec = 0.0
        last_partial_sec = 0.0
        noise_floor = 0.0035
        last_device_check = time.monotonic()
        current_key_snapshot = self.get_device_key()

        while not self._stop_event.is_set():
            # Hot-plug / Bluetooth device switch check every 2.5 seconds
            now_mono = time.monotonic()
            if now_mono - last_device_check >= 2.5:
                last_device_check = now_mono
                latest_key = self.get_device_key()
                if latest_key != current_key_snapshot:
                    return  # Restart stream with newly selected device
                if latest_key == "auto_default":
                    try:
                        probe_pa = pyaudio.PyAudio()
                        new_sig = self._query_default_signature(probe_pa)
                        probe_pa.terminate()
                        if new_sig and new_sig != active_dev_name:
                            logger.info("Detected default audio switch (e.g. Bluetooth): %s -> %s", active_dev_name, new_sig)
                            return
                    except Exception:
                        pass

            try:
                raw = pcm_queue.get(timeout=0.12)
            except queue.Empty:
                # NOTE: WASAPI Loopback emits NO callbacks when zero audio is playing in Windows!
                # Handle silence timeout cleanly so the last sentence before pausing a movie flushes immediately!
                self.on_level(self.channel, 0.0)
                if in_speech:
                    silence_sec += 0.12
                    if silence_sec >= self.get_pause_sec():
                        self._flush_utterance(speech_chunks, clean_label, is_final=True)
                        speech_chunks.clear()
                        in_speech = False
                        silence_sec = 0.0
                        speech_sec = 0.0
                        last_partial_sec = 0.0
                continue

            arr = np.frombuffer(raw, dtype=np.float32)
            if arr.size == 0 or not np.isfinite(arr).all():
                arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)

            mono_orig = downmix_to_mono(arr, channels)
            chunk_16k = resample_to_16k(mono_orig, orig_sr)
            if chunk_16k.size == 0:
                continue

            chunk_dur = chunk_16k.size / float(TARGET_SR)
            rms = float(np.sqrt(np.mean(chunk_16k * chunk_16k) + 1e-12))

            # Speech-band energy ratio (250Hz - 3800Hz) to distinguish human dialogue from low bass rumble in movies
            spec = np.abs(np.fft.rfft(chunk_16k))
            freqs = np.fft.rfftfreq(chunk_16k.size, d=1.0 / TARGET_SR)
            vocal_mask = (freqs >= 220.0) & (freqs <= 3900.0)
            vocal_energy = float(np.mean(spec[vocal_mask])) if np.any(vocal_mask) else rms
            total_energy = float(np.mean(spec)) + 1e-9
            vocal_ratio = vocal_energy / total_energy

            ui_level = min(1.0, math.pow(min(1.0, rms * 8.5), 0.65))
            self.on_level(self.channel, ui_level)

            # Sensitivity 0.1..0.9 -> lower threshold for higher sensitivity
            sens = min(0.95, max(0.1, self.get_vad_sensitivity()))
            base_thresh = 0.018 * (1.15 - sens)
            dynamic_thresh = max(base_thresh, min(0.028, noise_floor * (2.6 - sens * 1.1)))

            is_voiced = (rms >= dynamic_thresh) and (vocal_ratio >= 0.72 or rms >= dynamic_thresh * 1.9)

            if not in_speech:
                if not is_voiced:
                    noise_floor = 0.94 * noise_floor + 0.06 * rms
                pre_roll.append(chunk_16k)
                if len(pre_roll) > pre_roll_max_chunks:
                    pre_roll.pop(0)

                if is_voiced:
                    in_speech = True
                    self._utt_counter += 1
                    speech_chunks = list(pre_roll)
                    pre_roll.clear()
                    speech_sec = sum(c.size for c in speech_chunks) / float(TARGET_SR)
                    silence_sec = 0.0
                    last_partial_sec = 0.0
            else:
                speech_chunks.append(chunk_16k)
                speech_sec += chunk_dur

                if is_voiced:
                    silence_sec = 0.0
                else:
                    silence_sec += chunk_dur

                # Emit fast streaming partial hypothesis while speaker is still talking!
                if (
                    self.get_enable_partials()
                    and speech_sec >= 0.75
                    and (speech_sec - last_partial_sec) >= 0.75
                    and silence_sec < 0.25
                ):
                    last_partial_sec = speech_sec
                    self._flush_utterance(speech_chunks, clean_label, is_final=False)

                pause_target = self.get_pause_sec()
                # Smart movie BGM breath segmentation:
                # If continuous speech + background music exceeds 5.2s, split cleanly on even a brief 0.16s vocal dip,
                # or force-commit at 8.2s with 0.25s overlap so subtitles never stall during action movies!
                should_finalize = (
                    (silence_sec >= pause_target)
                    or (speech_sec >= 5.2 and silence_sec >= 0.16)
                    or (speech_sec >= 8.2)
                )

                if should_finalize:
                    tail_overlap = speech_chunks[-4:] if speech_sec >= 8.2 and silence_sec < 0.15 else []
                    self._flush_utterance(speech_chunks, clean_label, is_final=True)
                    speech_chunks.clear()
                    if tail_overlap:
                        pre_roll = list(tail_overlap)
                    in_speech = False
                    silence_sec = 0.0
                    speech_sec = 0.0
                    last_partial_sec = 0.0

    def _flush_utterance(self, chunks: List[np.ndarray], label: str, is_final: bool) -> None:
        if not chunks:
            return
        full_audio = np.concatenate(chunks)
        dur = full_audio.size / float(TARGET_SR)
        if is_final and dur < 0.30:
            return
        # Extract prosody on raw dynamics BEFORE AGC normalization!
        prosody = extract_prosody_metrics(full_audio, TARGET_SR) if is_final else ProsodyMetrics()
        norm_audio = normalize_speech_chunk(full_audio)

        utt = AudioUtterance(
            channel=self.channel,
            device_label=label,
            samples=norm_audio,
            is_final=is_final,
            utterance_id=self._utt_counter,
            duration_sec=round(dur, 2),
            prosody=prosody,
            timestamp=time.time(),
        )
        self.on_utterance(utt)


class AudioCaptureManager:
    """High-level coordinator supporting Loopback (movies/Bluetooth), Microphone (dialogue), or Dual Simultaneous mode."""

    def __init__(
        self,
        get_settings: Callable,
        on_utterance: Callable[[AudioUtterance], None],
        on_level: Callable[[str, float], None],
        on_status: Callable[[str], None],
    ) -> None:
        self.get_settings = get_settings
        self.on_utterance = on_utterance
        self.on_level = on_level
        self.on_status = on_status
        self._media_worker: Optional[_ChannelStreamWorker] = None
        self._mic_worker: Optional[_ChannelStreamWorker] = None
        self._running = False

    @staticmethod
    def list_devices() -> Tuple[List[AudioDeviceItem], List[AudioDeviceItem]]:
        """Enumerate all WASAPI Loopback (including Bluetooth headphones/speakers) and Microphone devices."""
        loopback_items: List[AudioDeviceItem] = [
            AudioDeviceItem(
                key="auto_default",
                index=-1,
                name="auto_default",
                display_name="⭐ 跟随系统当前播放设备 (推荐·蓝牙耳机/音响切换自动识别)",
                is_loopback=True,
                is_bluetooth=False,
                is_external=False,
                sample_rate=48000,
                channels=2,
            )
        ]
        mic_items: List[AudioDeviceItem] = [
            AudioDeviceItem(
                key="auto_default",
                index=-1,
                name="auto_default",
                display_name="⭐ 跟随系统默认麦克风 (推荐·含蓝牙通话麦/外接麦)",
                is_loopback=False,
                is_bluetooth=False,
                is_external=False,
                sample_rate=16000,
                channels=1,
            )
        ]

        pa = None
        try:
            pa = pyaudio.PyAudio()
            seen_loop = set()
            for dev in pa.get_loopback_device_info_generator():
                raw_name = str(dev.get("name", ""))
                if not raw_name or raw_name in seen_loop:
                    continue
                seen_loop.add(raw_name)
                clean = raw_name.replace("[Loopback]", "").strip()
                is_bt, is_ext, badge = classify_device_badge(clean)
                sr = int(round(float(dev.get("defaultSampleRate", 48000))))
                ch = int(dev.get("maxInputChannels", 2))
                loopback_items.append(
                    AudioDeviceItem(
                        key=raw_name,
                        index=int(dev["index"]),
                        name=raw_name,
                        display_name=f"{badge} {clean} ({sr}Hz)",
                        is_loopback=True,
                        is_bluetooth=is_bt,
                        is_external=is_ext,
                        sample_rate=sr,
                        channels=ch,
                    )
                )

            try:
                wasapi_idx = pa.get_host_api_info_by_type(pyaudio.paWASAPI)["index"]
            except Exception:
                wasapi_idx = -1

            seen_mic = set()
            for i in range(pa.get_device_count()):
                dev = pa.get_device_info_by_index(i)
                if dev.get("isLoopbackDevice", False) or int(dev.get("maxInputChannels", 0)) <= 0:
                    continue
                if wasapi_idx >= 0 and dev.get("hostApi") != wasapi_idx:
                    # Also keep Bluetooth Hands-Free devices even if exposed via MME/WDM when WASAPI hides them
                    raw_check = str(dev.get("name", ""))
                    if not classify_device_badge(raw_check)[0]:
                        continue
                raw_name = str(dev.get("name", "")).strip()
                if not raw_name or raw_name in seen_mic:
                    continue
                seen_mic.add(raw_name)
                is_bt, is_ext, badge = classify_device_badge(raw_name)
                sr = int(round(float(dev.get("defaultSampleRate", 16000))))
                ch = int(dev.get("maxInputChannels", 1))
                mic_items.append(
                    AudioDeviceItem(
                        key=raw_name,
                        index=int(dev["index"]),
                        name=raw_name,
                        display_name=f"{badge} {raw_name} ({sr}Hz)",
                        is_loopback=False,
                        is_bluetooth=is_bt,
                        is_external=is_ext,
                        sample_rate=sr,
                        channels=ch,
                    )
                )
        except Exception as exc:
            logger.error("Failed enumerating audio devices: %s", exc)
        finally:
            if pa is not None:
                try:
                    pa.terminate()
                except Exception:
                    pass

        return loopback_items, mic_items

    @property
    def is_running(self) -> bool:
        return self._running

    def start(self) -> None:
        self.stop()
        cfg = self.get_settings()
        mode = cfg.capture_mode  # "loopback", "mic", "dual"
        self._running = True

        if mode in ("loopback", "dual"):
            self._media_worker = _ChannelStreamWorker(
                channel="media",
                get_device_key=lambda: self.get_settings().loopback_device,
                get_vad_sensitivity=lambda: self.get_settings().vad_sensitivity,
                get_pause_sec=lambda: self.get_settings().phrase_pause_sec,
                get_enable_partials=lambda: self.get_settings().enable_streaming_partials,
                on_utterance=self.on_utterance,
                on_level=self.on_level,
                on_status=self.on_status,
            )
            self._media_worker.start()

        if mode in ("mic", "dual"):
            self._mic_worker = _ChannelStreamWorker(
                channel="mic",
                get_device_key=lambda: self.get_settings().mic_device,
                get_vad_sensitivity=lambda: self.get_settings().vad_sensitivity,
                get_pause_sec=lambda: self.get_settings().phrase_pause_sec,
                get_enable_partials=lambda: self.get_settings().enable_streaming_partials,
                on_utterance=self.on_utterance,
                on_level=self.on_level,
                on_status=self.on_status,
            )
            self._mic_worker.start()

    def stop(self) -> None:
        self._running = False
        if self._media_worker:
            self._media_worker.stop()
            self._media_worker = None
        if self._mic_worker:
            self._mic_worker.stop()
            self._mic_worker = None
        self.on_level("media", 0.0)
        self.on_level("mic", 0.0)
