# -*- coding: utf-8 -*-
"""
Audiolivro Studio — sonorização de uma narração já pronta.

Entrada: arquivo de áudio com a narração pronta (MP3 recomendado; também aceita WAV,
M4A, FLAC, OGG e AAC).
Saída: MP3 compacto por padrão (96, 128 ou 192 kbps), ou WAV PCM 16-bit opcional.

O programa NÃO gera nem substitui a voz. Ele transcreve o áudio localmente com
faster-whisper, identifica palavras/cenas por regras simples e posiciona os efeitos
nos tempos correspondentes. O processamento é local depois do download inicial
 do modelo de transcrição.
"""

from __future__ import annotations

import hashlib
import os
import re
import subprocess
import time
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

import gradio as gr
import numpy as np
import soundfile as sf

OUTPUT_DIR = Path(__file__).resolve().parent / "audiolivros_sonorizados"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

_MODELS: dict[str, object] = {}
SUPPORTED_AUDIO = [".mp3", ".wav", ".m4a", ".flac", ".ogg", ".aac"]


# ---------------------------------------------------------------------------
# Modelos e transcrição
# ---------------------------------------------------------------------------

def get_whisper_model(model_size: str):
    """Carrega e mantém em memória o modelo de transcrição escolhido."""
    if model_size not in _MODELS:
        from faster_whisper import WhisperModel

        cpu_threads = max(2, min(8, (os.cpu_count() or 4) - 1))
        _MODELS[model_size] = WhisperModel(
            model_size,
            device="cpu",
            compute_type="int8",
            cpu_threads=cpu_threads,
        )
    return _MODELS[model_size]


def transcribe_audio(
    audio_path: str,
    model_size: str,
    language_choice: str,
    progress,
) -> tuple[list[dict], str, float | None, float | None]:
    """Transcreve a narração e guarda o tempo de início/fim de cada trecho."""
    model = get_whisper_model(model_size)
    language = "pt" if language_choice == "Português" else None

    segments_iter, info = model.transcribe(
        audio_path,
        language=language,
        beam_size=3,
        vad_filter=True,
        condition_on_previous_text=True,
        word_timestamps=False,
    )

    segments: list[dict] = []
    for segment in segments_iter:
        text = (segment.text or "").strip()
        if text:
            segments.append({
                "start": max(0.0, float(segment.start)),
                "end": max(0.0, float(segment.end)),
                "text": text,
            })

    detected_language = getattr(info, "language", None) or "desconhecido"
    language_probability = getattr(info, "language_probability", None)
    duration = getattr(info, "duration", None)

    if not segments:
        raise RuntimeError(
            "Não consegui reconhecer fala no arquivo. Confira se o áudio contém uma narração audível."
        )

    return segments, detected_language, language_probability, duration


# ---------------------------------------------------------------------------
# Análise básica do texto reconhecido
# ---------------------------------------------------------------------------

def normalize_text(text: str) -> str:
    text = unicodedata.normalize("NFKD", text.lower())
    return "".join(char for char in text if not unicodedata.combining(char))


EFFECT_KEYWORDS = {
    "thunder": (
        "trovao", "trovoes", "tempestade", "relampago", "relampagos", "raio", "raios",
    ),
    "rain": (
        "chuva", "chovia", "chovendo", "temporal", "pingos", "goteira", "aguaceiro",
    ),
    "wind": (
        "vento", "ventania", "brisa", "rajada", "rajadas",
    ),
    "door": (
        "porta", "portao", " fechadura", "trancou a porta", "abriu a porta",
    ),
    "steps": (
        "passos", "caminhava", "caminhou", "caminhando", "corria", "correu", "correndo",
    ),
    "bell": (
        "sino", "sinos", "badalou", "badalavam", "campainha",
    ),
    "impact": (
        "explosao", "batalha", "estrondo", "colisao", "impacto", "disparo",
    ),
}

EFFECT_COOLDOWN = {
    "thunder": 13.0,
    "rain": 18.0,
    "wind": 18.0,
    "door": 5.0,
    "steps": 7.0,
    "bell": 6.0,
    "impact": 5.0,
}

MOOD_KEYWORDS = {
    "suspense": (
        "medo", "escuro", "escuridao", "sombra", "sombras", "perigo", "ameaca",
        "misterio", "silencio", "assustador", "terror", "perseguicao",
    ),
    "sad": (
        "triste", "tristeza", "chorou", "chorava", "lagrimas", "saudade", "luto",
        "perda", "solidao", "despedida",
    ),
    "action": (
        "luta", "lutava", "atacou", "ataque", "espada", "batalha", "corrida",
        "fugiu", "perseguicao", "explosao", "combate",
    ),
    "happy": (
        "alegria", "sorriu", "sorriso", "festa", "feliz", "felicidade", "risada",
        "riso", "abraco", "amor",
    ),
    "calm": (
        "paz", "tranquilo", "tranquilidade", "jardim", "amanhecer", "mar", "praia",
        "floresta", "sereno", "brisa",
    ),
}


def has_keyword(normalized_text: str, keywords: tuple[str, ...]) -> bool:
    """Busca palavras/frases sem disparar em partes de outras palavras."""
    for keyword in keywords:
        pattern = r"(?<!\w)" + re.escape(keyword.strip()) + r"(?!\w)"
        if re.search(pattern, normalized_text):
            return True
    return False


def detect_effects(text: str) -> list[str]:
    normalized = normalize_text(text)
    found = [
        effect for effect, keywords in EFFECT_KEYWORDS.items()
        if has_keyword(normalized, keywords)
    ]
    # Tempestade frequentemente combina trovão e chuva; o texto pode mencionar só tempestade.
    if "thunder" in found and "rain" not in found and has_keyword(normalized, ("tempestade",)):
        found.append("rain")
    return found


def detect_mood(text: str) -> str:
    normalized = normalize_text(text)
    # Prioridade para climas mais fortes, evitando classificar tudo como alegre/calmo.
    for mood in ("suspense", "sad", "action", "happy", "calm"):
        if has_keyword(normalized, MOOD_KEYWORDS[mood]):
            return mood
    return "neutral"


@dataclass
class SoundEvent:
    start_sample: int
    audio: np.ndarray
    kind: str
    excerpt: str

    @property
    def end_sample(self) -> int:
        return self.start_sample + len(self.audio)


def create_timeline(
    segments: list[dict],
    sample_rate: int,
    effects_percent: float,
) -> tuple[list[SoundEvent], list[tuple[float, str]], list[str]]:
    """Gera os efeitos necessários e uma linha do tempo simples de climas musicais."""
    effect_gain = max(0.0, min(float(effects_percent), 100.0)) / 100.0
    sound_events: list[SoundEvent] = []
    mood_timeline: list[tuple[float, str]] = [(0.0, "calm")]
    last_effect_time = {kind: -1_000_000.0 for kind in EFFECT_KEYWORDS}
    current_mood = "calm"
    last_mood_change = 0.0
    report_lines: list[str] = []

    for segment in segments:
        start = float(segment["start"])
        text = str(segment["text"])

        new_mood = detect_mood(text)
        if new_mood != "neutral" and new_mood != current_mood and start - last_mood_change >= 8.0:
            current_mood = new_mood
            last_mood_change = start
            mood_timeline.append((start, new_mood))

        if effect_gain <= 0:
            continue

        for effect in detect_effects(text):
            if start - last_effect_time[effect] < EFFECT_COOLDOWN[effect]:
                continue
            last_effect_time[effect] = start
            effect_audio = make_sfx(effect, text, sample_rate)
            # Os efeitos ficam discretos para não competir com a voz já gravada.
            effect_audio *= 0.20 * effect_gain
            event_start = max(0, int((start + 0.08) * sample_rate))
            sound_events.append(SoundEvent(event_start, effect_audio, effect, text[:100]))
            report_lines.append(f"{format_time(start)} — {effect_label(effect)}")

    sound_events.sort(key=lambda item: item.start_sample)
    mood_timeline.sort(key=lambda item: item[0])
    return sound_events, mood_timeline, report_lines


def effect_label(kind: str) -> str:
    return {
        "rain": "chuva",
        "wind": "vento",
        "thunder": "trovão",
        "door": "porta/fechadura",
        "steps": "passos",
        "bell": "sino/campainha",
        "impact": "impacto/estrondo",
    }.get(kind, kind)


def format_time(seconds: float) -> str:
    total = max(0, int(seconds))
    return f"{total // 60:02d}:{total % 60:02d}"


# ---------------------------------------------------------------------------
# Trilha e efeitos sintetizados pelo próprio programa
# ---------------------------------------------------------------------------

CHORDS = {
    "calm": [
        (130.81, 196.00, 261.63),
        (146.83, 220.00, 293.66),
        (110.00, 164.81, 220.00),
        (98.00, 146.83, 196.00),
    ],
    "suspense": [
        (73.42, 110.00, 146.83),
        (77.78, 116.54, 155.56),
        (69.30, 103.83, 138.59),
        (82.41, 123.47, 164.81),
    ],
    "sad": [
        (110.00, 130.81, 164.81),
        (98.00, 116.54, 146.83),
        (87.31, 110.00, 130.81),
        (103.83, 123.47, 155.56),
    ],
    "action": [
        (82.41, 123.47, 164.81),
        (98.00, 146.83, 196.00),
        (110.00, 164.81, 220.00),
        (92.50, 138.59, 185.00),
    ],
    "happy": [
        (146.83, 220.00, 293.66),
        (164.81, 246.94, 329.63),
        (130.81, 196.00, 261.63),
        (196.00, 293.66, 392.00),
    ],
    "neutral": [
        (110.00, 164.81, 220.00),
        (130.81, 196.00, 261.63),
        (98.00, 146.83, 196.00),
        (123.47, 185.00, 246.94),
    ],
}


def music_bed(
    start_sample: int,
    length: int,
    sample_rate: int,
    gain: float,
    mood: str,
) -> np.ndarray:
    """Cria uma trilha instrumental ambiente original, simples e contínua."""
    if length <= 0 or gain <= 0:
        return np.zeros(max(0, length), dtype=np.float32)

    chords = CHORDS.get(mood, CHORDS["neutral"])
    result = np.zeros(length, dtype=np.float32)
    cursor = 0
    chord_duration = 20.0

    while cursor < length:
        absolute_sample = start_sample + cursor
        absolute_time = absolute_sample / sample_rate
        chord_index = int(absolute_time // chord_duration) % len(chords)
        within_chord = absolute_time % chord_duration
        remaining = int((chord_duration - within_chord) * sample_rate)
        count = min(length - cursor, max(1, remaining))

        t = (np.arange(count, dtype=np.float32) + absolute_sample) / sample_rate
        f1, f2, f3 = chords[chord_index]
        pad = (
            0.43 * np.sin(2 * np.pi * f1 * t)
            + 0.27 * np.sin(2 * np.pi * f2 * t + 0.35)
            + 0.16 * np.sin(2 * np.pi * f3 * t + 0.75)
        )
        swell = 0.74 + 0.26 * np.sin(2 * np.pi * 0.035 * t)
        # Suaviza as bordas de cada acorde para evitar estalos na troca harmônica.
        fade_in = np.clip(within_chord / 1.4, 0.0, 1.0)
        remaining_seconds = chord_duration - within_chord
        fade_out = np.clip(remaining_seconds / 1.4, 0.0, 1.0)
        envelope = min(float(fade_in), float(fade_out))
        result[cursor:cursor + count] = pad * swell * gain * envelope
        cursor += count

    return result


def make_sfx(kind: str, seed_text: str, sample_rate: int) -> np.ndarray:
    """Gera um efeito curto por síntese digital; não usa samples externos."""
    seed = int(hashlib.sha256((kind + seed_text).encode("utf-8")).hexdigest()[:8], 16)
    rng = np.random.default_rng(seed)

    durations = {
        "rain": 2.0,
        "wind": 2.2,
        "thunder": 2.8,
        "door": 1.2,
        "steps": 1.5,
        "bell": 1.7,
        "impact": 1.3,
    }
    length = int(durations.get(kind, 1.0) * sample_rate)
    t = np.arange(length, dtype=np.float32) / sample_rate
    noise = rng.normal(0, 1, length).astype(np.float32)
    fade_in = np.clip(t / 0.07, 0.0, 1.0)
    fade_out = np.clip((length / sample_rate - t) / 0.32, 0.0, 1.0)
    env = fade_in * fade_out

    if kind == "rain":
        droplets = (rng.random(length) > 0.996).astype(np.float32)
        sound = (noise * 0.10 + droplets * rng.uniform(0.1, 0.8, length)) * env * 0.24
    elif kind == "wind":
        kernel_size = max(8, int(sample_rate * 0.012))
        kernel = np.ones(kernel_size, dtype=np.float32) / kernel_size
        low_noise = np.convolve(noise, kernel, mode="same")
        swell = 0.5 + 0.5 * np.sin(2 * np.pi * 0.22 * t)
        sound = low_noise * swell * env * 10.0
    elif kind == "thunder":
        frequency = 42 - 13 * t / max(float(t[-1]), 0.01)
        rumble = np.sin(2 * np.pi * frequency * t)
        sound = (rumble * 0.55 + noise * 0.16) * env * 0.42
    elif kind == "door":
        frequency = 180 + 95 * np.sin(2 * np.pi * 0.7 * t)
        creak = np.sin(2 * np.pi * frequency * t)
        sound = (creak * 0.45 + noise * 0.04) * env * 0.35
    elif kind == "steps":
        sound = np.zeros(length, dtype=np.float32)
        for center in (0.18, 0.58, 1.02):
            idx = int(center * sample_rate)
            count = min(int(0.16 * sample_rate), length - idx)
            if count > 0:
                local_t = np.arange(count, dtype=np.float32) / sample_rate
                sound[idx:idx + count] += (
                    np.sin(2 * np.pi * 74 * local_t) * np.exp(-local_t * 22) * 0.45
                )
    elif kind == "bell":
        sound = (
            np.sin(2 * np.pi * 660 * t)
            + 0.48 * np.sin(2 * np.pi * 990 * t)
            + 0.20 * np.sin(2 * np.pi * 1320 * t)
        ) * np.exp(-2.5 * t) * 0.20
    else:
        sweep = np.sin(2 * np.pi * (95 - 40 * t / max(float(t[-1]), 0.01)) * t)
        sound = (sweep * 0.7 + noise * 0.08) * env * 0.45

    return np.clip(sound, -0.95, 0.95).astype(np.float32)


# ---------------------------------------------------------------------------
# Leitura do áudio original e mixagem em blocos (suporta audiolivros longos)
# ---------------------------------------------------------------------------

def decode_audio_chunks(audio_path: str) -> Iterator[tuple[np.ndarray, int, int]]:
    """Decodifica o áudio com PyAV, preservando taxa de amostragem e mono/estéreo."""
    try:
        import av
    except ImportError as exc:
        raise RuntimeError(
            "A biblioteca PyAV não está instalada. Execute: pip install av"
        ) from exc

    try:
        with av.open(audio_path) as container:
            audio_streams = [stream for stream in container.streams if stream.type == "audio"]
            if not audio_streams:
                raise ValueError("O arquivo não contém uma faixa de áudio.")
            stream = audio_streams[0]
            codec = stream.codec_context
            sample_rate = int(codec.sample_rate or 44_100)
            input_channels = int(codec.channels or 1)
            channels = 1 if input_channels == 1 else 2
            layout = "mono" if channels == 1 else "stereo"
            resampler = av.AudioResampler(format="fltp", layout=layout, rate=sample_rate)

            for frame in container.decode(stream):
                for converted in resampler.resample(frame):
                    array = converted.to_ndarray().astype(np.float32, copy=False)
                    if array.ndim == 1:
                        array = array.reshape(1, -1)
                    yield array.T.copy(), sample_rate, channels

            for converted in resampler.resample(None):
                array = converted.to_ndarray().astype(np.float32, copy=False)
                if array.ndim == 1:
                    array = array.reshape(1, -1)
                yield array.T.copy(), sample_rate, channels
    except Exception as exc:
        if isinstance(exc, (ValueError, RuntimeError)):
            raise
        raise RuntimeError(
            "Não consegui decodificar esse áudio. Tente converter o arquivo para WAV ou MP3. "
            f"Detalhe: {exc}"
        ) from exc


def get_mood_at(time_seconds: float, mood_timeline: list[tuple[float, str]], index: int) -> tuple[str, int]:
    while index + 1 < len(mood_timeline) and mood_timeline[index + 1][0] <= time_seconds:
        index += 1
    return mood_timeline[index][1], index


def add_events_to_block(
    block: np.ndarray,
    block_start: int,
    active_events: list[SoundEvent],
    new_events: list[SoundEvent],
    event_index: int,
) -> tuple[np.ndarray, list[SoundEvent], int]:
    block_end = block_start + len(block)
    while event_index < len(new_events) and new_events[event_index].start_sample < block_end:
        active_events.append(new_events[event_index])
        event_index += 1

    for event in active_events:
        overlap_start = max(block_start, event.start_sample)
        overlap_end = min(block_end, event.end_sample)
        if overlap_end <= overlap_start:
            continue
        block_from = overlap_start - block_start
        event_from = overlap_start - event.start_sample
        count = overlap_end - overlap_start
        block[block_from:block_from + count] += event.audio[event_from:event_from + count, None]

    active_events = [event for event in active_events if event.end_sample > block_end]
    return block, active_events, event_index


def mix_audio(
    audio_path: str,
    output_path: Path,
    events: list[SoundEvent],
    mood_timeline: list[tuple[float, str]],
    music_percent: float,
    duration_hint: float | None,
    output_format: str,
    mp3_bitrate: str,
    progress,
) -> tuple[int, int, float]:
    """Soma música/efeitos à narração em blocos, exportando MP3 compacto ou WAV."""
    music_gain = max(0.0, min(float(music_percent), 40.0)) / 100.0 * 0.10
    processed_samples = 0
    sample_rate = None
    channels = None
    event_index = 0
    active_events: list[SoundEvent] = []
    mood_index = 0
    wav_writer = None
    ffmpeg_process = None

    iterator = iter(decode_audio_chunks(audio_path))
    first_chunk = next(iterator, None)
    if first_chunk is None:
        raise RuntimeError("O arquivo de áudio está vazio ou não pôde ser decodificado.")

    sample_rate = first_chunk[1]
    channels = first_chunk[2]

    if output_format == "MP3":
        try:
            import imageio_ffmpeg
        except ImportError as exc:
            raise RuntimeError(
                "A biblioteca imageio-ffmpeg não está instalada. Execute: "
                "pip install imageio-ffmpeg"
            ) from exc

        ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
        # MP3 aceita taxas de amostragem padronizadas até 48 kHz.
        mp3_sample_rate = sample_rate if sample_rate in {
            8_000, 11_025, 12_000, 16_000, 22_050, 24_000, 32_000, 44_100, 48_000
        } else 44_100
        command = [
            ffmpeg_exe,
            "-hide_banner", "-loglevel", "error", "-y",
            "-f", "f32le", "-ar", str(sample_rate), "-ac", str(channels),
            "-i", "pipe:0",
            "-vn", "-c:a", "libmp3lame", "-b:a", mp3_bitrate,
            "-ar", str(mp3_sample_rate), "-f", "mp3", str(output_path),
        ]
        try:
            ffmpeg_process = subprocess.Popen(
                command,
                stdin=subprocess.PIPE,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE,
            )
        except OSError as exc:
            raise RuntimeError(f"Não foi possível iniciar o codificador MP3: {exc}") from exc
    elif output_format != "WAV":
        raise ValueError("Formato de saída inválido. Escolha MP3 ou WAV.")

    def write_chunk(audio_chunk: np.ndarray):
        nonlocal processed_samples, event_index, active_events, mood_index
        block = np.asarray(audio_chunk, dtype=np.float32).copy()
        block_len = len(block)
        time_seconds = processed_samples / sample_rate
        mood, mood_index = get_mood_at(time_seconds, mood_timeline, mood_index)

        if music_gain > 0:
            bed = music_bed(processed_samples, block_len, sample_rate, music_gain, mood)
            block += bed[:, None]

        block, active_events, event_index = add_events_to_block(
            block, processed_samples, events, active_events, event_index
        )

        # Limiter de segurança apenas quando a soma ultrapassa o limite digital.
        peak = float(np.max(np.abs(block))) if block.size else 0.0
        if peak > 0.999:
            block *= 0.999 / peak
        block = np.clip(block, -1.0, 1.0)

        if output_format == "MP3":
            if ffmpeg_process is None or ffmpeg_process.stdin is None:
                raise RuntimeError("O codificador MP3 foi encerrado inesperadamente.")
            try:
                # PCM float32 intercalado: envia blocos diretamente ao FFmpeg,
                # sem criar um WAV temporário que ocuparia vários GB.
                ffmpeg_process.stdin.write(np.ascontiguousarray(block, dtype="<f4").tobytes())
            except (BrokenPipeError, OSError) as exc:
                raise RuntimeError("O codificador MP3 interrompeu a gravação.") from exc
        else:
            wav_writer.write(block)

        processed_samples += block_len

    def process_all_chunks():
        write_chunk(first_chunk[0])
        for audio_chunk, chunk_rate, chunk_channels in iterator:
            if chunk_rate != sample_rate or chunk_channels != channels:
                raise RuntimeError("A faixa de áudio mudou de formato durante a decodificação.")
            write_chunk(audio_chunk)
            if duration_hint and duration_hint > 0:
                fraction = min(1.0, processed_samples / (duration_hint * sample_rate))
                progress(0.40 + 0.58 * fraction, desc="Adicionando trilha e efeitos")

    try:
        if output_format == "WAV":
            with sf.SoundFile(
                str(output_path),
                mode="w",
                samplerate=sample_rate,
                channels=channels,
                subtype="PCM_16",
            ) as wav_writer_context:
                wav_writer = wav_writer_context
                process_all_chunks()
        else:
            process_all_chunks()
            assert ffmpeg_process is not None and ffmpeg_process.stdin is not None
            ffmpeg_process.stdin.close()
            stderr_text = (ffmpeg_process.stderr.read() if ffmpeg_process.stderr else b"").decode(
                "utf-8", errors="replace"
            ).strip()
            return_code = ffmpeg_process.wait()
            if return_code != 0:
                raise RuntimeError(
                    "Falha ao gerar o MP3. Verifique se o FFmpeg instalado inclui o encoder "
                    f"libmp3lame. Detalhe: {stderr_text or 'erro não informado'}"
                )
    except Exception:
        if ffmpeg_process is not None and ffmpeg_process.poll() is None:
            ffmpeg_process.kill()
            ffmpeg_process.wait()
        raise
    finally:
        if ffmpeg_process is not None and ffmpeg_process.stderr is not None:
            ffmpeg_process.stderr.close()

    duration = processed_samples / sample_rate
    return sample_rate, channels, duration


# ---------------------------------------------------------------------------
# Fluxo principal
# ---------------------------------------------------------------------------

def process_audio(
    audio_path: str,
    model_size: str = "base",
    language_choice: str = "Português",
    music_percent: float = 18,
    effects_percent: float = 55,
    output_format: str = "MP3",
    mp3_bitrate: str = "128k",
    progress=gr.Progress(),
) -> tuple[str, str]:
    if not audio_path:
        raise ValueError("Envie um arquivo de áudio com a narração já pronta.")

    source = Path(audio_path)
    if source.suffix.lower() not in SUPPORTED_AUDIO:
        raise ValueError("Formato não suportado. Use MP3 (recomendado), WAV, M4A, FLAC, OGG ou AAC.")

    timestamp = time.strftime("%Y%m%d_%H%M%S")
    extension = ".mp3" if output_format == "MP3" else ".wav"
    output_path = OUTPUT_DIR / f"{source.stem[:55]}_sonorizado_{timestamp}{extension}"

    try:
        progress(0.03, desc="Carregando reconhecimento de fala local")
        segments, language, probability, duration_hint = transcribe_audio(
            str(source), model_size, language_choice, progress
        )
        progress(0.34, desc="Analisando cenas e identificando efeitos")

        # A taxa é obtida do próprio arquivo pelo decoder. A transcrição já fornece
        # os tempos em segundos, que serão convertidos depois para amostras.
        first_audio_info = next(iter(decode_audio_chunks(str(source))), None)
        if first_audio_info is None:
            raise RuntimeError("Não foi possível ler o áudio enviado.")
        sample_rate = first_audio_info[1]

        events, mood_timeline, event_report = create_timeline(
            segments, sample_rate, effects_percent
        )
        progress(0.40, desc="Mixando a trilha com a narração original")
        mixed_rate, channels, duration = mix_audio(
            str(source),
            output_path,
            events,
            mood_timeline,
            music_percent,
            duration_hint,
            output_format,
            mp3_bitrate,
            progress,
        )

        if not output_path.exists() or output_path.stat().st_size < 1024:
            raise RuntimeError("A mixagem não gerou um arquivo de áudio válido.")

        confidence = f"{probability * 100:.0f}%" if probability is not None else "não informada"
        mood_names = {
            "calm": "calma", "suspense": "suspense", "sad": "melancólica",
            "action": "ação", "happy": "alegre", "neutral": "neutra",
        }
        mood_summary = ", ".join(
            f"{format_time(t)} {mood_names.get(m, m)}" for t, m in mood_timeline
        )
        report = [
            "ANÁLISE CONCLUÍDA",
            f"Duração processada: {format_time(duration)}",
            f"Idioma reconhecido: {language} (confiança: {confidence})",
            f"Modelo de transcrição: Whisper {model_size}",
            (
                f"Formato final: MP3, {mp3_bitrate}, {mixed_rate} Hz de origem, "
                f"{channels} canal(is)"
                if output_format == "MP3"
                else f"Formato final: WAV PCM 16-bit, {mixed_rate} Hz, {channels} canal(is)"
            ),
            "",
            f"Mudanças de clima musical: {mood_summary}",
            "",
            f"Efeitos adicionados ({len(event_report)}):",
        ]
        report.extend(f"  • {line}" for line in event_report[:80])
        if len(event_report) > 80:
            report.append(f"  • ... e mais {len(event_report) - 80} evento(s).")
        if not event_report:
            report.append("  • Nenhum gatilho de efeito encontrado; a trilha ambiente ainda foi aplicada.")
        report.extend([
            "",
            "Nota: os efeitos são acionados por palavras-chave reconhecidas na fala. "
            "A seleção de clima musical é heurística; revise o resultado antes de publicar.",
            "A voz original foi mantida; o programa não gera uma nova narração.",
        ])
        progress(1.0, desc="Pronto")
        return str(output_path), "\n".join(report)

    except Exception:
        output_path.unlink(missing_ok=True)
        raise


# ---------------------------------------------------------------------------
# Interface web local
# ---------------------------------------------------------------------------

def build_app():
    with gr.Blocks(title="Audiolivro Studio — sonorização") as app:
        gr.Markdown(
            "# 🎧 Audiolivro Studio — Sonorização\n"
            "Envie um **áudio que já contém a narração** — **MP3 é recomendado** para "
            "livros longos (1 a 10 horas), pois ocupa muito menos espaço que WAV. "
            "O programa analisa a fala e acrescenta trilha ambiente e efeitos sonoros. "
            "**A voz original não será gerada nem substituída.**"
        )

        audio_file = gr.File(
            label="1. Envie a narração pronta (MP3 recomendado)",
            file_count="single",
            file_types=SUPPORTED_AUDIO,
            type="filepath",
        )

        with gr.Row():
            model_size = gr.Dropdown(
                label="Modelo de análise",
                choices=[
                    ("Base — mais leve e rápido", "base"),
                    ("Small — melhor reconhecimento, mais lento", "small"),
                ],
                value="base",
            )
            language_choice = gr.Dropdown(
                label="Idioma da narração",
                choices=["Português", "Detectar automaticamente"],
                value="Português",
            )

        with gr.Row():
            output_format = gr.Radio(
                label="Formato do arquivo final",
                choices=[("MP3 — compacto (recomendado)", "MP3"), ("WAV — sem compressão (arquivo grande)", "WAV")],
                value="MP3",
            )
            mp3_bitrate = gr.Dropdown(
                label="Qualidade do MP3",
                choices=[("96 kbps — menor arquivo", "96k"), ("128 kbps — recomendado", "128k"), ("192 kbps — maior qualidade", "192k")],
                value="128k",
            )

        with gr.Row():
            music = gr.Slider(
                0, 40, value=18, step=1,
                label="Volume da música ambiente",
            )
            effects = gr.Slider(
                0, 100, value=55, step=5,
                label="Volume dos efeitos sonoros",
            )

        gr.Markdown(
            "**Análise automática:** reconhece palavras relacionadas a chuva, vento, trovão, "
            "portas, passos, sinos e impactos. A trilha muda de harmonia conforme sinais "
            "simples de calma, suspense, tristeza, ação ou alegria.\n\n"
            "**Tamanho:** em MP3 a 128 kbps, espere aproximadamente 58 MB por hora "
            "(cerca de 288 MB em 5 horas e 576 MB em 10 horas). Em 96 kbps o arquivo fica menor. "
            "O WAV permanece disponível, mas pode ocupar vários GB.\n\n"
            "**Privacidade e custo:** tudo é processado no seu computador. O modelo Whisper "
            "é baixado gratuitamente na primeira utilização; depois, a análise roda localmente. "
            "A trilha e os efeitos são sintetizados pelo programa, não são gravações realistas."
        )

        run_button = gr.Button("🔊 Analisar áudio e adicionar sonorização", variant="primary")
        output_audio = gr.Audio(label="2. Resultado — narração sonorizada", type="filepath")
        report = gr.Textbox(label="3. Relatório da análise", lines=12, interactive=False)

        run_button.click(
            fn=process_audio,
            inputs=[audio_file, model_size, language_choice, music, effects, output_format, mp3_bitrate],
            outputs=[output_audio, report],
        )

        gr.Markdown(
            "Dica: o modelo **Base** é indicado para começar. Em livros com nomes próprios, "
            "fantasia ou vocabulário incomum, experimente o modelo **Small**. "
            "A detecção por palavras-chave pode errar o contexto; escute o arquivo final."
        )
    return app


if __name__ == "__main__":
    app = build_app()
    app.queue(max_size=2).launch(
        server_name="127.0.0.1",
        server_port=7860,
        max_file_size="5gb",
        inbrowser=True,
        share=False,
    )
