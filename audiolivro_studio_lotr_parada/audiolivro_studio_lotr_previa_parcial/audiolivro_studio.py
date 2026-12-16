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
import html
import os
import queue
import re
import subprocess
import threading
import time
import traceback
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

import gradio as gr
import numpy as np
import soundfile as sf

BASE_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = BASE_DIR / "audiolivros_sonorizados"
LOG_DIR = BASE_DIR / "logs"
SOUNDTRACK_DIR = BASE_DIR / "trilhas_personalizadas"
SFX_DIR = BASE_DIR / "efeitos_personalizados"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
LOG_DIR.mkdir(parents=True, exist_ok=True)
SOUNDTRACK_DIR.mkdir(parents=True, exist_ok=True)
SFX_DIR.mkdir(parents=True, exist_ok=True)

_MODELS: dict[str, object] = {}
SUPPORTED_AUDIO = [".mp3", ".wav", ".m4a", ".flac", ".ogg", ".aac"]
_ACTIVE_CANCEL_EVENT: threading.Event | None = None
_ACTIVE_CANCEL_LOCK = threading.Lock()


class ProcessingCancelled(Exception):
    """Sinaliza um cancelamento solicitado pelo usuário."""


def check_cancel(cancel_event: threading.Event | None) -> None:
    if cancel_event is not None and cancel_event.is_set():
        raise ProcessingCancelled("Execução interrompida pelo usuário.")


def request_stop() -> str:
    """Callback do botão Parar; pode ser executado enquanto o job está na fila."""
    with _ACTIVE_CANCEL_LOCK:
        event = _ACTIVE_CANCEL_EVENT
    if event is None:
        return "**Status:** Não há dramatização em execução."
    event.set()
    return "**Status:** Solicitação de parada recebida. Finalizando a etapa atual com segurança…"




# ---------------------------------------------------------------------------
# Registro persistente e comunicação de progresso com a interface
# ---------------------------------------------------------------------------

class RunLogger:
    """Grava todos os eventos em disco e os publica numa fila para a interface."""

    def __init__(self, input_name: str):
        stamp = time.strftime("%Y%m%d_%H%M%S")
        safe_name = re.sub(r"[^A-Za-z0-9_-]+", "_", Path(input_name).stem)[:50] or "audiolivro"
        self.path = LOG_DIR / f"processamento_{safe_name}_{stamp}.log"
        self.events: queue.Queue[dict] = queue.Queue()
        self.started_at = time.monotonic()
        self._lock = threading.Lock()
        self._stream = self.path.open("w", encoding="utf-8", newline="\n")
        self._last_progress = -1.0
        self._last_progress_at = 0.0
        self._last_stage = ""

    def log(self, level: str, message: str) -> None:
        timestamp = time.strftime("%H:%M:%S")
        line = f"[{timestamp}] [{level.upper()}] {str(message).strip()}"
        with self._lock:
            if not self._stream.closed:
                self._stream.write(line + "\n")
                self._stream.flush()
        self.events.put({"type": "log", "line": line})

    def progress(self, fraction: float, stage: str) -> None:
        fraction = max(0.0, min(1.0, float(fraction)))
        now = time.monotonic()
        stage = str(stage or "Processando")
        # Evita dezenas de atualizações por segundo durante a leitura de blocos.
        if (stage != self._last_stage or fraction - self._last_progress >= 0.01
                or now - self._last_progress_at >= 1.0 or fraction >= 1.0):
            elapsed = max(0.0, now - self.started_at)
            eta = elapsed * (1.0 - fraction) / fraction if fraction >= 0.03 and fraction < 1 else None
            timestamp = time.strftime("%H:%M:%S")
            progress_line = f"[{timestamp}] [PROGRESS] {int(round(fraction * 100))}% — {stage}"
            with self._lock:
                if not self._stream.closed:
                    self._stream.write(progress_line + "\n")
                    self._stream.flush()
            self.events.put({"type": "log", "line": progress_line})
            self.events.put({
                "type": "progress", "fraction": fraction, "stage": stage,
                "elapsed": elapsed, "eta": eta,
            })
            self._last_progress = fraction
            self._last_progress_at = now
            self._last_stage = stage

    def close(self) -> None:
        with self._lock:
            if not self._stream.closed:
                self._stream.flush()
                self._stream.close()


def format_clock(seconds: float | None) -> str:
    if seconds is None:
        return "calculando..."
    total = max(0, int(seconds))
    hours, remainder = divmod(total, 3600)
    minutes, secs = divmod(remainder, 60)
    return f"{hours:02d}:{minutes:02d}:{secs:02d}" if hours else f"{minutes:02d}:{secs:02d}"


def render_progress_panel(fraction: float, stage: str, elapsed: float, eta: float | None) -> str:
    percent = max(0, min(100, int(round(fraction * 100))))
    safe_stage = html.escape(stage or "Aguardando")
    eta_text = format_clock(eta) if eta is not None else "calculando..."
    return f"""
    <div style="border:1px solid var(--border-color-primary);border-radius:12px;padding:14px;margin:6px 0 12px">
      <div style="display:flex;justify-content:space-between;gap:12px;margin-bottom:9px">
        <strong>{safe_stage}</strong><strong>{percent}%</strong>
      </div>
      <div style="height:12px;background:var(--block-background-fill);border-radius:99px;overflow:hidden">
        <div style="height:12px;width:{percent}%;background:var(--color-accent);border-radius:99px;transition:width .25s"></div>
      </div>
      <div style="display:flex;flex-wrap:wrap;gap:18px;margin-top:9px;color:var(--body-text-color);font-size:0.88em">
        <span>Tempo decorrido: <strong>{format_clock(elapsed)}</strong></span>
        <span>Estimativa restante: <strong>{eta_text}</strong></span>
      </div>
    </div>
    """


# ---------------------------------------------------------------------------
# Modelos e transcrição
# ---------------------------------------------------------------------------

def get_whisper_model(model_size: str, logger: RunLogger | None = None):
    """Carrega e mantém em memória o modelo de transcrição escolhido."""
    if model_size not in _MODELS:
        if logger:
            logger.log("INFO", f"Carregando o modelo Whisper {model_size}. Na primeira execução, os arquivos do modelo podem ser baixados.")
        from faster_whisper import WhisperModel

        cpu_threads = max(2, min(8, (os.cpu_count() or 4) - 1))
        _MODELS[model_size] = WhisperModel(
            model_size,
            device="cpu",
            compute_type="int8",
            cpu_threads=cpu_threads,
        )
        if logger:
            logger.log("SUCCESS", f"Modelo Whisper {model_size} carregado e pronto.")
    elif logger:
        logger.log("INFO", f"Reutilizando o modelo Whisper {model_size} já carregado na memória.")
    return _MODELS[model_size]


def transcribe_audio(
    audio_path: str,
    model_size: str,
    language_choice: str,
    progress,
    logger: RunLogger | None = None,
    cancel_event: threading.Event | None = None,
) -> tuple[list[dict], str, float | None, float | None]:
    """Transcreve a narração e guarda o tempo de início/fim de cada trecho."""
    check_cancel(cancel_event)
    model = get_whisper_model(model_size, logger=logger)
    check_cancel(cancel_event)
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
    detected_language = getattr(info, "language", None) or "desconhecido"
    language_probability = getattr(info, "language_probability", None)
    duration = getattr(info, "duration", None)
    last_log_bucket = -1

    for segment in segments_iter:
        check_cancel(cancel_event)
        text = (segment.text or "").strip()
        if text:
            start = max(0.0, float(segment.start))
            end = max(0.0, float(segment.end))
            segments.append({"start": start, "end": end, "text": text})
            if duration and duration > 0:
                fraction = min(1.0, end / float(duration))
                if progress:
                    progress(0.08 + 0.26 * fraction, desc="Analisando e transcrevendo a narração")
                bucket = int(fraction * 10)
                if logger and bucket > last_log_bucket:
                    logger.log("INFO", f"Transcrição: aproximadamente {int(fraction * 100)}% do áudio analisado ({format_time(end)} de {format_time(float(duration))}).")
                    last_log_bucket = bucket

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
    "birds": 24.0,
    "horse": 12.0,
    "cavern": 20.0,
    "fire": 16.0,
    "metal": 7.0,
    "magic": 18.0,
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


# Perfil narrativo de O Senhor dos Anéis. Os nomes alternativos incluem formas
# portuguesas, inglesas e nomes élficos usados no texto. O reconhecimento é por
# segmentos da transcrição, não por identificação visual/voz do personagem.
LOTR_ENTITIES = {
    # Lugares: tema musical próprio e efeito ambiente sugerido.
    "shire": {"label": "O Condado", "kind": "local", "theme": "shire", "aliases": ("o condado", "condado", "shire", "bolseiro do fim da bolsa", "hobbiton")},
    "bree": {"label": "Bree / Bri", "kind": "local", "theme": "bree", "aliases": ("bree", "bri", "estalagem do pônei empinado", "pônei empinado", "pon ei empinado", "prancing pony")},
    "rivendell": {"label": "Valfenda", "kind": "local", "theme": "rivendell", "aliases": ("valfenda", "rivendell", "imladris", "casa de elrond")},
    "moria": {"label": "Moria / Khazad-dûm", "kind": "local", "theme": "moria", "aliases": ("moria", "khazad-dum", "khazad dum", "minas de moria", "ponte de khazad-dum")},
    "lothlorien": {"label": "Lothlórien", "kind": "local", "theme": "lothlorien", "aliases": ("lothlorien", "lórien", "lorien", "caras galadhon", "cerin amroth")},
    "fangorn": {"label": "Floresta de Fangorn", "kind": "local", "theme": "fangorn", "aliases": ("fangorn", "floresta de fangorn", "floresta antiga")},
    "rohan": {"label": "Rohan", "kind": "local", "theme": "rohan", "aliases": ("rohan", "riddermark", "edoras", "abismo de helm", "helm's deep", "abismo do helm", "forte da trombeta")},
    "isengard": {"label": "Isengard", "kind": "local", "theme": "isengard", "aliases": ("isengard", "orthanc", "torre de orthanc")},
    "gondor": {"label": "Gondor / Minas Tirith", "kind": "local", "theme": "gondor", "aliases": ("gondor", "minas tirith", "osgiliath", "pelennor", "campos de pelennor", "cidade branca")},
    "mordor": {"label": "Mordor", "kind": "local", "theme": "mordor", "aliases": ("mordor", "barad-dur", "barad dur", "portão negro", "portao negro", "gorgoroth")},
    "mount_doom": {"label": "Monte da Perdição", "kind": "local", "theme": "mount_doom", "aliases": ("monte da perdicao", "orodruin", "sammath naur", "fendas da perdição", "fendas da perdicao")},
    "dead_marshes": {"label": "Pântanos Mortos", "kind": "local", "theme": "dead_marshes", "aliases": ("pantanos mortos", "pântanos mortos", "dead marshes")},
    # Personagens: temas associados ao arquétipo/aliança, não cópias de temas do filme.
    "frodo": {"label": "Frodo", "kind": "personagem", "theme": "fellowship", "aliases": ("frodo", "frodo bolseiro", "frodo baggins", "portador do anel")},
    "sam": {"label": "Sam / Samwise", "kind": "personagem", "theme": "fellowship", "aliases": ("samwise", "samwise gamgee", "sam gamgi", "sam gamgee", "samuel gamgee")},
    "merry": {"label": "Merry", "kind": "personagem", "theme": "fellowship", "aliases": ("merry", "meriadoc", "meriadoc brandebuque", "brandebuque")},
    "pippin": {"label": "Pippin", "kind": "personagem", "theme": "fellowship", "aliases": ("pippin", "peregrin", "peregrin tuk", "tuk")},
    "gandalf": {"label": "Gandalf", "kind": "personagem", "theme": "wizard", "aliases": ("gandalf", "mithrandir", "o cinzento", "o branco", "olorin")},
    "aragorn": {"label": "Aragorn", "kind": "personagem", "theme": "gondor", "aliases": ("aragorn", "passolargo", "strider", "elessar", "rei e-lessar")},
    "legolas": {"label": "Legolas", "kind": "personagem", "theme": "elven", "aliases": ("legolas", "legolas verdesfolha")},
    "gimli": {"label": "Gimli", "kind": "personagem", "theme": "dwarven", "aliases": ("gimli", "filho de gloin", "filho de glóin")},
    "boromir": {"label": "Boromir", "kind": "personagem", "theme": "gondor", "aliases": ("boromir", "filho de denethor")},
    "faramir": {"label": "Faramir", "kind": "personagem", "theme": "gondor", "aliases": ("faramir",)},
    "gollum": {"label": "Gollum / Sméagol", "kind": "personagem", "theme": "ring_dark", "aliases": ("gollum", "smeagol", "sméagol", "precioso", "meu precioso")},
    "sauron": {"label": "Sauron", "kind": "personagem", "theme": "mordor", "aliases": ("sauron", "senhor do escuro", "senhor do escuro", "olho de sauron", "olho sem pálpebra", "olho sem palpebra")},
    "saruman": {"label": "Saruman", "kind": "personagem", "theme": "isengard", "aliases": ("saruman", "saruman o branco", "curunir", "curunír")},
    "galadriel": {"label": "Galadriel", "kind": "personagem", "theme": "lothlorien", "aliases": ("galadriel", "dama de lórien", "dama de lorien", "senhora da luz")},
    "elrond": {"label": "Elrond", "kind": "personagem", "theme": "rivendell", "aliases": ("elrond", "senhor de valfenda")},
    "theoden": {"label": "Théoden", "kind": "personagem", "theme": "rohan", "aliases": ("theoden", "théoden", "rei theoden", "rei théoden")},
    "eowyn": {"label": "Éowyn", "kind": "personagem", "theme": "rohan", "aliases": ("eowyn", "éowyn", "derhelm")},
    "eomer": {"label": "Éomer", "kind": "personagem", "theme": "rohan", "aliases": ("eomer", "éomer")},
    "witch_king": {"label": "Rei-Bruxo", "kind": "personagem", "theme": "mordor", "aliases": ("rei bruxo", "rei-bruxo", "witch king", "senhor dos nazgul", "senhor dos nazgûl")},
    "bilbo": {"label": "Bilbo", "kind": "personagem", "theme": "shire", "aliases": ("bilbo", "bilbo bolseiro", "bilbo baggins")},
    "arwen": {"label": "Arwen", "kind": "personagem", "theme": "elven", "aliases": ("arwen", "arwen undomiel", "arwen undómiel", "estrela vespertina")},
    "denethor": {"label": "Denethor", "kind": "personagem", "theme": "gondor", "aliases": ("denethor", "denethor segundo", "regente de gondor")},
    "tom_bombadil": {"label": "Tom Bombadil", "kind": "personagem", "theme": "shire", "aliases": ("tom bombadil", "bombadil", "velho tom")},
    "treebeard": {"label": "Barbárvore", "kind": "personagem", "theme": "fangorn", "aliases": ("barbarvore", "barbárvore", "treebeard", "pastor de arvores", "pastor de árvores")},
    "shelob": {"label": "Laracna / Shelob", "kind": "personagem", "theme": "mordor", "aliases": ("laracna", "shelob", "ella-laraña", "ella-larana")},
    "nazgul": {"label": "Nazgûl", "kind": "personagem", "theme": "mordor", "aliases": ("nazgul", "nazgûl", "espectros do anel", "cavaleiros negros", "cavaleiro negro")},
    "glorfindel": {"label": "Glorfindel", "kind": "personagem", "theme": "elven", "aliases": ("glorfindel",)},
    "gildor": {"label": "Gildor", "kind": "personagem", "theme": "elven", "aliases": ("gildor", "gildor inglorion")},
    "amon_sul": {"label": "Topo do Vento / Amon Sûl", "kind": "local", "theme": "dead_marshes", "aliases": ("topo do vento", "amon sul", "amon sûl", "weathertop")},
    "amon_hen": {"label": "Amon Hen", "kind": "local", "theme": "gondor", "aliases": ("amon hen",)},
    "minas_morgul": {"label": "Minas Morgul", "kind": "local", "theme": "mordor", "aliases": ("minas morgul", "torre da lua")},
    "cirith_ungol": {"label": "Cirith Ungol", "kind": "local", "theme": "mordor", "aliases": ("cirith ungol", "passagem da aranha")},
    "grey_havens": {"label": "Portos Cinzentos", "kind": "local", "theme": "rivendell", "aliases": ("portos cinzentos", "grey havens", "mithlond")},
    "old_forest": {"label": "Floresta Velha", "kind": "local", "theme": "fangorn", "aliases": ("floresta velha", "old forest", "colinas dos tumulos", "colinas dos túmulos")},
    "emyn_muil": {"label": "Emyn Muil", "kind": "local", "theme": "dead_marshes", "aliases": ("emyn muil",)},
    "caradhras": {"label": "Caradhras / Montanhas Sombrias", "kind": "local", "theme": "moria", "aliases": ("caradhras", "passo de caradhras", "montanhas sombrias", "montanhas enevoadas")},
    "black_gate": {"label": "Portão Negro / Morannon", "kind": "local", "theme": "mordor", "aliases": ("morannon", "portao negro", "portão negro")},
}

# Chaves aceitas na pasta trilhas_personalizadas. Cada arquivo é opcional;
# se não existir, o motor usa uma composição sintetizada original para o tema.
LOTR_THEME_KEYS = {
    "shire", "bree", "rivendell", "moria", "lothlorien", "fangorn", "rohan",
    "isengard", "gondor", "mordor", "mount_doom", "dead_marshes", "fellowship",
    "wizard", "elven", "dwarven", "ring_dark",
}
THEME_FALLBACKS = {
    "shire": "calm", "bree": "calm", "rivendell": "calm", "lothlorien": "calm",
    "fangorn": "calm", "moria": "suspense", "mordor": "suspense",
    "mount_doom": "suspense", "dead_marshes": "suspense", "ring_dark": "suspense",
    "rohan": "action", "isengard": "action", "gondor": "neutral",
    "fellowship": "happy", "wizard": "neutral", "elven": "calm", "dwarven": "action",
}


def find_lotr_entities(text: str) -> list[str]:
    """Retorna entidades pela ordem em que aparecem no trecho transcrito."""
    normalized = normalize_text(text)
    matches: list[tuple[int, str]] = []
    for entity_id, data in LOTR_ENTITIES.items():
        positions = []
        for alias in data["aliases"]:
            alias_norm = normalize_text(alias)
            pattern = r"(?<!\w)" + re.escape(alias_norm) + r"(?!\w)"
            match = re.search(pattern, normalized)
            if match:
                positions.append(match.start())
        if positions:
            matches.append((min(positions), entity_id))
    return [entity_id for _, entity_id in sorted(matches)]


def resolve_work_profile(segments: list[dict], requested: str) -> tuple[str, list[str]]:
    """Detecta LOTR por entidades fortes ou respeita seleção explícita do usuário."""
    all_text = " ".join(str(item.get("text", "")) for item in segments)
    entities = find_lotr_entities(all_text)
    if requested == "O Senhor dos Anéis":
        return "lotr", entities
    if requested == "Genérico":
        return "generic", []
    return ("lotr", entities) if entities else ("generic", [])


def scene_theme_for_segment(text: str, entity_ids: list[str]) -> tuple[str | None, list[str]]:
    # Se o segmento menciona um local e personagem, o local domina a paisagem sonora.
    # Em cenas sem local explícito, o personagem define a família musical.
    local_ids = [eid for eid in entity_ids if LOTR_ENTITIES[eid]["kind"] == "local"]
    chosen = local_ids[0] if local_ids else (entity_ids[0] if entity_ids else None)
    if not chosen:
        return None, []
    labels = [LOTR_ENTITIES[eid]["label"] for eid in entity_ids]
    return LOTR_ENTITIES[chosen]["theme"], labels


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



def load_effect_library(folder: str | Path, target_rate: int) -> dict[str, np.ndarray]:
    """Carrega efeitos externos opcionais (WAV/FLAC/OGG); usa síntese se ausentes."""
    folder = Path(folder).expanduser() if folder else SFX_DIR
    if not folder.exists() or not folder.is_dir():
        return {}
    valid = {"rain", "wind", "thunder", "door", "steps", "bell", "impact", "birds", "horse", "cavern", "fire", "metal", "magic"}
    loaded: dict[str, np.ndarray] = {}
    for path in sorted(folder.iterdir()):
        if path.suffix.lower() not in {".wav", ".flac", ".ogg"} or path.stem.lower() not in valid:
            continue
        try:
            data, rate = sf.read(str(path), dtype="float32", always_2d=True)
            if data.size == 0:
                continue
            mono = np.mean(data, axis=1).astype(np.float32)
            if int(rate) != target_rate:
                new_len = max(1, int(round(len(mono) * target_rate / int(rate))))
                mono = np.interp(np.linspace(0, max(0, len(mono)-1), new_len), np.arange(len(mono)), mono).astype(np.float32)
            # Limita cada efeito a 8 segundos para manter memória previsível.
            mono = mono[: target_rate * 8]
            peak = float(np.max(np.abs(mono))) if len(mono) else 0.0
            if peak > 1e-6:
                mono = mono * (0.85 / peak)
            fade_in = min(len(mono), int(target_rate * 0.025))
            fade_out = min(len(mono), int(target_rate * 0.18))
            if fade_in:
                mono[:fade_in] *= np.linspace(0, 1, fade_in, dtype=np.float32)
            if fade_out:
                mono[-fade_out:] *= np.linspace(1, 0, fade_out, dtype=np.float32)
            loaded[path.stem.lower()] = mono
        except Exception:
            # Um arquivo inválido não interrompe o audiolivro; o sintetizador será usado.
            continue
    return loaded


def get_effect_audio(kind: str, seed_text: str, sample_rate: int, library: dict[str, np.ndarray]) -> np.ndarray:
    custom = library.get(kind)
    return custom.copy() if custom is not None else make_sfx(kind, seed_text, sample_rate)

def create_timeline(
    segments: list[dict],
    sample_rate: int,
    effects_percent: float,
    work_profile: str = "Auto detectar obra",
    sfx_folder: str = "",
) -> tuple[list[SoundEvent], list[tuple[float, str]], list[str], list[str], int]:
    """Gera efeitos, temas, relatório de entidades e total de trechos com contexto herdado."""
    effect_gain = max(0.0, min(float(effects_percent), 100.0)) / 100.0
    sound_events: list[SoundEvent] = []
    mood_timeline: list[tuple[float, str]] = [(0.0, "calm")]
    last_effect_time = {kind: -1_000_000.0 for kind in EFFECT_KEYWORDS}
    current_mood = "calm"
    last_mood_change = 0.0
    report_lines: list[str] = []
    profile, all_entities = resolve_work_profile(segments, work_profile)
    custom_sfx = load_effect_library(sfx_folder or SFX_DIR, sample_rate)
    entity_report: list[str] = []
    last_theme = "calm"
    # Estado narrativo persistente: o último local/personagem continua valendo
    # até a transcrição mencionar outro. Não é reiniciado em pausas ou capítulos.
    active_location: str | None = None
    active_character: str | None = None
    active_scene_theme: str | None = None
    last_scene_effect: dict[str, float] = {kind: -1_000_000.0 for kind in ("birds", "horse", "cavern", "fire", "metal", "magic", "bell", "wind")}
    last_scene_effect_theme: str | None = None
    context_carry_count = 0
    continuity_logged_for_scene = False
    previous_segment_end = 0.0
    scene_effect_interval = 75.0

    for segment in segments:
        start = float(segment["start"])
        end = float(segment.get("end", start))
        gap_before = max(0.0, start - previous_segment_end) if previous_segment_end else 0.0
        text = str(segment["text"])

        entity_ids = find_lotr_entities(text) if profile == "lotr" else []
        explicit_locations = [eid for eid in entity_ids if LOTR_ENTITIES[eid]["kind"] == "local"]
        explicit_characters = [eid for eid in entity_ids if LOTR_ENTITIES[eid]["kind"] == "personagem"]

        # Atualiza somente as entidades realmente citadas; as demais são herdadas.
        if explicit_locations:
            active_location = explicit_locations[0]
        if explicit_characters:
            active_character = explicit_characters[0]
        if entity_ids:
            continuity_logged_for_scene = False

        effective_entity = active_location or active_character
        effective_theme = LOTR_ENTITIES[effective_entity]["theme"] if effective_entity else None
        if effective_theme:
            active_scene_theme = effective_theme
            if effective_theme != last_theme:
                current_mood = effective_theme
                last_theme = effective_theme
                last_mood_change = start
                mood_timeline.append((start, effective_theme))

            # Relata as menções explícitas e também informa quando a cena foi herdada.
            for eid in entity_ids:
                line = f"{format_time(start)} — {LOTR_ENTITIES[eid]['label']} (menção explícita)"
                if line not in entity_report:
                    entity_report.append(line)
            if not entity_ids and active_location and (not continuity_logged_for_scene or gap_before >= 8.0):
                # Registra a herança da cena e também a retomada após pausas longas
                # que frequentemente separam capítulos no arquivo de áudio.
                carry_line = f"{format_time(start)} — continuidade mantida em {LOTR_ENTITIES[active_location]['label']}"
                if gap_before >= 8.0:
                    carry_line += f" após pausa de {format_time(gap_before)}"
                entity_report.append(carry_line)
                continuity_logged_for_scene = True
                context_carry_count += 1

            # O ambiente é mantido durante a cena; reaparece em intervalos longos,
            # não em cada parágrafo, para evitar rajadas repetitivas de efeitos.
            theme_effect = {
                "shire": "birds", "bree": "birds", "fangorn": "birds",
                "lothlorien": "magic", "rivendell": "magic",
                "moria": "cavern", "rohan": "horse", "mordor": "fire",
                "mount_doom": "fire", "isengard": "metal", "gondor": "bell",
                "dead_marshes": "wind",
            }.get(effective_theme)
            scene_changed = effective_theme != last_scene_effect_theme
            due_for_refresh = theme_effect and start - last_scene_effect.get(theme_effect, -1_000_000.0) >= scene_effect_interval
            if theme_effect and (scene_changed or due_for_refresh):
                last_scene_effect_theme = effective_theme
                last_scene_effect[theme_effect] = start
                if effect_gain > 0:
                    effect_audio = get_effect_audio(theme_effect, text + effective_theme, sample_rate, custom_sfx) * 0.30 * effect_gain
                    sound_events.append(SoundEvent(max(0, int((start + 0.10) * sample_rate)), effect_audio, theme_effect, text[:100]))
                    report_lines.append(f"{format_time(start)} — ambiente contínuo de {LOTR_ENTITIES[effective_entity]['label']}: {effect_label(theme_effect)}")

        # Emoções só substituem o tema narrativo quando ainda não existe uma cena
        # contextual ativa. Assim, parágrafos sem nomes não apagam a ambientação.
        new_mood = detect_mood(text)
        if new_mood != "neutral" and new_mood != current_mood and start - last_mood_change >= 8.0 and not active_scene_theme:
            current_mood = new_mood
            last_mood_change = start
            mood_timeline.append((start, new_mood))

        previous_segment_end = max(previous_segment_end, end)

        if effect_gain <= 0:
            continue

        for effect in detect_effects(text):
            if start - last_effect_time[effect] < EFFECT_COOLDOWN[effect]:
                continue
            last_effect_time[effect] = start
            effect_audio = get_effect_audio(effect, text, sample_rate, custom_sfx)
            # Os efeitos ficam discretos para não competir com a voz já gravada.
            effect_audio *= 0.38 * effect_gain
            event_start = max(0, int((start + 0.08) * sample_rate))
            sound_events.append(SoundEvent(event_start, effect_audio, effect, text[:100]))
            report_lines.append(f"{format_time(start)} — {effect_label(effect)}")

    sound_events.sort(key=lambda item: item.start_sample)
    mood_timeline.sort(key=lambda item: item[0])
    return sound_events, mood_timeline, report_lines, entity_report, context_carry_count


def effect_label(kind: str) -> str:
    return {
        "rain": "chuva",
        "wind": "vento",
        "thunder": "trovão",
        "door": "porta/fechadura",
        "steps": "passos",
        "bell": "sino/campainha",
        "impact": "impacto/estrondo",
        "birds": "pássaros da floresta", "horse": "cascos de cavalo",
        "cavern": "ambiente de cavernas", "fire": "fogo e crepitação",
        "metal": "choque de metal/armas", "magic": "brilho mágico sutil",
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


# Progressões originais por região/personagem (não reproduzem a trilha dos filmes).
CHORDS.update({
    "shire": [(196.00, 246.94, 293.66), (174.61, 220.00, 261.63), (196.00, 293.66, 392.00), (146.83, 196.00, 246.94)],
    "bree": [(146.83, 174.61, 220.00), (130.81, 164.81, 196.00), (146.83, 185.00, 220.00), (123.47, 164.81, 196.00)],
    "rivendell": [(261.63, 329.63, 392.00), (220.00, 293.66, 349.23), (246.94, 329.63, 392.00), (196.00, 261.63, 329.63)],
    "lothlorien": [(293.66, 369.99, 440.00), (261.63, 329.63, 392.00), (220.00, 293.66, 369.99), (246.94, 329.63, 440.00)],
    "fangorn": [(110.00, 164.81, 220.00), (130.81, 164.81, 196.00), (98.00, 146.83, 196.00), (110.00, 146.83, 196.00)],
    "moria": [(73.42, 110.00, 146.83), (69.30, 103.83, 138.59), (65.41, 98.00, 130.81), (77.78, 116.54, 155.56)],
    "rohan": [(110.00, 164.81, 220.00), (123.47, 185.00, 246.94), (98.00, 146.83, 196.00), (130.81, 196.00, 261.63)],
    "isengard": [(82.41, 123.47, 164.81), (77.78, 116.54, 155.56), (92.50, 138.59, 185.00), (73.42, 110.00, 146.83)],
    "gondor": [(130.81, 196.00, 261.63), (146.83, 220.00, 293.66), (123.47, 185.00, 246.94), (110.00, 164.81, 220.00)],
    "mordor": [(55.00, 82.41, 110.00), (58.27, 87.31, 116.54), (65.41, 98.00, 130.81), (51.91, 77.78, 103.83)],
    "mount_doom": [(55.00, 82.41, 110.00), (65.41, 98.00, 130.81), (58.27, 87.31, 116.54), (49.00, 73.42, 98.00)],
    "dead_marshes": [(65.41, 98.00, 130.81), (73.42, 110.00, 146.83), (61.74, 92.50, 123.47), (69.30, 103.83, 138.59)],
    "fellowship": [(146.83, 220.00, 293.66), (164.81, 246.94, 329.63), (130.81, 196.00, 261.63), (196.00, 293.66, 392.00)],
    "wizard": [(110.00, 164.81, 220.00), (130.81, 196.00, 261.63), (146.83, 220.00, 293.66), (98.00, 146.83, 196.00)],
    "elven": [(261.63, 329.63, 392.00), (293.66, 369.99, 440.00), (220.00, 293.66, 349.23), (246.94, 329.63, 392.00)],
    "dwarven": [(82.41, 123.47, 164.81), (98.00, 146.83, 196.00), (110.00, 164.81, 220.00), (92.50, 138.59, 185.00)],
    "ring_dark": [(65.41, 98.00, 130.81), (58.27, 87.31, 116.54), (69.30, 103.83, 138.59), (55.00, 82.41, 110.00)],
})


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
        "birds": 2.8, "horse": 2.2, "cavern": 2.8, "fire": 2.8, "metal": 1.2, "magic": 2.4,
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
    elif kind == "birds":
        sound = np.zeros(length, dtype=np.float32)
        for center, freq in ((0.35, 1800), (1.05, 2350), (1.85, 2050)):
            idx = int(center * sample_rate)
            count = min(int(0.22 * sample_rate), length - idx)
            if count > 0:
                local_t = np.arange(count, dtype=np.float32) / sample_rate
                chirp = np.sin(2 * np.pi * (freq + 500 * local_t) * local_t)
                sound[idx:idx + count] += chirp * np.sin(np.pi * np.clip(local_t / 0.22, 0, 1)) * 0.10
    elif kind == "horse":
        sound = np.zeros(length, dtype=np.float32)
        for center in (0.15, 0.48, 0.82, 1.16, 1.50, 1.84):
            idx = int(center * sample_rate)
            count = min(int(0.12 * sample_rate), length - idx)
            if count > 0:
                local_t = np.arange(count, dtype=np.float32) / sample_rate
                sound[idx:idx + count] += (np.sin(2 * np.pi * 68 * local_t) + 0.3 * noise[idx:idx + count]) * np.exp(-local_t * 24) * 0.20
    elif kind == "cavern":
        low = np.convolve(noise, np.ones(max(8, int(sample_rate * 0.025)), dtype=np.float32) / max(8, int(sample_rate * 0.025)), mode="same")
        echo = np.roll(low, int(sample_rate * 0.19)) * 0.5
        sound = (low + echo) * env * 5.0
    elif kind == "fire":
        crackles = (rng.random(length) > 0.992).astype(np.float32) * rng.uniform(0.1, 0.8, length)
        sound = (noise * 0.045 + crackles * 0.22) * env
    elif kind == "metal":
        ring = np.sin(2 * np.pi * 920 * t) + 0.45 * np.sin(2 * np.pi * 1380 * t)
        sound = (ring * np.exp(-5.0 * t) + noise * 0.035) * env * 0.30
    elif kind == "magic":
        tones = np.sin(2 * np.pi * 523.25 * t) + 0.5 * np.sin(2 * np.pi * 783.99 * t) + 0.25 * np.sin(2 * np.pi * 1046.5 * t)
        sound = tones * np.sin(np.pi * np.clip(t / max(float(t[-1]), 0.01), 0, 1)) * env * 0.10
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


def load_soundtrack_library(folder: str | Path, target_rate: int, target_channels: int) -> dict[str, np.ndarray]:
    """Carrega trilhas fornecidas pelo usuário. Nomeie arquivos por clima ou como default.

    Arquivos aceitos: WAV, FLAC, OGG, MP3, M4A e AAC (conforme suporte do libsndfile).
    Para máxima compatibilidade, prefira WAV/FLAC. Cada trilha é mantida em memória;
    recomenda-se usar faixas curtas/ambientes, não arquivos de audiolivro completos.
    """
    folder = Path(folder).expanduser() if folder else SOUNDTRACK_DIR
    if not folder.exists() or not folder.is_dir():
        raise ValueError(f"Pasta de trilhas não encontrada: {folder}")
    allowed = {".wav", ".flac", ".ogg", ".mp3", ".m4a", ".aac"}
    tracks: dict[str, np.ndarray] = {}
    for path in sorted(folder.iterdir()):
        if path.suffix.lower() not in allowed:
            continue
        key = path.stem.lower().strip().replace("-", "_").replace(" ", "_")
        if key not in ({"calm", "suspense", "sad", "action", "happy", "neutral", "default"} | LOTR_THEME_KEYS):
            continue
        data, rate = sf.read(str(path), dtype="float32", always_2d=True)
        if data.size == 0:
            continue
        if data.shape[1] > target_channels:
            data = data[:, :target_channels]
        elif data.shape[1] == 1 and target_channels == 2:
            data = np.repeat(data, 2, axis=1)
        elif data.shape[1] < target_channels:
            data = np.repeat(data[:, :1], target_channels, axis=1)
        if int(rate) != target_rate:
            new_len = max(1, int(round(len(data) * target_rate / int(rate))))
            old_x = np.arange(len(data), dtype=np.float64)
            new_x = np.linspace(0, max(0, len(data) - 1), new_len)
            data = np.column_stack([np.interp(new_x, old_x, data[:, ch]) for ch in range(target_channels)]).astype(np.float32)
        # Corrige trilhas fornecidas com master muito baixo, limitando o reforço
        # para evitar amplificar excessivamente ruído de gravações quase silenciosas.
        source_peak = float(np.max(np.abs(data))) if data.size else 0.0
        if source_peak > 1e-5:
            data *= min(0.75 / source_peak, 8.0)
        tracks[key] = np.asarray(data, dtype=np.float32)
    return tracks


def soundtrack_block(tracks: dict[str, np.ndarray], start_sample: int, length: int, mood: str, gain: float) -> np.ndarray:
    """Retorna trecho em loop contínuo da trilha correspondente ao clima atual."""
    track = tracks.get(mood)
    if track is None:
        fallback = THEME_FALLBACKS.get(mood)
        track = tracks.get(fallback) if fallback else None
    if track is None:
        track = tracks.get("default")
    if track is None or len(track) == 0 or gain <= 0:
        channels = next(iter(tracks.values())).shape[1] if tracks else 1
        return np.zeros((length, channels), dtype=np.float32)
    positions = (np.arange(length, dtype=np.int64) + start_sample) % len(track)
    return track[positions] * gain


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
    soundtrack_folder: str = "",
    cancel_event: threading.Event | None = None,
) -> tuple[int, int, float]:
    """Soma música/efeitos à narração em blocos, exportando MP3 compacto ou WAV."""
    music_gain = max(0.0, min(float(music_percent), 100.0)) / 100.0 * 0.40
    processed_samples = 0
    sample_rate = None
    channels = None
    event_index = 0
    active_events: list[SoundEvent] = []
    mood_index = 0
    wav_writer = None
    ffmpeg_process = None
    # Controle automático de volume (ducking) guiado pelo nível da narração original.
    speech_envelope = 0.0
    ducking_enabled = True
    music_floor = 0.42       # música permanece claramente audível, sem dominar a voz
    effect_floor = 0.90      # efeitos quase não são reduzidos durante a fala

    iterator = iter(decode_audio_chunks(audio_path))
    first_chunk = next(iterator, None)
    if first_chunk is None:
        raise RuntimeError("O arquivo de áudio está vazio ou não pôde ser decodificado.")

    sample_rate = first_chunk[1]
    channels = first_chunk[2]
    custom_tracks = load_soundtrack_library(soundtrack_folder or SOUNDTRACK_DIR, sample_rate, channels) if soundtrack_folder or any(SOUNDTRACK_DIR.glob("*")) else {}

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
        check_cancel(cancel_event)
        nonlocal processed_samples, event_index, active_events, mood_index, speech_envelope
        block = np.asarray(audio_chunk, dtype=np.float32).copy()
        block_len = len(block)
        time_seconds = processed_samples / sample_rate
        mood, mood_index = get_mood_at(time_seconds, mood_timeline, mood_index)

        # Estima presença de voz a partir do áudio original, sem alterar seu ganho.
        # A envoltória suavizada evita que a música bombeie entre sílabas.
        mono = np.mean(block, axis=1) if block.ndim == 2 else block
        rms = float(np.sqrt(np.mean(np.square(mono, dtype=np.float64)))) if block_len else 0.0
        # 0.008 equivale a aproximadamente -42 dBFS; 0.035 representa fala bem presente.
        speech_target = float(np.clip((rms - 0.008) / (0.035 - 0.008), 0.0, 1.0))
        tau = 0.075 if speech_target > speech_envelope else 0.55
        alpha = 1.0 - np.exp(-(block_len / sample_rate) / tau) if block_len else 1.0
        speech_envelope += (speech_target - speech_envelope) * alpha
        speech_presence = float(np.clip(speech_envelope, 0.0, 1.0)) if ducking_enabled else 0.0

        # Durante a fala a trilha recua; nos intervalos ela retorna gradualmente.
        music_duck = 1.0 - (1.0 - music_floor) * speech_presence
        effect_duck = 1.0 - (1.0 - effect_floor) * speech_presence
        if music_gain > 0:
            effective_music_gain = music_gain * music_duck
            if custom_tracks:
                block += soundtrack_block(custom_tracks, processed_samples, block_len, mood, effective_music_gain)
            else:
                bed = music_bed(processed_samples, block_len, sample_rate, effective_music_gain, mood)
                block += bed[:, None]

        # Efeitos em trilha separada temporariamente para aplicar redução durante a fala.
        effect_layer = np.zeros_like(block)
        effect_layer, active_events, event_index = add_events_to_block(
            effect_layer, processed_samples, events, active_events, event_index
        )
        block += effect_layer * effect_duck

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
        check_cancel(cancel_event)
        write_chunk(first_chunk[0])
        for audio_chunk, chunk_rate, chunk_channels in iterator:
            check_cancel(cancel_event)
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

def custom_tracks_available(folder: Path) -> bool:
    return folder.exists() and any(p.suffix.lower() in {".wav", ".flac", ".ogg", ".mp3", ".m4a", ".aac"} and p.stem.lower().replace("-", "_").replace(" ", "_") in ({"calm", "suspense", "sad", "action", "happy", "neutral", "default"} | LOTR_THEME_KEYS) for p in folder.iterdir())


def process_audio(
    audio_path: str,
    model_size: str = "base",
    language_choice: str = "Português",
    music_percent: float = 48,
    effects_percent: float = 75,
    output_format: str = "MP3",
    mp3_bitrate: str = "128k",
    progress=None,
    logger: RunLogger | None = None,
    soundtrack_folder: str = "",
    work_profile: str = "Auto detectar obra",
    sfx_folder: str = "",
    cancel_event: threading.Event | None = None,
) -> tuple[str, str]:
    """Executa a sonorização e publica progresso/logs quando um logger é informado."""
    started_at = time.monotonic()

    def log(level: str, message: str) -> None:
        if logger:
            logger.log(level, message)

    def update_progress(value: float, desc: str = "Processando") -> None:
        if logger:
            logger.progress(value, desc)
        if progress is not None:
            try:
                progress(value, desc=desc)
            except TypeError:
                progress(value)

    if not audio_path:
        raise ValueError("Envie um arquivo de áudio com a narração já pronta.")

    source = Path(audio_path)
    if source.suffix.lower() not in SUPPORTED_AUDIO:
        raise ValueError("Formato não suportado. Use MP3 (recomendado), WAV, M4A, FLAC, OGG ou AAC.")

    timestamp = time.strftime("%Y%m%d_%H%M%S")
    extension = ".mp3" if output_format == "MP3" else ".wav"
    output_path = OUTPUT_DIR / f"{source.stem[:55]}_sonorizado_{timestamp}{extension}"

    try:
        file_size_mb = source.stat().st_size / (1024 * 1024)
        log("INFO", f"Iniciando processamento de: {source.name}")
        log("INFO", f"Arquivo de entrada: {source.suffix.upper()[1:]}, {file_size_mb:.1f} MB.")
        log("INFO", f"Configurações: Whisper {model_size}; idioma {language_choice}; música {music_percent}%; efeitos {effects_percent}%; saída {output_format}.")
        selected_folder = Path(soundtrack_folder).expanduser() if soundtrack_folder else SOUNDTRACK_DIR
        log("INFO", f"Pasta de trilhas personalizadas: {selected_folder}.")
        log("INFO", f"Perfil narrativo selecionado: {work_profile}.")
        log("INFO", f"Pasta de efeitos personalizados: {sfx_folder or SFX_DIR}.")
        check_cancel(cancel_event)
        update_progress(0.02, "Validando arquivo de áudio")

        update_progress(0.06, "Carregando reconhecimento de fala local")
        segments, language, probability, duration_hint = transcribe_audio(
            str(source), model_size, language_choice, update_progress, logger=logger,
            cancel_event=cancel_event,
        )
        if duration_hint:
            log("SUCCESS", f"Transcrição concluída. Duração reconhecida: {format_clock(duration_hint)}; {len(segments)} segmentos de fala.")
        else:
            log("SUCCESS", f"Transcrição concluída com {len(segments)} segmentos de fala.")
        update_progress(0.36, "Identificando cenas e oportunidades de efeitos")

        # A taxa é obtida do próprio arquivo pelo decoder. A transcrição já fornece
        # os tempos em segundos, que serão convertidos depois para amostras.
        log("INFO", "Lendo propriedades técnicas do áudio para preparar a mixagem.")
        first_audio_info = next(iter(decode_audio_chunks(str(source))), None)
        if first_audio_info is None:
            raise RuntimeError("Não foi possível ler o áudio enviado.")
        sample_rate = first_audio_info[1]
        channels_in = first_audio_info[2]
        log("INFO", f"Áudio decodificado: {sample_rate} Hz, {channels_in} canal(is).")

        check_cancel(cancel_event)
        events, mood_timeline, event_report, entity_report, context_carry_count = create_timeline(
            segments, sample_rate, effects_percent, work_profile, sfx_folder
        )
        log("SUCCESS", f"Análise de cenas concluída: {len(events)} evento(s) de efeito identificados e {len(mood_timeline)} ponto(s) de mudança musical.")
        log("INFO", f"Entidades e registros de continuidade narrativa: {len(entity_report)} ocorrência(s).")
        for item in entity_report[:40]:
            log("INFO", f"Entidade narrativa: {item}")
        if event_report:
            counts: dict[str, int] = {}
            for event in events:
                counts[event.kind] = counts.get(event.kind, 0) + 1
            summary = ", ".join(f"{effect_label(kind)}: {count}" for kind, count in sorted(counts.items()))
            log("INFO", f"Efeitos identificados por tipo: {summary}.")

        update_progress(0.40, "Mixando a trilha com a narração original")
        log("INFO", "Mixagem revisada: música em nível mais alto, ducking moderado durante a fala e efeitos quase sem atenuação.")
        log("INFO", "O ganho da narração original não é alterado. Um limitador de segurança atua apenas se a soma atingir clipping.")
        mixed_rate, channels, duration = mix_audio(
            str(source),
            output_path,
            events,
            mood_timeline,
            music_percent,
            duration_hint,
            output_format,
            mp3_bitrate,
            update_progress,
            soundtrack_folder,
            cancel_event=cancel_event,
        )

        update_progress(0.99, "Validando arquivo exportado")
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
        output_size_mb = output_path.stat().st_size / (1024 * 1024)
        elapsed = time.monotonic() - started_at
        report = [
            "ANÁLISE CONCLUÍDA",
            f"Duração processada: {format_clock(duration)}",
            f"Tempo total de processamento: {format_clock(elapsed)}",
            f"Idioma reconhecido: {language} (confiança: {confidence})",
            f"Modelo de transcrição: Whisper {model_size}",
            (
                f"Formato final: MP3, {mp3_bitrate}, {mixed_rate} Hz de origem, "
                f"{channels} canal(is)"
                if output_format == "MP3"
                else f"Formato final: WAV PCM 16-bit, {mixed_rate} Hz, {channels} canal(is)"
            ),
            f"Tamanho do arquivo final: {output_size_mb:.1f} MB",
            "",
            f"Biblioteca de trilhas: {selected_folder if custom_tracks_available(selected_folder) else 'música ambiente sintetizada'}",
            f"Efeitos personalizados: {sfx_folder or SFX_DIR} (arquivos reconhecidos são usados quando presentes; demais efeitos são sintetizados).",
            f"Mudanças de clima/tema musical: {mood_summary}",
            f"Perfil da obra: {work_profile}",
            "Personagens e locais reconhecidos:",
            *(f"  • {line}" for line in entity_report[:100]),
            "Mixagem revisada: música mais presente durante a fala e mais alta nos silêncios; efeitos com atenuação mínima; narração original sem ajuste de ganho.",
            f"Continuidade de cena mantida em {context_carry_count} segmento(s)/transição(ões) sem nova menção explícita.",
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
            f"Arquivo gerado: {output_path}",
            "",
            "Nota: os efeitos são acionados por palavras-chave reconhecidas na fala. "
            "A identificação inicial usa nomes e aliases encontrados na transcrição; depois disso, o último local/personagem é mantido até uma nova menção explícita. Isso melhora a continuidade, mas uma mudança de cena sem nome de local pode exigir revisão manual.",
            "A voz original foi mantida; o programa não gera uma nova narração.",
        ])
        log("SUCCESS", f"Arquivo exportado com sucesso: {output_path.name} ({output_size_mb:.1f} MB).")
        log("SUCCESS", f"Processamento concluído em {format_clock(elapsed)}.")
        update_progress(1.0, "Processamento concluído")
        return str(output_path), "\n".join(report)

    except Exception as exc:
        output_path.unlink(missing_ok=True)
        if isinstance(exc, ProcessingCancelled):
            log("WARNING", "Processamento cancelado pelo usuário. Arquivo final incompleto descartado.")
        else:
            log("ERROR", f"Falha durante o processamento: {exc}")
        raise


def process_audio_live(
    audio_path: str,
    model_size: str = "base",
    language_choice: str = "Português",
    music_percent: float = 48,
    effects_percent: float = 75,
    output_format: str = "MP3",
    mp3_bitrate: str = "128k",
    soundtrack_folder: str = "",
    work_profile: str = "Auto detectar obra",
    sfx_folder: str = "",
):
    """Wrapper em streaming: executa o processamento numa thread e atualiza a UI."""
    input_name = Path(audio_path).name if audio_path else "sem_arquivo"
    global _ACTIVE_CANCEL_EVENT
    run_logger = RunLogger(input_name)
    cancel_event = threading.Event()
    with _ACTIVE_CANCEL_LOCK:
        _ACTIVE_CANCEL_EVENT = cancel_event
    run_logger.log("INFO", "Sessão de processamento iniciada. Os registros completos serão salvos neste arquivo de log.")
    done = threading.Event()
    result: dict[str, str] = {}
    error: dict[str, str] = {}

    def worker() -> None:
        try:
            output_path, report = process_audio(
                audio_path, model_size, language_choice, music_percent,
                effects_percent, output_format, mp3_bitrate,
                progress=None, logger=run_logger, soundtrack_folder=soundtrack_folder,
                work_profile=work_profile, sfx_folder=sfx_folder,
                cancel_event=cancel_event,
            )
            result["audio"] = output_path
            result["report"] = report
        except Exception as exc:
            error["message"] = str(exc)
            if isinstance(exc, ProcessingCancelled):
                run_logger.log("WARNING", "A execução foi cancelada pelo usuário.")
            else:
                run_logger.log("ERROR", "A execução foi interrompida. Consulte o log completo para detalhes técnicos.")
                run_logger.log("ERROR", traceback.format_exc().strip().replace("\n", " | "))
        finally:
            run_logger.close()
            done.set()

    thread = threading.Thread(target=worker, name="audiolivro-processamento", daemon=True)
    thread.start()

    displayed_lines: list[str] = []
    fraction = 0.0
    stage = "Preparando processamento"
    elapsed = 0.0
    eta = None
    status = "**Status:** Em execução"
    report_text = "O processamento está em andamento. O relatório final aparecerá aqui ao terminar."
    last_refresh = 0.0
    yield None, report_text, render_progress_panel(fraction, stage, elapsed, eta), status, "", None

    while not done.is_set() or not run_logger.events.empty():
        received = False
        try:
            event = run_logger.events.get(timeout=0.35)
            received = True
            if event["type"] == "log":
                displayed_lines.append(event["line"])
                # Mantém a interface leve; o arquivo .log continua guardando tudo.
                displayed_lines = displayed_lines[-500:]
            elif event["type"] == "progress":
                fraction = event["fraction"]
                stage = event["stage"]
                elapsed = event["elapsed"]
                eta = event["eta"]
        except queue.Empty:
            elapsed = time.monotonic() - run_logger.started_at

        now = time.monotonic()
        if received or now - last_refresh >= 1.0 or (done.is_set() and run_logger.events.empty()):
            yield (
                None,
                report_text,
                render_progress_panel(fraction, stage, elapsed, eta),
                status,
                "\n".join(displayed_lines),
                None,
            )
            last_refresh = now

    thread.join()
    with _ACTIVE_CANCEL_LOCK:
        if _ACTIVE_CANCEL_EVENT is cancel_event:
            _ACTIVE_CANCEL_EVENT = None
    elapsed = time.monotonic() - run_logger.started_at
    log_path = str(run_logger.path)
    if error and cancel_event.is_set():
        status = "**Status:** Execução cancelada pelo usuário"
        report_text = (
            "PROCESSAMENTO CANCELADO\n\n"
            "A execução foi parada com segurança. O arquivo final incompleto foi descartado. "
            "Os logs permanecem disponíveis para consulta.\n\n"
            f"Log completo salvo em: {log_path}"
        )
        final_stage = "Execução cancelada"
    elif error:
        status = "**Status:** Falha no processamento"
        report_text = (
            "PROCESSAMENTO NÃO CONCLUÍDO\n\n"
            f"Motivo informado: {error['message']}\n\n"
            f"Log completo salvo em: {log_path}"
        )
        final_stage = "Processamento interrompido"
    else:
        status = "**Status:** Concluído com sucesso"
        report_text = result.get("report", "Processamento concluído.")
        fraction = 1.0
        eta = 0.0
        final_stage = "Processamento concluído"
    yield (
        result.get("audio"),
        report_text,
        render_progress_panel(fraction, final_stage, elapsed, eta),
        status,
        "\n".join(displayed_lines),
        log_path,
    )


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
            music = gr.Slider(0, 100, value=48, step=1, label="Volume máximo/base da música ambiente")
            effects = gr.Slider(0, 100, value=75, step=5, label="Volume base dos efeitos sonoros")

        soundtrack_folder = gr.Textbox(
            label="Pasta com trilhas próprias/licenciadas (opcional)",
            value=str(SOUNDTRACK_DIR),
            placeholder=r"Ex.: C:\Trilhas\Senhor_dos_Aneis",
            info="Use nomes de clima ou região/personagem, por exemplo shire.wav, rivendell.wav, moria.wav, rohan.wav e mordor.wav. WAV/FLAC recomendados.",
        )

        work_profile = gr.Dropdown(
            label="Identificação da obra / perfil narrativo",
            choices=["Auto detectar obra", "O Senhor dos Anéis", "Genérico"],
            value="O Senhor dos Anéis",
            info="O perfil de Tolkien reconhece personagens e locais citados na narração e adapta música e efeitos. A detecção automática ativa o perfil quando encontra nomes característicos.",
        )

        sfx_folder = gr.Textbox(
            label="Pasta de efeitos sonoros personalizados (opcional)",
            value=str(SFX_DIR),
            placeholder=r"Ex.: C:\Trilhas\efeitos",
            info="Arquivos WAV/FLAC/OGG: birds.wav, horse.wav, cavern.wav, fire.wav, metal.wav, magic.wav, wind.wav, bell.wav etc. Se não houver arquivo, o efeito é sintetizado.",
        )

        gr.Markdown(
            "**Mixagem revisada:** música e efeitos agora têm níveis mais altos. A música continua reduzida durante a fala, mas fica mais presente; os efeitos sofrem apenas uma redução pequena para não desaparecerem sob a narração. A voz original não recebe ganho. Se a soma atingir clipping, o limitador de segurança atua.\n\n"
            "**Continuidade narrativa:** o sistema mantém em memória o último local e personagem reconhecidos. Assim, parágrafos e capítulos sem repetição dos nomes continuam usando a ambientação da cena anterior; a cena muda quando um novo local é citado. A continuidade vale durante todo o áudio, inclusive após pausas entre capítulos.\n\n"
            "**Parar execução:** use o botão ⏹ Parar dramatização a qualquer momento. O sistema interrompe a transcrição no próximo segmento ou a mixagem no próximo bloco de áudio, encerra o codificador e descarta o arquivo final incompleto. O log é preservado.\n\n"
            "**Análise automática:** reconhece palavras relacionadas a chuva, vento, trovão, "
            "portas, passos, sinos e impactos. A trilha muda de harmonia conforme sinais "
            "simples de calma, suspense, tristeza, ação ou alegria.\n\n"
            "**Tamanho:** em MP3 a 128 kbps, espere aproximadamente 58 MB por hora "
            "(cerca de 288 MB em 5 horas e 576 MB em 10 horas). Em 96 kbps o arquivo fica menor. "
            "O WAV permanece disponível, mas pode ocupar vários GB.\n\n"
            "**Trilhas personalizadas:** indique uma pasta com músicas próprias ou licenciadas. "
            "Use os nomes calm.wav, suspense.wav, sad.wav, action.wav, happy.wav, neutral.wav, default.wav ou temas como shire.wav, rivendell.wav, moria.wav, rohan.wav, gondor.wav, mordor.wav, lothlorien.wav, fangorn.wav, isengard.wav, fellowship.wav, wizard.wav, elven.wav, dwarven.wav e ring_dark.wav. "
            "As faixas são repetidas em loop conforme o clima detectado. Para obras como O Senhor dos Anéis, "
            "forneça somente arquivos que você tenha direito de usar; o programa não baixa nem extrai trilhas comerciais dos filmes. "
            "Prefira WAV ou FLAC.\n\n"
            "**Efeitos personalizados:** arquivos em efeitos_personalizados podem substituir os efeitos sintetizados. O sistema aceita WAV, FLAC ou OGG e usa birds.wav, horse.wav, metal.wav etc. quando disponíveis.\n\n"
            "**Privacidade e custo:** tudo é processado no seu computador. O modelo Whisper "
            "é baixado gratuitamente na primeira utilização; depois, a análise roda localmente. "
            "Na ausência de trilhas personalizadas, a música e os efeitos continuam sendo sintetizados pelo programa."
        )

        with gr.Row():
            run_button = gr.Button("🔊 Analisar áudio e adicionar sonorização", variant="primary", scale=4)
            stop_button = gr.Button("⏹ Parar dramatização", variant="stop", scale=1)
        status = gr.Markdown("**Status:** Aguardando arquivo")
        progress_panel = gr.HTML(render_progress_panel(0, "Aguardando início", 0, None))

        with gr.Accordion("Acompanhamento em tempo real", open=True):
            log_output = gr.Textbox(
                label="Log de atividades (atualização em tempo real)",
                lines=18,
                max_lines=24,
                interactive=False,
                autoscroll=True,
                placeholder="Os eventos do processamento aparecerão aqui...",
            )
            log_file = gr.File(label="Arquivo de log completo (.log)", interactive=False)

        output_audio = gr.Audio(label="2. Resultado — narração sonorizada", type="filepath")
        report = gr.Textbox(label="3. Relatório da análise", lines=14, interactive=False)

        run_button.click(
            fn=process_audio_live,
            inputs=[audio_file, model_size, language_choice, music, effects, output_format, mp3_bitrate, soundtrack_folder, work_profile, sfx_folder],
            outputs=[output_audio, report, progress_panel, status, log_output, log_file],
        )
        stop_button.click(fn=request_stop, inputs=None, outputs=[status], queue=False)

        gr.Markdown(
            "**Logs persistentes:** cada execução cria um arquivo `.log` na pasta `logs`. "
            "O painel mostra até as 500 mensagens mais recentes; o arquivo salvo mantém o histórico completo.\n\n"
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
