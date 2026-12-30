"""Configuración y limpieza de texto comunes a las consultas a OpenAI (eventos y análisis de desvíos)."""

import os
import re

ENV_MODELO = "OPENAI_MODEL"
MODELO_DEFAULT = "gpt-6.1-terra"

_DESTINO = r"\((?:https?://|www\.)[^\s()]*(?:\([^\s()]*\)[^\s()]*)*(?:\s+\"[^\"]*\")?\)"
_ENLACE_MD = r"\[[^\[\]]*\]" + _DESTINO
# Cita del buscador: uno o varios enlaces entre paréntesis, p. ej. "([xm.com.co](https://...))"
_CITA_ENTRE_PARENTESIS = re.compile(r"\s*\(\s*" + _ENLACE_MD + r"(?:\s*(?:[,;]\s*)?" + _ENLACE_MD + r")*\s*\)")
_ENLACE = re.compile(r"\[([^\[\]]*)\]" + _DESTINO)
_PARENTESIS_CON_URL = re.compile(r"\s*\([^()]*https?://[^()]*\)")
_URL_SUELTA = re.compile(r"\s*https?://[^\s()]*(?:\([^\s()]*\)[^\s()]*)*")


def modelo_openai() -> str:
    """Modelo a usar: `OPENAI_MODEL` del entorno o, si falta o está vacío, el default."""
    return (os.getenv(ENV_MODELO) or "").strip() or MODELO_DEFAULT


def quitar_enlaces(texto: str) -> str:
    """Quita citas y URLs que agrega la búsqueda web; de un enlace en una frase conserva su texto."""
    if not texto:
        return texto
    limpio = _CITA_ENTRE_PARENTESIS.sub("", texto)
    limpio = _ENLACE.sub(r"\1", limpio)
    limpio = _PARENTESIS_CON_URL.sub("", limpio)
    # conserva la puntuación que cierra la frase después de la URL
    return _URL_SUELTA.sub(lambda m: re.search(r"[.,;:]*$", m.group()).group(), limpio).strip()
