"""Configuración común de los tests."""

import os

# `src.api.main` ejecuta load_dotenv() al importarse. Con API_KEY ya definida (vacía) no toma la del .env, así
# ningún test llama a OpenAI de verdad ni genera costo.
os.environ["API_KEY"] = ""
