# Histórico de demanda: que entren las correcciones de la fuente

Rama `fix/historico-correcciones` (desde `origin/test` 4a07f95), worktree `EPM-wt-hist`. Sin push ni despliegue sin permiso.
No tocar `src/prediction/` ni `src/adjustments/` (otra rama, `feat/ajustes-dias-especiales`).

## Plan (archivo `src/pipeline/update_csv.py` + `tests/test_update_csv.py`)
1. Merge horario y diario: lo recién descargado reemplaza lo guardado por FECHA; un hueco (nulo) en la API no borra el dato guardado y TOTAL queda coherente; salida ordenada por FECHA.
2. Volver a pedir `DIAS_REVISION_DEMANDA = 180` días desde min(última fecha, hoy), como el clima.
3. `timeout` en todos los `requests.get`.
4. Escritura atómica (temporal en la misma carpeta + `os.replace`) de datos.csv, datos_diario.csv y clima_new.csv.

## Progreso
- Línea base en el worktree: 1128 passed, 19 skipped, 1 failed preexistente
  (`test_holiday_homology.py::...test_christmas_profile_uses_prior_christmases`, ajeno a esta tarea).

## Decisiones
- La tarea manda que lo recién descargado reemplace lo guardado. No se le preguntó más al usuario.

## Progreso real hasta ahora
- Implementado (cambio + tests). Ronda 1 completa: 8 ángulos + regresión; sin regresión en caminos felices.
- Corregido en línea: reintento de `os.replace` (Windows), columnas propias del CSV se conservan,
  valor guardado no numérico ya no revienta, el log lista los días cambiados sin volcar el JSON.
- ABIERTO, decide el usuario (altitud: "alta, PLAUSIBLE"; el resto de agentes: media): los días cargados
  a mano desde XM (`contingencia/medidas_xm.py`) ahora se pisan con lo que traiga la API en los últimos
  180 días. Es el comportamiento pedido; si XM debe mandar, hace falta marcar el origen de la fila.
  No se corrió segunda ronda porque no hubo cambio de código para este punto.
- Aceptados: un 0 de la API reemplaza (no se distingue de un dato real); correcciones de más de 180 días
  no entran; `TOTAL` 0 si la fila guardada no tenía P1..P24 y la API los trae todos nulos (no visto en datos);
  `groupby.last` como alternativa de fusión (opcional); escritura atómica duplicada con `api/main.py`;
  el temporal podría cruzarse con el tar de `backup_empresas.py` (ventana mínima); `medidas_xm` sigue sin escritura atómica.
