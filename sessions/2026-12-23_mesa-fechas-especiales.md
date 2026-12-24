# Mesa de ajustes: 24/12, 31/12, 2/1 y referencias de fin de año

## Contexto
El usuario reportó que la Mesa trata el 24 y el 31 como días normales. Plan aprobado 2026-12-23.

## Ramas (`feat/ajustes-dias-especiales`, desde origin/test)
- Este repo (backend), la pantalla (Sphere) y el proxy (sphere_backend, whitelist de `especiales.fechas_fijas`).
- El backtest necesita el histórico de Antioquia (`data/raw/Antioquia/datos.csv`, no versionado).

## Decisiones
- 24/12, 31/12 y 2/1 se aplican solos al 100 %; el resto de especiales sigue como sugerencia.
- Sin push ni despliegue sin permiso del usuario.

## Contrato compartido
`src/prediction/fechas_especiales.py`:
- `motivo_fecha(d) -> "24_dic" | "31_dic" | "02_ene" | None`
- `calcular(d, curvas, festivos) -> None | {motivo, factor, energia_base, energia, forma (24, suma 1), anios, fechas_base, fechas_fuente}`
  con `curvas` = {fecha ISO: 24 valores reales}; solo usa fechas < d presentes en `curvas`.
- Base: mismo día de semana 2-4 semanas antes (2/1: 4-6 semanas antes), sin festivos (se retrocede más).
- Factor: mediana de energia(fecha)/base en años anteriores, sin 2020, mismo grupo laboral o fin de semana.
- Forma: promedio de formas normalizadas de los últimos 3 años comparables.
- Paso especiales: param `fechas_fijas` (bool, default true). Por día: `motivo`, `factor`, `energia_base_fecha`,
  `anios_fuente`, `automatico`, `aplicado`. Alerta `FECHA_ESPECIAL_APLICADA` (warning).
- `clase_dia` devuelve además `fecha_especial` (prioridad: fecha_especial > festivo > post_festivo; la API marca el 31/12/2025 como festivo en Antioquia).

## Progreso real
- [x] Ramas y carpetas creadas.
- [x] Agente A: módulo, paso especiales, clase_dia, referencias de enero (ventana solo Antioquia), homólogos, backtest
  (`scripts/backtest_fechas_especiales.py`). Suite: 1173 pasan, 19 omitidos, 0 fallos.
- [x] Agente B: modelo base (forecaster, forma horaria).
- [x] Agente C: pantalla.
- [x] Revisión por ángulos y correcciones; última pasada (medios/bajos) y verificación.
- [ ] Commit local (sin push ni despliegue sin permiso).

### Correcciones de la revisión (backend)
- [x] La clase `fecha_especial` como objetivo solo si `especiales` va a fijar el día (`data.especiales_aplicables`,
  `ctx.extras["fechas_fijas"]` puesto por el pipeline); el veto como día donante se mantiene. Omitir `especiales`
  o cambiar `fechas_fijas` por PATCH recalcula desde `nivel`.
- [x] Mínimo 2 años comparables y factor acotado a [0.70, 1.00] (módulo compartido, también Modelo Base).
  Backtest (MAE energía, perfiles defecto/jamer): Antioquia N=1 sin cota 7,30/7,30, N=2 cota 6,08/6,28, N=3 7,09/7,73;
  Atlántico N=1 6,55/6,55, N=2 6,00/6,35, N=3 5,87/6,83. Media vs mediana/descarte de la base: mixto
  (empeora Antioquia), se mantiene la media.
- [x] 24/12/2026, 31/12/2026, 2/1/2027 se aplican en ambos mercados si el histórico está al día:
  Antioquia 0,834 / 0,784 / 0,846; Atlántico 0,904 / 0,852 / 0,905.
- [x] Contrato: claves nuevas en `dias[f]` (`factor_estimado`, `factor_recortado`, `ultimo_dato`, `automatico`,
  `editado`), alertas nuevas `FECHA_ESPECIAL_SIN_SEMANAS` y `FECHA_ESPECIAL_BASE_ATRASADA`; módulo:
  `evaluar()` (diagnóstico) y `calcular()` (solo aplicable), `fechas_forma`. Documentado en CONTRATO_BACKEND y README.
  Copiado a Sphere (`src/providers/ajustes/CONTRATO_BACKEND.md`).
- [x] Días editados a mano fuera de `dias_automaticos`, de la alerta de aplicadas y de la de sugeridos.
- [x] Fecha fija sin aplicar: los candidatos también se clasifican como en origin/test (31/12/2022 Atlántico
  jamer vuelve a 0,74 % de error).
- Cambios en festivos y junio 2026 fuera de diciembre/enero: 21 días-perfil (incluido 16-21/06/2026) salen
  solo del arreglo de homólogos; 7 (lunes de Reyes, perfil jamer, energía <= 0,4 %) salen de `Y`, que ya no usa
  pares de 24/31-dic y 2/1 (Atlántico) ni, en Antioquia, la ventana.
- Aceptado/a vigilar: 02/01 en Atlántico empeora (5,42 -> 7,00 defecto; 6,27 -> 7,73 jamer; 3 casos).
- Verificación: `pytest tests/` 1184 pasan, 19 omitidos.

### Última pasada (hallazgos medios/bajos)
- Análogos y anclas automáticos (`_analogos.py`) y forma `fuente="referencia"` aplican `sirve_de_referencia`
  con la ventana del mercado; el mapa `analogos` del analista no se filtra.
- `FECHA_ESPECIAL_SIN_SEMANAS` es warning e incluye el factor estimado. Mensaje de aplicadas: "revisa" y, en fin
  de semana, muestras y rango de factores. Diagnóstico nuevo: `muestras`, `factor_min`, `factor_max`.
- 2/1 posterior a festivo sin fijar (`fechas_fijas=false`, sin historia o sin base) vuelve a ser `post_festivo`.
- `rerun_from` solo retrocede a `nivel` si la semana objetivo tiene 24/12, 31/12 o 2/1.
- `especiales_aplicables` una vez por paso en forma; `ultimo_dato` se busca desde la fecha más reciente.
- Contrato (`docs/work/ajustes/fase3/CONTRATO_BACKEND.md`) y docstrings al día.
- Pantalla: etiqueta de `SIN_SEMANAS`, tipos, quitar/restaurar en vista previa reutiliza la petición de la vista
  mostrada, el mock de aprendizaje usa el tipo de día del calendario, chip del stepper con un solo campo.
- Verificación: `pytest tests/` 1193 pasan, 19 omitidos. Pantalla: `tsc -b` 177 errores (igual que la base),
  eslint de los archivos tocados sin errores, `vite build` correcto. Proxy sin cambios en esta pasada.

## Despliegue (2026-12-23, 22:00 hora Colombia)
- Ramas subidas y avanzadas a `test` en los tres repos: EPM `86d789f` (antes `4a07f95`), sphere_backend `12456a4` (antes `d3a6503`), Sphere `0735304` (antes `2e0ebba`).
- Servidor: intermedio y cálculo actualizados y reiniciados (health 200). Pantalla publicada; copia anterior en `sphaerai.jmdatalabs.co.bak-20261223`.
- Vista previa en el servidor: Antioquia aplica 24/12 (29 471), 31/12 (27 962) y 2/1. Atlántico aplica 31/12 y 2/1; la semana del 21/12 no admite vista previa sin pronóstico emitido (ya tiene datos reales).
- Sin probar: la pantalla con sesión iniciada.
- Visto de paso: la búsqueda de eventos falla porque el modelo `gpt-5-mini` fue retirado.
