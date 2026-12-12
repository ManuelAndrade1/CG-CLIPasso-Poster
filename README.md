# CLIPasso: en busca de una mejor inicialización

Código, datos y resultados usados en el póster de Computación Gráfica (UTDT).
Manuel Andrade, Luisina Cubilledo y Daniel Puyol.

## Ver sin instalar nada

- `resultados/<imagen>/<8 o 16>_trazos/`: foto preparada y resultados de
  **Base**, **XDoG** y **Mapa textual**, todos de la semilla 0.
- Cada método incluye PNG, SVG, configuración y registro de pérdida original.
  Base: hasta 1.000 pasos; las dos variantes: hasta 300.
- `curvas/`: gráficos y CSV con los 48 puntos exactos del póster;
  `inventario.csv` indica qué checkpoints de optimizador están disponibles.
- Se incluyen 16 checkpoints originales. Para Base, camello y flamenco de
  16 trazos, el checkpoint existente correspondía al paso 2.000 y se excluyó.
  Los estados visuales exactos de los pasos 300 y 1.000 están en PNG y SVG.
  Los checkpoints son archivos PyTorch: cargar sólo si se confía en su origen,
  usando `torch.load(..., map_location="cpu", weights_only=True)`.

## Reproducción

Entorno original: macOS arm64, Python 3.11 y PyTorch con MPS. El render de
diffvg corre en CPU. Instalar con `bash scripts/setup_mac.sh`. El código
descarga los pesos oficiales de CLIP al correr si aún no están en la caché.
Los pesos y binarios no se incluyen. Para CPU, usar `--device cpu`.
Los resultados guardados no se sobrescriben: la CLI escribe en `reproduccion/`.

```sh
.venv/bin/python -m cg_experiments --verify-only
.venv/bin/python -m cg_experiments --image camel --strokes 16 --method xdog
.venv/bin/python -m cg_experiments --image flamingo --strokes 8 --method mapa_textual
.venv/bin/python scripts/graficos.py
```

Omitir los filtros para correr las 18 combinaciones. Usar `--steps 1` y
`--output <directorio-nuevo>` para una prueba rápida, o `--resume` para una
corrida interrumpida por este lanzador. Los checkpoints históricos entregados
son para inspección y no se cargan automáticamente al lanzar corridas nuevas.

Se reutilizan los insumos de inicialización guardados de las corridas:
atención, máscara de bordes, controles aleatorios y mapas textuales. El
lanzador vuelve a construir y verifica la huella de las curvas iniciales.
Base usa el paseo aleatorio; XDoG ajusta las curvas a bordes cercanos; Mapa
textual reemplaza la atención de CLIP y usa XDoG para el muestreo, no para
orientar las curvas. Para recalcular el mapa textual desde los recortes
en vez de usar el NPZ, agregar `--regenerate-heatmap`; por diferencias de
hardware, la reproducción desde cero puede variar numéricamente.

## Créditos

Vinker et al., *CLIPasso: Semantically-Aware Object Sketching*,
ACM TOG (2022), arXiv:2202.05822. Atribución y licencias en
`THIRD_PARTY.md` y `licenses/`. Retrato: Eileen Collins, NASA (recorte).
