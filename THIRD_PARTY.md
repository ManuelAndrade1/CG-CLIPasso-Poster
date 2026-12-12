# Procedencia y licencias

- `src/cg_experiments/_clip/model.py` y `auxilary.py`: CLIP de OpenAI,
  con captura explícita de atención de [CLIPasso](https://github.com/yael-vinker/CLIPasso),
  revisión local base `92262f702b6592b6c25c80def6284ad06225eadd`.
  Licencia MIT original en `licenses/CLIP-MIT.txt`; se conserva también la licencia
  del repositorio CLIPasso. Cambio adicional: registrar el hook de backward solo
  cuando el tensor requiere gradientes, para permitir inferencia congelada con `no_grad`.
- `vendor/diffvg`: fuentes del renderizador y API PyTorch de
  [diffvg](https://github.com/BachiLi/diffvg), commit
  `85802a71fbcc72d79cb75716eb4da4392fd09532`, Apache 2.0.
  Los algoritmos C++ y la API PyTorch se conservan. Se reemplaza solamente la
  configuración de compilación por una CPU sin CUDA, con pybind11 moderno y Python explícito.
- `vendor/diffvg/thrust`: headers de Thrust, commit
  `ff00c813aa3a6bbfd1d8c338313f382b6b340005`. Licencia y NOTICE en `licenses/`.
  Se reemplaza la macro retirada `_VSTD` por `::std` para compilar con libc++ reciente.
- `data/examples`: camel y flamingo del repositorio CLIPasso,
  distribuidos como ejemplos de investigación con atribución al proyecto.
  La licencia de CLIPasso es CC BY-NC-SA 4.0, copiada en `licenses/`.
  No se atribuye a este paquete la autoría de las fotografías.
- La inicialización, XDoG y pérdida perceptual nuevas se basan en el procedimiento
  de CLIPasso. Ver el README de este paquete.

Los pesos preentrenados CLIP se descargan de las URLs del proyecto oficial,
se verifican por SHA-256 y no se incluyen en Git. No se redistribuyen binarios
compilados ni entornos virtuales. Este paquete se prepara para investigación no comercial.

- Retrato: Eileen Collins, NASA (recorte).
