# Plan: módulo de posprocesado (`model.post`)

Objetivo: que el usuario obtenga un buen posprocesado sin escribir código de gráficos ni de integrales. Este documento es el traspaso:
qué hay, cómo está construido, qué se decidió y qué queda. Convenciones de trabajo: las de `docs/PLAN_INYECCION.md`. Rama de trabajo:
`posprocesado-fase1` (sale de `test-branch`).

## Uso

```python
model.post.summary()                      # mín, máx y media de cada campo
model.post.plot('T')                      # 1D curva, 2D contorno (también axisimétrico), 3D con pyvista
model.post.plot('vorticity')              # derivados de la velocidad: vorticity, divergence, shear_rate
model.post.flow()                         # velocidad con líneas de corriente, presión, cizalla, viscosidad, vorticidad (2D)
model.post.animate('T', 'T.gif')          # GIF; MP4 con imageio-ffmpeg; escala de color fija
model.post.sample('T', (0.1, 0.05)); model.post.line('u', p0, p1, n=101); model.post.history('T', (0.1, 0.05))
model.post.integrate('T'); model.post.average('T'); model.post.measure()
model.post.boundary_integral('T', lambda x, y: x > 0.99); model.post.flux('u', 'salida')
case.post.injection(); case.post.animate_filling('llenado.gif')     # InjectionCase o HeleShawFilling
model.post.report('informe.html')         # HTML con las secciones que la física necesita
```

`plot` devuelve la figura (1D/2D) o el plotter de pyvista (3D) y solo abre ventana con un backend interactivo: sirve con `MPLBACKEND=Agg`
y en cuadernos. `save='x.png'` escribe la imagen.

## Arquitectura

| Módulo (`Source/Post_processing/`) | Papel |
|---|---|
| `Result.py` | Vista uniforme de un `Model` resuelto, un `HeleShawFilling` o un `InjectionCase`: `fields`, `field(name, step, component)`, `series`, `value_range`, `statistics`, pasos con índices negativos. Campos derivados de `u` (`_derive`). Caché de `Discretization` y del localizador, invalidada si cambia la malla |
| `Fields.py` | Etiqueta con unidad, mapa de color y escala simétrica por campo conocido |
| `Plot.py` | `plot` (1D/2D/3D), `plot_line`, `plot_history` y la clase `Post` (lo que devuelve `model.post`) |
| `Analysis.py` | `Locator` (símplices de esquina + coordenadas baricéntricas), `sample`, `line`, `history`, `measure`, `integrate`, `average`, `boundary_integral`, `flux` |
| `Animation.py` | `animate` (1D/2D con matplotlib sin ventana; 3D con pyvista fuera de pantalla), `animate_filling`, `write_frames` (GIF con PIL; MP4 con imageio) |
| `Presets.py` | `streamlines`, `flow`, `injection` |
| `Report.py` | Informe HTML autocontenido; `add_model` y `add_injection` dibujan con `Plot`/`Presets` |
| `Viewer.py`, `VTK.py` | Ya existían: visor pyvista (ahora acepta un `Result` y `clim`) y salida VTK (sin cambios) |

`model.post`, `case.post` y `filling.post` guardan su `Post`; `Post.result` se reconstruye si el modelo se vuelve a resolver o el llenado
se vuelve a ejecutar (conservando la caché de geometría).

## Decisiones

1. **pyvista y imageio-ffmpeg son opcionales.** 1D y 2D (y los GIF) solo necesitan matplotlib y Pillow; 3D y MP4 fallan con un mensaje que
   dice cómo instalarlos (`pip install femsim[view]`, `femsim[video]`).
2. **Los campos derivados no se guardan en `sol`.** `Result` los calcula al pedirlos (gradientes en los puntos de Gauss proyectados); si el
   solver ya guarda `shear_rate`, se usa ese (la derivación da el mismo valor, comprobado).
3. **En un modelo axisimétrico las integrales y flujos incluyen 2π** (el valor físico del cuerpo de revolución); `Discretization` los deja
   sin él.
4. **`postProcess` y `postProcess2D` de `core.py` no cambian.** Siguen haciendo `plt.show()` y los usan ejemplos y cuadernos antiguos; la
   migración de los ejemplos a `model.post` es gradual.
5. **Los nodos sin valor (NaN, p. ej. no alcanzados por el frente) se dejan en blanco**, no se rellenan.

## Estado por fases

| Fase | Contenido | Pruebas |
|---|---|---|
| 1 | `Result`, `plot` 1D/2D/3D, `model.post`, `summary` (commit `9e42080`) | `Test/test_post_plot.py` (7) |
| 2 | Puntos, perfiles, historias, integrales y flujos (commit `579d453`) | `Test/test_post_analysis.py` (7) |
| 3 | `animate` GIF/MP4 y escala fija (commit `ba2a66b`) | `Test/test_post_animation.py` (7) |
| 4 | `Fields`, campos derivados, `flow`, `streamlines`, `injection`, `animate_filling`, `.post` en `InjectionCase` y `HeleShawFilling` | `Test/test_post_presets.py` (6) |
| 5 | `Report` sobre `Plot`/`Presets`, `add_injection`, `Post.report`, `Cases` por el mismo camino (arregla el informe 1D, que iba por la rama 3D) | `Test/test_post_report.py` (5) |
| 6 | Ejemplos migrados (`Example_NavierStokes_Cavity`, `Example_2D_Transient`, `Example_Filling_NonIsothermal`, `Example_Filling_Box_3D`) y documentación | los ejemplos 1, 2 y 4 ejecutados completos; el 3 (≈ 50 min) solo su tramo de posprocesado |

Las pruebas comparan con valores exactos: campos lineales y cuadráticos en Q4, T3, Q9, T6, hex8, tet4 y axisimétrico; rotación rígida,
cizalla simple, radial axisimétrico y espín 3D para los derivados; Poiseuille para flujo, vorticidad y caudal.

## Límites conocidos

- `sample`, `line` y `history` interpolan linealmente sobre los vértices de las celdas: en T6, Q9, tet10 y hex27 es una aproximación a
  trozos. Sobre una superficie no plana en el espacio lanzan `NotImplementedError` (`integrate` y `boundary_integral` sí funcionan).
- El `Locator` recorre las cajas de todos los símplices por cada punto: bien con decenas de miles de elementos, lento con cientos de
  miles y miles de puntos (`streamlines` usa una rejilla de 80 puntos de ancho).
- `flow()` y `streamlines()` son 2D; en 3D se dibuja cada campo con `plot()` o `animate()`.
- `animate_filling` muestra los campos finales (`p`, `T`, ...) a medida que llega el frente, no sus estados en cada instante: el llenado
  no guarda el historial de esos campos.
- MP4: la ruta de escritura no se ha probado de punta a punta (falta `imageio-ffmpeg` en `.venv`); sí su mensaje de error.
- Las líneas de corriente de un flujo recto muestran un hueco cosmético en la rejilla de trazado.

## Próximos pasos propuestos

1. **Presets de contracción y alabeo** (`Cooling`, `PartWarpage`, `Warpage`): contracción volumétrica, desplazamientos amplificados,
   comparación con la pieza sin deformar; sería `post.warpage()` en la línea de `injection()`.
2. **Historial de campos del llenado** (guardar `p`, `T` en instantes elegidos) para que `animate_filling` muestre estados reales.
3. **Localizador con KD-tree** sobre los centroides de los símplices, y muestreo por lotes.
4. **Probar el MP4** con `imageio-ffmpeg` instalado y añadirlo a las pruebas condicionalmente (como el 3D con pyvista).
5. **Línea de comandos**: `femsim report <caso>` y `femsim plot <modelo> <campo>` sobre los casos de `Source/Cases.py`.
6. **Migrar más ejemplos y cuadernos** a `model.post` y retirar `postProcess2D` cuando ya no los use nadie.
7. Salida XDMF/HDF5 (pendiente desde antes; independiente de este módulo).
