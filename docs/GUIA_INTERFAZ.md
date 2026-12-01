# Guía rápida: empezar a operar la interfaz

Todo lo que sigue funciona con lo que hay en el repositorio. La interfaz se sirve desde `frontend/dist` (compilada con `npm run build`) y se usa con el entorno `.venv` del proyecto. Para el diseño y las decisiones, ver [PLAN_GUI.md](PLAN_GUI.md).

## 1. Abrir la interfaz

Hay dos formas, y la pantalla es la misma. Ejecute los comandos desde la carpeta del proyecto.

**En el navegador:**

```powershell
.venv/Scripts/python.exe -m femsim.server
```

Abra luego `http://127.0.0.1:8765`. La consola imprime esa dirección y se queda en marcha; `Ctrl+C` la detiene.

**Como aplicación de escritorio** (ventana propia):

```powershell
.venv/Scripts/python.exe -m femsim.desktop
```

Al cerrar la ventana, el servidor se para. Si hay un cálculo en curso, la aplicación pregunta antes, porque cerrar lo cancelaría.

Arriba a la derecha debe aparecer **«servidor v0.1.0»** con un punto verde. Si no, el servidor no está en marcha.

## 2. Cómo está organizada la pantalla

- **Barra lateral:** «Nuevo caso», «Constructor de modelos» y la lista de **Ejecuciones** (las más recientes primero, con su estado). Se guardan en disco: siguen ahí al reiniciar.
- **Zona principal:** el editor de casos, el constructor o la ejecución que esté abierta.

## 3. Primer caso: un ejemplo que ya existe (sin construir nada)

Se usa el dado de rendija: es rápido (unos segundos por punto) y sirve para ver todo el recorrido.

1. Pulse **Nuevo caso**.
2. En **«Cargar ejemplo…»** elija `dado_rendija`. Se rellena el formulario: tipo `slit_die`, material, geometría, proceso y un barrido.
3. Baje a la sección **[output]** y marque **`vtk`**. Sin esa casilla el cálculo no guarda campos y el visor no tendrá nada que mostrar.
4. Abajo aparece **«Caso válido · 3 ejecuciones»**. Es la validación del servidor, la misma que `--dry-run`. Si se escribe algo inválido, el campo se marca en rojo y el mensaje nombra la clave.
5. Pulse **Calcular**.

**Mientras calcula:**
- El **log en vivo** del solver, con una barra de progreso.
- **Cancelar**, para parar.

**Cuando termina:**
- **Campos:** el visor del resultado. Se elige el campo (`p`, `T`, `u`…), el mapa de color y el rango, y se activa «malla». Al pasar el ratón sobre la figura se ve el valor en ese punto. Con varios resultados aparece el selector «Resultado».
- **Barrido:** una tabla y una gráfica con los ejes que se elijan (por ejemplo, caudal frente a caída de presión). Cada ejecución del barrido se despliega aparte.
- **Archivos:** los archivos generados: JSON de resultados, CSV del barrido y los `.vtu`.
- **Descargar TOML:** guarda el caso como archivo. También lo ejecuta la línea de órdenes con `python -m femsim caso.toml`.

## 4. Segundo caso: construir un modelo (calor en una placa con orificio)

1. Pulse **Constructor de modelos**.
2. En **«Cargar ejemplo…»** elija `placa_con_orificio`.
3. **1 · Geometría y malla:** a la derecha se ve la malla generada, con cada borde de un color (`left`, `right`, `bottom`, `top`, `hole`). Si se cambia el tamaño de malla o el radio del orificio, se vuelve a mallar sola. Al pasar el ratón sobre un borde, se resalta.
4. **2 · Física y material:** conducción de calor, con `k`, `ρ`, `Cp`, fuente y temperatura inicial.
5. **3 · Condiciones de contorno:** una fila por condición (en el ejemplo: temperatura fija en `hole` y convección en `left` y `right`). Para añadir una nueva, se hace **clic sobre un borde de la malla** o se usa «+ Añadir condición». Los bordes sin condición están aislados (es el comportamiento natural del calor).
6. **4 · Estudio:** estacionario o transitorio.
7. Cuando abajo diga **«Modelo válido»**, pulse **Calcular**. Se abre la ejecución y, al terminar, el visor muestra la temperatura (en este ejemplo entre unos 83 y 150 °C).

**Para experimentar:** en la ejecución, pulse **Editar copia**. Vuelve al constructor con el mismo modelo y se puede cambiar, por ejemplo, el coeficiente de convección, el radio del orificio, o pasar a estudio transitorio. Un caso propio desde cero es igual: se elige una forma, la física, se ponen condiciones haciendo clic en los bordes y se calcula.

## 4 bis. Tercer caso: un fundido de polímero (flujo y calor acoplados)

Para ver el material de biblioteca, el caudal de entrada y el calentamiento viscoso:

1. En **Constructor de modelos**, **«Cargar ejemplo…»** → `dado_fundido`. Es la mitad de una rendija de 20 mm × 1 mm: `bottom` es el plano de simetría, `top` la pared, `left` la entrada y `right` la salida.
2. **2 · Física y material:** la física es «Flujo con calor (fundido)» y el material `POLYFORT_FPP30GFC_K1079`. Debajo se ve su ley de viscosidad (Cross-WLF). Los campos vacíos usan los valores del material; si se escribe `μ`, la ley deja de usarse.
3. **3 · Condiciones de contorno:** en `left` hay dos filas: **«Entrada con caudal»** (q = 1e-4 m²/s: el perfil parabólico se pone solo) y **«Temperatura fija»** (230 °C). Un borde puede llevar condiciones de flujo y de calor a la vez.
4. **Calcular.** Tarda unos segundos. En el visor, **`T`** muestra el calentamiento por fricción cerca de la pared (de 230 a unos 231 °C), **`viscosity`** el adelgazamiento (de unos 150 a casi 3000 Pa·s) y **`shear_rate`** la velocidad de corte. En **Resultados** están la caída de presión (`pressure_drop`) y los caudales de entrada y de salida.

Para un tubo de revolución, cargue `capilar_axisimetrico`: tiene marcada la casilla **«Axisimétrico»** (x = r, y = z; el borde `left` es el eje, con simetría) y la entrada con un caudal en m³/s.

**Ojo con la malla:** la caída de presión depende del tamaño de malla a través del hueco. Con `mesh_size` 2e-4 en esta rendija la diferencia con una malla fina es de un 1 %; con 4e-4, de un 8 %. Refine hasta que el resultado deje de cambiar.

## 5. Cosas útiles

- **Importar/Exportar TOML:** en el constructor y en «Nuevo caso». El archivo exportado se ejecuta también desde la consola (`python -m femsim archivo.toml`).
- **Dónde quedan los resultados:** en `~/.femsim/runs/<id>/` (o en la carpeta que indique `FEMSIM_WORKSPACE`). Desde la ejecución se abre cada archivo con los enlaces de **Archivos**.
- **Borrar:** el botón **Borrar** de una ejecución terminada elimina la ejecución y sus archivos, y no se puede deshacer.
- **Mallas propias:** en el constructor, forma «Archivo de malla (.msh)» → «Subir .msh…». Debe ser una malla 2D de gmsh con **grupos físicos de líneas**: cada grupo es un borde con nombre.
- **Flujo de un fluido:** en el constructor, «Física y material» → «Flujo de un fluido». El ejemplo `canal_flujo` pone velocidad en la entrada, presión en la salida y paredes sin deslizamiento. Con un material de biblioteca la viscosidad es su ley, a la temperatura que se indique (flujo isotermo); para que la temperatura intervenga, use «Flujo con calor».

## 6. Si algo no va

| Síntoma | Qué mirar |
|---|---|
| La página sale en blanco o sin estilo | Falta compilar la interfaz: `cd frontend; npm install; npm run build` |
| Aviso rojo «No se puede contactar con el servidor» | El servidor no está en marcha (apartado 1) |
| El visor dice que no hay campos | Marcar `vtk` en `[output]` y volver a calcular |
| El botón Calcular está desactivado | Mirar el mensaje de abajo: indica el campo o la condición que falta |
| Una ejecución queda en «con error» | El mensaje rojo y el final del log dicen la causa (por ejemplo, un borde que no existe en la malla) |

**Aviso de seguridad:** el servidor escucha solo en el propio equipo (`127.0.0.1`) y ejecuta cualquier caso que reciba. No debe exponerse a una red sin añadir antes autenticación.
