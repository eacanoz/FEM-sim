import { useCallback, useEffect, useRef, useState } from 'react'
import { api } from '../api'
import { COLORMAPS, colorize, displayRange, gradientCss } from '../colormap'
import { decodeFields, decodeGeometry, pickField } from '../meshData'
import type { Field, Geometry } from '../meshData'
import { formatValue } from '../resultsModel'
import type { FieldSeries } from '../types'
import { ViewerScene } from '../viewer/ViewerScene'

interface Meta {
  dim: 2 | 3
  points: number
  triangles: number
  cells: string[]
}

type Override = { min?: number; max?: number }

const parse = (text: string): number | undefined => {
  const n = Number(text.trim().replace(',', '.'))
  return text.trim() !== '' && Number.isFinite(n) ? n : undefined
}

/** Visor de los campos nodales de una ejecución (los .vtu / .pvd que escribe el caso): superficie coloreada, rango y mapa de color a elegir,
 *  pasos de tiempo, valor bajo el cursor. 2D con zoom y desplazamiento; 3D con órbita. */
export default function FieldViewer({ runId }: { runId: string }) {
  const [series, setSeries] = useState<FieldSeries[] | null>(null)
  const [seriesId, setSeriesId] = useState('')
  const [step, setStep] = useState(0)
  const [playing, setPlaying] = useState(false)
  const [fields, setFields] = useState<Field[]>([])
  const [geometry, setGeometry] = useState<Geometry | null>(null)
  const [meta, setMeta] = useState<Meta | null>(null)
  const [fieldName, setFieldName] = useState<string | null>(null)
  const [cmap, setCmap] = useState('viridis')
  const [override, setOverride] = useState<Override | null>(null)
  const [outline, setOutline] = useState(false)
  const [error, setError] = useState<string | null>(null)
  const [loading, setLoading] = useState(false)
  const [tip, setTip] = useState<{ x: number; y: number; text: string } | null>(null)

  const canvas = useRef<HTMLCanvasElement>(null)
  const stage = useRef<HTMLDivElement>(null)
  const scene = useRef<ViewerScene | null>(null)
  const known = useRef<Geometry | null>(null) // la geometría que ya tiene la escena: los pasos siguientes la reutilizan

  const current = series?.find((s) => s.id === seriesId) ?? null
  const field = fields.find((f) => f.name === fieldName) ?? null
  const [lo, hi] = displayRange(field?.min ?? null, field?.max ?? null, override)
  const ready = series !== null && series.length > 0

  // las series de la ejecución
  useEffect(() => {
    api
      .fieldSeries(runId)
      .then((list) => {
        setSeries(list)
        if (list.length) setSeriesId(list[0].id)
      })
      .catch((e: Error) => setError(e.message))
  }, [runId])

  // la escena three.js, mientras haya algo que ver
  useEffect(() => {
    if (!ready || !canvas.current || !stage.current) return
    const viewer = new ViewerScene(canvas.current)
    scene.current = viewer
    const observer = new ResizeObserver(([entry]) => viewer.resize(entry.contentRect.width, entry.contentRect.height))
    observer.observe(stage.current)
    return () => {
      observer.disconnect()
      viewer.dispose()
      scene.current = null
      known.current = null
    }
  }, [ready])

  // el paso elegido: sus campos y, si la malla cambió, su geometría
  useEffect(() => {
    if (!current) return
    const file = current.steps[Math.min(step, current.steps.length - 1)].file
    let cancelled = false
    setLoading(true)
    ;(async () => {
      let mesh = await api.mesh(runId, file, known.current === null)
      let g = decodeGeometry(mesh)
      if (!g && known.current?.id !== mesh.geometry_id) {
        mesh = await api.mesh(runId, file, true) // otra malla: se pide completa
        g = decodeGeometry(mesh)
      }
      if (cancelled) return
      if (g) {
        known.current = g
        setGeometry(g)
      }
      const decoded = decodeFields(mesh)
      setFields(decoded)
      setMeta({ dim: mesh.dim, points: mesh.n_points, triangles: mesh.n_triangles, cells: mesh.cell_types })
      setFieldName((previous) => pickField(decoded.map((f) => f.name), previous))
      setError(null)
    })()
      .catch((e: Error) => !cancelled && setError(e.message))
      .finally(() => !cancelled && setLoading(false))
    return () => {
      cancelled = true
    }
  }, [runId, current, step])

  useEffect(() => {
    if (geometry) scene.current?.setGeometry(geometry)
  }, [geometry])

  useEffect(() => {
    const viewer = scene.current
    if (!viewer || !field || !geometry) return
    viewer.setValues(field.data)
    viewer.setColors(colorize(field.data, lo, hi, cmap))
  }, [field, geometry, lo, hi, cmap])

  useEffect(() => {
    scene.current?.setOutline(outline)
  }, [outline, geometry])

  // la animación de una serie
  useEffect(() => {
    if (!playing || !current) return
    const timer = window.setInterval(() => setStep((s) => (s + 1) % current.steps.length), 500)
    return () => window.clearInterval(timer)
  }, [playing, current])

  const onMove = useCallback((e: React.PointerEvent) => {
    if (e.buttons) return setTip(null) // arrastrando: se mueve la vista, no se lee
    const probe = scene.current?.probe(e.clientX, e.clientY)
    const box = stage.current?.getBoundingClientRect()
    if (!probe || !box) return setTip(null)
    setTip({ x: e.clientX - box.left, y: e.clientY - box.top, text: formatValue(probe.value) })
  }, [])

  if (error && !ready) return <div className="error-box">{error}</div>
  if (series === null) return <p className="muted">Buscando campos…</p>
  if (!ready)
    return (
      <p className="muted">
        Esta ejecución no guardó campos para visualizar. Active <code>vtk</code> en la sección <code>[output]</code> del caso y vuelva a calcular.
      </p>
    )

  const steps = current?.steps ?? []
  const time = steps[Math.min(step, steps.length - 1)]?.time
  const ticks = [0, 0.25, 0.5, 0.75, 1].map((t) => hi - t * (hi - lo))

  const setLimit = (key: 'min' | 'max', text: string) => {
    const value = parse(text)
    setOverride((o) => {
      const next = { ...o }
      if (value === undefined) delete next[key]
      else next[key] = value
      return Object.keys(next).length ? next : null
    })
  }

  return (
    <div className="viewer">
      <div className="chart-controls">
        {series.length > 1 && (
          <label>
            Resultado
            <select value={seriesId} onChange={(e) => { setSeriesId(e.target.value); setStep(0); setPlaying(false) }}>
              {series.map((s) => (
                <option key={s.id} value={s.id}>
                  {s.title}
                </option>
              ))}
            </select>
          </label>
        )}
        <label>
          Campo
          <select value={fieldName ?? ''} onChange={(e) => { setFieldName(e.target.value); setOverride(null) }}>
            {fields.map((f) => (
              <option key={f.name} value={f.name}>
                {f.name}
                {f.vector ? ' (módulo)' : ''}
              </option>
            ))}
          </select>
        </label>
        <label>
          Colores
          <select value={cmap} onChange={(e) => setCmap(e.target.value)}>
            {Object.entries(COLORMAPS).map(([k, m]) => (
              <option key={k} value={k}>
                {m.label}
              </option>
            ))}
          </select>
        </label>
        <label>
          <input type="checkbox" checked={outline} onChange={(e) => setOutline(e.target.checked)} /> malla
        </label>
      </div>

      <div className="chart-controls">
        <label>
          mín
          <input type="text" className="range-input" value={override?.min ?? ''} placeholder={formatValue(field?.min ?? lo)} onChange={(e) => setLimit('min', e.target.value)} spellCheck={false} />
        </label>
        <label>
          máx
          <input type="text" className="range-input" value={override?.max ?? ''} placeholder={formatValue(field?.max ?? hi)} onChange={(e) => setLimit('max', e.target.value)} spellCheck={false} />
        </label>
        <button className="btn small" disabled={!override} onClick={() => setOverride(null)}>
          Rango automático
        </button>
        <button className="btn small" onClick={() => scene.current?.fit()}>
          Encuadrar
        </button>
        <button
          className="btn small"
          onClick={() => {
            const url = scene.current?.snapshot()
            if (!url) return
            const a = document.createElement('a')
            a.href = url
            a.download = `${current?.title ?? 'campo'}_${fieldName ?? ''}.png`
            a.click()
          }}
        >
          Guardar PNG
        </button>
      </div>

      <div className="viewer-stage" ref={stage} onPointerMove={onMove} onPointerLeave={() => setTip(null)}>
        <canvas ref={canvas} aria-label={`Campo ${fieldName ?? ''}`} />
        {loading && <div className="viewer-loading">Cargando…</div>}
        {error && <div className="viewer-error">{error}</div>}
        <div className="colorbar" aria-hidden="true">
          <div className="bar" style={{ background: gradientCss(cmap) }} />
          <div className="labels">
            {ticks.map((t, i) => (
              <span key={i}>{formatValue(t)}</span>
            ))}
          </div>
        </div>
        {tip && (
          <div className="viewer-tip" style={{ left: tip.x + 12, top: tip.y + 12 }}>
            {fieldName} = {tip.text}
          </div>
        )}
      </div>

      {steps.length > 1 && (
        <div className="row" style={{ marginTop: 8 }}>
          <button className="btn small" onClick={() => setPlaying((p) => !p)} aria-label={playing ? 'Pausa' : 'Reproducir'}>
            {playing ? '⏸' : '▶'}
          </button>
          <input type="range" min={0} max={steps.length - 1} value={Math.min(step, steps.length - 1)} onChange={(e) => { setStep(Number(e.target.value)); setPlaying(false) }} style={{ flex: 1, minWidth: 120 }} aria-label="Paso de tiempo" />
          <span className="muted" style={{ fontVariantNumeric: 'tabular-nums' }}>
            paso {step + 1}/{steps.length}
            {time !== null && time !== undefined ? ` · t = ${formatValue(time)} s` : ''}
          </span>
        </div>
      )}

      {meta && (
        <p className="muted" style={{ marginBottom: 0 }}>
          {meta.dim}D · {meta.points} nodos · {meta.triangles} triángulos dibujados ({meta.cells.join(', ')}) ·{' '}
          {meta.dim === 2 ? 'arrastre para mover y rueda para ampliar' : 'arrastre para girar, botón derecho para mover, rueda para ampliar'}
        </p>
      )}
    </div>
  )
}
