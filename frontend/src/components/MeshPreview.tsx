import { useEffect, useMemo, useRef, useState } from 'react'
import { decodeGeometry, decodeUint32 } from '../meshData'
import type { PreviewMesh } from '../meshData'
import { formatValue } from '../resultsModel'
import { ViewerScene } from '../viewer/ViewerScene'

const PALETTE = ['#e15759', '#4e79a7', '#59a14f', '#f28e2b', '#b07aa1', '#76b7b2', '#edc948', '#9c755f', '#bab0ac', '#ff9da7']

/** El color de un borde: el mismo en la malla, en la leyenda y en la lista de condiciones (según su posición en la lista de bordes). */
export const boundaryColor = (names: string[], name: string) => PALETTE[Math.max(0, names.indexOf(name)) % PALETTE.length]

interface Props {
  preview: PreviewMesh | null
  loading: boolean
  error: string | null
  assigned: Set<string> // los bordes que ya tienen una condición
  highlight: string | null
  onHover: (name: string | null) => void
  onPick: (name: string) => void
}

/** La malla de la geometría con sus bordes con nombre en color: el cursor sobre un borde lo resalta y un clic lo elige. */
export function MeshPreview({ preview, loading, error, assigned, highlight, onHover, onPick }: Props) {
  const canvas = useRef<HTMLCanvasElement>(null)
  const stage = useRef<HTMLDivElement>(null)
  const scene = useRef<ViewerScene | null>(null)
  const down = useRef<[number, number] | null>(null)
  const [hover, setHover] = useState<string | null>(null)

  const names = useMemo(() => preview?.boundaries.map((b) => b.name) ?? [], [preview])

  useEffect(() => {
    if (!canvas.current || !stage.current) return
    const viewer = new ViewerScene(canvas.current)
    scene.current = viewer
    const observer = new ResizeObserver(([entry]) => viewer.resize(entry.contentRect.width, entry.contentRect.height))
    observer.observe(stage.current)
    return () => {
      observer.disconnect()
      viewer.dispose()
      scene.current = null
    }
  }, [])

  useEffect(() => {
    const viewer = scene.current
    if (!viewer || !preview) return
    const geometry = decodeGeometry(preview)
    if (!geometry) return
    viewer.setGeometry(geometry)
    viewer.setColors(new Float32Array(geometry.points.length).fill(0.86))
    viewer.setOutline(true)
    viewer.setBoundaries(preview.boundaries.map((b) => ({ name: b.name, edges: decodeUint32(b.edges), color: boundaryColor(names, b.name) })))
  }, [preview, names])

  const active = hover ?? highlight
  useEffect(() => {
    scene.current?.highlightBoundary(active)
  }, [active, preview])

  const move = (e: React.PointerEvent) => {
    if (e.buttons) return
    const name = scene.current?.pickBoundary(e.clientX, e.clientY) ?? null
    setHover(name)
    onHover(name)
  }

  return (
    <div>
      <div
        className="viewer-stage preview-stage"
        ref={stage}
        style={{ cursor: hover ? 'pointer' : undefined }}
        onPointerDown={(e) => (down.current = [e.clientX, e.clientY])}
        onPointerUp={(e) => {
          const start = down.current
          down.current = null
          if (!start || Math.hypot(e.clientX - start[0], e.clientY - start[1]) > 4) return // un arrastre mueve la vista, no elige
          const name = scene.current?.pickBoundary(e.clientX, e.clientY)
          if (name) onPick(name)
        }}
        onPointerMove={move}
        onPointerLeave={() => {
          setHover(null)
          onHover(null)
        }}
      >
        <canvas ref={canvas} aria-label="Malla de la geometría" />
        {loading && <div className="viewer-loading">Mallando…</div>}
        {error && <div className="viewer-error">{error}</div>}
        {!preview && !loading && !error && <div className="viewer-loading">Defina la geometría para ver la malla.</div>}
        <button className="btn small preview-fit" onClick={() => scene.current?.fit()}>
          Encuadrar
        </button>
      </div>

      {preview && (
        <>
          <ul className="legend" aria-label="Bordes">
            {preview.boundaries.map((b) => (
              <li key={b.name}>
                <button
                  className={`chip${active === b.name ? ' on' : ''}`}
                  onClick={() => onPick(b.name)}
                  onMouseEnter={() => onHover(b.name)}
                  onMouseLeave={() => onHover(null)}
                  title={assigned.has(b.name) ? 'Tiene una condición' : 'Sin condición (borde natural)'}
                >
                  <span className="swatch" style={{ background: boundaryColor(names, b.name) }} />
                  {b.name}
                  <span className="muted">{assigned.has(b.name) ? ' ●' : ' ○'}</span>
                </button>
              </li>
            ))}
          </ul>
          <p className="muted" style={{ margin: '6px 0 0' }}>
            {preview.n_points} nodos · {preview.n_elements} elementos ({preview.element_type}) · lado entre {formatValue(preview.size_min)} y {formatValue(preview.size_max)} ·
            clic en un borde para ponerle una condición
          </p>
        </>
      )}
    </div>
  )
}
