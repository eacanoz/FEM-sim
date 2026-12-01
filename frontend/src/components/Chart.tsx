import { useMemo, useState } from 'react'
import { formatValue, logTicks, niceTicks } from '../resultsModel'
import type { Table } from '../resultsModel'

const W = 640
const H = 340
const M = { left: 64, right: 16, top: 12, bottom: 44 }

interface Props {
  table: Table
  x: number
  y: number
  logX: boolean
  logY: boolean
}

function scaler(lo: number, hi: number, a: number, b: number, log: boolean) {
  if (log) {
    const l = Math.log10(lo)
    const h = Math.log10(hi)
    return (v: number) => a + ((Math.log10(v) - l) / (h - l || 1)) * (b - a)
  }
  return (v: number) => a + ((v - lo) / (hi - lo || 1)) * (b - a)
}

function extent(values: number[], log: boolean): [number, number] {
  let lo = Math.min(...values)
  let hi = Math.max(...values)
  if (lo === hi) {
    const d = Math.abs(lo) * 0.1 || 1
    lo = log ? lo / 2 : lo - d
    hi = log ? hi * 2 : hi + d
  } else if (!log) {
    const pad = (hi - lo) * 0.04
    lo -= pad
    hi += pad
  }
  return [lo, hi]
}

/** Línea con puntos de dos columnas de una tabla; escalas lineales o logarítmicas (los valores ≤ 0 se omiten en una logarítmica). */
export function Chart({ table, x, y, logX, logY }: Props) {
  const [hover, setHover] = useState<number | null>(null)

  const points = useMemo(
    () =>
      table.rows
        .map((r) => [r[x], r[y]] as [number, number])
        .filter(([a, b]) => Number.isFinite(a) && Number.isFinite(b) && (!logX || a > 0) && (!logY || b > 0)),
    [table, x, y, logX, logY],
  )

  if (points.length < 1) return <p className="muted">No hay valores que dibujar con estas escalas.</p>

  const [x0, x1] = extent(points.map((p) => p[0]), logX)
  const [y0, y1] = extent(points.map((p) => p[1]), logY)
  const sx = scaler(x0, x1, M.left, W - M.right, logX)
  const sy = scaler(y0, y1, H - M.bottom, M.top, logY)
  const xt = logX ? logTicks(x0, x1) : niceTicks(x0, x1)
  const yt = logY ? logTicks(y0, y1) : niceTicks(y0, y1)
  const path = points.map(([a, b], i) => `${i ? 'L' : 'M'}${sx(a).toFixed(1)},${sy(b).toFixed(1)}`).join(' ')

  const onMove = (e: React.MouseEvent<SVGSVGElement>) => {
    const box = e.currentTarget.getBoundingClientRect()
    const px = ((e.clientX - box.left) / box.width) * W
    let best = 0
    points.forEach(([a], i) => {
      if (Math.abs(sx(a) - px) < Math.abs(sx(points[best][0]) - px)) best = i
    })
    setHover(best)
  }

  const h = hover !== null ? points[hover] : null
  const tip = h ? `${table.columns[x]} = ${formatValue(h[0])}   ${table.columns[y]} = ${formatValue(h[1])}` : ''
  const tipX = h ? Math.min(Math.max(sx(h[0]), M.left + 120), W - M.right - 120) : 0

  return (
    <div className="chart">
      <svg viewBox={`0 0 ${W} ${H}`} role="img" aria-label={`${table.columns[y]} frente a ${table.columns[x]}`} onMouseMove={onMove} onMouseLeave={() => setHover(null)}>
        {xt.map((t) => (
          <g key={`x${t}`}>
            <line className="grid-line" x1={sx(t)} x2={sx(t)} y1={M.top} y2={H - M.bottom} />
            <text x={sx(t)} y={H - M.bottom + 16} textAnchor="middle">
              {formatValue(t)}
            </text>
          </g>
        ))}
        {yt.map((t) => (
          <g key={`y${t}`}>
            <line className="grid-line" x1={M.left} x2={W - M.right} y1={sy(t)} y2={sy(t)} />
            <text x={M.left - 6} y={sy(t) + 4} textAnchor="end">
              {formatValue(t)}
            </text>
          </g>
        ))}
        <line className="axis" x1={M.left} x2={W - M.right} y1={H - M.bottom} y2={H - M.bottom} />
        <line className="axis" x1={M.left} x2={M.left} y1={M.top} y2={H - M.bottom} />
        <text x={(M.left + W - M.right) / 2} y={H - 6} textAnchor="middle">
          {table.columns[x]}
        </text>
        <text transform={`translate(14 ${(M.top + H - M.bottom) / 2}) rotate(-90)`} textAnchor="middle">
          {table.columns[y]}
        </text>
        {points.length > 1 && <path className="series-line" d={path} />}
        {points.map(([a, b], i) => (
          <circle key={i} className="series-dot" cx={sx(a)} cy={sy(b)} r={3} />
        ))}
        {h && (
          <g>
            <circle className="hover-dot" cx={sx(h[0])} cy={sy(h[1])} r={5} />
            <text className="tip" x={tipX} y={M.top + 12} textAnchor="middle">
              {tip}
            </text>
          </g>
        )}
      </svg>
    </div>
  )
}

interface PanelProps {
  table: Table
  defaultX?: number
  defaultY?: number
}

/** Una columna positiva que abarca más de una década (curvas de viscosidad, tasas de corte) se ve mejor en escala logarítmica. */
function spansDecades(table: Table, column: number): boolean {
  const values = table.rows.map((r) => r[column]).filter(Number.isFinite)
  return values.length > 1 && Math.min(...values) > 0 && Math.max(...values) / Math.min(...values) > 10
}

/** La gráfica con los selectores de las columnas de los ejes y las escalas. */
export function ChartPanel({ table, defaultX = 0, defaultY = 1 }: PanelProps) {
  const [x, setX] = useState(Math.min(defaultX, table.columns.length - 1))
  const [y, setY] = useState(Math.min(defaultY, table.columns.length - 1))
  const [logX, setLogX] = useState(() => spansDecades(table, defaultX))
  const [logY, setLogY] = useState(() => spansDecades(table, defaultY))

  if (table.columns.length < 2) return null

  return (
    <div>
      <div className="chart-controls">
        <label>
          Eje x
          <select value={x} onChange={(e) => setX(Number(e.target.value))}>
            {table.columns.map((c, i) => (
              <option key={c} value={i}>
                {c}
              </option>
            ))}
          </select>
        </label>
        <label>
          Eje y
          <select value={y} onChange={(e) => setY(Number(e.target.value))}>
            {table.columns.map((c, i) => (
              <option key={c} value={i}>
                {c}
              </option>
            ))}
          </select>
        </label>
        <label>
          <input type="checkbox" checked={logX} onChange={(e) => setLogX(e.target.checked)} /> log x
        </label>
        <label>
          <input type="checkbox" checked={logY} onChange={(e) => setLogY(e.target.checked)} /> log y
        </label>
      </div>
      <Chart table={table} x={x} y={y} logX={logX} logY={logY} />
    </div>
  )
}
