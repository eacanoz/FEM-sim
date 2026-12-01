// De los registros de resultados a lo que se muestra: escalares, columnas (listas del mismo largo) y la tabla de un barrido. Lógica pura.

import type { RunRecord } from './types'

export interface Table {
  columns: string[]
  rows: number[][] // rows[i][j] = valor de columns[j] en la fila i
}

const isNumber = (v: unknown): v is number => typeof v === 'number' && Number.isFinite(v)

/** Un resultado que es una ruta de archivo del equipo del servidor (results['plot'], ['vtk'], ['report']): se muestra por su nombre. */
export function isPath(v: unknown): v is string {
  return typeof v === 'string' && /[\\/]/.test(v) && /\.[A-Za-z0-9]{2,5}$/.test(v)
}

export const baseName = (p: string) => p.split(/[\\/]/).pop() ?? p

export function scalars(results: Record<string, unknown>): [string, number | string | boolean][] {
  return Object.entries(results).filter(
    (e): e is [string, number | string | boolean] => ['number', 'string', 'boolean'].includes(typeof e[1]) && !isPath(e[1]),
  )
}

export function filePaths(results: Record<string, unknown>): [string, string][] {
  return Object.entries(results).filter((e): e is [string, string] => isPath(e[1])).map(([k, v]) => [k, baseName(v)])
}

/** Las listas numéricas del resultado con el mismo largo (más de un valor) como una tabla; null si no hay ninguna. */
export function columnsTable(results: Record<string, unknown>): Table | null {
  const lists = Object.entries(results).filter(
    (e): e is [string, number[]] => Array.isArray(e[1]) && e[1].length > 1 && e[1].every(isNumber),
  )
  if (!lists.length) return null
  const n = lists[0][1].length
  const same = lists.filter(([, v]) => v.length === n)
  return { columns: same.map(([k]) => k), rows: Array.from({ length: n }, (_, i) => same.map(([, v]) => v[i])) }
}

/** Barrido: una fila por ejecución con las variables barridas y los resultados numéricos; null si no es un barrido. */
export function sweepTable(records: RunRecord[]): Table | null {
  if (records.length < 2) return null
  const sweepKeys = Object.keys(records[0].sweep)
  if (!sweepKeys.length) return null
  const resultKeys = Object.entries(records[0].results)
    .filter(([, v]) => isNumber(v))
    .map(([k]) => k)
    .filter((k) => !sweepKeys.includes(k))
  const columns = [...sweepKeys, ...resultKeys]
  const rows = records.map((r) => [
    ...sweepKeys.map((k) => Number(r.sweep[k])),
    ...resultKeys.map((k) => (isNumber(r.results[k]) ? (r.results[k] as number) : NaN)),
  ])
  return { columns, rows }
}

export function formatValue(v: unknown): string {
  if (typeof v === 'boolean') return v ? 'sí' : 'no'
  if (typeof v === 'string') return v
  if (!isNumber(v)) return Number.isNaN(v) ? '—' : String(v)
  if (v === 0) return '0'
  const a = Math.abs(v)
  if (a >= 1e5 || a < 1e-3) return v.toExponential(3).replace('e+', 'e')
  return Number(v.toPrecision(5)).toString()
}

/** Marcas "bonitas" de un eje: ~n valores 1, 2, 5 × 10^k dentro de [lo, hi]. */
export function niceTicks(lo: number, hi: number, n = 5): number[] {
  if (!(hi > lo)) return [lo]
  const raw = (hi - lo) / n
  const mag = Math.pow(10, Math.floor(Math.log10(raw)))
  const step = [1, 2, 5, 10].map((m) => m * mag).find((s) => s >= raw) ?? 10 * mag
  const ticks: number[] = []
  for (let t = Math.ceil(lo / step) * step; t <= hi + step * 1e-9; t += step) ticks.push(Number(t.toPrecision(12)))
  return ticks
}

/** Marcas de un eje logarítmico (lo, hi > 0): las décadas si el rango abarca cuatro o más; si no, también 2 y 5 de cada década. */
export function logTicks(lo: number, hi: number): number[] {
  const a = Math.floor(Math.log10(lo))
  const b = Math.ceil(Math.log10(hi))
  const multipliers = b - a >= 4 ? [1] : [1, 2, 5]
  const ticks: number[] = []
  for (let e = a; e <= b; e++)
    for (const m of multipliers) {
      const t = Number((m * Math.pow(10, e)).toPrecision(12))
      if (t >= lo * (1 - 1e-9) && t <= hi * (1 + 1e-9)) ticks.push(t)
    }
  return ticks.length >= 2 ? ticks : [lo, hi]
}
