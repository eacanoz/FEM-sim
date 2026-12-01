// El caso en edición: texto de los campos <-> el diccionario que entiende el servidor (lo mismo que un archivo TOML) y su exportación a TOML.
// Todo es lógica pura, sin React, para probarla aparte (caseModel.test.ts).

import type { CaseData, CaseType, Field } from './types'

export interface SweepAxis {
  key: string // 'seccion.clave' (o la clave sola si no es ambigua, como en un TOML escrito a mano)
  values: string // '0.25, 0.5, 1' (lista de números)
}

export interface FormState {
  type: string
  name: string
  values: Record<string, Record<string, string | boolean>> // seccion -> clave -> texto del campo
  sweep: SweepAxis[]
}

export type FieldErrors = Record<string, string> // 'seccion.clave' (o 'sweep.<i>') -> mensaje

export const isHidden = (f: Field) => f.widget === 'hidden'

export function formatNumber(n: number): string {
  return String(n)
}

function formatDefault(f: Field): string | boolean {
  if (f.type === 'boolean') return f.default === true
  if (f.default === null || f.default === undefined) return ''
  if (Array.isArray(f.default)) return f.default.join(', ')
  return String(f.default)
}

export function emptyState(ct: CaseType): FormState {
  const values: FormState['values'] = {}
  for (const s of ct.sections) {
    values[s.name] = {}
    for (const f of s.fields) values[s.name][f.key] = formatDefault(f)
  }
  return { type: ct.name, name: '', values, sweep: [] }
}

/** Número a partir del texto de un campo; undefined si está vacío; lanza Error con el mensaje para el usuario si no es válido. */
export function parseNumber(text: string, integer = false): number | undefined {
  const t = text.trim().replace(',', '.')
  if (t === '') return undefined
  const n = Number(t)
  if (!Number.isFinite(n)) throw new Error(`"${text.trim()}" no es un número`)
  if (integer && !Number.isInteger(n)) throw new Error(`"${text.trim()}" no es un entero`)
  return n
}

export function parseList(text: string, itemType: 'number' | 'string' = 'number'): (number | string)[] {
  const items = text.split(/[\s,;]+/).filter(Boolean)
  return itemType === 'number' ? items.map((i) => parseNumber(i) as number) : items
}

function sameValue(a: unknown, b: unknown): boolean {
  return JSON.stringify(a) === JSON.stringify(b)
}

/** El diccionario del caso a partir del formulario: solo lo que no es el valor por defecto (más lo obligatorio), como en un TOML a mano. */
export function buildCase(ct: CaseType, state: FormState): { data: CaseData; errors: FieldErrors } {
  const errors: FieldErrors = {}
  const data: CaseData = { type: ct.name }
  if (state.name.trim()) data.name = state.name.trim()

  for (const s of ct.sections) {
    const section: Record<string, unknown> = {}
    for (const f of s.fields) {
      if (isHidden(f)) continue
      const raw = state.values[s.name]?.[f.key]
      const where = `${s.name}.${f.key}`
      try {
        let value: unknown
        if (f.type === 'boolean') value = raw === true
        else {
          const text = typeof raw === 'string' ? raw : ''
          if (text.trim() === '') value = undefined
          else if (f.type === 'number') value = parseNumber(text)
          else if (f.type === 'integer') value = parseNumber(text, true)
          else if (f.type === 'list') value = parseList(text, f.item_type)
          else if (f.type === 'any') value = Number.isFinite(Number(text.replace(',', '.'))) ? Number(text.replace(',', '.')) : text.trim()
          else value = text.trim()
        }
        if (value === undefined) continue // vacío: el servidor usa el valor por defecto (o dice que falta si es obligatorio)
        if (!f.required && sameValue(value, f.default)) continue
        section[f.key] = value
      } catch (e) {
        errors[where] = (e as Error).message
      }
    }
    if (Object.keys(section).length) data[s.name] = section
  }

  const sweep: Record<string, unknown[]> = {}
  state.sweep.forEach((axis, i) => {
    if (!axis.key.trim() && !axis.values.trim()) return
    try {
      if (!axis.key.trim()) throw new Error('falta la variable del barrido')
      const list = parseList(axis.values)
      if (!list.length) throw new Error('escriba al menos un valor')
      sweep[axis.key.trim()] = list
    } catch (e) {
      errors[`sweep.${i}`] = (e as Error).message
    }
  })
  if (Object.keys(sweep).length) data.sweep = sweep

  return { data, errors }
}

/** El formulario de un caso (un ejemplo, un TOML importado, una ejecución anterior). Lo que el tipo no conoce se ignora. */
export function stateFromCase(ct: CaseType, data: CaseData): FormState {
  const state = emptyState(ct)
  if (typeof data.name === 'string') state.name = data.name
  for (const s of ct.sections) {
    const given = data[s.name]
    if (!given || typeof given !== 'object') continue
    for (const f of s.fields) {
      const v = (given as Record<string, unknown>)[f.key]
      if (v === undefined || isHidden(f)) continue
      state.values[s.name][f.key] = f.type === 'boolean' ? v === true : Array.isArray(v) ? v.join(', ') : v === null ? '' : String(v)
    }
  }
  const sweep = data.sweep
  if (sweep && typeof sweep === 'object')
    state.sweep = Object.entries(sweep).map(([key, values]) => ({ key, values: Array.isArray(values) ? values.join(', ') : String(values) }))
  return state
}

/** Variables que se pueden barrer: los campos numéricos del tipo, como 'seccion.clave'. */
export function sweepable(ct: CaseType): string[] {
  const keys: string[] = []
  for (const s of ct.sections)
    for (const f of s.fields) if ((f.type === 'number' || f.type === 'integer') && !isHidden(f)) keys.push(`${s.name}.${f.key}`)
  return keys
}

// ----- TOML -----

function tomlValue(v: unknown): string {
  if (typeof v === 'string') return JSON.stringify(v)
  if (typeof v === 'boolean') return v ? 'true' : 'false'
  if (typeof v === 'number') return String(v)
  if (Array.isArray(v)) return `[${v.map(tomlValue).join(', ')}]`
  throw new Error(`valor no representable en TOML: ${JSON.stringify(v)}`)
}

const tomlKey = (k: string) => (/^[A-Za-z0-9_-]+$/.test(k) ? k : JSON.stringify(k))

/** El caso como archivo TOML, ejecutable también por la línea de órdenes: python -m femsim caso.toml */
const isTables = (v: unknown): v is Record<string, unknown>[] =>
  Array.isArray(v) && v.length > 0 && v.every((item) => item !== null && typeof item === 'object' && !Array.isArray(item))

export function toToml(data: CaseData): string {
  const lines: string[] = []
  for (const [k, v] of Object.entries(data)) if (!isTables(v) && (typeof v !== 'object' || Array.isArray(v))) lines.push(`${tomlKey(k)} = ${tomlValue(v)}`)
  for (const [k, v] of Object.entries(data)) {
    if (v === null || typeof v !== 'object' || Array.isArray(v)) continue
    lines.push('', `[${tomlKey(k)}]`)
    for (const [kk, vv] of Object.entries(v as Record<string, unknown>)) lines.push(`${tomlKey(kk)} = ${tomlValue(vv)}`)
  }
  for (const [k, v] of Object.entries(data)) {
    if (!isTables(v)) continue
    for (const item of v) {
      lines.push('', `[[${tomlKey(k)}]]`)
      for (const [kk, vv] of Object.entries(item)) lines.push(`${tomlKey(kk)} = ${tomlValue(vv)}`)
    }
  }
  return lines.join('\n') + '\n'
}
