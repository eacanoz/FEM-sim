// Formas de lo que devuelve el servidor (femsim/server/app.py y schema.py).

export type FieldType = 'number' | 'integer' | 'boolean' | 'string' | 'list' | 'any'

export interface Field {
  key: string
  required: boolean
  default: unknown
  type: FieldType
  widget?: 'material' | 'hidden'
  item_type?: 'number' | 'string'
}

export interface Section {
  name: string
  fields: Field[]
}

export interface CaseType {
  name: string
  title: string
  doc: string
  sections: Section[]
  lists?: Section[] // listas de tablas ([[bc]]): las edita el constructor, no el formulario genérico
  builder?: string | null // el tipo se edita en el constructor de modelos
}

export type Status = 'queued' | 'running' | 'done' | 'failed' | 'cancelled' | 'interrupted'
export const FINAL: Status[] = ['done', 'failed', 'cancelled', 'interrupted']

export interface RunSummary {
  id: string
  name: string | null
  type: string | null
  status: Status
  created: number
  started: number | null
  finished: number | null
  error: string | null
  runs: number
}

export type CaseData = Record<string, unknown>

export interface RunRecord {
  name: string
  run: string
  type: string
  sweep: Record<string, unknown>
  params: Record<string, Record<string, unknown>>
  results: Record<string, unknown>
}

export interface RunDetail extends RunSummary {
  case: CaseData
  overrides: string[]
  records: RunRecord[] | null
}

export interface RunFile {
  path: string
  size: number
}

export interface FieldSeries {
  id: string
  title: string
  steps: { file: string; time: number | null }[]
}

export interface ServerEvent {
  type: 'log' | 'status' | 'result' | 'error'
  time: number
  text?: string
  level?: string
  status?: Status
  message?: string
  count?: number
}

export interface Example {
  id: string
  case: CaseData
}

export interface Validation {
  valid: boolean
  type: string
  name: string
  runs: { sweep: Record<string, unknown>; params: Record<string, Record<string, unknown>> }[]
}
