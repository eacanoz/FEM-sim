// Cliente del servidor local de FEM-sim (femsim/server/app.py).

import type { BuilderInfo, MaterialInfo } from './builder/model'
import type { MeshJson, PreviewMesh } from './meshData'
import type { CaseData, CaseType, Example, FieldSeries, RunDetail, RunFile, RunSummary, ServerEvent, Status, Validation } from './types'
import { FINAL } from './types'

export class ApiError extends Error {
  status: number
  constructor(message: string, status: number) {
    super(message)
    this.status = status
  }
}

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  let response: Response
  try {
    response = await fetch(`/api${path}`, init)
  } catch {
    throw new ApiError('No se puede contactar con el servidor de FEM-sim. ¿Está en marcha (python -m femsim.server)?', 0)
  }
  if (!response.ok) {
    let detail = response.statusText
    try {
      const body = await response.json()
      detail = typeof body.detail === 'string' ? body.detail : JSON.stringify(body.detail)
    } catch {
      /* sin cuerpo JSON */
    }
    throw new ApiError(detail, response.status)
  }
  return response.status === 204 ? (undefined as T) : ((await response.json()) as T)
}

const json = (body: unknown): RequestInit => ({
  method: 'POST',
  headers: { 'Content-Type': 'application/json' },
  body: JSON.stringify(body),
})

export const api = {
  health: () => request<{ ok: boolean; version: string; workspace: string }>('/health'),
  caseTypes: () => request<CaseType[]>('/case-types'),
  materials: () => request<string[]>('/materials'),
  examples: () => request<Example[]>('/examples'),
  parseToml: (toml: string) => request<CaseData>('/parse-toml', json({ toml })),
  validate: (data: CaseData) => request<Validation>('/validate', json({ case: data })),
  start: (data: CaseData) => request<RunDetail>('/runs', json({ case: data })),
  runs: () => request<RunSummary[]>('/runs'),
  run: (id: string) => request<RunDetail>(`/runs/${id}`),
  cancel: (id: string) => request<RunDetail>(`/runs/${id}/cancel`, { method: 'POST' }),
  remove: (id: string) => request<void>(`/runs/${id}`, { method: 'DELETE' }),
  files: (id: string) => request<RunFile[]>(`/runs/${id}/files`),
  materialInfo: (name: string) => request<MaterialInfo>(`/materials/${encodeURIComponent(name)}`),
  builderInfo: () => request<BuilderInfo>('/model-builder'),
  previewMesh: (geometry: Record<string, unknown>) => request<PreviewMesh>('/preview-mesh', json({ geometry })),
  uploads: () => request<{ name: string; size: number }[]>('/uploads'),
  upload: (name: string, content: Blob) =>
    request<{ name: string; size: number }>(`/uploads/${encodeURIComponent(name)}`, { method: 'PUT', body: content }),
  fieldSeries: (id: string) => request<FieldSeries[]>(`/runs/${id}/fields`),
  mesh: (id: string, file: string, geometry: boolean) =>
    request<MeshJson>(`/runs/${id}/mesh?file=${encodeURIComponent(file)}&geometry=${geometry}`),
  fileUrl: (id: string, path: string) => `/api/runs/${id}/files/${path.split('/').map(encodeURIComponent).join('/')}`,
}

/** Sigue los eventos de una ejecución (SSE). Devuelve la función que cierra la conexión; se cierra sola al llegar un estado final. */
export function followRun(id: string, onEvent: (e: ServerEvent) => void): () => void {
  const source = new EventSource(`/api/runs/${id}/events`)
  const handle = (message: Event) => {
    // 'error' es también el evento de conexión de EventSource: los del servidor traen datos
    if (!(message instanceof MessageEvent) || typeof message.data !== 'string') return
    const event = JSON.parse(message.data) as ServerEvent
    onEvent(event)
    if (event.type === 'status' && FINAL.includes(event.status as Status)) source.close()
  }
  for (const name of ['log', 'status', 'result', 'error']) source.addEventListener(name, handle)
  return () => source.close()
}
