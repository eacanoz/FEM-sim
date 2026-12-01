// La malla que da GET /api/runs/{id}/mesh (femsim/server/meshview.py): arreglos base64 de float32 / uint32 que aquí pasan a vectores tipados.

export interface FieldJson {
  name: string
  min: number | null
  max: number | null
  data: string
  vector?: boolean
}

export interface MeshJson {
  dim: 2 | 3
  n_points: number
  n_triangles: number
  n_edges: number
  bounds: [number[], number[]] | null
  cell_types: string[]
  geometry_id: string
  fields: FieldJson[]
  points: string | null
  triangles: string | null
  edges: string | null
}

/** La malla que da POST /api/preview-mesh: como MeshJson, sin campos, y con los bordes con nombre como grupos de segmentos. */
export interface PreviewMesh extends MeshJson {
  n_elements: number
  element_type: string
  size_min: number
  size_max: number
  boundaries: { name: string; count: number; edges: string }[]
}

export interface Field {
  name: string
  min: number | null
  max: number | null
  data: Float32Array
  vector: boolean
}

export interface Geometry {
  id: string
  dim: 2 | 3
  points: Float32Array // (n, 3)
  triangles: Uint32Array // (nt, 3)
  edges: Uint32Array // (ne, 2)
  bounds: [number[], number[]]
}

function bytes(b64: string): ArrayBuffer {
  const binary = atob(b64)
  const array = new Uint8Array(binary.length)
  for (let i = 0; i < binary.length; i++) array[i] = binary.charCodeAt(i)
  return array.buffer
}

export const decodeFloat32 = (b64: string) => new Float32Array(bytes(b64))
export const decodeUint32 = (b64: string) => new Uint32Array(bytes(b64))

export function decodeFields(mesh: MeshJson): Field[] {
  return mesh.fields.map((f) => ({ name: f.name, min: f.min, max: f.max, data: decodeFloat32(f.data), vector: f.vector === true }))
}

export function decodeGeometry(mesh: MeshJson): Geometry | null {
  if (mesh.points === null || mesh.triangles === null || mesh.edges === null || mesh.bounds === null) return null
  return {
    id: mesh.geometry_id,
    dim: mesh.dim,
    points: decodeFloat32(mesh.points),
    triangles: decodeUint32(mesh.triangles),
    edges: decodeUint32(mesh.edges),
    bounds: mesh.bounds,
  }
}

/** El campo que se muestra al abrir: el que ya se miraba si existe, si no el primero de una lista de preferidos, si no el primero. */
export function pickField(names: string[], previous: string | null): string | null {
  if (previous && names.includes(previous)) return previous
  for (const preferred of ['T', 'p', 'pressure', 'fill_time', 'u', 'phi']) if (names.includes(preferred)) return preferred
  return names[0] ?? null
}
