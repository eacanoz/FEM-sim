// El modelo del constructor: lo que describe el servidor (GET /api/model-builder), el estado que edita la página (texto de los campos) y
// su paso al diccionario de un caso de tipo 'model' y de vuelta. Lógica pura, sin React (model.test.ts).

import { parseNumber } from '../caseModel'
import type { CaseData } from '../types'

export interface ShapeInfo {
  name: string
  title: string
  doc: string
  params: Record<string, number | null> // null: opcional
  boundaries: string[]
  axisymmetric: boolean // puede ser el plano meridiano de un cuerpo de revolución
}

export interface BcTypeInfo {
  name: string
  title: string
  params: Record<string, number | null> // null: obligatorio; número: valor por defecto
}

export interface PhysicsInfo {
  name: string
  title: string
  doc: string
  material: Record<string, number> // propiedades que usa, con su valor por defecto sin material de biblioteca
  settings: Record<string, number | boolean>
  fields: string[]
  transient: boolean
  uses_law: boolean // la viscosidad puede ser la ley de un material de biblioteca
  bc_types: BcTypeInfo[]
}

export interface BuilderInfo {
  shapes: ShapeInfo[]
  physics: PhysicsInfo[]
  study: Record<string, number | string>
  elements: string[]
  geometry_defaults: Record<string, number | string | boolean | null>
}

/** Lo que el servidor dice de un material de la biblioteca (GET /api/materials/{name}). */
export interface MaterialInfo {
  id: string
  name: string
  source: string | null
  properties: Record<string, number>
  viscosity: ({ model: string } & Record<string, unknown>) | null
  pvt: boolean
  kinetics: boolean
}

export interface BcRow {
  boundary: string
  type: string
  params: Record<string, string>
}

export interface BuilderState {
  name: string
  shape: string
  geometry: Record<string, string> // parámetros de la forma y mesh_size, como texto
  axisymmetric: boolean
  elements: string
  file: string
  materialFile: string // material de la biblioteca ('' = propiedades constantes)
  physics: string
  material: Record<string, string> // '' = el del archivo o el de la física
  settings: Record<string, string | boolean>
  study: { kind: string; total_time: string; time_step: string; theta: string }
  bcs: BcRow[]
}

export type BuilderErrors = Record<string, string> // 'geometry.width', 'material.k', 'bc.2.value', ...

const text = (v: unknown) => (v === null || v === undefined ? '' : String(v))

export const shapeOf = (info: BuilderInfo, name: string) => info.shapes.find((s) => s.name === name)
export const physicsOf = (info: BuilderInfo, name: string) => info.physics.find((p) => p.name === name)

/** ¿Admite la forma elegida ser axisimétrica? (un archivo sí: lo comprueba el servidor al leerlo). */
export const canBeAxisymmetric = (info: BuilderInfo, shape: string) => shape === 'file' || shapeOf(info, shape)?.axisymmetric === true

export function initialBuilderState(info: BuilderInfo): BuilderState {
  const shape = info.shapes[0]
  const physics = info.physics[0]
  const state: BuilderState = {
    name: '',
    shape: shape.name,
    geometry: {},
    axisymmetric: false,
    elements: 'triangles',
    file: '',
    materialFile: '',
    physics: physics.name,
    material: {},
    settings: {},
    study: { kind: 'steady', total_time: text(info.study.total_time), time_step: text(info.study.time_step), theta: text(info.study.theta) },
    bcs: [],
  }
  return withShapeDefaults(withPhysics(state, info, physics.name), info)
}

/** El estado con los valores por defecto de la forma elegida (mantiene el tamaño de malla y lo que el usuario ya escribió de esa forma). */
export function withShapeDefaults(state: BuilderState, info: BuilderInfo): BuilderState {
  const shape = shapeOf(info, state.shape)
  const geometry = { ...state.geometry }
  geometry.mesh_size ??= text(info.geometry_defaults.mesh_size)
  for (const [key, value] of Object.entries(shape?.params ?? {})) geometry[key] ??= text(value)
  return { ...state, geometry, axisymmetric: state.axisymmetric && canBeAxisymmetric(info, state.shape) }
}

/** Los ajustes de una física son suyos (cada una tiene sus valores por defecto): al cambiar de física se parte de los de la nueva. */
function settingsOf(physics: PhysicsInfo | undefined): Record<string, string | boolean> {
  return Object.fromEntries(Object.entries(physics?.settings ?? {}).map(([k, v]) => [k, typeof v === 'boolean' ? v : text(v)]))
}

/** Las propiedades del material: vacías con un material de biblioteca (valen las suyas), con su valor por defecto sin él. */
function materialOf(physics: PhysicsInfo | undefined, materialFile: string, previous: Record<string, string> = {}): Record<string, string> {
  return Object.fromEntries(Object.entries(physics?.material ?? {}).map(([k, v]) => [k, materialFile ? '' : (previous[k] || text(v))]))
}

/** Cambia de física: sus ajustes y propiedades, y las condiciones pasan a ser del mismo borde con el primer tipo de la física nueva. */
export function withPhysics(state: BuilderState, info: BuilderInfo, name: string): BuilderState {
  const physics = physicsOf(info, name)
  return {
    ...state,
    physics: name,
    settings: settingsOf(physics),
    material: materialOf(physics, state.materialFile, state.material),
    study: physics?.transient ? state.study : { ...state.study, kind: 'steady' },
    bcs: state.bcs.map((row) => newBc(info, name, row.boundary)),
  }
}

/** Elige el material de la biblioteca ('' = propiedades constantes, que vuelven a sus valores por defecto). */
export function withMaterialFile(state: BuilderState, info: BuilderInfo, file: string): BuilderState {
  return { ...state, materialFile: file, material: materialOf(physicsOf(info, state.physics), file, {}) }
}

/** Una fila de condición nueva de ese tipo, con los valores por defecto del tipo. */
export function newBc(info: BuilderInfo, physicsName: string, boundary: string, type?: string): BcRow {
  const types = physicsOf(info, physicsName)?.bc_types ?? []
  const chosen = types.find((t) => t.name === type) ?? types[0]
  return { boundary, type: chosen?.name ?? '', params: Object.fromEntries(Object.entries(chosen?.params ?? {}).map(([k, v]) => [k, text(v)])) }
}

/** Los bordes de una forma sin mallarla (la lista fija de la forma); null si no se conocen (un archivo: están en él). */
export function staticBoundaries(info: BuilderInfo, state: BuilderState): string[] | null {
  return shapeOf(info, state.shape)?.boundaries ?? null
}

/** Los parámetros de la forma que el usuario puede ver/editar. */
export function shapeParams(info: BuilderInfo, state: BuilderState): string[] {
  return Object.keys(shapeOf(info, state.shape)?.params ?? {})
}

/** Los ajustes de la física que se muestran: la temperatura de la ley solo importa con un material de biblioteca. */
export function visibleSettings(info: BuilderInfo, state: BuilderState): string[] {
  return Object.keys(physicsOf(info, state.physics)?.settings ?? {}).filter((key) => key !== 'temperature' || state.materialFile !== '')
}

function num(errors: BuilderErrors, where: string, raw: string | undefined, required: boolean): number | undefined {
  try {
    const value = parseNumber(raw ?? '')
    if (value === undefined && required) errors[where] = 'falta el valor'
    return value
  } catch (e) {
    errors[where] = (e as Error).message
    return undefined
  }
}

/** La geometría de un caso (sección [geometry]) a partir del estado; es lo que recibe la previsualización de la malla. */
export function buildGeometry(info: BuilderInfo, state: BuilderState): { geometry: Record<string, unknown>; errors: BuilderErrors } {
  const errors: BuilderErrors = {}
  const geometry: Record<string, unknown> = { shape: state.shape }
  const size = num(errors, 'geometry.mesh_size', state.geometry.mesh_size, true)
  if (size !== undefined) geometry.mesh_size = size
  if (state.elements !== 'triangles') geometry.elements = state.elements
  if (state.axisymmetric && canBeAxisymmetric(info, state.shape)) geometry.axisymmetric = true

  if (state.shape === 'file') {
    if (!state.file) errors['geometry.file'] = 'elija o suba un archivo .msh'
    geometry.file = state.file
  } else {
    for (const [key, def] of Object.entries(shapeOf(info, state.shape)?.params ?? {})) {
      const value = num(errors, `geometry.${key}`, state.geometry[key], def !== null)
      if (value !== undefined) geometry[key] = value
    }
  }
  return { geometry, errors }
}

/** El caso 'model' completo a partir del estado. Solo se escribe lo necesario; el servidor completa con sus valores por defecto. */
export function buildModelCase(info: BuilderInfo, state: BuilderState): { data: CaseData; errors: BuilderErrors } {
  const { geometry, errors } = buildGeometry(info, state)
  const physics = physicsOf(info, state.physics)
  const data: CaseData = { type: 'model' }
  data.name = state.name.trim() || 'modelo' // el nombre de la ejecución y de sus archivos
  data.geometry = geometry

  if (physics) {
    const material: Record<string, unknown> = {}
    if (state.materialFile) material.file = state.materialFile
    for (const key of Object.keys(physics.material)) {
      const value = num(errors, `material.${key}`, state.material[key], !state.materialFile) // con material de biblioteca, vacío = el suyo
      if (value !== undefined) material[key] = value
    }
    data.material = material

    const settings: Record<string, unknown> = { kind: physics.name }
    for (const key of visibleSettings(info, state)) {
      const def = physics.settings[key]
      const raw = state.settings[key]
      if (typeof def === 'boolean') settings[key] = raw === true
      else {
        const value = num(errors, `physics.${key}`, typeof raw === 'string' ? raw : '', true)
        if (value !== undefined) settings[key] = value
      }
    }
    data.physics = settings

    if (state.study.kind === 'transient' && physics.transient) {
      const study: Record<string, unknown> = { kind: 'transient' }
      for (const key of ['total_time', 'time_step', 'theta'] as const) {
        const value = num(errors, `study.${key}`, state.study[key], true)
        if (value !== undefined) study[key] = value
      }
      data.study = study
    }

    data.bc = state.bcs.map((row, i) => {
      const item: Record<string, unknown> = { boundary: row.boundary, type: row.type }
      if (!row.boundary) errors[`bc.${i}.boundary`] = 'elija el borde'
      const type = physics.bc_types.find((t) => t.name === row.type)
      for (const [key, def] of Object.entries(type?.params ?? {})) {
        const value = num(errors, `bc.${i}.${key}`, row.params[key], def === null)
        item[key] = value ?? def
        if (item[key] === null) delete item[key]
      }
      return item
    })
    if (!state.bcs.length) delete data.bc
  }

  return { data, errors }
}

/** El estado a partir de un caso 'model' (un archivo TOML, una ejecución anterior, un ejemplo). Lo que el servidor no conoce se ignora. */
export function stateFromModelCase(info: BuilderInfo, data: CaseData): BuilderState {
  let state = initialBuilderState(info)
  const section = (name: string) => (data[name] && typeof data[name] === 'object' && !Array.isArray(data[name]) ? (data[name] as Record<string, unknown>) : {})
  const geometry = section('geometry')
  const physics = section('physics')
  const material = section('material')

  if (typeof data.name === 'string') state.name = data.name
  if (typeof geometry.shape === 'string' && (geometry.shape === 'file' || shapeOf(info, geometry.shape))) state.shape = geometry.shape
  if (typeof geometry.elements === 'string') state.elements = geometry.elements
  if (typeof geometry.file === 'string') state.file = geometry.file
  state.axisymmetric = geometry.axisymmetric === true
  if (typeof material.file === 'string') state.materialFile = material.file

  const kind = typeof physics.kind === 'string' && physicsOf(info, physics.kind) ? physics.kind : state.physics
  state = withPhysics({ ...state, bcs: [] }, info, kind)
  state = withShapeDefaults({ ...state, geometry: {} }, info)

  for (const key of Object.keys(state.geometry)) if (geometry[key] !== undefined && geometry[key] !== null) state.geometry[key] = text(geometry[key])
  for (const key of Object.keys(state.material)) if (material[key] !== undefined && material[key] !== null) state.material[key] = text(material[key])
  for (const [key, value] of Object.entries(physics))
    if (key in state.settings && value !== null) state.settings[key] = typeof state.settings[key] === 'boolean' ? value === true : text(value)

  const study = section('study')
  if (study.kind === 'transient') state.study.kind = 'transient'
  for (const key of ['total_time', 'time_step', 'theta'] as const) if (study[key] !== undefined) state.study[key] = text(study[key])

  const bcs = Array.isArray(data.bc) ? data.bc : []
  state.bcs = bcs
    .filter((b): b is Record<string, unknown> => !!b && typeof b === 'object')
    .map((b) => {
      const row = newBc(info, state.physics, text(b.boundary), text(b.type))
      for (const key of Object.keys(row.params)) row.params[key] = b[key] === undefined || b[key] === null ? '' : text(b[key])
      return { ...row, type: text(b.type) || row.type }
    })

  return state
}
