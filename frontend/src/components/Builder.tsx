import { useEffect, useMemo, useRef, useState } from 'react'
import { api } from '../api'
import { toToml } from '../caseModel'
import {
  buildGeometry, buildModelCase, canBeAxisymmetric, newBc, physicsOf, shapeOf, shapeParams, staticBoundaries, stateFromModelCase, visibleSettings,
  withMaterialFile, withPhysics, withShapeDefaults,
} from '../builder/model'
import type { BcRow, BuilderErrors, BuilderInfo, BuilderState, MaterialInfo } from '../builder/model'
import type { PreviewMesh } from '../meshData'
import type { CaseData, Example, Validation } from '../types'
import { download } from '../util'
import { MeshPreview, boundaryColor } from './MeshPreview'

// Etiquetas con unidades de lo que el servidor llama por su clave.
const LABELS: Record<string, string> = {
  width: 'ancho [m]', height: 'alto [m]', hole_radius: 'radio del orificio [m]', hole_x: 'x del orificio [m] (centro si vacío)',
  hole_y: 'y del orificio [m] (centro si vacío)', inner_radius: 'radio interior [m]', outer_radius: 'radio exterior [m]', radius: 'radio [m]',
  mesh_size: 'tamaño de malla [m]', k: 'conductividad k [W/m·K]', rho: 'densidad ρ [kg/m³]', Cp: 'calor específico Cp [J/kg·K]',
  mu: 'viscosidad μ [Pa·s]', source: 'fuente Q [W/m³]', initial: 'temperatura inicial [°C]', inertia: 'con inercia (Navier–Stokes)',
  total_time: 'tiempo total [s]', time_step: 'paso de tiempo [s]', theta: 'θ (1 = Euler implícito, 0.5 = Crank–Nicolson)',
  h: 'h [W/m²·K]', T_ext: 'T exterior [°C]', emissivity: 'emisividad ε', ux: 'ux [m/s]', uy: 'uy [m/s]', p: 'presión p [Pa]',
  temperature: 'temperatura de la ley de viscosidad [°C]', viscous_heating: 'con calentamiento viscoso',
}

const bcLabel = (type: string, key: string, axisymmetric: boolean) =>
  key === 'value' ? (type === 'temperature' ? 'T [°C]' : type === 'flux' ? 'q saliente [W/m²]' : 'valor')
    : key === 'q' ? (axisymmetric ? 'caudal Q [m³/s]' : 'caudal q [m²/s por unidad de profundidad]')
    : (LABELS[key] ?? key)

/** Una línea con la ley de viscosidad de un material de biblioteca: su modelo y sus parámetros. */
function lawSummary(material: MaterialInfo | null): string {
  const law = material?.viscosity
  if (!law) return 'Sin ley de viscosidad: hay que dar μ.'
  const { model, ...params } = law
  const format = (v: unknown) =>
    typeof v !== 'number' ? String(v) : Math.abs(v) >= 1e5 || (v !== 0 && Math.abs(v) < 1e-3) ? v.toExponential(3).replace('e+', 'e') : String(Number(v.toPrecision(4)))
  const shown = Object.entries(params).slice(0, 5).map(([k, v]) => `${k} = ${format(v)}`)
  return `Viscosidad: ${model} (${shown.join(', ')}${Object.keys(params).length > 5 ? ', …' : ''})`
}

function Field({ id, label, value, placeholder, error, onChange, disabled }: {
  id: string
  label: string
  value: string
  placeholder?: string
  error?: string
  onChange: (value: string) => void
  disabled?: boolean
}) {
  return (
    <div className="field">
      <label htmlFor={id} style={{ fontFamily: 'inherit' }}>{label}</label>
      <input id={id} type="text" inputMode="decimal" className={error ? 'invalid' : undefined} value={value} placeholder={placeholder} disabled={disabled}
        autoComplete="off" spellCheck={false} onChange={(e) => onChange(e.target.value)} />
      {error && <span className="msg">{error}</span>}
    </div>
  )
}

interface Props {
  info: BuilderInfo
  materials: string[]
  examples: Example[]
  state: BuilderState
  onChange: (state: BuilderState) => void
  onStarted: (runId: string) => void
}

/** El constructor de modelos: geometría (con la malla a la vista y sus bordes con nombre), material y física, condiciones de cada borde y estudio. */
export default function Builder({ info, materials, examples, state, onChange, onStarted }: Props) {
  const [preview, setPreview] = useState<PreviewMesh | null>(null)
  const [previewError, setPreviewError] = useState<string | null>(null)
  const [previewing, setPreviewing] = useState(false)
  const [hover, setHover] = useState<string | null>(null)
  const [rowHover, setRowHover] = useState<string | null>(null)
  const [uploads, setUploads] = useState<{ name: string; size: number }[]>([])
  const [materialInfo, setMaterialInfo] = useState<MaterialInfo | null>(null)
  const [validation, setValidation] = useState<Validation | null>(null)
  const [serverError, setServerError] = useState<string | null>(null)
  const [message, setMessage] = useState<string | null>(null)
  const [busy, setBusy] = useState(false)
  const mshInput = useRef<HTMLInputElement>(null)
  const tomlInput = useRef<HTMLInputElement>(null)

  const physics = physicsOf(info, state.physics)
  const shape = shapeOf(info, state.shape)
  const { geometry, errors: geometryErrors } = useMemo(() => buildGeometry(info, state), [info, state])
  const { data, errors } = useMemo<{ data: CaseData; errors: BuilderErrors }>(() => buildModelCase(info, state), [info, state])
  const geometryKey = JSON.stringify(geometry)
  const dataKey = JSON.stringify(data)
  const geometryOk = Object.keys(geometryErrors).length === 0
  const allOk = Object.keys(errors).length === 0

  // los bordes: los de la malla ya hecha, o los de la forma sin mallarla
  const boundaries = useMemo(() => preview?.boundaries.map((b) => b.name) ?? staticBoundaries(info, state) ?? [], [preview, info, state])
  const assigned = useMemo(() => new Set(state.bcs.map((b) => b.boundary)), [state.bcs])

  useEffect(() => {
    api.uploads().then(setUploads).catch(() => undefined)
  }, [])

  // lo que dice el servidor del material de biblioteca elegido (propiedades y ley de viscosidad)
  useEffect(() => {
    setMaterialInfo(null)
    if (!state.materialFile) return
    let current = true
    api.materialInfo(state.materialFile).then((m) => current && setMaterialInfo(m)).catch(() => undefined)
    return () => {
      current = false
    }
  }, [state.materialFile])

  // la malla de la geometría, tras una pausa al escribir
  useEffect(() => {
    if (!geometryOk) {
      setPreview(null)
      setPreviewError(null)
      setPreviewing(false)
      return
    }
    let current = true
    setPreviewing(true)
    const timer = window.setTimeout(async () => {
      try {
        const mesh = await api.previewMesh(JSON.parse(geometryKey) as Record<string, unknown>)
        if (current) {
          setPreview(mesh)
          setPreviewError(null)
        }
      } catch (e) {
        if (current) {
          setPreview(null)
          setPreviewError((e as Error).message)
        }
      } finally {
        if (current) setPreviewing(false)
      }
    }, 500)
    return () => {
      current = false
      window.clearTimeout(timer)
    }
  }, [geometryKey, geometryOk])

  // la validación del servidor del caso entero
  useEffect(() => {
    setValidation(null)
    setServerError(null)
    if (!allOk) return
    let current = true
    const timer = window.setTimeout(async () => {
      try {
        const v = await api.validate(JSON.parse(dataKey) as CaseData)
        if (current) setValidation(v)
      } catch (e) {
        if (current) setServerError((e as Error).message)
      }
    }, 350)
    return () => {
      current = false
      window.clearTimeout(timer)
    }
  }, [dataKey, allOk])

  const patch = (changes: Partial<BuilderState>) => onChange({ ...state, ...changes })
  const setIn = <K extends 'geometry' | 'material' | 'settings'>(group: K, key: string, value: string | boolean) =>
    onChange({ ...state, [group]: { ...state[group], [key]: value } } as BuilderState)

  const changeShape = (name: string) => {
    const known = info.shapes.find((s) => s.name === name)?.boundaries
    const next = withShapeDefaults({ ...state, shape: name }, info)
    // una condición sobre un borde que la forma nueva no tiene se quita (un archivo: no se sabe hasta leerlo)
    onChange({ ...next, bcs: known ? state.bcs.filter((b) => known.includes(b.boundary)) : state.bcs })
  }

  const changePhysics = (name: string) => onChange(withPhysics(state, info, name))

  // En un modelo axisimétrico el borde 'left' es el eje: el flujo necesita ahí la condición de simetría (se añade al activarlo).
  const toggleAxisymmetric = (on: boolean) => {
    const needsAxis = on && state.shape === 'rectangle' && (physics?.bc_types.some((t) => t.name === 'symmetry') ?? false)
    const hasAxis = state.bcs.some((b) => b.boundary === 'left' && b.type === 'symmetry')
    onChange({ ...state, axisymmetric: on, bcs: needsAxis && !hasAxis ? [...state.bcs, newBc(info, state.physics, 'left', 'symmetry')] : state.bcs })
  }

  const addBc = (boundary?: string) => {
    const target = boundary ?? boundaries.find((b) => !assigned.has(b)) ?? boundaries[0] ?? ''
    onChange({ ...state, bcs: [...state.bcs, newBc(info, state.physics, target)] })
  }

  const updateBc = (index: number, changes: Partial<BcRow>) =>
    onChange({ ...state, bcs: state.bcs.map((row, i) => (i === index ? { ...row, ...changes } : row)) })

  const pick = (name: string) => {
    const existing = state.bcs.findIndex((b) => b.boundary === name)
    if (existing >= 0) document.getElementById(`bc-${existing}`)?.scrollIntoView({ behavior: 'smooth', block: 'center' })
    else addBc(name)
  }

  const importToml = async (file: File) => {
    try {
      const parsed = await api.parseToml(await file.text())
      if (parsed.type !== 'model') throw new Error(`El archivo es de tipo ${String(parsed.type)}: el constructor edita casos de tipo "model".`)
      onChange(stateFromModelCase(info, parsed))
      setMessage(null)
    } catch (e) {
      setMessage((e as Error).message)
    }
  }

  const uploadMsh = async (file: File) => {
    try {
      const stored = await api.upload(file.name, file)
      setUploads(await api.uploads())
      onChange({ ...state, shape: 'file', file: stored.name, bcs: state.bcs })
      setMessage(null)
    } catch (e) {
      setMessage((e as Error).message)
    }
  }

  const start = async () => {
    setBusy(true)
    try {
      onStarted((await api.start(data)).id)
    } catch (e) {
      setServerError((e as Error).message)
    } finally {
      setBusy(false)
    }
  }

  const status = !allOk ? (
    <span className="muted">Revise los campos marcados.</span>
  ) : serverError ? (
    <span style={{ color: 'var(--bad)' }}>{serverError}</span>
  ) : validation ? (
    <span className="ok-text">Modelo válido</span>
  ) : (
    <span className="muted">Comprobando…</span>
  )

  const activeStudy = physics?.transient ? state.study.kind : 'steady'

  return (
    <div className="page">
      <div className="card">
        <div className="row" style={{ justifyContent: 'space-between' }}>
          <label className="row">
            <span className="muted">Nombre</span>
            <input type="text" value={state.name} placeholder="modelo" onChange={(e) => patch({ name: e.target.value })} />
          </label>
          <div className="row">
            {examples.length > 0 && (
              <select aria-label="Cargar un ejemplo" value="" onChange={(e) => {
                const example = examples.find((x) => x.id === e.target.value)
                if (example) onChange(stateFromModelCase(info, example.case))
              }}>
                <option value="">Cargar ejemplo…</option>
                {examples.map((x) => (
                  <option key={x.id} value={x.id}>{x.id}</option>
                ))}
              </select>
            )}
            <button className="btn" onClick={() => tomlInput.current?.click()}>
              Importar TOML
            </button>
            <input ref={tomlInput} type="file" accept=".toml,text/plain" hidden onChange={(e) => {
              const file = e.target.files?.[0]
              e.target.value = ''
              if (file) void importToml(file)
            }} />
            <button className="btn" disabled={!allOk} onClick={() => download(`${state.name || 'modelo'}.toml`, toToml(data), 'application/toml')}>
              Exportar TOML
            </button>
          </div>
        </div>
        {message && <div className="error-box" style={{ marginTop: 12 }}>{message}</div>}
      </div>

      <div className="card">
        <h2>1 · Geometría y malla</h2>
        <div className="two-col">
          <div className="page" style={{ gap: 12 }}>
            <div className="field">
              <label htmlFor="shape" style={{ fontFamily: 'inherit' }}>forma</label>
              <select id="shape" value={state.shape} onChange={(e) => changeShape(e.target.value)}>
                {info.shapes.map((s) => (
                  <option key={s.name} value={s.name}>{s.title}</option>
                ))}
                <option value="file">Archivo de malla (.msh)</option>
              </select>
              <span className="muted" style={{ fontSize: 12 }}>
                {state.shape === 'file' ? 'Malla 2D de gmsh con grupos físicos: cada grupo de líneas es un borde con nombre.' : shape?.doc}
              </span>
            </div>

            {state.shape === 'file' ? (
              <div className="field">
                <label htmlFor="msh" style={{ fontFamily: 'inherit' }}>archivo</label>
                <div className="row">
                  <select id="msh" value={state.file} onChange={(e) => patch({ file: e.target.value })}>
                    <option value="">— elija —</option>
                    {uploads.map((u) => (
                      <option key={u.name} value={u.name}>{u.name}</option>
                    ))}
                  </select>
                  <button className="btn small" onClick={() => mshInput.current?.click()}>
                    Subir .msh…
                  </button>
                  <input ref={mshInput} type="file" accept=".msh" hidden onChange={(e) => {
                    const file = e.target.files?.[0]
                    e.target.value = ''
                    if (file) void uploadMsh(file)
                  }} />
                </div>
                {errors['geometry.file'] && <span className="msg">{errors['geometry.file']}</span>}
              </div>
            ) : (
              <div className="fields" style={{ gridTemplateColumns: 'repeat(auto-fill, minmax(150px, 1fr))' }}>
                {shapeParams(info, state).map((key) => (
                  <Field key={key} id={`g-${key}`} label={LABELS[key] ?? key} value={state.geometry[key] ?? ''} error={errors[`geometry.${key}`]}
                    placeholder={shape?.params[key] === null ? 'opcional' : undefined} onChange={(v) => setIn('geometry', key, v)} />
                ))}
              </div>
            )}

            <div className="fields" style={{ gridTemplateColumns: 'repeat(auto-fill, minmax(150px, 1fr))' }}>
              <Field id="g-mesh_size" label={LABELS.mesh_size} value={state.geometry.mesh_size ?? ''} error={errors['geometry.mesh_size']}
                onChange={(v) => setIn('geometry', 'mesh_size', v)} />
              <div className="field">
                <label htmlFor="elements" style={{ fontFamily: 'inherit' }}>elementos</label>
                <select id="elements" value={state.elements} onChange={(e) => patch({ elements: e.target.value })}>
                  {info.elements.map((el) => (
                    <option key={el} value={el}>{el === 'triangles' ? 'triángulos' : 'cuadriláteros'}</option>
                  ))}
                </select>
              </div>
            </div>

            {canBeAxisymmetric(info, state.shape) && (
              <div className="field check">
                <input id="axisymmetric" type="checkbox" checked={state.axisymmetric} onChange={(e) => toggleAxisymmetric(e.target.checked)} />
                <label htmlFor="axisymmetric" style={{ fontFamily: 'inherit' }}>
                  Axisimétrico: x = r, y = z, el borde <code>left</code> es el eje (tubos, toberas, barriles)
                </label>
              </div>
            )}
          </div>

          <MeshPreview preview={preview} loading={previewing} error={previewError} assigned={assigned} highlight={rowHover} onHover={setHover} onPick={pick} />
        </div>
      </div>

      <div className="card">
        <h2>2 · Física y material</h2>
        <div className="row" style={{ marginBottom: 12 }}>
          <select aria-label="Física" value={state.physics} onChange={(e) => changePhysics(e.target.value)}>
            {info.physics.map((p) => (
              <option key={p.name} value={p.name}>{p.title}</option>
            ))}
          </select>
          <span className="muted">{physics?.doc}</span>
        </div>
        {physics?.uses_law && (
          <div className="field" style={{ marginBottom: 12, maxWidth: 520 }}>
            <label htmlFor="material-file" style={{ fontFamily: 'inherit' }}>material</label>
            <select id="material-file" value={state.materialFile} onChange={(e) => onChange(withMaterialFile(state, info, e.target.value))}>
              <option value="">Propiedades constantes (μ fija)</option>
              {materials.map((m) => (
                <option key={m} value={m}>{m}</option>
              ))}
            </select>
            <span className="muted" style={{ fontSize: 12 }}>
              {state.materialFile
                ? `${lawSummary(materialInfo)}. Los campos vacíos usan los valores del material; si da μ, la ley no se usa.`
                : 'Con un material de biblioteca la viscosidad es su ley: adelgazante y dependiente de la temperatura.'}
            </span>
          </div>
        )}
        <div className="fields">
          {Object.keys(physics?.material ?? {}).map((key) => (
            <Field key={key} id={`m-${key}`} label={LABELS[key] ?? key} value={state.material[key] ?? ''} error={errors[`material.${key}`]}
              placeholder={state.materialFile ? (materialInfo?.properties[key] !== undefined ? `del material: ${materialInfo.properties[key]}` : key === 'mu' ? 'de la ley' : 'del material') : undefined}
              onChange={(v) => setIn('material', key, v)} />
          ))}
          {visibleSettings(info, state).map((key) => [key, physics?.settings[key]] as const).map(([key, def]) =>
            typeof def === 'boolean' ? (
              <div className="field check" key={key}>
                <input id={`s-${key}`} type="checkbox" checked={state.settings[key] === true} onChange={(e) => setIn('settings', key, e.target.checked)} />
                <label htmlFor={`s-${key}`} style={{ fontFamily: 'inherit' }}>{LABELS[key] ?? key}</label>
              </div>
            ) : (
              <Field key={key} id={`s-${key}`} label={LABELS[key] ?? key} value={String(state.settings[key] ?? '')} error={errors[`physics.${key}`]}
                onChange={(v) => setIn('settings', key, v)} />
            ),
          )}
        </div>
      </div>

      <div className="card">
        <h2>3 · Condiciones de contorno</h2>
        <p className="muted" style={{ marginTop: -4 }}>
          Un borde sin condición es el natural de la física (calor: aislado; flujo: tracción libre). Haga clic en un borde de la malla o añada una condición.
        </p>
        {state.bcs.map((row, i) => {
          const type = physics?.bc_types.find((t) => t.name === row.type)
          const listed = boundaries.includes(row.boundary) || row.boundary === ''
          return (
            <div key={i} id={`bc-${i}`} className="bc-row" style={{ borderLeftColor: boundaryColor(boundaries, row.boundary) }}
              onMouseEnter={() => setRowHover(row.boundary)} onMouseLeave={() => setRowHover(null)}>
              <div className="field">
                <label htmlFor={`bc-b-${i}`} style={{ fontFamily: 'inherit' }}>borde</label>
                {boundaries.length ? (
                  <select id={`bc-b-${i}`} value={row.boundary} className={errors[`bc.${i}.boundary`] || !listed ? 'invalid' : undefined}
                    onChange={(e) => updateBc(i, { boundary: e.target.value })}>
                    {!listed && <option value={row.boundary}>{row.boundary} (no existe)</option>}
                    {boundaries.map((b) => (
                      <option key={b} value={b}>{b}</option>
                    ))}
                  </select>
                ) : (
                  <input id={`bc-b-${i}`} type="text" value={row.boundary} placeholder="nombre del grupo" spellCheck={false} onChange={(e) => updateBc(i, { boundary: e.target.value })} />
                )}
                {!listed && <span className="msg">Este borde no existe en la geometría.</span>}
              </div>
              <div className="field">
                <label htmlFor={`bc-t-${i}`} style={{ fontFamily: 'inherit' }}>condición</label>
                <select id={`bc-t-${i}`} value={row.type} onChange={(e) => updateBc(i, newBc(info, state.physics, row.boundary, e.target.value))}>
                  {physics?.bc_types.map((t) => (
                    <option key={t.name} value={t.name}>{t.title}</option>
                  ))}
                </select>
              </div>
              <div className="params">
                {Object.entries(type?.params ?? {}).map(([key, def]) => (
                  <Field key={key} id={`bc-${i}-${key}`} label={bcLabel(row.type, key, state.axisymmetric)} value={row.params[key] ?? ''} error={errors[`bc.${i}.${key}`]}
                    placeholder={def === null ? 'obligatorio' : String(def)} onChange={(v) => updateBc(i, { params: { ...row.params, [key]: v } })} />
                ))}
              </div>
              <button className="btn" aria-label="Quitar condición" onClick={() => onChange({ ...state, bcs: state.bcs.filter((_, j) => j !== i) })}>✕</button>
            </div>
          )
        })}
        <button className="btn small" disabled={!boundaries.length && state.shape !== 'file'} onClick={() => addBc()}>+ Añadir condición</button>
        {hover && <span className="muted"> &nbsp;borde: <code>{hover}</code></span>}
      </div>

      <div className="card">
        <h2>4 · Estudio</h2>
        <div className="row" style={{ marginBottom: 12 }}>
          <select aria-label="Tipo de estudio" value={activeStudy} onChange={(e) => patch({ study: { ...state.study, kind: e.target.value } })}>
            <option value="steady">Estacionario</option>
            {physics?.transient && <option value="transient">Transitorio</option>}
          </select>
          {!physics?.transient && <span className="muted">Esta física solo admite estudio estacionario por ahora.</span>}
        </div>
        {activeStudy === 'transient' && (
          <div className="fields">
            {(['total_time', 'time_step', 'theta'] as const).map((key) => (
              <Field key={key} id={`st-${key}`} label={LABELS[key]} value={state.study[key]} error={errors[`study.${key}`]}
                onChange={(v) => patch({ study: { ...state.study, [key]: v } })} />
            ))}
          </div>
        )}
      </div>

      <div className="sticky-bar">
        <div role="status">{status}</div>
        <button className="btn primary" disabled={busy || !allOk || !validation} onClick={start}>
          {busy ? 'Iniciando…' : 'Calcular'}
        </button>
      </div>
    </div>
  )
}
