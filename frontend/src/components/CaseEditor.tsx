import { useEffect, useMemo, useRef, useState } from 'react'
import { api } from '../api'
import { buildCase, emptyState, stateFromCase, sweepable, toToml } from '../caseModel'
import type { FieldErrors, FormState } from '../caseModel'
import type { CaseData, CaseType, Example, Field, Validation } from '../types'
import { download } from '../util'

interface Props {
  caseTypes: CaseType[]
  materials: string[]
  examples: Example[]
  state: FormState
  onChange: (state: FormState) => void
  onStarted: (runId: string) => void
}

function placeholder(f: Field): string {
  if (f.required) return 'obligatorio'
  if (f.default === null || f.default === undefined) return 'opcional'
  return Array.isArray(f.default) ? f.default.join(', ') : String(f.default)
}

function FieldInput({ section, field, state, error, onSet, materials }: {
  section: string
  field: Field
  state: FormState
  error?: string
  onSet: (value: string | boolean) => void
  materials: string[]
}) {
  const id = `f-${section}-${field.key}`
  const value = state.values[section]?.[field.key]
  const label = (
    <label htmlFor={id}>
      {field.key}
      {field.required && <span className="req"> *</span>}
    </label>
  )

  if (field.type === 'boolean')
    return (
      <div className="field check">
        <input id={id} type="checkbox" checked={value === true} onChange={(e) => onSet(e.target.checked)} />
        {label}
      </div>
    )

  return (
    <div className="field">
      {label}
      <input
        id={id}
        type="text"
        className={error ? 'invalid' : undefined}
        value={typeof value === 'string' ? value : ''}
        placeholder={placeholder(field)}
        inputMode={field.type === 'number' || field.type === 'integer' ? 'decimal' : undefined}
        list={field.widget === 'material' ? 'materials-list' : undefined}
        autoComplete="off"
        spellCheck={false}
        onChange={(e) => onSet(e.target.value)}
      />
      {field.type === 'list' && <span className="muted" style={{ fontSize: 12 }}>valores separados por comas</span>}
      {field.widget === 'material' && materials.length > 0 && <datalist id="materials-list">{materials.map((m) => <option key={m} value={m} />)}</datalist>}
      {error && <span className="msg">{error}</span>}
    </div>
  )
}

export function CaseEditor({ caseTypes, materials, examples, state, onChange, onStarted }: Props) {
  const ct = caseTypes.find((t) => t.name === state.type) ?? caseTypes[0]
  const { data, errors } = useMemo<{ data: CaseData; errors: FieldErrors }>(() => buildCase(ct, state), [ct, state])
  const hasLocalErrors = Object.keys(errors).length > 0
  const key = JSON.stringify(data)

  const [validation, setValidation] = useState<Validation | null>(null)
  const [serverError, setServerError] = useState<string | null>(null)
  const [busy, setBusy] = useState(false)
  const [message, setMessage] = useState<string | null>(null)
  const fileInput = useRef<HTMLInputElement>(null)

  // La validación del servidor (la misma que --dry-run) tras una pausa al escribir.
  useEffect(() => {
    setValidation(null)
    setServerError(null)
    if (hasLocalErrors) return
    let current = true
    const timer = window.setTimeout(async () => {
      try {
        const v = await api.validate(JSON.parse(key) as CaseData)
        if (current) setValidation(v)
      } catch (e) {
        if (current) setServerError((e as Error).message)
      }
    }, 350)
    return () => {
      current = false
      window.clearTimeout(timer)
    }
  }, [key, hasLocalErrors])

  const setValue = (section: string, field: string, value: string | boolean) =>
    onChange({ ...state, values: { ...state.values, [section]: { ...state.values[section], [field]: value } } })

  const load = (text: string) => {
    api
      .parseToml(text)
      .then((parsed) => {
        const target = caseTypes.find((t) => t.name === parsed.type)
        if (!target) throw new Error(`Tipo de caso desconocido: ${String(parsed.type)} (válidos: ${caseTypes.map((t) => t.name).join(', ')}).`)
        onChange(stateFromCase(target, parsed))
        setMessage(null)
      })
      .catch((e: Error) => setMessage(e.message))
  }

  const start = async () => {
    setBusy(true)
    try {
      const run = await api.start(data)
      onStarted(run.id)
    } catch (e) {
      setServerError((e as Error).message)
    } finally {
      setBusy(false)
    }
  }

  const axes = sweepable(ct)
  const setSweep = (i: number, patch: Partial<FormState['sweep'][number]>) =>
    onChange({ ...state, sweep: state.sweep.map((a, j) => (j === i ? { ...a, ...patch } : a)) })

  const status = hasLocalErrors ? (
    <span className="muted">Revise los campos marcados.</span>
  ) : serverError ? (
    <span style={{ color: 'var(--bad)' }}>{serverError}</span>
  ) : validation ? (
    <span className="ok-text">
      Caso válido · {validation.runs.length} {validation.runs.length === 1 ? 'ejecución' : 'ejecuciones'}
    </span>
  ) : (
    <span className="muted">Comprobando…</span>
  )

  return (
    <div className="page">
      <div className="card">
        <div className="row" style={{ justifyContent: 'space-between' }}>
          <div className="row">
            <label className="row">
              <span className="muted">Tipo</span>
              <select
                value={ct.name}
                onChange={(e) => {
                  const next = caseTypes.find((t) => t.name === e.target.value)
                  if (next) onChange({ ...emptyState(next), name: state.name })
                }}
              >
                {caseTypes.map((t) => (
                  <option key={t.name} value={t.name}>
                    {t.name}
                  </option>
                ))}
              </select>
            </label>
            <label className="row">
              <span className="muted">Nombre</span>
              <input type="text" value={state.name} placeholder={ct.name} onChange={(e) => onChange({ ...state, name: e.target.value })} />
            </label>
          </div>
          <div className="row">
            <select
              aria-label="Cargar un ejemplo"
              value=""
              onChange={(e) => {
                const example = examples.find((x) => x.id === e.target.value)
                const target = example && caseTypes.find((t) => t.name === example.case.type)
                if (example && target) onChange(stateFromCase(target, example.case))
              }}
            >
              <option value="">Cargar ejemplo…</option>
              {examples.map((x) => (
                <option key={x.id} value={x.id}>
                  {x.id}
                </option>
              ))}
            </select>
            <button className="btn" onClick={() => fileInput.current?.click()}>
              Importar TOML
            </button>
            <input
              ref={fileInput}
              type="file"
              accept=".toml,text/plain"
              hidden
              onChange={async (e) => {
                const file = e.target.files?.[0]
                e.target.value = ''
                if (file) load(await file.text())
              }}
            />
            <button className="btn" disabled={hasLocalErrors} onClick={() => download(`${state.name || ct.name}.toml`, toToml(data), 'application/toml')}>
              Exportar TOML
            </button>
          </div>
        </div>
        {message && <div className="error-box" style={{ marginTop: 12 }}>{message}</div>}
        <details style={{ marginTop: 12 }}>
          <summary className="muted">Qué calcula este tipo de caso</summary>
          <p className="type-doc">{ct.doc}</p>
        </details>
      </div>

      {ct.sections.map((section) => {
        const fields = section.fields.filter((f) => f.widget !== 'hidden')
        if (!fields.length) return null
        return (
          <div className="card" key={section.name}>
            <h2>[{section.name}]</h2>
            <div className="fields">
              {fields.map((f) => (
                <FieldInput
                  key={f.key}
                  section={section.name}
                  field={f}
                  state={state}
                  error={errors[`${section.name}.${f.key}`]}
                  onSet={(v) => setValue(section.name, f.key, v)}
                  materials={materials}
                />
              ))}
            </div>
          </div>
        )
      })}

      <div className="card">
        <h2>[sweep] — barrido (opcional)</h2>
        <p className="muted" style={{ marginTop: -4 }}>
          Una ejecución por cada combinación de valores. Escriba la variable (p. ej. <code>process.fill_time</code>) y sus valores separados por comas.
        </p>
        <datalist id="sweep-keys">{axes.map((a) => <option key={a} value={a} />)}</datalist>
        {state.sweep.map((axis, i) => (
          <div key={i}>
            <div className="sweep-row">
              <input type="text" list="sweep-keys" placeholder="seccion.clave" value={axis.key} className={errors[`sweep.${i}`] ? 'invalid' : undefined} onChange={(e) => setSweep(i, { key: e.target.value })} spellCheck={false} />
              <input type="text" placeholder="0.25, 0.5, 1, 2" value={axis.values} className={errors[`sweep.${i}`] ? 'invalid' : undefined} onChange={(e) => setSweep(i, { values: e.target.value })} spellCheck={false} />
              <button className="btn" aria-label="Quitar variable del barrido" onClick={() => onChange({ ...state, sweep: state.sweep.filter((_, j) => j !== i) })}>
                ✕
              </button>
            </div>
            {errors[`sweep.${i}`] && <div className="msg" style={{ color: 'var(--bad)', fontSize: 12, marginTop: -4, marginBottom: 8 }}>{errors[`sweep.${i}`]}</div>}
          </div>
        ))}
        <button className="btn small" onClick={() => onChange({ ...state, sweep: [...state.sweep, { key: '', values: '' }] })}>
          + Añadir variable
        </button>
      </div>

      <div className="sticky-bar">
        <div role="status">{status}</div>
        <button className="btn primary" disabled={busy || hasLocalErrors || !validation} onClick={start}>
          {busy ? 'Iniciando…' : validation && validation.runs.length > 1 ? `Calcular (${validation.runs.length})` : 'Calcular'}
        </button>
      </div>
    </div>
  )
}
