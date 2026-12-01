import { Suspense, lazy, useCallback, useEffect, useState } from 'react'
import { api } from './api'
import { initialBuilderState, stateFromModelCase } from './builder/model'
import type { BuilderInfo, BuilderState } from './builder/model'
import { emptyState, stateFromCase } from './caseModel'
import type { FormState } from './caseModel'
import { CaseEditor } from './components/CaseEditor'
import { RunPanel } from './components/RunPanel'
import { FINAL } from './types'
import type { CaseData, CaseType, Example, RunSummary } from './types'
import { STATUS_LABEL, formatDate } from './util'

const Builder = lazy(() => import('./components/Builder')) // arrastra three.js (la malla a la vista): se baja al abrir el constructor

type View = { kind: 'editor' } | { kind: 'builder' } | { kind: 'run'; id: string }

const DRAFT = 'femsim.draft'
const BUILDER_DRAFT = 'femsim.builder'

function loadDraft(): FormState | null {
  try {
    const text = localStorage.getItem(DRAFT)
    return text ? (JSON.parse(text) as FormState) : null
  } catch {
    return null // sin almacenamiento (ventana privada): se parte de cero
  }
}

function saveDraft(state: FormState) {
  try {
    localStorage.setItem(DRAFT, JSON.stringify(state))
  } catch {
    /* sin almacenamiento */
  }
}

function loadBuilderDraft(): BuilderState | null {
  try {
    const text = localStorage.getItem(BUILDER_DRAFT)
    return text ? (JSON.parse(text) as BuilderState) : null
  } catch {
    return null
  }
}

function saveBuilderDraft(state: BuilderState) {
  try {
    localStorage.setItem(BUILDER_DRAFT, JSON.stringify(state))
  } catch {
    /* sin almacenamiento */
  }
}

/** Un borrador guardado solo sirve si sigue teniendo la forma de lo que el servidor describe (la forma, la física y las condiciones existen). */
function usableBuilderDraft(draft: BuilderState | null, info: BuilderInfo): BuilderState | null {
  if (!draft || !Array.isArray(draft.bcs) || !draft.geometry || !draft.material || !draft.settings || !draft.study) return null
  if (typeof draft.materialFile !== 'string' || typeof draft.axisymmetric !== 'boolean') return null // un borrador de antes del material de biblioteca
  const knownShape = draft.shape === 'file' || info.shapes.some((s) => s.name === draft.shape)
  const physics = info.physics.find((p) => p.name === draft.physics)
  const knownBcs = physics !== undefined && draft.bcs.every((b) => physics.bc_types.some((t) => t.name === b.type) && b.params)
  return knownShape && knownBcs ? draft : null
}

interface Boot {
  builder: BuilderInfo | null
  caseTypes: CaseType[]
  materials: string[]
  examples: Example[]
  version: string
}

export default function App() {
  const [boot, setBoot] = useState<Boot | null>(null)
  const [bootError, setBootError] = useState<string | null>(null)
  const [runs, setRuns] = useState<RunSummary[]>([])
  const [view, setView] = useState<View>({ kind: 'editor' })
  const [form, setForm] = useState<FormState | null>(null)
  const [builderState, setBuilderState] = useState<BuilderState | null>(null)

  useEffect(() => {
    Promise.all([api.health(), api.caseTypes(), api.materials(), api.examples(), api.builderInfo().catch(() => null)])
      .then(([health, caseTypes, materials, examples, builder]) => {
        setBoot({ caseTypes, materials, examples, builder, version: health.version })
        const draft = loadDraft()
        const editable = caseTypes.filter((t) => !t.builder) // los tipos con constructor propio no salen en el formulario genérico
        const known = draft && editable.find((t) => t.name === draft.type)
        setForm(known ? draft : emptyState(editable[0]))
        if (builder) setBuilderState(usableBuilderDraft(loadBuilderDraft(), builder) ?? initialBuilderState(builder))
      })
      .catch((e: Error) => setBootError(e.message))
  }, [])

  useEffect(() => {
    if (form) saveDraft(form)
  }, [form])

  useEffect(() => {
    if (builderState) saveBuilderDraft(builderState)
  }, [builderState])

  const refreshRuns = useCallback(() => {
    api.runs().then(setRuns).catch(() => undefined)
  }, [])

  useEffect(() => {
    if (!boot) return
    refreshRuns()
    const timer = window.setInterval(refreshRuns, 3000)
    return () => window.clearInterval(timer)
  }, [boot, refreshRuns])

  const editCopy = (data: CaseData) => {
    if (data.type === 'model' && boot?.builder) {
      setBuilderState(stateFromModelCase(boot.builder, data))
      setView({ kind: 'builder' })
      return
    }
    const target = boot?.caseTypes.find((t) => t.name === data.type)
    if (!target) return
    setForm(stateFromCase(target, data))
    setView({ kind: 'editor' })
  }

  if (bootError)
    return (
      <div className="main">
        <div className="page">
          <h1>FEM-sim</h1>
          <div className="error-box">{bootError}</div>
          <button className="btn" onClick={() => window.location.reload()}>
            Reintentar
          </button>
        </div>
      </div>
    )

  if (!boot || !form) return <p className="muted" style={{ padding: 20 }}>Conectando con el servidor…</p>

  const active = runs.filter((r) => !FINAL.includes(r.status)).length

  return (
    <div className="app">
      <header className="topbar">
        <h1>FEM-sim</h1>
        <span className="spacer" />
        <span className="server-state">
          <span className="dot ok" /> servidor v{boot.version}
          {active > 0 && ` · ${active} en curso`}
        </span>
      </header>
      <div className="layout">
        <nav className="sidebar" aria-label="Ejecuciones">
          <button className={`btn${view.kind === 'editor' ? ' primary' : ''}`} onClick={() => setView({ kind: 'editor' })}>
            Nuevo caso
          </button>
          {boot.builder && (
            <button className={`btn${view.kind === 'builder' ? ' primary' : ''}`} onClick={() => setView({ kind: 'builder' })}>
              Constructor de modelos
            </button>
          )}
          <h2>Ejecuciones</h2>
          {runs.length === 0 && <p className="muted" style={{ margin: '4px' }}>Todavía no hay ejecuciones.</p>}
          {runs.map((r) => (
            <button key={r.id} className={`run-item${view.kind === 'run' && view.id === r.id ? ' active' : ''}`} onClick={() => setView({ kind: 'run', id: r.id })}>
              <div className="title">
                <span>{r.name ?? r.id}</span>
                <span className={`badge ${r.status}`}>{STATUS_LABEL[r.status]}</span>
              </div>
              <div className="meta">
                {r.type} · {formatDate(r.created)}
              </div>
            </button>
          ))}
        </nav>
        <main className="main">
          {view.kind === 'builder' && boot.builder && builderState ? (
            <Suspense fallback={<p className="muted">Cargando el constructor…</p>}>
              <Builder
                info={boot.builder}
                materials={boot.materials}
                examples={boot.examples.filter((x) => x.case.type === 'model')}
                state={builderState}
                onChange={setBuilderState}
                onStarted={(id) => {
                  refreshRuns()
                  setView({ kind: 'run', id })
                }}
              />
            </Suspense>
          ) : view.kind === 'editor' ? (
            <CaseEditor
              caseTypes={boot.caseTypes.filter((t) => !t.builder)}
              materials={boot.materials}
              examples={boot.examples.filter((x) => x.case.type !== 'model')}
              state={form}
              onChange={setForm}
              onStarted={(id) => {
                refreshRuns()
                setView({ kind: 'run', id })
              }}
            />
          ) : view.kind === 'run' ? (
            <RunPanel key={view.id} runId={view.id} onChanged={refreshRuns} onEdit={editCopy} onDeleted={() => setView({ kind: 'editor' })} />
          ) : null}
        </main>
      </div>
    </div>
  )
}
