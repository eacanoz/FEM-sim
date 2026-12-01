import { useCallback, useEffect, useState } from 'react'
import { api } from './api'
import { emptyState, stateFromCase } from './caseModel'
import type { FormState } from './caseModel'
import { CaseEditor } from './components/CaseEditor'
import { RunPanel } from './components/RunPanel'
import { FINAL } from './types'
import type { CaseData, CaseType, Example, RunSummary } from './types'
import { STATUS_LABEL, formatDate } from './util'

type View = { kind: 'editor' } | { kind: 'run'; id: string }

const DRAFT = 'femsim.draft'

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

interface Boot {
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

  useEffect(() => {
    Promise.all([api.health(), api.caseTypes(), api.materials(), api.examples()])
      .then(([health, caseTypes, materials, examples]) => {
        setBoot({ caseTypes, materials, examples, version: health.version })
        const draft = loadDraft()
        const known = draft && caseTypes.find((t) => t.name === draft.type)
        setForm(known ? draft : emptyState(caseTypes[0]))
      })
      .catch((e: Error) => setBootError(e.message))
  }, [])

  useEffect(() => {
    if (form) saveDraft(form)
  }, [form])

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
          {view.kind === 'editor' ? (
            <CaseEditor
              caseTypes={boot.caseTypes}
              materials={boot.materials}
              examples={boot.examples}
              state={form}
              onChange={setForm}
              onStarted={(id) => {
                refreshRuns()
                setView({ kind: 'run', id })
              }}
            />
          ) : (
            <RunPanel key={view.id} runId={view.id} onChanged={refreshRuns} onEdit={editCopy} onDeleted={() => setView({ kind: 'editor' })} />
          )}
        </main>
      </div>
    </div>
  )
}
