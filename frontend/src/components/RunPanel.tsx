import { Suspense, lazy, useCallback, useEffect, useRef, useState } from 'react'
import { api, followRun } from '../api'
import { toToml } from '../caseModel'
import { FINAL } from '../types'
import type { CaseData, RunDetail, RunFile, ServerEvent } from '../types'
import { STATUS_LABEL, download, formatDuration } from '../util'
import { Results } from './Results'

const FieldViewer = lazy(() => import('./FieldViewer')) // three.js pesa: solo se baja al abrir una ejecución terminada

const MAX_LINES = 5000

interface Props {
  runId: string
  onChanged: () => void
  onEdit: (data: CaseData) => void
  onDeleted: () => void
}

/** Último porcentaje que el solver ha escrito en el log ("… 41.8 % de los nodos llenos …", "Paso 3/10 (30 %)"). */
function lastPercent(lines: ServerEvent[]): number | null {
  for (let i = lines.length - 1; i >= Math.max(0, lines.length - 30); i--) {
    const m = /(\d+(?:\.\d+)?)\s*%/.exec(lines[i].text ?? '')
    if (m) return Math.min(100, Number(m[1]))
  }
  return null
}

function LogView({ lines }: { lines: ServerEvent[] }) {
  const ref = useRef<HTMLPreElement>(null)
  const stick = useRef(true)

  useEffect(() => {
    const el = ref.current
    if (el && stick.current) el.scrollTop = el.scrollHeight
  }, [lines])

  return (
    <pre
      className="log"
      ref={ref}
      aria-live="off"
      onScroll={(e) => {
        const el = e.currentTarget
        stick.current = el.scrollHeight - el.scrollTop - el.clientHeight < 24 // sigue el final salvo que el usuario suba
      }}
    >
      {lines.length === 0 && <span className="muted">Sin mensajes todavía…</span>}
      {lines.map((l, i) => (
        <div key={i} className={l.type === 'error' ? 'err' : l.level === 'WARNING' || l.text?.startsWith('[stderr]') ? 'warn' : l.level === 'ERROR' ? 'err' : undefined}>
          {l.type === 'error' ? l.message : l.text}
        </div>
      ))}
    </pre>
  )
}

export function RunPanel({ runId, onChanged, onEdit, onDeleted }: Props) {
  const [run, setRun] = useState<RunDetail | null>(null)
  const [files, setFiles] = useState<RunFile[]>([])
  const [lines, setLines] = useState<ServerEvent[]>([])
  const [error, setError] = useState<string | null>(null)
  const [now, setNow] = useState(() => Date.now() / 1000)

  const refresh = useCallback(async () => {
    try {
      const detail = await api.run(runId)
      setRun(detail)
      setFiles(await api.files(runId))
      setError(null)
      onChanged()
    } catch (e) {
      setError((e as Error).message)
    }
  }, [runId, onChanged])

  useEffect(() => {
    setRun(null)
    setFiles([])
    setLines([])
    setError(null)
    void refresh()
    const buffer: ServerEvent[] = []
    let timer: number | undefined
    const flush = () => {
      timer = undefined
      setLines((old) => [...old, ...buffer.splice(0)].slice(-MAX_LINES))
    }
    const stop = followRun(runId, (event) => {
      if (event.type === 'status') void refresh()
      if (event.type === 'log' || event.type === 'error') {
        buffer.push(event)
        timer ??= window.setTimeout(flush, 100) // agrupa las líneas que llegan juntas
      }
    })
    return () => {
      stop()
      if (timer !== undefined) window.clearTimeout(timer)
    }
  }, [runId, refresh])

  const active = run !== null && !FINAL.includes(run.status)
  useEffect(() => {
    if (!active) return
    const id = window.setInterval(() => setNow(Date.now() / 1000), 1000)
    return () => window.clearInterval(id)
  }, [active])

  if (error && !run) return <div className="error-box">{error}</div>
  if (!run) return <p className="muted">Cargando…</p>

  const elapsed = run.started ? (run.finished ?? now) - run.started : 0
  const percent = lastPercent(lines)

  return (
    <div className="page">
      <div className="card">
        <div className="row" style={{ justifyContent: 'space-between' }}>
          <div>
            <div className="row">
              <strong style={{ fontSize: 16 }}>{run.name ?? run.id}</strong>
              <span className={`badge ${run.status}`}>{STATUS_LABEL[run.status]}</span>
            </div>
            <div className="muted">
              {run.type} · {run.runs} {run.runs === 1 ? 'ejecución' : 'ejecuciones'}
              {run.started ? ` · ${formatDuration(elapsed)}` : ''} · <code>{run.id}</code>
            </div>
          </div>
          <div className="row">
            <button className="btn" onClick={() => onEdit(run.case)}>
              Editar copia
            </button>
            <button className="btn" onClick={() => download(`${run.name ?? run.id}.toml`, toToml(run.case), 'application/toml')}>
              Descargar TOML
            </button>
            {active ? (
              <button
                className="btn danger"
                onClick={async () => {
                  await api.cancel(run.id)
                  void refresh()
                }}
              >
                Cancelar
              </button>
            ) : (
              <button
                className="btn danger"
                onClick={async () => {
                  if (!window.confirm('¿Borrar esta ejecución y sus archivos? No se puede deshacer.')) return
                  await api.remove(run.id)
                  onChanged()
                  onDeleted()
                }}
              >
                Borrar
              </button>
            )}
          </div>
        </div>
      </div>

      {run.error && <div className="error-box">{run.error}</div>}

      <div className="card">
        <h2>Progreso</h2>
        {run.status === 'running' && (
          <div className={`progress${percent === null ? ' indeterminate' : ''}`} role="progressbar" aria-valuenow={percent ?? undefined} aria-valuemin={0} aria-valuemax={100}>
            <div style={percent === null ? undefined : { width: `${percent}%` }} />
          </div>
        )}
        <LogView lines={lines} />
      </div>

      {run.status === 'done' && (
        <div className="card">
          <h2>Campos</h2>
          <Suspense fallback={<p className="muted">Cargando el visor…</p>}>
            <FieldViewer runId={run.id} />
          </Suspense>
        </div>
      )}

      {run.records && <Results runId={run.id} records={run.records} files={files} />}
    </div>
  )
}
