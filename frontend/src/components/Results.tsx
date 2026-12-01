import { api } from '../api'
import { columnsTable, filePaths, formatValue, scalars, sweepTable } from '../resultsModel'
import type { Table } from '../resultsModel'
import type { RunFile, RunRecord } from '../types'
import { ChartPanel } from './Chart'

export function DataTable({ table }: { table: Table }) {
  return (
    <div className="table-wrap">
      <table>
        <thead>
          <tr>
            {table.columns.map((c) => (
              <th key={c}>{c}</th>
            ))}
          </tr>
        </thead>
        <tbody>
          {table.rows.map((row, i) => (
            <tr key={i}>
              {row.map((v, j) => (
                <td key={j}>{formatValue(v)}</td>
              ))}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  )
}

function Scalars({ results }: { results: Record<string, unknown> }) {
  const items = scalars(results)
  if (!items.length) return null
  return (
    <dl className="kv">
      {items.map(([k, v]) => (
        <div key={k}>
          <dt>{k}</dt>
          <dd>{formatValue(v)}</dd>
        </div>
      ))}
    </dl>
  )
}

function RecordView({ record }: { record: RunRecord }) {
  const table = columnsTable(record.results)
  return (
    <div className="page" style={{ gap: 12 }}>
      <Scalars results={record.results} />
      {table && (
        <>
          <ChartPanel table={table} defaultX={Math.max(0, table.columns.indexOf('gamma_wall'))} defaultY={Math.max(1, table.columns.indexOf('eta_measured'))} />
          <details>
            <summary>Tabla de valores</summary>
            <DataTable table={table} />
          </details>
        </>
      )}
    </div>
  )
}

const IMAGE = /\.(png|jpe?g|gif|svg|webp)$/i

export function Files({ runId, files }: { runId: string; files: RunFile[] }) {
  const images = files.filter((f) => IMAGE.test(f.path))
  const others = files.filter((f) => !IMAGE.test(f.path))
  return (
    <div className="page" style={{ gap: 12 }}>
      {images.length > 0 && (
        <div className="images">
          {images.map((f) => (
            <figure key={f.path}>
              <a href={api.fileUrl(runId, f.path)} target="_blank" rel="noreferrer">
                <img src={api.fileUrl(runId, f.path)} alt={f.path} />
              </a>
              <figcaption>{f.path}</figcaption>
            </figure>
          ))}
        </div>
      )}
      {others.length > 0 && (
        <ul className="files">
          {others.map((f) => (
            <li key={f.path}>
              <a href={api.fileUrl(runId, f.path)} target="_blank" rel="noreferrer">
                {f.path}
              </a>{' '}
              <span className="muted">({formatSize(f.size)})</span>
            </li>
          ))}
        </ul>
      )}
    </div>
  )
}

function formatSize(n: number) {
  return n < 1024 ? `${n} B` : n < 1048576 ? `${(n / 1024).toFixed(1)} kB` : `${(n / 1048576).toFixed(1)} MB`
}

export function Results({ runId, records, files }: { runId: string; records: RunRecord[]; files: RunFile[] }) {
  const sweep = sweepTable(records)
  const known = new Set(files.map((f) => f.path))
  const missing = records.flatMap((r) => filePaths(r.results)).filter(([, name]) => !known.has(name))

  return (
    <>
      {sweep && (
        <div className="card">
          <h2>Barrido ({records.length} ejecuciones)</h2>
          <div className="page" style={{ gap: 12 }}>
            <ChartPanel table={sweep} defaultX={0} defaultY={1} />
            <DataTable table={sweep} />
          </div>
        </div>
      )}

      {records.map((record) => (
        <div className="card" key={record.run}>
          {sweep ? (
            <details>
              <summary>
                {record.run}{' '}
                <span className="muted">
                  {Object.entries(record.sweep)
                    .map(([k, v]) => `${k} = ${formatValue(v)}`)
                    .join(', ')}
                </span>
              </summary>
              <div style={{ marginTop: 12 }}>
                <RecordView record={record} />
              </div>
            </details>
          ) : (
            <>
              <h2>Resultados</h2>
              <RecordView record={record} />
            </>
          )}
        </div>
      ))}

      {files.length > 0 && (
        <div className="card">
          <h2>Archivos</h2>
          <Files runId={runId} files={files} />
          {missing.length > 0 && <p className="muted">Sin archivo en la ejecución: {missing.map(([, n]) => n).join(', ')}</p>}
        </div>
      )}
    </>
  )
}
