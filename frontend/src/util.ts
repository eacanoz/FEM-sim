export function download(name: string, text: string, mime = 'text/plain') {
  const url = URL.createObjectURL(new Blob([text], { type: `${mime};charset=utf-8` }))
  const a = document.createElement('a')
  a.href = url
  a.download = name
  a.click()
  URL.revokeObjectURL(url)
}

export function formatDuration(seconds: number): string {
  const s = Math.max(0, Math.round(seconds))
  return s < 60 ? `${s} s` : `${Math.floor(s / 60)} min ${String(s % 60).padStart(2, '0')} s`
}

export function formatDate(epochSeconds: number): string {
  return new Date(epochSeconds * 1000).toLocaleString('es', { dateStyle: 'short', timeStyle: 'short' })
}

export const STATUS_LABEL: Record<string, string> = {
  queued: 'en cola',
  running: 'calculando',
  done: 'terminada',
  failed: 'con error',
  cancelled: 'cancelada',
  interrupted: 'interrumpida',
}
