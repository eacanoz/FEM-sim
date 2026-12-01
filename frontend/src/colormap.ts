// Mapas de color por tramos lineales (sRGB 0-255) y su aplicación a un campo nodal. Lógica pura.

export type RGB = [number, number, number]

export const COLORMAPS: Record<string, { label: string; stops: RGB[] }> = {
  viridis: {
    label: 'Viridis',
    stops: [[68, 1, 84], [71, 44, 122], [59, 81, 139], [44, 113, 142], [33, 144, 141], [39, 173, 129], [92, 200, 99], [170, 220, 50], [253, 231, 37]],
  },
  inferno: {
    label: 'Inferno',
    stops: [[0, 0, 4], [31, 12, 72], [85, 15, 109], [136, 34, 106], [186, 54, 85], [227, 89, 51], [249, 140, 10], [249, 201, 50], [252, 255, 164]],
  },
  coolwarm: {
    label: 'Frío–calor (divergente)',
    stops: [[59, 76, 192], [141, 176, 254], [221, 221, 221], [244, 154, 123], [180, 4, 38]],
  },
}

export const NO_DATA: RGB = [150, 150, 150]

/** Color (0-255) de t en [0, 1] (fuera del rango se recorta). */
export function colorAt(stops: RGB[], t: number): RGB {
  const x = Math.min(1, Math.max(0, t)) * (stops.length - 1)
  const i = Math.min(stops.length - 2, Math.floor(x))
  const f = x - i
  const a = stops[i]
  const b = stops[i + 1]
  return [a[0] + (b[0] - a[0]) * f, a[1] + (b[1] - a[1]) * f, a[2] + (b[2] - a[2]) * f]
}

/** Colores por vértice (r, g, b en 0-1, intercalados) de un campo entre min y max; NaN y ±Infinity dan gris. Escribe en `out` si se le da. */
export function colorize(values: ArrayLike<number>, min: number, max: number, map: string, out?: Float32Array): Float32Array {
  const stops = (COLORMAPS[map] ?? COLORMAPS.viridis).stops
  const result = out && out.length === values.length * 3 ? out : new Float32Array(values.length * 3)
  const span = max - min
  const lut = Array.from({ length: 256 }, (_, i) => colorAt(stops, i / 255))

  for (let i = 0; i < values.length; i++) {
    const v = values[i]
    const c = Number.isFinite(v) ? lut[Math.round(Math.min(1, Math.max(0, span > 0 ? (v - min) / span : 0.5)) * 255)] : NO_DATA
    result[3 * i] = c[0] / 255
    result[3 * i + 1] = c[1] / 255
    result[3 * i + 2] = c[2] / 255
  }
  return result
}

/** CSS linear-gradient de la barra de color (de abajo arriba). */
export function gradientCss(map: string): string {
  const stops = (COLORMAPS[map] ?? COLORMAPS.viridis).stops
  const steps = 16
  const parts = Array.from({ length: steps + 1 }, (_, i) => {
    const [r, g, b] = colorAt(stops, i / steps)
    return `rgb(${Math.round(r)}, ${Math.round(g)}, ${Math.round(b)}) ${((100 * i) / steps).toFixed(1)}%`
  })
  return `linear-gradient(to top, ${parts.join(', ')})`
}

/** Rango a mostrar: el del campo o el fijado a mano; si es un solo valor se abre un poco para que haya escala. */
export function displayRange(fieldMin: number | null, fieldMax: number | null, override: { min?: number; max?: number } | null): [number, number] {
  let lo = override?.min ?? fieldMin ?? 0
  let hi = override?.max ?? fieldMax ?? 1
  if (hi < lo) [lo, hi] = [hi, lo]
  if (hi === lo) {
    const d = Math.abs(lo) * 0.05 || 0.5
    return [lo - d, hi + d]
  }
  return [lo, hi]
}
