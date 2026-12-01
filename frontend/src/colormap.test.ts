import { describe, expect, it } from 'vitest'
import { COLORMAPS, NO_DATA, colorAt, colorize, displayRange, gradientCss } from './colormap'

describe('colormap', () => {
  it('interpola entre los tramos y recorta los extremos', () => {
    const stops = COLORMAPS.coolwarm.stops
    expect(colorAt(stops, 0)).toEqual(stops[0])
    expect(colorAt(stops, 1)).toEqual(stops[4])
    expect(colorAt(stops, 0.5)).toEqual(stops[2])
    expect(colorAt(stops, -3)).toEqual(stops[0])
    expect(colorAt(stops, 9)).toEqual(stops[4])
    const mid = colorAt(stops, 0.125) // entre los dos primeros tramos
    expect(mid[0]).toBeCloseTo((stops[0][0] + stops[1][0]) / 2)
  })

  it('colorea por vértice: mínimo, máximo y sin datos', () => {
    const out = colorize([0, 10, NaN, 5], 0, 10, 'viridis')
    const first = COLORMAPS.viridis.stops[0]
    const last = COLORMAPS.viridis.stops[8]
    expect(out.length).toBe(12)
    expect(Array.from(out.slice(0, 3))).toEqual(first.map((c) => Math.fround(c / 255)))
    expect(Array.from(out.slice(3, 6))).toEqual(last.map((c) => Math.fround(c / 255)))
    expect(Array.from(out.slice(6, 9))).toEqual(NO_DATA.map((c) => Math.fround(c / 255)))
    const half = colorAt(COLORMAPS.viridis.stops, 0.5)
    expect(out[9]).toBeCloseTo(half[0] / 255, 2)
  })

  it('reutiliza el arreglo de salida y un campo constante no divide por cero', () => {
    const buffer = new Float32Array(6)
    expect(colorize([3, 3], 3, 3, 'inferno', buffer)).toBe(buffer)
    expect(Number.isFinite(buffer[0])).toBe(true)
  })

  it('rango visible', () => {
    expect(displayRange(1, 5, null)).toEqual([1, 5])
    expect(displayRange(1, 5, { min: 0 })).toEqual([0, 5])
    expect(displayRange(1, 5, { min: 9, max: 2 })).toEqual([2, 9])
    expect(displayRange(null, null, null)).toEqual([0, 1])
    const [lo, hi] = displayRange(4, 4, null)
    expect(lo).toBeLessThan(4)
    expect(hi).toBeGreaterThan(4)
  })

  it('el gradiente CSS empieza y termina en los colores del mapa', () => {
    const css = gradientCss('viridis')
    expect(css.startsWith('linear-gradient(to top, rgb(68, 1, 84) 0.0%')).toBe(true)
    expect(css.endsWith('rgb(253, 231, 37) 100.0%)')).toBe(true)
  })
})
