import { describe, expect, it } from 'vitest'
import { baseName, columnsTable, filePaths, formatValue, isPath, logTicks, niceTicks, scalars, sweepTable } from './resultsModel'
import type { RunRecord } from './types'

const record = (sweep: Record<string, unknown>, results: Record<string, unknown>): RunRecord => ({
  name: 'n',
  run: 'n',
  type: 'injection',
  sweep,
  params: {},
  results,
})

describe('resultados', () => {
  it('separa escalares y archivos', () => {
    const results = { fill_time: 1.2, short_shot: false, plot: 'C:\\ws\\run\\placa_isochrones.png', note: 'ok', gate: [1, 2] }
    expect(scalars(results).map(([k]) => k)).toEqual(['fill_time', 'short_shot', 'note'])
    expect(filePaths(results)).toEqual([['plot', 'placa_isochrones.png']])
    expect(isPath('texto sin ruta.png')).toBe(false)
    expect(baseName('/a/b/c.vtu')).toBe('c.vtu')
  })

  it('las listas del mismo largo forman una tabla', () => {
    expect(columnsTable({ a: 1, x: [1, 2, 3], y: [4, 5, 6], z: [1, 2] })).toEqual({
      columns: ['x', 'y'],
      rows: [
        [1, 4],
        [2, 5],
        [3, 6],
      ],
    })
    expect(columnsTable({ a: 1, x: [1] })).toBeNull()
  })

  it('la tabla de un barrido tiene las variables y los resultados numéricos', () => {
    const table = sweepTable([
      record({ fill_time: 0.5 }, { p: 10, short_shot: false }),
      record({ fill_time: 1 }, { p: 8, short_shot: true }),
    ])
    expect(table).toEqual({
      columns: ['fill_time', 'p'],
      rows: [
        [0.5, 10],
        [1, 8],
      ],
    })
    expect(sweepTable([record({}, { p: 1 })])).toBeNull()
    expect(sweepTable([record({ a: 1 }, {}), record({ a: 2 }, {})])).toEqual({ columns: ['a'], rows: [[1], [2]] })
  })
})

describe('formato y ejes', () => {
  it('formatea números legiblemente', () => {
    expect(formatValue(13583080.15)).toBe('1.358e7')
    expect(formatValue(0.0000123)).toBe('1.230e-5')
    expect(formatValue(230.38211)).toBe('230.38')
    expect(formatValue(0)).toBe('0')
    expect(formatValue(true)).toBe('sí')
    expect(formatValue(NaN)).toBe('—')
  })

  it('marcas de ejes', () => {
    expect(niceTicks(0, 10)).toEqual([0, 2, 4, 6, 8, 10])
    expect(niceTicks(0.1, 0.9)).toEqual([0.2, 0.4, 0.6, 0.8])
    expect(logTicks(15, 8000)).toEqual([20, 50, 100, 200, 500, 1000, 2000, 5000])
    expect(logTicks(0.5, 5e5)).toEqual([1, 10, 100, 1000, 1e4, 1e5])
    expect(logTicks(31.9, 870)).toEqual([50, 100, 200, 500])
    expect(logTicks(21, 24)).toEqual([21, 24])
  })
})
