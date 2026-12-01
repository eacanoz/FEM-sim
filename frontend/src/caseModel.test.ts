import { describe, expect, it } from 'vitest'
import { buildCase, emptyState, parseNumber, stateFromCase, sweepable, toToml } from './caseModel'
import type { CaseType } from './types'

// Un tipo como el que describe femsim/server/schema.py para 'injection' (recortado).
const injection: CaseType = {
  name: 'injection',
  title: 'Llenado',
  doc: '',
  sections: [
    {
      name: 'material',
      fields: [
        { key: 'file', required: true, default: null, type: 'string', widget: 'material' },
        { key: 'rho', required: false, default: null, type: 'any' },
      ],
    },
    {
      name: 'geometry',
      fields: [
        { key: 'length', required: false, default: 0.1, type: 'number' },
        { key: 'nx', required: false, default: 40, type: 'integer' },
      ],
    },
    {
      name: 'process',
      fields: [
        { key: 'fill_time', required: true, default: null, type: 'number' },
        { key: 'T_melt', required: false, default: 230.0, type: 'number' },
        { key: 'thermal', required: false, default: true, type: 'boolean' },
        { key: 'shear_rates', required: false, default: [20, 60], type: 'list', item_type: 'number' },
      ],
    },
    { name: 'output', fields: [{ key: 'directory', required: false, default: '.', type: 'string', widget: 'hidden' }] },
  ],
}

describe('parseNumber', () => {
  it('lee notación científica y coma decimal', () => {
    expect(parseNumber('2.5e-3')).toBe(0.0025)
    expect(parseNumber(' 2,5 ')).toBe(2.5)
    expect(parseNumber('')).toBeUndefined()
  })
  it('rechaza lo que no es un número o un entero', () => {
    expect(() => parseNumber('abc')).toThrow('"abc"')
    expect(() => parseNumber('1.5', true)).toThrow('entero')
  })
})

describe('buildCase', () => {
  it('solo escribe lo que cambia y lo obligatorio', () => {
    const state = emptyState(injection)
    state.values.material.file = 'POLYFORT'
    state.values.process.fill_time = '1.0'
    state.values.process.T_melt = '230' // el valor por defecto: no se escribe
    const { data, errors } = buildCase(injection, state)
    expect(errors).toEqual({})
    expect(data).toEqual({ type: 'injection', material: { file: 'POLYFORT' }, process: { fill_time: 1 } })
  })

  it('escribe los cambios: números, enteros, booleanos, listas y el campo libre', () => {
    const state = emptyState(injection)
    state.name = ' placa '
    state.values.material.file = 'X'
    state.values.material.rho = '900'
    state.values.geometry.nx = '60'
    state.values.process.fill_time = '2e-1'
    state.values.process.thermal = false
    state.values.process.shear_rates = '10 100, 1000'
    const { data } = buildCase(injection, state)
    expect(data).toEqual({
      type: 'injection',
      name: 'placa',
      material: { file: 'X', rho: 900 },
      geometry: { nx: 60 },
      process: { fill_time: 0.2, thermal: false, shear_rates: [10, 100, 1000] },
    })
  })

  it('un campo obligatorio vacío no se envía: lo dice el servidor', () => {
    const { data, errors } = buildCase(injection, emptyState(injection))
    expect(errors).toEqual({})
    expect(data).toEqual({ type: 'injection' })
  })

  it('señala el campo con el texto inválido', () => {
    const state = emptyState(injection)
    state.values.geometry.nx = '12.5'
    state.values.process.fill_time = 'rápido'
    const { errors } = buildCase(injection, state)
    expect(Object.keys(errors).sort()).toEqual(['geometry.nx', 'process.fill_time'])
  })

  it('arma el barrido y señala sus errores', () => {
    const state = emptyState(injection)
    state.sweep = [
      { key: 'process.fill_time', values: '0.25, 0.5; 1' },
      { key: 'geometry.length', values: '' },
      { key: '', values: '1' },
      { key: '', values: '' }, // fila vacía: se ignora
    ]
    const { data, errors } = buildCase(injection, state)
    expect(data.sweep).toEqual({ 'process.fill_time': [0.25, 0.5, 1] })
    expect(Object.keys(errors)).toEqual(['sweep.1', 'sweep.2'])
  })
})

describe('stateFromCase', () => {
  it('es la inversa de buildCase', () => {
    const data = {
      type: 'injection',
      name: 'placa',
      material: { file: 'X', rho: 900 },
      geometry: { nx: 60 },
      process: { fill_time: 0.2, thermal: false, shear_rates: [10, 100] },
      sweep: { fill_time: [0.25, 0.5] },
    }
    const state = stateFromCase(injection, data)
    expect(state.values.process.shear_rates).toBe('10, 100')
    expect(state.values.process.thermal).toBe(false)
    expect(state.values.geometry.length).toBe('0.1') // lo que falta, por defecto
    expect(state.sweep).toEqual([{ key: 'fill_time', values: '0.25, 0.5' }])
    expect(buildCase(injection, state).data).toEqual(data)
  })

  it('ignora secciones y claves que el tipo no conoce', () => {
    const state = stateFromCase(injection, { type: 'injection', extra: { a: 1 }, process: { fill_time: 1, otra: 2 } })
    expect(state.values.process.fill_time).toBe('1')
    expect('otra' in state.values.process).toBe(false)
  })
})

describe('sweepable', () => {
  it('lista los campos numéricos con su sección', () => {
    expect(sweepable(injection)).toEqual(['geometry.length', 'geometry.nx', 'process.fill_time', 'process.T_melt'])
  })
})

describe('toToml', () => {
  it('escribe un TOML que lee femsim', () => {
    const text = toToml({
      type: 'injection',
      name: 'placa',
      material: { file: 'X' },
      process: { fill_time: 1, thermal: false, shear_rates: [10, 100], T_melt: 2.3e-7 },
      sweep: { 'process.fill_time': [0.25, 0.5] },
    })
    expect(text).toBe(
      [
        'type = "injection"',
        'name = "placa"',
        '',
        '[material]',
        'file = "X"',
        '',
        '[process]',
        'fill_time = 1',
        'thermal = false',
        'shear_rates = [10, 100]',
        'T_melt = 2.3e-7',
        '',
        '[sweep]',
        '"process.fill_time" = [0.25, 0.5]',
        '',
      ].join('\n'),
    )
  })
})
