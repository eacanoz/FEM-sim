import { describe, expect, it } from 'vitest'
import { toToml } from '../caseModel'
import { buildGeometry, buildModelCase, initialBuilderState, newBc, shapeParams, staticBoundaries, stateFromModelCase, withPhysicsDefaults, withShapeDefaults } from './model'
import type { BuilderInfo } from './model'

// Lo que describe ModelBuilder.describe() (recortado a lo que el constructor usa).
const info: BuilderInfo = {
  shapes: [
    { name: 'rectangle', title: 'Rectángulo', doc: '', params: { width: 1.0, height: 0.5 }, boundaries: ['left', 'right', 'bottom', 'top'] },
    { name: 'rectangle_with_hole', title: 'Placa con orificio', doc: '', params: { width: 1.0, height: 1.0, hole_radius: 0.2, hole_x: null, hole_y: null }, boundaries: ['left', 'right', 'bottom', 'top', 'hole'] },
  ],
  physics: [
    {
      name: 'heat', title: 'Calor', doc: '', material: { k: 1.0, rho: 1000.0, Cp: 1000.0 }, settings: { source: 0.0, initial: 20.0 }, fields: ['T'], transient: true,
      bc_types: [
        { name: 'temperature', title: 'Temperatura', params: { value: null } },
        { name: 'convection', title: 'Convección', params: { h: null, T_ext: null } },
      ],
    },
    {
      name: 'flow', title: 'Flujo', doc: '', material: { mu: 1.0, rho: 1000.0 }, settings: { inertia: false }, fields: ['u', 'p'], transient: false,
      bc_types: [
        { name: 'no_slip', title: 'Pared', params: {} },
        { name: 'outlet', title: 'Salida', params: { p: 0.0 } },
      ],
    },
  ],
  study: { kind: 'steady', total_time: 10.0, time_step: 0.1, theta: 1.0 },
  elements: ['triangles', 'quadrilaterals'],
  geometry_defaults: { shape: 'rectangle', file: null, mesh_size: 0.05, elements: 'triangles' },
}

describe('estado inicial', () => {
  it('parte de la primera forma y física con sus valores por defecto', () => {
    const s = initialBuilderState(info)
    expect(s.shape).toBe('rectangle')
    expect(s.geometry).toEqual({ mesh_size: '0.05', width: '1', height: '0.5' })
    expect(s.material).toEqual({ k: '1', rho: '1000', Cp: '1000' })
    expect(s.settings).toEqual({ source: '0', initial: '20' })
    expect(s.bcs).toEqual([])
    expect(staticBoundaries(info, s)).toEqual(['left', 'right', 'bottom', 'top'])
    expect(shapeParams(info, s)).toEqual(['width', 'height'])
  })

  it('cambiar de forma o de física añade sus valores sin perder lo escrito', () => {
    let s = initialBuilderState(info)
    s.geometry.width = '2'
    s = withShapeDefaults({ ...s, shape: 'rectangle_with_hole' }, info)
    expect(s.geometry.width).toBe('2') // lo ya escrito se conserva
    expect(s.geometry.hole_radius).toBe('0.2')
    expect(s.geometry.hole_x).toBe('') // opcional
    s = withPhysicsDefaults({ ...s, physics: 'flow' }, info)
    expect(s.material.mu).toBe('1')
    expect(s.settings.inertia).toBe(false)
  })

  it('una condición nueva trae los valores por defecto de su tipo', () => {
    expect(newBc(info, 'heat', 'left')).toEqual({ boundary: 'left', type: 'temperature', params: { value: '' } })
    expect(newBc(info, 'heat', 'top', 'convection').params).toEqual({ h: '', T_ext: '' })
    expect(newBc(info, 'flow', 'right', 'outlet').params).toEqual({ p: '0' })
    expect(newBc(info, 'flow', 'left', 'no_slip').params).toEqual({})
  })
})

describe('buildModelCase', () => {
  it('arma el caso con la geometría, el material, la física y las condiciones', () => {
    const s = initialBuilderState(info)
    s.name = ' barra '
    s.geometry.width = '2'
    s.material.k = '3'
    s.bcs = [
      { boundary: 'left', type: 'temperature', params: { value: '100' } },
      { boundary: 'right', type: 'convection', params: { h: '10', T_ext: '25' } },
    ]
    const { data, errors } = buildModelCase(info, s)
    expect(errors).toEqual({})
    expect(buildModelCase(info, { ...s, name: '  ' }).data.name).toBe('modelo') // sin nombre: el de siempre
    expect(data).toEqual({
      type: 'model',
      name: 'barra',
      geometry: { shape: 'rectangle', mesh_size: 0.05, width: 2, height: 0.5 },
      material: { k: 3, rho: 1000, Cp: 1000 },
      physics: { kind: 'heat', source: 0, initial: 20 },
      bc: [
        { boundary: 'left', type: 'temperature', value: 100 },
        { boundary: 'right', type: 'convection', h: 10, T_ext: 25 },
      ],
    })
  })

  it('el estudio transitorio solo si la física lo admite', () => {
    const s = initialBuilderState(info)
    s.study = { kind: 'transient', total_time: '5', time_step: '0.5', theta: '0.5' }
    expect(buildModelCase(info, s).data.study).toEqual({ kind: 'transient', total_time: 5, time_step: 0.5, theta: 0.5 })
    expect(buildModelCase(info, { ...s, physics: 'flow', material: { mu: '1', rho: '1' }, settings: { inertia: true } }).data.study).toBeUndefined()
  })

  it('los parámetros opcionales vacíos no se escriben y los booleanos sí', () => {
    let s = withShapeDefaults({ ...initialBuilderState(info), shape: 'rectangle_with_hole' }, info)
    expect(buildModelCase(info, s).data.geometry).toEqual({ shape: 'rectangle_with_hole', mesh_size: 0.05, width: 1, height: 0.5, hole_radius: 0.2 })
    s = withPhysicsDefaults({ ...s, physics: 'flow' }, info)
    expect((buildModelCase(info, s).data.physics as Record<string, unknown>).inertia).toBe(false)
  })

  it('señala los campos con texto inválido o sin valor, con su posición', () => {
    const s = initialBuilderState(info)
    s.geometry.width = 'ancho'
    s.material.k = ''
    s.settings.initial = '1,2,3'
    s.bcs = [
      { boundary: 'left', type: 'temperature', params: { value: '' } },
      { boundary: '', type: 'convection', params: { h: '5', T_ext: 'frio' } },
    ]
    const { errors } = buildModelCase(info, s)
    expect(Object.keys(errors).sort()).toEqual(['bc.0.value', 'bc.1.T_ext', 'bc.1.boundary', 'geometry.width', 'material.k', 'physics.initial'])
  })

  it('la geometría sola, para la previsualización; un archivo pide su nombre', () => {
    const s = initialBuilderState(info)
    expect(buildGeometry(info, s).geometry).toEqual({ shape: 'rectangle', mesh_size: 0.05, width: 1, height: 0.5 })
    const file = buildGeometry(info, { ...s, shape: 'file', elements: 'quadrilaterals' })
    expect(file.errors['geometry.file']).toBeDefined()
    expect(file.geometry).toMatchObject({ shape: 'file', elements: 'quadrilaterals', mesh_size: 0.05 })
    expect(buildGeometry(info, { ...s, shape: 'file', file: 'a.msh' }).errors).toEqual({})
    expect(staticBoundaries(info, { ...s, shape: 'file' })).toBeNull()
  })
})

describe('stateFromModelCase', () => {
  it('es la inversa de buildModelCase', () => {
    const s = initialBuilderState(info)
    s.name = 'placa'
    s.shape = 'rectangle_with_hole'
    s.geometry = { mesh_size: '0.1', width: '2', height: '1', hole_radius: '0.3', hole_x: '0.5', hole_y: '' }
    s.elements = 'quadrilaterals'
    s.material = { k: '5', rho: '7800', Cp: '500' }
    s.settings = { source: '100', initial: '30' }
    s.study = { kind: 'transient', total_time: '20', time_step: '1', theta: '0.5' }
    s.bcs = [
      { boundary: 'hole', type: 'temperature', params: { value: '150' } },
      { boundary: 'left', type: 'convection', params: { h: '10', T_ext: '25' } },
    ]
    const built = buildModelCase(info, s)
    expect(built.errors).toEqual({})
    const back = stateFromModelCase(info, built.data)
    expect(back).toEqual(s)
    expect(buildModelCase(info, back).data).toEqual(built.data)
  })

  it('un caso con lo mínimo se completa con los valores por defecto; lo desconocido se ignora', () => {
    const s = stateFromModelCase(info, {
      type: 'model',
      geometry: { shape: 'rectangle', otra: 1 },
      physics: { kind: 'plasma' },
      extra: { a: 1 },
      bc: [{ boundary: 'left', type: 'temperature', value: 5 }, 7],
    })
    expect(s.shape).toBe('rectangle')
    expect(s.physics).toBe('heat') // una física desconocida cae a la primera
    expect(s.geometry.width).toBe('1')
    expect(s.bcs).toEqual([{ boundary: 'left', type: 'temperature', params: { value: '5' } }])
  })

  it('una forma de archivo conserva su nombre', () => {
    const s = stateFromModelCase(info, { type: 'model', geometry: { shape: 'file', file: 'a.msh' } })
    expect(s.shape).toBe('file')
    expect(s.file).toBe('a.msh')
  })
})

describe('toToml con condiciones', () => {
  it('escribe cada condición como una tabla [[bc]] al final', () => {
    const s = initialBuilderState(info)
    s.name = 'barra'
    s.bcs = [
      { boundary: 'left', type: 'temperature', params: { value: '100' } },
      { boundary: 'right', type: 'convection', params: { h: '10', T_ext: '25' } },
    ]
    const text = toToml(buildModelCase(info, s).data)
    expect(text).toBe(
      [
        'type = "model"',
        'name = "barra"',
        '',
        '[geometry]',
        'shape = "rectangle"',
        'mesh_size = 0.05',
        'width = 1',
        'height = 0.5',
        '',
        '[material]',
        'k = 1',
        'rho = 1000',
        'Cp = 1000',
        '',
        '[physics]',
        'kind = "heat"',
        'source = 0',
        'initial = 20',
        '',
        '[[bc]]',
        'boundary = "left"',
        'type = "temperature"',
        'value = 100',
        '',
        '[[bc]]',
        'boundary = "right"',
        'type = "convection"',
        'h = 10',
        'T_ext = 25',
        '',
      ].join('\n'),
    )
  })
})
