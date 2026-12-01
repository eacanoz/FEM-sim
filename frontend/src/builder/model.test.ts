import { describe, expect, it } from 'vitest'
import { toToml } from '../caseModel'
import {
  buildGeometry, buildModelCase, canBeAxisymmetric, initialBuilderState, newBc, shapeParams, staticBoundaries, stateFromModelCase, visibleSettings,
  withMaterialFile, withPhysics, withShapeDefaults,
} from './model'
import type { BuilderInfo } from './model'

// Lo que describe ModelBuilder.describe() (recortado a lo que el constructor usa).
const info: BuilderInfo = {
  shapes: [
    { name: 'rectangle', title: 'Rectángulo', doc: '', params: { width: 1.0, height: 0.5 }, boundaries: ['left', 'right', 'bottom', 'top'], axisymmetric: true },
    {
      name: 'rectangle_with_hole', title: 'Placa con orificio', doc: '', params: { width: 1.0, height: 1.0, hole_radius: 0.2, hole_x: null, hole_y: null },
      boundaries: ['left', 'right', 'bottom', 'top', 'hole'], axisymmetric: false,
    },
  ],
  physics: [
    {
      name: 'heat', title: 'Calor', doc: '', material: { k: 1.0, rho: 1000.0, Cp: 1000.0 }, settings: { source: 0.0, initial: 20.0 }, fields: ['T'],
      transient: true, uses_law: false,
      bc_types: [
        { name: 'temperature', title: 'Temperatura', params: { value: null } },
        { name: 'convection', title: 'Convección', params: { h: null, T_ext: null } },
      ],
    },
    {
      name: 'flow', title: 'Flujo', doc: '', material: { mu: 1.0, rho: 1000.0 }, settings: { inertia: false, temperature: 230.0 }, fields: ['u', 'p'],
      transient: false, uses_law: true,
      bc_types: [
        { name: 'no_slip', title: 'Pared', params: {} },
        { name: 'inlet_flow', title: 'Entrada con caudal', params: { q: null } },
        { name: 'outlet', title: 'Salida', params: { p: 0.0 } },
      ],
    },
    {
      name: 'flow_heat', title: 'Flujo con calor', doc: '', material: { mu: 1.0, rho: 1000.0, Cp: 1000.0, k: 1.0 },
      settings: { inertia: false, viscous_heating: true, source: 0.0, initial: 230.0 }, fields: ['u', 'p', 'T'], transient: false, uses_law: true,
      bc_types: [
        { name: 'inlet_flow', title: 'Entrada con caudal', params: { q: null } },
        { name: 'temperature', title: 'Temperatura', params: { value: null } },
      ],
    },
  ],
  study: { kind: 'steady', total_time: 10.0, time_step: 0.1, theta: 1.0 },
  elements: ['triangles', 'quadrilaterals'],
  geometry_defaults: { shape: 'rectangle', file: null, mesh_size: 0.05, elements: 'triangles', axisymmetric: false },
}

describe('estado inicial', () => {
  it('parte de la primera forma y física con sus valores por defecto', () => {
    const s = initialBuilderState(info)
    expect(s.shape).toBe('rectangle')
    expect(s.geometry).toEqual({ mesh_size: '0.05', width: '1', height: '0.5' })
    expect(s.material).toEqual({ k: '1', rho: '1000', Cp: '1000' })
    expect(s.settings).toEqual({ source: '0', initial: '20' })
    expect(s.materialFile).toBe('')
    expect(s.axisymmetric).toBe(false)
    expect(s.bcs).toEqual([])
    expect(staticBoundaries(info, s)).toEqual(['left', 'right', 'bottom', 'top'])
    expect(shapeParams(info, s)).toEqual(['width', 'height'])
  })

  it('cambiar de forma añade sus valores sin perder lo escrito, y quita la axisimetría si la forma no la admite', () => {
    let s = initialBuilderState(info)
    s.geometry.width = '2'
    s.axisymmetric = true
    expect(withShapeDefaults({ ...s, shape: 'rectangle' }, info).axisymmetric).toBe(true)
    s = withShapeDefaults({ ...s, shape: 'rectangle_with_hole' }, info)
    expect(s.geometry.width).toBe('2') // lo ya escrito se conserva
    expect(s.geometry.hole_radius).toBe('0.2')
    expect(s.geometry.hole_x).toBe('') // opcional
    expect(s.axisymmetric).toBe(false)
    expect(canBeAxisymmetric(info, 'rectangle')).toBe(true)
    expect(canBeAxisymmetric(info, 'rectangle_with_hole')).toBe(false)
    expect(canBeAxisymmetric(info, 'file')).toBe(true) // lo comprueba el servidor al leerlo
  })

  it('cada física trae sus ajustes por defecto; las condiciones pasan al primer tipo de la nueva', () => {
    let s = initialBuilderState(info)
    s.settings.initial = '50'
    s.bcs = [{ boundary: 'left', type: 'convection', params: { h: '5', T_ext: '20' } }]
    s = withPhysics(s, info, 'flow_heat')
    expect(s.settings).toEqual({ inertia: false, viscous_heating: true, source: '0', initial: '230' }) // los de flow_heat, no los de calor
    expect(s.material).toEqual({ mu: '1', rho: '1000', Cp: '1000', k: '1' })
    expect(s.bcs).toEqual([{ boundary: 'left', type: 'inlet_flow', params: { q: '' } }])
    expect(withPhysics(s, info, 'flow').study.kind).toBe('steady') // sin estudio transitorio
    expect(withPhysics({ ...s, study: { ...s.study, kind: 'transient' } }, info, 'heat').study.kind).toBe('transient')
  })

  it('una condición nueva trae los valores por defecto de su tipo', () => {
    expect(newBc(info, 'heat', 'left')).toEqual({ boundary: 'left', type: 'temperature', params: { value: '' } })
    expect(newBc(info, 'heat', 'top', 'convection').params).toEqual({ h: '', T_ext: '' })
    expect(newBc(info, 'flow', 'right', 'outlet').params).toEqual({ p: '0' })
    expect(newBc(info, 'flow', 'left', 'no_slip').params).toEqual({})
    expect(newBc(info, 'flow', 'left', 'inlet_flow').params).toEqual({ q: '' })
  })
})

describe('material de biblioteca', () => {
  it('con archivo las propiedades quedan vacías (valen las suyas) y sin él vuelven a sus valores por defecto', () => {
    let s = withPhysics(initialBuilderState(info), info, 'flow_heat')
    s = withMaterialFile(s, info, 'POLYFORT')
    expect(s.materialFile).toBe('POLYFORT')
    expect(s.material).toEqual({ mu: '', rho: '', Cp: '', k: '' })
    s = withMaterialFile(s, info, '')
    expect(s.material).toEqual({ mu: '1', rho: '1000', Cp: '1000', k: '1' })
  })

  it('el archivo se escribe en el caso y solo lo que el usuario sobreescribe', () => {
    let s = withMaterialFile(withPhysics(initialBuilderState(info), info, 'flow_heat'), info, 'POLYFORT')
    s.material.k = '0.3'
    s.bcs = [{ boundary: 'left', type: 'temperature', params: { value: '230' } }]
    const { data, errors } = buildModelCase(info, s)
    expect(errors).toEqual({})
    expect(data.material).toEqual({ file: 'POLYFORT', k: 0.3 })
    expect((data.physics as Record<string, unknown>).viscous_heating).toBe(true)
  })

  it('sin archivo las propiedades son obligatorias; con archivo, no', () => {
    const s = initialBuilderState(info)
    s.material.k = ''
    expect(buildModelCase(info, s).errors['material.k']).toBeDefined()
    expect(buildModelCase(info, { ...s, materialFile: 'POLYFORT' }).errors['material.k']).toBeUndefined()
  })

  it('la temperatura de la ley solo cuenta con un material de biblioteca', () => {
    let s = withPhysics(initialBuilderState(info), info, 'flow')
    expect(visibleSettings(info, s)).toEqual(['inertia'])
    expect((buildModelCase(info, s).data.physics as Record<string, unknown>).temperature).toBeUndefined()
    s = withMaterialFile(s, info, 'POLYFORT')
    expect(visibleSettings(info, s)).toEqual(['inertia', 'temperature'])
    expect((buildModelCase(info, s).data.physics as Record<string, unknown>).temperature).toBe(230)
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

  it('la geometría axisimétrica se escribe solo si está activa y la forma la admite', () => {
    const s = initialBuilderState(info)
    expect(buildGeometry(info, s).geometry.axisymmetric).toBeUndefined()
    expect(buildGeometry(info, { ...s, axisymmetric: true }).geometry.axisymmetric).toBe(true)
    expect(buildGeometry(info, { ...s, axisymmetric: true, shape: 'rectangle_with_hole' }).geometry.axisymmetric).toBeUndefined()
  })

  it('el estudio transitorio solo si la física lo admite', () => {
    const s = initialBuilderState(info)
    s.study = { kind: 'transient', total_time: '5', time_step: '0.5', theta: '0.5' }
    expect(buildModelCase(info, s).data.study).toEqual({ kind: 'transient', total_time: 5, time_step: 0.5, theta: 0.5 })
    expect(buildModelCase(info, withPhysics(s, info, 'flow')).data.study).toBeUndefined()
  })

  it('los parámetros opcionales vacíos no se escriben y los booleanos sí', () => {
    let s = withShapeDefaults({ ...initialBuilderState(info), shape: 'rectangle_with_hole' }, info)
    expect(buildModelCase(info, s).data.geometry).toEqual({ shape: 'rectangle_with_hole', mesh_size: 0.05, width: 1, height: 0.5, hole_radius: 0.2 })
    s = withPhysics(s, info, 'flow')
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
    let s = withPhysics(initialBuilderState(info), info, 'flow_heat')
    s = withMaterialFile(s, info, 'POLYFORT')
    s.name = 'dado'
    s.shape = 'rectangle'
    s.geometry = { mesh_size: '0.1', width: '2', height: '1' }
    s.axisymmetric = true
    s.elements = 'quadrilaterals'
    s.material.k = '0.5'
    s.settings = { inertia: false, viscous_heating: false, source: '10', initial: '250' }
    s.bcs = [
      { boundary: 'left', type: 'inlet_flow', params: { q: '0.0001' } },
      { boundary: 'left', type: 'temperature', params: { value: '230' } },
    ]
    const built = buildModelCase(info, s)
    expect(built.errors).toEqual({})
    const back = stateFromModelCase(info, built.data)
    expect(back).toEqual(s)
    expect(buildModelCase(info, back).data).toEqual(built.data)
  })

  it('un caso sin material de biblioteca conserva sus propiedades', () => {
    let s = initialBuilderState(info)
    s.name = 'placa'
    s.shape = 'rectangle_with_hole'
    s = withShapeDefaults(s, info)
    s.geometry = { mesh_size: '0.1', width: '2', height: '1', hole_radius: '0.3', hole_x: '0.5', hole_y: '' }
    s.material = { k: '5', rho: '7800', Cp: '500' }
    s.settings = { source: '100', initial: '30' }
    s.study = { kind: 'transient', total_time: '20', time_step: '1', theta: '0.5' }
    s.bcs = [{ boundary: 'hole', type: 'temperature', params: { value: '150' } }]
    const built = buildModelCase(info, s)
    expect(built.errors).toEqual({})
    expect(stateFromModelCase(info, built.data)).toEqual(s)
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

  it('un TOML que deja un ajuste en blanco (null) usa el de su física', () => {
    const s = stateFromModelCase(info, { type: 'model', physics: { kind: 'flow_heat', initial: null }, material: { file: 'POLYFORT' } })
    expect(s.settings.initial).toBe('230')
    expect(s.materialFile).toBe('POLYFORT')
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
