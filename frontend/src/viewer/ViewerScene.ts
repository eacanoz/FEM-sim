// La escena three.js del visor, aparte de React: la superficie coloreada por vértice, el contorno de los elementos, la cámara (ortográfica y
// sin giro en 2D; en perspectiva con órbita en 3D) y la lectura del valor bajo el cursor. Se dibuja bajo demanda, sin bucle continuo.

import * as THREE from 'three'
import { OrbitControls } from 'three/addons/controls/OrbitControls.js'
import { LineMaterial } from 'three/addons/lines/LineMaterial.js'
import { LineSegments2 } from 'three/addons/lines/LineSegments2.js'
import { LineSegmentsGeometry } from 'three/addons/lines/LineSegmentsGeometry.js'
import type { Geometry } from '../meshData'

export interface Probe {
  index: number // vértice más cercano al punto
  value: number // valor del campo interpolado en el punto
  point: [number, number, number]
}

export interface BoundaryGroup {
  name: string
  edges: Uint32Array // pares de índices de puntos (segmentos)
  color: string
}

interface DrawnBoundary {
  name: string
  object: LineSegments2
  segments: Float32Array // x1, y1, x2, y2 de cada segmento, para encontrar el más cercano al cursor
}

export class ViewerScene {
  private renderer: THREE.WebGLRenderer
  private scene = new THREE.Scene()
  private perspective = new THREE.PerspectiveCamera(40, 1, 0.01, 1e6)
  private orthographic = new THREE.OrthographicCamera(-1, 1, 1, -1, -1e6, 1e6)
  private camera: THREE.Camera = this.orthographic
  private controls: OrbitControls
  private mesh: THREE.Mesh | null = null
  private outline: THREE.LineSegments | null = null
  private geometry: Geometry | null = null
  private raycaster = new THREE.Raycaster()
  private pending = 0
  private width = 1
  private height = 1
  private values: Float32Array | null = null
  private boundaries: DrawnBoundary[] = []
  private lift = 0 // lo que se adelantan los bordes respecto a la malla, para que no se mezclen en profundidad

  constructor(private canvas: HTMLCanvasElement) {
    this.renderer = new THREE.WebGLRenderer({ canvas, antialias: true, alpha: true, preserveDrawingBuffer: true })
    this.renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2))
    this.controls = new OrbitControls(this.camera, canvas)
    this.controls.addEventListener('change', this.requestRender)
    this.scene.add(new THREE.AmbientLight(0xffffff, 1.1))
    const light = new THREE.DirectionalLight(0xffffff, 1.6)
    light.position.set(0.4, 0.6, 1) // fija respecto a la cámara (se añade a ella)
    this.perspective.add(light)
    this.scene.add(this.perspective)
  }

  readonly requestRender = () => {
    if (this.pending) return
    this.pending = requestAnimationFrame(() => {
      this.pending = 0
      this.renderer.render(this.scene, this.camera)
    })
  }

  resize(width: number, height: number) {
    this.width = Math.max(1, width)
    this.height = Math.max(1, height)
    this.renderer.setSize(this.width, this.height, false)
    this.perspective.aspect = this.width / this.height
    this.perspective.updateProjectionMatrix()
    for (const b of this.boundaries) (b.object.material as LineMaterial).resolution.set(this.width, this.height)
    if (this.geometry?.dim === 2) this.fit()
    else this.requestRender()
  }

  /** Cambia la malla (puntos, triángulos y contorno). Los colores se dan después con setColors. */
  setGeometry(g: Geometry) {
    this.clear()
    this.clearBoundaries()
    this.geometry = g
    const geometry = new THREE.BufferGeometry()
    geometry.setAttribute('position', new THREE.BufferAttribute(g.points, 3))
    geometry.setAttribute('color', new THREE.BufferAttribute(new Float32Array(g.points.length).fill(0.6), 3))
    geometry.setIndex(new THREE.BufferAttribute(g.triangles, 1))
    if (g.dim === 3) geometry.computeVertexNormals()

    const material =
      g.dim === 3
        ? new THREE.MeshLambertMaterial({ vertexColors: true, side: THREE.DoubleSide, polygonOffset: true, polygonOffsetFactor: 1, polygonOffsetUnits: 1 })
        : new THREE.MeshBasicMaterial({ vertexColors: true, side: THREE.DoubleSide, polygonOffset: true, polygonOffsetFactor: 1, polygonOffsetUnits: 1 })
    this.mesh = new THREE.Mesh(geometry, material)
    this.scene.add(this.mesh)

    const lines = new THREE.BufferGeometry()
    lines.setAttribute('position', new THREE.BufferAttribute(g.points, 3))
    lines.setIndex(new THREE.BufferAttribute(g.edges, 1))
    this.outline = new THREE.LineSegments(lines, new THREE.LineBasicMaterial({ color: 0x000000, transparent: true, opacity: 0.35 }))
    this.outline.visible = false
    this.scene.add(this.outline)

    this.setupCamera(g.dim)
    this.fit()
  }

  private clear() {
    for (const object of [this.mesh, this.outline]) {
      if (!object) continue
      this.scene.remove(object)
      object.geometry.dispose()
      ;(object.material as THREE.Material).dispose()
    }
    this.mesh = this.outline = null
  }

  private setupCamera(dim: 2 | 3) {
    this.camera = dim === 2 ? this.orthographic : this.perspective
    this.controls.dispose()
    this.controls = new OrbitControls(this.camera, this.canvas)
    this.controls.addEventListener('change', this.requestRender)
    if (dim === 2) {
      this.controls.enableRotate = false
      this.controls.screenSpacePanning = true
      this.controls.mouseButtons = { LEFT: THREE.MOUSE.PAN, MIDDLE: THREE.MOUSE.DOLLY, RIGHT: THREE.MOUSE.PAN }
      this.controls.touches = { ONE: THREE.TOUCH.PAN, TWO: THREE.TOUCH.DOLLY_PAN }
    }
  }

  setColors(colors: Float32Array) {
    const attribute = this.mesh?.geometry.getAttribute('color') as THREE.BufferAttribute | undefined
    if (!attribute) return
    attribute.array.set(colors.subarray(0, attribute.array.length))
    attribute.needsUpdate = true
    this.requestRender()
  }

  /** Los valores que `probe` interpola (el campo que se está viendo). */
  setValues(values: Float32Array | null) {
    this.values = values
  }

  setOutline(visible: boolean) {
    if (this.outline) this.outline.visible = visible
    this.requestRender()
  }

  /** Encuadra la malla entera: vista cenital en 2D, isométrica en 3D. */
  fit() {
    const g = this.geometry
    if (!g) return
    const [lo, hi] = g.bounds
    const center = new THREE.Vector3((lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2, (lo[2] + hi[2]) / 2)
    const size = new THREE.Vector3(hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2])

    if (g.dim === 2) {
      const aspect = this.width / this.height
      const half = Math.max(size.y / 2, size.x / 2 / aspect, 1e-12) * 1.08
      this.orthographic.left = -half * aspect
      this.orthographic.right = half * aspect
      this.orthographic.top = half
      this.orthographic.bottom = -half
      const s = Math.max(size.x, size.y, 1e-12)
      this.lift = s * 1e-3
      this.orthographic.zoom = 1
      this.orthographic.up.set(0, 1, 0)
      this.orthographic.near = s * 0.1 // el rango de profundidad es corto: los bordes (adelantados 1e-3 s) se ven delante de la malla
      this.orthographic.far = s * 4
      this.orthographic.position.set(center.x, center.y, center.z + s * 2)
      this.orthographic.updateProjectionMatrix()
      this.controls.target.copy(center)
    } else {
      const radius = Math.max(size.length() / 2, 1e-12)
      const distance = (radius / Math.sin((this.perspective.fov * Math.PI) / 360)) * 1.05
      this.perspective.up.set(0, 0, 1)
      this.perspective.position.copy(center).add(new THREE.Vector3(1, -1.2, 0.9).normalize().multiplyScalar(distance))
      this.perspective.near = distance / 1000
      this.perspective.far = distance * 100
      this.perspective.updateProjectionMatrix()
      this.controls.target.copy(center)
    }
    this.controls.update()
    this.requestRender()
  }

  /** Dibuja los bordes con nombre como líneas gruesas de color sobre la malla (2D). Sustituye a los anteriores. */
  setBoundaries(groups: BoundaryGroup[]) {
    this.clearBoundaries()
    const g = this.geometry
    if (!g) return
    for (const group of groups) {
      const segments = new Float32Array((group.edges.length / 2) * 4)
      const positions = new Float32Array(group.edges.length * 3)
      group.edges.forEach((index, i) => {
        positions.set(g.points.subarray(3 * index, 3 * index + 3), 3 * i)
        segments[2 * i] = g.points[3 * index] // el extremo i % 2 del segmento i >> 1 ocupa [2 i, 2 i + 1]
        segments[2 * i + 1] = g.points[3 * index + 1]
      })
      const geometry = new LineSegmentsGeometry()
      geometry.setPositions(positions)
      const material = new LineMaterial({ color: new THREE.Color(group.color), linewidth: 3, transparent: true })
      material.resolution.set(this.width, this.height)
      const object = new LineSegments2(geometry, material)
      object.position.z = this.lift
      this.scene.add(object)
      this.boundaries.push({ name: group.name, object, segments })
    }
    this.requestRender()
  }

  /** Resalta un borde (más grueso) y atenúa los demás; null los deja todos iguales. */
  highlightBoundary(name: string | null) {
    for (const b of this.boundaries) {
      const material = b.object.material as LineMaterial
      material.linewidth = name === null ? 3 : b.name === name ? 7 : 2
      material.opacity = name === null || b.name === name ? 1 : 0.4
    }
    this.requestRender()
  }

  private clearBoundaries() {
    for (const b of this.boundaries) {
      this.scene.remove(b.object)
      b.object.geometry.dispose()
      ;(b.object.material as THREE.Material).dispose()
    }
    this.boundaries = []
  }

  /** El borde más cercano al cursor (coordenadas de cliente) a menos de `tolerance` píxeles; null si no hay ninguno. Solo 2D. */
  pickBoundary(clientX: number, clientY: number, tolerance = 10): string | null {
    if (this.geometry?.dim !== 2 || !this.boundaries.length) return null
    const box = this.canvas.getBoundingClientRect()
    this.camera.updateMatrixWorld()
    const world = new THREE.Vector3(((clientX - box.left) / box.width) * 2 - 1, -((clientY - box.top) / box.height) * 2 + 1, 0).unproject(this.camera)
    const perPixel = (this.orthographic.top - this.orthographic.bottom) / this.orthographic.zoom / this.height
    let best: string | null = null
    let bestDistance = tolerance * perPixel
    for (const b of this.boundaries) {
      for (let i = 0; i < b.segments.length; i += 4) {
        const [ax, ay, bx, by] = [b.segments[i], b.segments[i + 1], b.segments[i + 2], b.segments[i + 3]]
        const dx = bx - ax
        const dy = by - ay
        const t = Math.max(0, Math.min(1, ((world.x - ax) * dx + (world.y - ay) * dy) / (dx * dx + dy * dy || 1)))
        const d = Math.hypot(world.x - (ax + t * dx), world.y - (ay + t * dy))
        if (d < bestDistance) {
          bestDistance = d
          best = b.name
        }
      }
    }
    return best
  }

  /** Valor del campo bajo el cursor (coordenadas de cliente), interpolado en el triángulo; null si no hay malla ahí. */
  probe(clientX: number, clientY: number): Probe | null {
    if (!this.mesh || !this.values) return null
    const box = this.canvas.getBoundingClientRect()
    const pointer = new THREE.Vector2(((clientX - box.left) / box.width) * 2 - 1, -((clientY - box.top) / box.height) * 2 + 1)
    this.camera.updateMatrixWorld()
    this.raycaster.setFromCamera(pointer, this.camera)
    const hit = this.raycaster.intersectObject(this.mesh, false)[0]
    if (!hit?.face) return null

    const position = (this.mesh.geometry.getAttribute('position') as THREE.BufferAttribute)
    const vertex = (i: number) => new THREE.Vector3().fromBufferAttribute(position, i)
    const { a, b, c } = hit.face
    const weights = new THREE.Vector3()
    THREE.Triangle.getBarycoord(hit.point, vertex(a), vertex(b), vertex(c), weights)
    const v = [this.values[a], this.values[b], this.values[c]]
    const value = weights.x * v[0] + weights.y * v[1] + weights.z * v[2]
    const nearest = [a, b, c][weights.toArray().indexOf(Math.max(weights.x, weights.y, weights.z))]

    return { index: nearest, value, point: [hit.point.x, hit.point.y, hit.point.z] }
  }

  /** PNG de lo que se ve. */
  snapshot(): string {
    this.renderer.render(this.scene, this.camera)
    return this.canvas.toDataURL('image/png')
  }

  dispose() {
    if (this.pending) cancelAnimationFrame(this.pending)
    this.controls.dispose()
    this.clear()
    this.clearBoundaries()
    this.renderer.dispose()
  }
}
