## Car bodies for the display (GUI only, never simulation state): a loft of rounded
## cross-sections along the car instead of a side profile extruded across the width.
## The sections follow the side silhouette (bumper, bonnet, windscreen, roof, rear
## window, boot), round their corners, narrow above the waistline (tumblehome), narrow
## towards the bumpers in plan, and rise over the wheel arches, so the wheels show.
## Surfaces of the mesh: 0 paint, 1 glass (the greenhouse above the waistline, the roof
## panel and the pillars left in paint), 2 trim (the lower band: bumpers and sills).
## Axes: x forward, y up, z across (centred on `zc`).
extends RefCounted

const STATIONS := 64          # sections along the car
const AROUND := 28            # points around a section
const SQUIRCLE := 5.0         # section corner shape (2: ellipse, large: rectangle)
const TUMBLEHOME := 0.17      # the roof's half width is this much narrower than the body's
const END_WIDTH := 0.86       # plan width at the bumpers (rounded corners in between)
const END_ROUND := 0.45       # [m] over this length from each end
const TRIM_BAND := 0.13       # [m] the lower trim band above the body's bottom
const PAINT := 0
const GLASS := 1
const TRIM := 2


## `spec`: x0, x1 (rear and front ends), width, zc, clearance (body bottom), top (side
## silhouette: PackedVector2Array of (x, y) from rear to front), belt (waistline height),
## glass (x range of the greenhouse: Vector2), roof (x range of the roof panel: Vector2),
## pillars (x of the B/C pillars: Array), axles (Array of x), arch (arch radius), wheel_y
## (wheel centre height).
static func build(spec: Dictionary) -> ArrayMesh:
	var x0 := float(spec.x0)
	var x1 := float(spec.x1)
	var hw0 := float(spec.width) / 2.0
	var zc := float(spec.get("zc", 0.0))
	var top: PackedVector2Array = spec.top
	var belt := float(spec.belt)
	var glass_x: Vector2 = spec.glass
	var roof_x: Vector2 = spec.roof
	var pillars: Array = spec.get("pillars", [])
	var roof_y := 0.0
	for p in top:
		roof_y = maxf(roof_y, p.y)
	# the sections
	var xs := PackedFloat32Array()
	var bottoms := PackedFloat32Array()
	var tops := PackedFloat32Array()
	for i in STATIONS + 1:
		var x := lerpf(x0, x1, float(i) / STATIONS)
		xs.append(x)
		tops.append(_outline(top, x))
		var b := float(spec.clearance)
		for ax in spec.get("axles", []):
			var dx := x - float(ax)
			var r := float(spec.arch)
			if absf(dx) < r:
				b = maxf(b, float(spec.wheel_y) + sqrt(r * r - dx * dx))
		bottoms.append(b)
	tops = _smooth(_smooth(tops))
	var rings: Array = []
	for i in xs.size():
		var x := xs[i]
		var lo := bottoms[i]
		var hi := maxf(tops[i], lo + 0.05)
		var e := minf(x - x0, x1 - x) / END_ROUND
		var plan := lerpf(END_WIDTH, 1.0, sqrt(clampf(e, 0.0, 1.0) * (2.0 - clampf(e, 0.0, 1.0))))
		var ring := PackedVector3Array()
		for k in AROUND:
			var a := TAU * float(k) / AROUND
			var c := cos(a)
			var s := sin(a)
			var u := signf(c) * pow(absf(c), 2.0 / SQUIRCLE)       # -1..1 across
			var v := signf(s) * pow(absf(s), 2.0 / SQUIRCLE)       # -1..1 up
			var y := lerpf(lo, hi, (v + 1.0) / 2.0)
			var t := clampf((y - belt) / maxf(roof_y - belt, 0.1), 0.0, 1.0)
			var hw := hw0 * plan * (1.0 - TUMBLEHOME * t)
			ring.append(Vector3(x, y, zc + u * hw))
		rings.append(ring)
	# smooth normals of the loft (across the paint / glass / trim seams): along x x around
	var normals: Array = []
	for i in rings.size():
		var nr := PackedVector3Array()
		var ra: PackedVector3Array = rings[maxi(i - 1, 0)]
		var rb: PackedVector3Array = rings[mini(i + 1, rings.size() - 1)]
		var rc: PackedVector3Array = rings[i]
		for k in AROUND:
			var along: Vector3 = rb[k] - ra[k]
			var around: Vector3 = rc[(k + 1) % AROUND] - rc[(k + AROUND - 1) % AROUND]
			var n := along.cross(around)      # +x cross up = +z: outward on the +z side
			nr.append(n.normalized() if n.length() > 1e-9 else Vector3.UP)
		normals.append(nr)
	# the surfaces
	var tools := [SurfaceTool.new(), SurfaceTool.new(), SurfaceTool.new()]
	for st in tools:
		st.begin(Mesh.PRIMITIVE_TRIANGLES)
	var used := [false, false, false]
	for i in xs.size() - 1:
		var ra: PackedVector3Array = rings[i]
		var rb: PackedVector3Array = rings[i + 1]
		var xm := (xs[i] + xs[i + 1]) / 2.0
		var lo := (bottoms[i] + bottoms[i + 1]) / 2.0
		for k in AROUND:
			var k2 := (k + 1) % AROUND
			var q := [ra[k], rb[k], rb[k2], ra[k2]]
			var qm: Vector3 = (ra[k] + rb[k] + rb[k2] + ra[k2]) / 4.0
			var ym := qm.y
			var surf := PAINT
			if ym < float(spec.clearance) + TRIM_BAND or ym < lo + 0.03:   # sills, bumpers, a thin arch lip
				surf = TRIM
			elif xm > glass_x.x and xm < glass_x.y and ym > belt + 0.015:
				# where the quad sits around the section: the top face (screens, roof) or the sides
				var up := sin(TAU * (float(k) + 0.5) / AROUND)
				var hi := (tops[i] + tops[i + 1]) / 2.0
				if up > 0.93:                       # top face: windscreen and rear window, the roof in paint
					surf = PAINT if xm > roof_x.x and xm < roof_x.y else GLASS
				elif up > 0.0 and ym < hi - 0.06:   # upper sides: side windows under a roof rail
					surf = GLASS
					for px in pillars:
						if absf(xm - float(px)) < 0.07:
							surf = PAINT
			var nq := [normals[i][k], normals[i + 1][k], normals[i + 1][k2], normals[i][k2]]
			_tri_n(tools[surf], [q[0], q[2], q[1]], [nq[0], nq[2], nq[1]])
			_tri_n(tools[surf], [q[0], q[3], q[2]], [nq[0], nq[3], nq[2]])
			used[surf] = true
	# the end caps (rear and front)
	for end in [0, xs.size() - 1]:
		var ring: PackedVector3Array = rings[end]
		var centre := Vector3.ZERO
		for p in ring:
			centre += p
		centre /= ring.size()
		for k in AROUND:
			var a: Vector3 = ring[k]
			var b: Vector3 = ring[(k + 1) % AROUND]
			var surf := TRIM if (a.y + b.y) / 2.0 < bottoms[end] + TRIM_BAND else PAINT
			var n := Vector3(-1, 0, 0) if end == 0 else Vector3(1, 0, 0)
			if end == 0:
				_tri_n(tools[surf], [centre, b, a], [n, n, n])
			else:
				_tri_n(tools[surf], [centre, a, b], [n, n, n])
			used[surf] = true
	var mesh := ArrayMesh.new()
	for s in 3:
		if not used[s]:      # keep the surface indices: an empty surface is one degenerate triangle
			_tri_n(tools[s], [Vector3.ZERO, Vector3.ZERO, Vector3.ZERO], [Vector3.UP, Vector3.UP, Vector3.UP])
		tools[s].commit(mesh)
	return mesh


## The passenger cars' bodies (`build` specs) between x0 (rear) and x1 (front): side silhouette, waistline, the
## greenhouse and roof panel, pillars, the wheel arches; the lamps' heights follow the
## silhouette at the bumpers.
static func spec(kind: String, x0: float, x1: float, W: float, H: float, axles: Array, r: float,
		zc := 0.0) -> Dictionary:
	var L := x1 - x0
	var top: PackedVector2Array
	var belt: float
	var glass: Vector2
	var roof: Vector2
	var pillars := []
	match kind:
		"kei":
			top = PackedVector2Array([Vector2(x0, 0.74), Vector2(x0 + 0.1, H - 0.05), Vector2(x0 + 0.3, H),
				Vector2(x1 - 0.9, H), Vector2(x1 - 0.42, 0.9), Vector2(x1 - 0.12, 0.8), Vector2(x1, 0.66)])
			belt = 0.88
			glass = Vector2(x0 + 0.05, x1 - 0.42)
			roof = Vector2(x0 + 0.2, x1 - 0.95)
			pillars = [x0 + 0.5 * (L - 0.9) + 0.05]
		"minivan":
			top = PackedVector2Array([Vector2(x0, 0.82), Vector2(x0 + 0.1, H - 0.06), Vector2(x0 + 0.35, H),
				Vector2(x1 - 1.4, H), Vector2(x1 - 0.65, 1.0), Vector2(x1 - 0.18, 0.86), Vector2(x1, 0.68)])
			belt = 0.98
			glass = Vector2(x0 + 0.05, x1 - 0.65)
			roof = Vector2(x0 + 0.25, x1 - 1.45)
			pillars = [x0 + L * 0.36, x0 + L * 0.58]
		_:   # sedan, taxi
			top = PackedVector2Array([Vector2(x0, 0.68), Vector2(x0 + 0.15, 0.86), Vector2(x0 + 0.85, 0.92),
				Vector2(x0 + 1.55, H), Vector2(x1 - 1.95, H), Vector2(x1 - 1.15, 0.9), Vector2(x1 - 0.3, 0.8),
				Vector2(x1, 0.66)])
			belt = 0.9
			glass = Vector2(x0 + 0.85, x1 - 1.15)
			roof = Vector2(x0 + 1.5, x1 - 1.9)
			pillars = [(x0 + 1.55 + x1 - 1.95) / 2.0]
	return {"x0": x0, "x1": x1, "width": W, "zc": zc, "clearance": 0.22, "top": top, "belt": belt, "glass": glass,
		"roof": roof, "pillars": pillars, "axles": axles, "arch": r + 0.08, "wheel_y": r,
		"lamp_front": top[top.size() - 1].y - 0.1, "lamp_rear": top[0].y - 0.08}



## The silhouette's height at x (linear between its points, held beyond them).
static func _outline(top: PackedVector2Array, x: float) -> float:
	if x <= top[0].x:
		return top[0].y
	for i in range(1, top.size()):
		if x <= top[i].x:
			var a := top[i - 1]
			var b := top[i]
			return lerpf(a.y, b.y, (x - a.x) / maxf(b.x - a.x, 1e-6))
	return top[top.size() - 1].y


static func _smooth(v: PackedFloat32Array) -> PackedFloat32Array:
	var out := v.duplicate()
	for i in range(1, v.size() - 1):
		out[i] = 0.25 * v[i - 1] + 0.5 * v[i] + 0.25 * v[i + 1]
	return out


## Outward winding: the rings run counter-clockwise seen from the front (+x); Godot's
## front faces are clockwise.
static func _tri_n(st: SurfaceTool, v: Array, n: Array) -> void:
	for j in 3:
		st.set_normal(n[j])
		st.add_vertex(v[j])


## Car glass: tinted and reflective, as a real car's (the models' own is nearly clear; one
## material for every car).
static var _glass: StandardMaterial3D = null
static func car_glass() -> StandardMaterial3D:
	if _glass == null:
		_glass = StandardMaterial3D.new()
		_glass.resource_name = "car_glass"
		_glass.transparency = BaseMaterial3D.TRANSPARENCY_ALPHA
		_glass.albedo_color = Color(0.035, 0.045, 0.055, 0.86)
		_glass.metallic = 0.65
		_glass.roughness = 0.04
		_glass.metallic_specular = 0.9
	return _glass
