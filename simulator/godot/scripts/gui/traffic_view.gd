## Visual models of the world's traffic (display only), attached to the kinematic
## bodies of sim/traffic.gd: vehicles by kind (sedan, kei car, minivan, taxi, box truck,
## bus, scooter, a road cyclist; meshes built once per kind and shared) with paint from a Japanese street's
## palette, spinning wheels, brake lights and blinking indicators (both: hazards) from the simulated
## state; pedestrians with clothes by their look and a walking animation driven by
## their speed (a skinned body on a skeleton: hips, knees, shoulders, elbows). Body origin: the box centre on the ground, local +X forward.
extends Node

const CHILD_HEIGHT := 1.45           # [m] shorter: a child (a school satchel)
const UMBRELLA_SHARE := 8         # of 10 pedestrians under an umbrella in the rain
const CarBody = preload("res://scripts/gui/car_body.gd")
const Human = preload("res://scripts/gui/human.gd")
const CAR_PAINT = preload("res://scripts/gui/car_paint.gdshader")

const PALETTE := [   # car paint (linear-ish albedo) and weight
	[Color(0.86, 0.86, 0.84), 30], [Color(0.03, 0.03, 0.035), 15], [Color(0.55, 0.56, 0.58), 18],
	[Color(0.30, 0.31, 0.33), 8], [Color(0.06, 0.10, 0.25), 6], [Color(0.55, 0.06, 0.05), 5],
	[Color(0.12, 0.25, 0.55), 4], [Color(0.62, 0.55, 0.42), 4], [Color(0.10, 0.25, 0.15), 3],
	[Color(0.30, 0.18, 0.10), 3], [Color(0.85, 0.65, 0.10), 2], [Color(0.60, 0.75, 0.80), 2]]
const TOPS := [Color(0.85, 0.85, 0.82), Color(0.08, 0.10, 0.20), Color(0.05, 0.05, 0.05), Color(0.45, 0.45, 0.47),
	Color(0.70, 0.62, 0.48), Color(0.55, 0.10, 0.10), Color(0.25, 0.40, 0.65), Color(0.40, 0.55, 0.40),
	Color(0.80, 0.70, 0.60), Color(0.35, 0.25, 0.40)]
const BOTTOMS := [Color(0.12, 0.18, 0.32), Color(0.05, 0.05, 0.06), Color(0.35, 0.35, 0.37),
	Color(0.55, 0.48, 0.36), Color(0.18, 0.22, 0.30)]
const SKINS := [Color(0.80, 0.64, 0.52), Color(0.72, 0.56, 0.44), Color(0.86, 0.70, 0.58), Color(0.60, 0.45, 0.35)]
const HAIRS := [Color(0.03, 0.03, 0.03), Color(0.10, 0.07, 0.05), Color(0.25, 0.17, 0.10), Color(0.5, 0.5, 0.5)]

const CAR_SIZES := {"sedan": Vector3(4.5, 1.76, 1.45), "kei": Vector3(3.4, 1.48, 1.68),   # model.VEHICLE_TYPES
	"minivan": Vector3(4.7, 1.72, 1.85), "suv": Vector3(4.6, 1.85, 1.70), "van": Vector3(4.7, 1.70, 1.98)}
const FALLBACK_SHAPE := {"suv": "minivan", "van": "minivan", "kei_truck": "truck"}   # kinds drawn as another without a model
var traffic: Node = null
var _cars: Array = []        # per vehicle: {wheels, brake, ind_l, ind_r, r}
var _peds: Array = []        # per pedestrian: {skeleton (or a cyclist's legs, knees, wheels), body, phase}
var _meshes := {}
var _mats := {}
var _blink := 0.0
var night := false                 # brighter headlights
var rain := false                  # most pedestrians under an umbrella
const WALK_CLIP_SPEED := 1.25      # [m/s] the downloaded people's walking clip at its own pace (scale 1)
const ANIMATE_DIST := 50.0         # [m] pedestrians farther from the viewing camera are not re-posed


var _models := {}                 # role -> {path, ...}: car_<kind> glTF models (tools/blender)
var _scenes := {}                 # kind -> the loaded model (duplicated per car)


func build(t: Node, at_night := false, models: Dictionary = {}, raining := false) -> void:
	rain = raining
	traffic = t
	_models = models
	if at_night != night:
		night = at_night
		_mats.erase("head")
	_cars.clear()
	_peds.clear()
	if t == null:
		return
	for i in t.vehicles.size():
		_cars.append(_car(t.vehicles[i], t.vehicle_specs[i]))
		var spec: Dictionary = t.vehicle_specs[i]
		if night and str(spec.get("kind", "")) != "bicycle":   # its beam on the road ahead
			headlight(t.vehicles[i], Vector3(float(spec.length) / 2.0 + 0.1, 0.7, 0.0), 40.0, 14.0, false)
	for j in t.pedestrians.size():                       # (a child and a grown-up hand in hand: generated
		var sp: Dictionary = t.pedestrian_specs[j]       # people, who have that pose)
		var k := int(sp.get("beside", -1))
		var pair: bool = k >= 0 and k < t.pedestrian_specs.size() and \
			(float(sp.get("height", 1.7)) < CHILD_HEIGHT) != (float(t.pedestrian_specs[k].get("height", 1.7)) < CHILD_HEIGHT)
		_peds.append(_person(t.pedestrians[j], sp, pair))
	for j in _peds.size():                               # a child and a grown-up side by side: hand in hand
		var sp: Dictionary = t.pedestrian_specs[j]
		var k := int(sp.get("beside", -1))
		if k < 0 or k >= _peds.size() or bool(sp.get("bike", false)):
			continue
		var h := float(sp.get("height", 1.7))
		var hk := float(t.pedestrian_specs[k].get("height", 1.7))
		if (h < CHILD_HEIGHT) != (hk < CHILD_HEIGHT):
			_peds[j]["hold"] = "l" if bool(sp.get("beside_left", false)) else "r"
			_peds[j]["child"] = h < CHILD_HEIGHT


func _process(delta: float) -> void:
	if traffic == null or not is_instance_valid(traffic):
		return
	_blink += delta
	var blink_on := fmod(_blink, 0.8) < 0.4
	var rows: Array = traffic.vehicle_rows
	for i in mini(_cars.size(), rows.size()):
		var c: Dictionary = _cars[i]
		var r: Array = rows[i]
		var speed := float(r[3])
		var lights := int(r[4])
		c.spin += speed * delta / c.r
		if c.has("bases"):                                # a model's wheels: about their own axle (local Y)
			for k in c.wheels.size():
				c.wheels[k].basis = c.bases[k] * Basis(Vector3.UP, -c.spin)
		else:
			for w in c.wheels:
				w.rotation.z = -c.spin
		if c.has("legs"):                                 # a road cyclist pedals (a crank turn per 4.5 m)
			c.phase += speed * delta / 4.5 * TAU
			if c.has("rig"):
				_pedal(c.rig, -c.phase)
			else:
				for k in 2:
					var ph: float = c.phase + PI * k
					c.legs[k].rotation.z = 0.75 + 0.38 * sin(ph)
					c.knees[k].rotation.z = -1.25 + 0.45 * cos(ph)
		var braking := (lights & 1) != 0
		for b in c.brake:
			b.material_override = _light("brake_on" if braking else "brake_off")
		var ind := (lights >> 1) & 3
		for b in c.ind_l:
			b.material_override = _light("ind_on" if (ind & 1) != 0 and blink_on else "ind_off")
		for b in c.ind_r:
			b.material_override = _light("ind_on" if (ind & 2) != 0 and blink_on else "ind_off")
		if c.has("beacons"):                               # an ambulance's beacons, in turn
			var turn := int(_blink / 0.25) % 2
			for k in c.beacons.size():
				c.beacons[k].material_override = _light("beacon_on" if k == turn else "beacon_off")
	var prow: Array = traffic.pedestrian_rows
	var cam := get_viewport().get_camera_3d() if is_inside_tree() else null
	for j in mini(_peds.size(), prow.size()):
		var p: Dictionary = _peds[j]
		p.body.visible = prow[j].size() < 5 or float(prow[j][4]) > -10.0   # not aboard a bus
		if not p.body.visible:
			continue
		var speed := float(prow[j][3])
		if p.has("anim"):                                   # a downloaded person: its clips
			var ap: AnimationPlayer = p.anim
			var act := int(prow[j][5]) if prow[j].size() > 5 else 0
			if act == 3:                                    # a courier from now on: a generated person,
				p.body.visible = false                      # who carries the parcel in both arms
				p.body.queue_free()
				_peds[j] = _person(p.node, p.spec, true)
				continue
			var want := "phone" if act == 1 else ("idle" if speed < 0.05 else "walk")
			if ap.current_animation != want:
				ap.play(want, 0.3)
			var near := cam == null or cam.global_position.distance_squared_to(p.body.global_position) \
				< ANIMATE_DIST * ANIMATE_DIST
			ap.speed_scale = 0.0 if not near else (speed / (WALK_CLIP_SPEED * float(p.scale)) if want == "walk" else 1.0)
			p.phone.visible = act == 1
			p.parcel.visible = act == 3
			continue
		var amp := clampf(speed / 1.3, 0.0, 1.0)
		p.amp = lerpf(p.amp, amp, clampf(delta * 6.0, 0.0, 1.0))
		if p.get("bike", false):                          # pedal (a crank turn per 4.5 m) and roll the wheels
			p.phase += delta * speed / 4.5 * TAU
			for w in p.wheels:
				w.rotation.z -= delta * speed / 0.335
			if p.has("rig"):                              # a downloaded rider (near the camera only)
				if cam == null or cam.global_position.distance_squared_to(p.body.global_position) \
						< ANIMATE_DIST * ANIMATE_DIST:
					_pedal(p.rig, -p.phase)
				continue
			for k in 2:
				var c: float = p.phase + PI * k
				p.legs[k].rotation.z = 0.75 + 0.38 * sin(c)
				p.knees[k].rotation.z = -1.25 + 0.45 * cos(c)
			continue
		p.phase += delta * speed / p.stride * PI
		var sw: float = sin(p.phase) * 0.5 * p.amp
		var c := cos(p.phase)
		if cam != null and cam.global_position.distance_squared_to(p.body.global_position) > ANIMATE_DIST * ANIMATE_DIST:
			continue                                        # far away: walks on, not re-posed
		Human.pose(p.skeleton, sw, 0.9 * maxf(c, 0.0) * p.amp, 0.9 * maxf(-c, 0.0) * p.amp,  # the swinging knee bends
			0.15 + 0.35 * maxf(-sw, 0.0), 0.15 + 0.35 * maxf(sw, 0.0))                  # elbows bent more forward
		var activity := int(prow[j][5]) if prow[j].size() > 5 else 0
		if p.has("hold") and activity != 3:                # holding the other one's hand
			Human.hold(p.skeleton, p.hold == "l", bool(p.child))
		p.phone.visible = activity == 1
		p.parcel.visible = activity == 3
		if activity == 0 and speed < 0.05:                 # standing (a light, a bus): looks about, shifts its weight
			Human.idle(p.skeleton, _blink + float(p.phase))
		if activity == 1:                                  # stopped, a look at the phone: held up, head bent
			Human.phone(p.skeleton)
		elif activity == 3:                                # a courier carrying a parcel in both arms
			Human.carry(p.skeleton)
		# the stance leg is straight at the swing angle: the hips drop by its length x (1 - cos), so
		# that foot stays on the ground
		p.body.position.y = -0.9 * float(p.get("scale", 1.0)) * (1.0 - cos(sw))


## A vehicle's low beam at night: a spot light at `pos` (its node's frame, +X forward)
## pointing ahead and slightly down, fading out with the distance to the camera (and,
## for the traffic, without shadows: there are many of them).
static func headlight(parent: Node3D, pos: Vector3, reach: float, energy: float, shadow: bool) -> SpotLight3D:
	var s := SpotLight3D.new()
	s.transform = Transform3D(Basis(Vector3.UP, -PI / 2.0) * Basis(Vector3.RIGHT, -0.06), pos)
	s.light_color = Color(1.0, 0.95, 0.86)
	s.light_energy = energy
	s.spot_range = reach
	s.spot_angle = 28.0
	s.spot_angle_attenuation = 1.6
	s.spot_attenuation = 0.9
	s.shadow_enabled = shadow
	s.distance_fade_enabled = not shadow
	s.distance_fade_begin = 90.0
	s.distance_fade_length = 30.0
	s.name = "headlight"
	parent.add_child(s)
	return s


## A parked car's head lamps are off.
static func _head(spec: Dictionary) -> String:
	return "head_off" if bool(spec.get("parked", false)) else "head"


## The traffic kind of a passenger car of this size (a scene actor), "" for none near it.
static func kind_of(L: float, W: float, H: float) -> String:
	var best := ""
	var err := 0.35
	for k in CAR_SIZES:
		var s: Vector3 = CAR_SIZES[k]
		var e := absf(s.x - L) + absf(s.y - W) + absf(s.z - H)
		if e < err:
			best = k
			err = e
	return best


## Scene actor: a car of the traffic's kinds drawn with its model (or generated body); a
## stationary one (parked) with its lamps off. Empty when the size is not one of them.
func actor_car(body: Node3D, actor_id: int, L: float, W: float, H: float, parked: bool) -> Dictionary:
	var kind := kind_of(L, W, H)
	if kind == "":
		return {}
	return _car(body, {"kind": kind, "length": L, "width": W, "height": H, "color": actor_id * 7919 + 13,
		"parked": parked})


func _light(kind: String) -> StandardMaterial3D:
	if _mats.has(kind):
		return _mats[kind]
	var spec := {"brake_on": [Color(1.0, 0.05, 0.03), 4.0], "brake_off": [Color(0.45, 0.03, 0.03), 0.5],
		"ind_on": [Color(1.0, 0.55, 0.05), 5.0], "ind_off": [Color(0.45, 0.30, 0.10), 0.0],
		"head": [Color(0.95, 0.95, 0.90), 6.0 if night else 0.6], "head_off": [Color(0.72, 0.72, 0.70), 0.0],
		"beacon_on": [Color(1.0, 0.04, 0.03), 8.0], "beacon_off": [Color(0.4, 0.04, 0.04), 0.0]}
	var m := StandardMaterial3D.new()
	m.albedo_color = spec[kind][0]
	if float(spec[kind][1]) > 0.0:
		m.emission_enabled = true
		m.emission = spec[kind][0]
		m.emission_energy_multiplier = float(spec[kind][1])
	m.roughness = 0.3
	_mats[kind] = m
	return m


func _mat(key: String, c: Color, rough := 0.8, metal := 0.0, coat := false) -> StandardMaterial3D:
	if _mats.has(key):
		return _mats[key]
	var m := StandardMaterial3D.new()
	m.albedo_color = c
	m.roughness = rough
	m.metallic = metal
	if coat:
		m.clearcoat_enabled = true
		m.clearcoat = 0.7
		m.clearcoat_roughness = 0.15
	_mats[key] = m
	return m


static func _pick(palette: Array, k: int) -> Color:
	var total := 0
	for p in palette:
		total += int(p[1])
	var x := k % total
	for p in palette:
		x -= int(p[1])
		if x < 0:
			return p[0]
	return palette[0][0]


## ------------------------------------------------------------------ vehicles
## A side profile (x forward, y up) extruded across `width` (centred on z = 0).
static func _extrude(profile: PackedVector2Array, width: float) -> ArrayMesh:
	var st := SurfaceTool.new()
	st.begin(Mesh.PRIMITIVE_TRIANGLES)
	var tri := Geometry2D.triangulate_polygon(profile)
	var hz := width / 2.0
	for side in [1.0, -1.0]:
		var n := Vector3(0, 0, side)
		for i in range(0, tri.size(), 3):
			var ids := [tri[i], tri[i + 1], tri[i + 2]]
			if side < 0.0:
				ids = [tri[i], tri[i + 2], tri[i + 1]]
			for k in ids:
				st.set_normal(n)
				st.add_vertex(Vector3(profile[k].x, profile[k].y, hz * side))
	var ccw := Geometry2D.is_polygon_clockwise(profile) == false
	for i in profile.size():
		var a := profile[i]
		var b := profile[(i + 1) % profile.size()]
		var e := (b - a).normalized()
		var n := Vector3(e.y, -e.x, 0) if ccw else Vector3(-e.y, e.x, 0)
		var q := [Vector3(a.x, a.y, hz), Vector3(b.x, b.y, hz), Vector3(b.x, b.y, -hz), Vector3(a.x, a.y, -hz)]
		var order := [0, 1, 2, 0, 2, 3] if ccw else [0, 2, 1, 0, 3, 2]
		for k in order:
			st.set_normal(n)
			st.add_vertex(q[k])
	return st.commit()


func _kind_meshes(kind: String, L: float, W: float, H: float) -> Dictionary:
	var key := "%s_%.2f_%.2f_%.2f" % [kind, L, W, H]
	if _meshes.has(key):
		return _meshes[key]
	var x0 := -L / 2.0
	var x1 := L / 2.0
	var body: PackedVector2Array
	var glass: PackedVector2Array
	var roof := Vector4.ZERO            # x0, x1, y0, y1 of a painted roof slab (0: none)
	var extra := []                     # [mesh, material key, transform]
	match kind:
		"kei":
			body = PackedVector2Array([Vector2(x0 + 0.05, 0.22), Vector2(x1 - 0.05, 0.22), Vector2(x1, 0.35),
				Vector2(x1, 0.62), Vector2(x1 - 0.32, 0.86), Vector2(x0 + 0.05, 0.88), Vector2(x0, 0.75), Vector2(x0, 0.3)])
			glass = PackedVector2Array([Vector2(x0 + 0.08, 0.86), Vector2(x1 - 0.38, 0.86), Vector2(x1 - 0.85, H - 0.06),
				Vector2(x0 + 0.14, H - 0.06)])
			roof = Vector4(x0 + 0.12, x1 - 0.86, H - 0.07, H)
		"minivan":
			body = PackedVector2Array([Vector2(x0 + 0.08, 0.24), Vector2(x1 - 0.08, 0.24), Vector2(x1, 0.4),
				Vector2(x1, 0.66), Vector2(x1 - 0.55, 0.95), Vector2(x0 + 0.05, 0.98), Vector2(x0, 0.85), Vector2(x0, 0.32)])
			glass = PackedVector2Array([Vector2(x0 + 0.1, 0.96), Vector2(x1 - 0.6, 0.96), Vector2(x1 - 1.35, H - 0.07),
				Vector2(x0 + 0.22, H - 0.07)])
			roof = Vector4(x0 + 0.2, x1 - 1.36, H - 0.08, H)
		"truck":
			body = PackedVector2Array([Vector2(x1 - 1.75, 0.45), Vector2(x1, 0.45), Vector2(x1, 1.3), Vector2(x1 - 0.12, 2.25),
				Vector2(x1 - 1.75, 2.3)])
			glass = PackedVector2Array([Vector2(x1 - 0.55, 1.35), Vector2(x1 - 0.06, 1.35), Vector2(x1 - 0.14, 2.05),
				Vector2(x1 - 0.55, 2.08)])
			var cargo := BoxMesh.new()
			cargo.size = Vector3(L - 1.85, H - 0.75, W)
			extra.append([cargo, "cargo", Transform3D(Basis(), Vector3(x0 + (L - 1.85) / 2.0, 0.75 + (H - 0.75) / 2.0, 0))])
			var chassis := BoxMesh.new()
			chassis.size = Vector3(L - 0.4, 0.25, W - 0.3)
			extra.append([chassis, "trim", Transform3D(Basis(), Vector3(0, 0.55, 0))])
		"bus":
			body = PackedVector2Array([Vector2(x0, 0.32), Vector2(x1, 0.32), Vector2(x1, H - 0.15), Vector2(x1 - 0.15, H),
				Vector2(x0 + 0.1, H), Vector2(x0, H - 0.1)])
			glass = PackedVector2Array([Vector2(x0 + 0.35, 1.05), Vector2(x1 - 0.05, 1.05), Vector2(x1 - 0.05, 2.45),
				Vector2(x0 + 0.35, 2.45)])
			var band := BoxMesh.new()
			band.size = Vector3(L - 0.4, 0.25, W + 0.02)
			extra.append([band, "bus_band", Transform3D(Basis(), Vector3(0, 0.75, 0))])
		_:   # sedan, taxi
			body = PackedVector2Array([Vector2(x0 + 0.1, 0.25), Vector2(x1 - 0.1, 0.25), Vector2(x1, 0.4),
				Vector2(x1, 0.62), Vector2(x1 - 0.25, 0.76), Vector2(x1 - 1.15, 0.86), Vector2(x0 + 0.9, 0.9),
				Vector2(x0 + 0.05, 0.86), Vector2(x0, 0.7), Vector2(x0, 0.35)])
			glass = PackedVector2Array([Vector2(x0 + 0.95, 0.88), Vector2(x1 - 1.2, 0.86), Vector2(x1 - 1.95, H - 0.05),
				Vector2(x0 + 1.55, H - 0.05)])
			roof = Vector4(x0 + 1.55, x1 - 1.96, H - 0.06, H)
			if kind == "taxi":
				var sign := BoxMesh.new()
				sign.size = Vector3(0.18, 0.16, 0.42)
				extra.append([sign, "taxi_sign", Transform3D(Basis(), Vector3(x0 + 2.0, H + 0.08, 0))])
	if kind in ["sedan", "taxi", "kei", "minivan"]:
		var loft := CarBody.spec(kind, -L / 2.0, L / 2.0, W - 0.02, H, [_axle_front(kind, L), _axle_rear(kind, L)], 0.31)
		var out_l := {"loft": CarBody.build(loft), "extra": extra, "lamp_front": float(loft.lamp_front),
			"lamp_rear": float(loft.lamp_rear)}
		_meshes[key] = out_l
		return out_l
	var out := {"body": _extrude(body, W - 0.04), "glass": _extrude(glass, W * (0.995 if kind == "bus" else 0.86)),
		"extra": extra, "roof": null}
	if roof != Vector4.ZERO:
		var rm := BoxMesh.new()
		rm.size = Vector3(roof.y - roof.x, roof.w - roof.z, W * 0.84)
		out["roof"] = [rm, Transform3D(Basis(), Vector3((roof.x + roof.y) / 2.0, (roof.z + roof.w) / 2.0, 0))]
	_meshes[key] = out
	return out


static func _axle_front(kind: String, L: float) -> float:
	return L / 2.0 - (1.3 if kind == "bus" else (1.0 if kind == "truck" else maxf(0.65, L * 0.18)))


static func _axle_rear(kind: String, L: float) -> float:
	return -L / 2.0 + (2.0 if kind == "bus" else (1.6 if kind == "truck" else maxf(0.6, L * 0.17)))


func _car(body: Node3D, spec: Dictionary) -> Dictionary:
	var kind := str(spec.get("kind", "sedan"))
	if kind == "scooter":
		return _scooter(body, spec)
	if kind == "bicycle":                                # a road cyclist: the sidewalk cyclists' bicycle and rider
		var b := _cyclist(body, {"look": int(spec.get("color", 0))})
		var rc := {"wheels": b.wheels, "brake": [], "ind_l": [], "ind_r": [], "r": 0.335, "spin": 0.0,
			"legs": b.legs, "knees": b.knees, "phase": b.phase}
		if b.has("rig"):
			rc["rig"] = b.rig
		return rc
	if kind == "ambulance":                             # a van in white, a red stripe, red beacons on the roof
		var van := spec.duplicate()
		van.kind = "van"
		van.color = 0                                    # (white)
		var a := _car(body, van)
		_ambulance(body, a, float(spec.length), float(spec.width), float(spec.height))
		return a
	if _models.has("car_" + kind):
		var r := _car_model(body, spec)
		if not r.is_empty():
			return r
	kind = FALLBACK_SHAPE.get(kind, kind)              # without its model: the generated body of a similar kind
	var L := float(spec.length)
	var W := float(spec.width)
	var H := float(spec.height)
	var k := int(spec.get("color", 0))
	var paint_c := _pick(PALETTE, k)
	if kind == "taxi":
		paint_c = [Color(0.03, 0.03, 0.035), Color(0.80, 0.62, 0.06), Color(0.10, 0.30, 0.18)][k % 3]
	elif kind == "bus":
		paint_c = Color(0.88, 0.88, 0.86)
	elif kind == "truck":
		paint_c = [Color(0.88, 0.88, 0.86), Color(0.20, 0.35, 0.65), Color(0.12, 0.40, 0.20)][k % 3]
	var paint := _mat("paint_%s" % paint_c.to_html(), paint_c, 0.3, 0.45, true)
	var glass := _mat("glass", Color(0.05, 0.07, 0.09), 0.08, 0.3)
	var trim := _mat("trim", Color(0.06, 0.06, 0.065), 0.7)
	var m := _kind_meshes(kind, L, W, H)
	var root := Node3D.new()
	body.add_child(root)
	var loft: bool = m.has("loft")
	if loft:
		var mi := MeshInstance3D.new()
		mi.mesh = m.loft
		var body_paint := _car_paint(kind, paint_c, L)
		for s in [[CarBody.PAINT, body_paint], [CarBody.GLASS, glass], [CarBody.TRIM, trim]]:
			mi.set_surface_override_material(int(s[0]), s[1])
		root.add_child(mi)
	else:
		_mi(root, m.body, paint)
		_mi(root, m.glass, glass)
		if m.roof != null:
			_mi(root, m.roof[0], paint, m.roof[1])
	for e in m.extra:
		var mat: Material = trim
		match str(e[1]):
			"cargo":
				mat = _mat("cargo", Color(0.78, 0.79, 0.80), 0.45, 0.6)
			"bus_band":
				mat = _mat("bus_band", Color(0.10, 0.45, 0.30), 0.4)
			"taxi_sign":
				mat = _mat("taxi_sign", Color(0.95, 0.92, 0.80), 0.4)
		_mi(root, e[0], mat, e[2])
	var r := 0.45 if kind in ["truck", "bus"] else 0.31
	var wheel := _wheel_mesh(r)
	var wheels := []
	var axle_f := _axle_front(kind, L)
	var axle_r := _axle_rear(kind, L)
	var rim := _rim_mesh(r)
	for ax in [axle_f, axle_r]:
		for z in [W / 2.0 - 0.16, -W / 2.0 + 0.16]:
			var w := _mi(root, wheel, _mat("tyre", Color(0.04, 0.04, 0.045), 0.9), Transform3D())
			w.position = Vector3(ax, r, z)
			_mi(w, rim, _mat("rim", Color(0.62, 0.63, 0.65), 0.3, 0.8), Transform3D(Basis(), Vector3(0, 0, signf(z) * 0.02)))
			wheels.append(w)
	if kind not in ["truck", "bus"] and not loft:
		var sill := BoxMesh.new()                       # rocker panels and bumpers
		sill.size = Vector3(L - 0.5, 0.12, W + 0.004)
		_mi(root, sill, trim, Transform3D(Basis(), Vector3(0, 0.27, 0)))
		var bumper := BoxMesh.new()
		bumper.size = Vector3(0.1, 0.2, W - 0.08)
		for x in [L / 2.0 - 0.02, -L / 2.0 + 0.02]:
			_mi(root, bumper, trim, Transform3D(Basis(), Vector3(x, 0.36, 0)))
	if kind not in ["truck", "bus"]:
		var mirror := BoxMesh.new()
		mirror.size = Vector3(0.14, 0.11, 0.2)
		var xm := L / 2.0 - (0.9 if kind == "kei" else (1.35 if kind == "minivan" else 1.3))
		for z in [W / 2.0 + 0.02, -W / 2.0 - 0.02]:
			_mi(root, mirror, paint, Transform3D(Basis(), Vector3(xm, 0.98 if kind != "minivan" else 1.05, z)))
	var plate := BoxMesh.new()                          # number plates (yellow for kei cars)
	plate.size = Vector3(0.02, 0.17, 0.34)
	var plate_mat := _mat("plate_kei" if kind == "kei" else "plate", Color(0.85, 0.75, 0.15) if kind == "kei"
		else Color(0.9, 0.9, 0.88), 0.5)
	for x in [L / 2.0 + 0.05, -L / 2.0 - 0.05]:
		_mi(root, plate, plate_mat, Transform3D(Basis(), Vector3(x, 0.45 if kind not in ["truck", "bus"] else 0.6, 0)))
	var lamp := BoxMesh.new()
	lamp.size = Vector3(0.04, 0.12, 0.26)
	var y_lamp := 0.72 if kind not in ["truck", "bus"] else 0.9
	var brake := []
	var ind_l := []
	var ind_r := []
	var y_head := y_lamp - 0.08
	var y_brake := y_lamp
	var y_ind := y_lamp + 0.12
	var half := W / 2.0
	if loft:                       # on the bumper faces: the lamps beside each other, under the silhouette
		y_head = m.lamp_front
		y_brake = m.lamp_rear
		y_ind = (y_head + y_brake) / 2.0
		half = W / 2.0 * CarBody.END_WIDTH
	var inset := 0.24 if loft else 0.2
	for z in [half - inset, -half + inset]:
		_mi(root, lamp, _light(_head(spec)), Transform3D(Basis(), Vector3(L / 2.0 + 0.005, y_head, z)))
		brake.append(_mi(root, lamp, _light("brake_off"), Transform3D(Basis(), Vector3(-L / 2.0 - 0.005, y_brake, z))))
		var small := BoxMesh.new()
		small.size = Vector3(0.05, 0.08, 0.12)
		for x in [L / 2.0 + 0.008, -L / 2.0 - 0.008]:
			var corner := signf(z) * (half - 0.05 if loft else W / 2.0 - 0.08)
			var yi := y_ind if not loft else (y_head if x > 0.0 else y_brake)
			var ind := _mi(root, small, _light("ind_off"), Transform3D(Basis(), Vector3(x, yi, corner)))
			if z < 0.0:
				ind_l.append(ind)        # local -Z is the vehicle's left (Godot vehicle axes)
			else:
				ind_r.append(ind)
	return {"wheels": wheels, "brake": brake, "ind_l": ind_l, "ind_r": ind_r, "r": r, "spin": 0.0}


## A car, truck or bus from its model (tools/blender/make_vehicles.py, or a downloaded one adapted
## by tools/blender/adapt_vehicles.py): the paint (generated cars: with panel gaps; a downloaded
## model's ``paint_plain``: plain) in the vehicle's colour, lamps and indicators driven like the generated bodies',
## the wheels spinning; {} if the model cannot be loaded.
func _car_model(body: Node3D, spec: Dictionary) -> Dictionary:
	var kind := str(spec.get("kind", "sedan"))
	if not _scenes.has(kind):
		var doc := GLTFDocument.new()
		var state := GLTFState.new()
		if doc.append_from_file(str(_models["car_" + kind].get("path", "")), state) != OK:
			push_error("traffic: cannot load the %s model" % kind)
			_scenes[kind] = null
		else:
			_scenes[kind] = doc.generate_scene(state)
	var proto: Node3D = _scenes[kind]
	if proto == null:
		return {}
	var root := proto.duplicate() as Node3D
	body.add_child(root)
	var k := int(spec.get("color", 0))
	var paint_c := _pick(PALETTE, k)
	if kind == "taxi":
		paint_c = [Color(0.03, 0.03, 0.035), Color(0.80, 0.62, 0.06), Color(0.10, 0.30, 0.18)][k % 3]
	var paint: Material
	if kind in ["bus", "truck", "kei_truck"]:    # their own panels (the passenger cars' gaps do not fit)
		paint_c = Color(0.88, 0.88, 0.86) if kind == "bus" else \
			[Color(0.88, 0.88, 0.86), Color(0.20, 0.35, 0.65), Color(0.12, 0.40, 0.20)][k % 3]
		if kind == "kei_truck":                  # mostly white or silver (a working vehicle)
			paint_c = [Color(0.90, 0.90, 0.88), Color(0.62, 0.64, 0.66), Color(0.90, 0.90, 0.88), Color(0.40, 0.55, 0.70)][k % 4]
		paint = _mat("paint_%s" % paint_c.to_html(), paint_c, 0.3, 0.45, true)
	elif kind == "van":                          # mostly white or silver too
		paint_c = [Color(0.90, 0.90, 0.88), Color(0.62, 0.64, 0.66), Color(0.12, 0.12, 0.13)][k % 3]
		paint = _car_paint(kind, paint_c, float(spec.length))
	else:
		paint = _car_paint(kind, paint_c, float(spec.length))
	var out := {"wheels": [], "bases": [], "brake": [], "ind_l": [], "ind_r": [], "r": 0.3, "spin": 0.0}
	for n in root.find_children("*", "", true, false):
		var name := String(n.name)
		if n is MeshInstance3D:
			var mi := n as MeshInstance3D
			for i in mi.mesh.get_surface_count():
				var mat := mi.mesh.surface_get_material(i)
				if mat != null and mat.resource_name == "paint":
					mi.set_surface_override_material(i, paint)
				elif mat != null and mat.resource_name == "paint_plain":   # a downloaded model: its own panels
					mi.set_surface_override_material(i, _mat("plain_%s" % paint_c.to_html(), paint_c, 0.3, 0.35, true))
				elif mat != null and mat.resource_name == "glass":
					mi.set_surface_override_material(i, CarBody.car_glass())
			if name.begins_with("lamp_brake"):
				mi.material_override = _light("brake_off")
				out.brake.append(mi)
			elif name.begins_with("lamp_head"):
				mi.material_override = _light(_head(spec))
			elif name.begins_with("ind_left"):
				out.ind_l.append(mi)
			elif name.begins_with("ind_right"):
				out.ind_r.append(mi)
		if name.begins_with("wheel_") and n is Node3D and (n as Node3D).position.y > 0.1:   # (a wheel's pivot)
			out.wheels.append(n)
			out.bases.append((n as Node3D).basis)        # (the axle is the node's local Y: a glTF cylinder)
			out.r = (n as Node3D).position.y
	if kind == "taxi" and root.find_child("taxi_sign", true, false) == null:
		# a downloaded model has no roof sign (行灯): one on the roof, a little behind the middle
		var top := 0.0
		for n in root.find_children("body*", "MeshInstance3D", true, false):
			var mi := n as MeshInstance3D
			var box: AABB = mi.transform * mi.get_aabb()
			top = maxf(top, box.end.y)
		var sign := BoxMesh.new()
		sign.size = Vector3(0.2, 0.18, 0.45)
		_mi(root, sign, _mat("taxi_sign", Color(0.95, 0.92, 0.80), 0.4),
			Transform3D(Basis(), Vector3(-0.25, top + 0.07, 0)))
	return out


## An ambulance's markings on a van: a red stripe along each side, a roof bar with two red
## beacons that flash in turn (``beacons``, driven by _process).
func _ambulance(body: Node3D, c: Dictionary, L: float, W: float, H: float) -> void:
	var red := _mat("amb_red", Color(0.75, 0.05, 0.06), 0.5)
	for side in [1.0, -1.0]:
		var stripe := BoxMesh.new()
		stripe.size = Vector3(L * 0.8, 0.14, 0.01)
		_mi(body, stripe, red, Transform3D(Basis(), Vector3(-0.1, H * 0.45, side * (W / 2 + 0.005))))
	var bar := BoxMesh.new()
	bar.size = Vector3(0.3, 0.1, W * 0.75)
	_mi(body, bar, _mat("amb_bar", Color(0.85, 0.85, 0.85), 0.4), Transform3D(Basis(), Vector3(L * 0.22, H - 0.12, 0)))
	c["beacons"] = []
	for side in [1.0, -1.0]:
		var lamp := BoxMesh.new()
		lamp.size = Vector3(0.24, 0.12, 0.22)
		c.beacons.append(_mi(body, lamp, _light("beacon_off"), Transform3D(Basis(), Vector3(L * 0.22, H - 0.04, side * W * 0.27))))


## Paint with panel gaps (car_paint.gdshader) for a passenger car of `kind` and length L.
func _car_paint(kind: String, c: Color, L: float) -> Material:
	var key := "carpaint_%s_%s_%.2f" % [kind, c.to_html(), L]
	if _mats.has(key):
		return _mats[key]
	var x0 := -L / 2.0
	var x1 := L / 2.0
	var sm := ShaderMaterial.new()
	sm.shader = CAR_PAINT
	sm.set_shader_parameter("paint", c)
	match kind:
		"kei":
			sm.set_shader_parameter("doors", Vector4(x0 + 0.75, x0 + 1.75, x1 - 0.85, 0))
			sm.set_shader_parameter("ends", Vector2(x0 + 0.05, x1 - 0.42))
			sm.set_shader_parameter("heights", Vector2(0.32, 0.9))
		"minivan", "van":
			sm.set_shader_parameter("doors", Vector4(x0 + 1.0, x0 + 2.55, x1 - 1.35, 0))
			sm.set_shader_parameter("ends", Vector2(x0 + 0.05, x1 - 0.65))
			sm.set_shader_parameter("heights", Vector2(0.34, 1.0))
		_:
			sm.set_shader_parameter("doors", Vector4(x0 + 1.05, x0 + 2.2, x1 - 1.25, 0))
			sm.set_shader_parameter("ends", Vector2(x0 + 0.85, x1 - 1.15))
			sm.set_shader_parameter("heights", Vector2(0.32, 0.92))
	_mats[key] = sm
	return sm


func _wheel_mesh(r: float) -> Mesh:
	var key := "wheel_%.2f" % r
	if _meshes.has(key):
		return _meshes[key]
	var c := CylinderMesh.new()
	c.top_radius = r
	c.bottom_radius = r
	c.height = 0.22
	c.radial_segments = 14
	c.rings = 1
	var st := SurfaceTool.new()
	st.append_from(c, 0, Transform3D(Basis(Vector3.RIGHT, PI / 2.0), Vector3.ZERO))   # axis along Z
	var m := st.commit()
	_meshes[key] = m
	return m


## A rim: a recessed disc, five spokes and a hub on both faces of the wheel.
func _rim_mesh(r: float) -> Mesh:
	var key := "rim_%.2f" % r
	if _meshes.has(key):
		return _meshes[key]
	var st := SurfaceTool.new()
	var c := CylinderMesh.new()
	c.top_radius = r * 0.64
	c.bottom_radius = r * 0.64
	c.height = 0.18
	c.radial_segments = 16
	c.rings = 1
	st.append_from(c, 0, Transform3D(Basis(Vector3.RIGHT, PI / 2.0), Vector3.ZERO))
	for face in [1.0, -1.0]:
		for k in 5:
			var spoke := BoxMesh.new()
			spoke.size = Vector3(r * 0.58, 0.05, 0.03)
			var b := Basis(Vector3.BACK, TAU * k / 5.0)
			st.append_from(spoke, 0, Transform3D(b, b * Vector3(r * 0.3, 0, 0) + Vector3(0, 0, face * 0.1)))
		var hub := CylinderMesh.new()
		hub.top_radius = r * 0.16
		hub.bottom_radius = r * 0.18
		hub.height = 0.04
		hub.radial_segments = 10
		st.append_from(hub, 0, Transform3D(Basis(Vector3.RIGHT, PI / 2.0), Vector3(0, 0, face * 0.11)))
	var m := st.commit()
	_meshes[key] = m
	return m


func _mi(parent: Node3D, mesh: Mesh, mat: Material, xf := Transform3D()) -> MeshInstance3D:
	var mi := MeshInstance3D.new()
	mi.mesh = mesh
	mi.material_override = mat
	mi.transform = xf
	parent.add_child(mi)
	return mi


## ------------------------------------------------------------------ pedestrians
func _person(body: Node3D, spec: Dictionary, generated := false) -> Dictionary:
	if bool(spec.get("bike", false)):
		return _cyclist(body, spec)
	if not generated:
		var downloaded := _person_model(body, spec)
		if not downloaded.is_empty():
			downloaded["node"] = body
			downloaded["spec"] = spec
			return downloaded
	var look := int(spec.get("look", 0))
	var h := float(spec.get("height", 1.7))
	var s := h / 1.72
	var top := _mat("top_%d" % (look % TOPS.size()), TOPS[look % TOPS.size()], 0.9)
	var bottom := _mat("bot_%d" % ((look / 7) % BOTTOMS.size()), BOTTOMS[(look / 7) % BOTTOMS.size()], 0.9)
	var skin := _mat("skin_%d" % ((look / 31) % SKINS.size()), SKINS[(look / 31) % SKINS.size()], 0.7)
	var hair := _mat("hair_%d" % ((look / 113) % HAIRS.size()), HAIRS[(look / 113) % HAIRS.size()], 0.8)
	var shoe := _mat("shoe", Color(0.08, 0.08, 0.08), 0.8)
	var short_sleeves := (look / 3) % 3 == 0
	var root := Node3D.new()
	root.scale = Vector3(s, s, s)
	body.add_child(root)
	# a skinned body (human.gd) on its own skeleton: the joints bend without seams
	var sk := Human.skeleton(root)
	var mi := MeshInstance3D.new()
	mi.mesh = Human.mesh()
	for k in [[Human.BOTTOM, bottom], [Human.TOP, top], [Human.SKIN, skin], [Human.FOREARM, skin if short_sleeves else top]]:
		mi.set_surface_override_material(int(k[0]), k[1])
	sk.add_child(mi)
	mi.skeleton = NodePath("..")
	var at := func(bone: String) -> BoneAttachment3D:
		var ba := BoneAttachment3D.new()
		ba.bone_name = bone
		sk.add_child(ba)
		return ba
	var head: BoneAttachment3D = at.call("head")
	_mi(head, _head_mesh(), skin, Transform3D(Basis(), Vector3(0.01, 0.06, 0)))
	_head_details(head, look, skin, hair, Vector3(0.01, 0.06, 0))
	for side in ["l", "r"]:
		_mi(at.call("shin_" + side), _shoe(), shoe, Transform3D(Basis(), Vector3(0.05, -0.425, 0)))
	if h < CHILD_HEIGHT:                                # a child: a school satchel (ランドセル)
		var bag := BoxMesh.new()
		bag.size = Vector3(0.16, 0.3, 0.24)
		var col: Color = [Color(0.5, 0.05, 0.06), Color(0.05, 0.05, 0.06), Color(0.32, 0.12, 0.08),
			Color(0.08, 0.12, 0.3)][(look >> 4) % 4]
		_mi(at.call("chest"), bag, _mat("randoseru_%d" % ((look >> 4) % 4), col, 0.35, 0.0, true),
			Transform3D(Basis(), Vector3(-0.2, 0.0, 0)))
	elif look % 5 == 1:                                 # a shoulder bag or a backpack for some
		var bag := BoxMesh.new()
		bag.size = Vector3(0.24, 0.2, 0.08)
		_mi(at.call("hips"), bag, _mat("bag", Color(0.16, 0.11, 0.08), 0.7), Transform3D(Basis(), Vector3(0.0, 0.06, 0.24)))
	elif look % 5 == 3:                                 # a backpack: rounded, with a front pocket
		var chest: BoneAttachment3D = at.call("chest")
		var pm := _mat("pack_%d" % (look % 3), [Color(0.05, 0.05, 0.06), Color(0.12, 0.2, 0.4),
			Color(0.35, 0.1, 0.08)][look % 3], 0.8)
		_mi(chest, _capsule(0.14, 0.42), pm, Transform3D(Basis().scaled(Vector3(0.5, 1.0, 1.0)), Vector3(-0.17, 0.02, 0)))
		_mi(chest, _capsule(0.1, 0.2), pm, Transform3D(Basis().scaled(Vector3(0.35, 1.0, 0.95)), Vector3(-0.235, -0.06, 0)))
	if rain and look % 10 < UMBRELLA_SHARE:
		_umbrella(at.call("chest"), look)
	if not _meshes.has("phone"):                        # a smartphone in the right hand (shown when stopped)
		var ph := BoxMesh.new()
		ph.size = Vector3(0.075, 0.15, 0.012)
		_meshes["phone"] = ph
	var phone := _mi(at.call("forearm_r"), _meshes["phone"], _mat("phone", Color(0.04, 0.04, 0.05), 0.2, 0.3),
		Transform3D(Basis(Vector3.RIGHT, PI / 2.0), Vector3(0.03, -0.3, 0.0)))
	phone.visible = false
	if not _meshes.has("parcel"):                       # a cardboard box (a courier's parcel)
		var bx := BoxMesh.new()
		bx.size = Vector3(0.32, 0.24, 0.36)
		_meshes["parcel"] = bx
	var parcel := _mi(at.call("chest"), _meshes["parcel"], _mat("parcel", Color(0.62, 0.45, 0.27), 0.9),
		Transform3D(Basis(), Vector3(0.3, -0.12, 0.0)))
	parcel.visible = false
	return {"skeleton": sk, "body": root, "phone": phone, "parcel": parcel, "phase": float(look % 100) * 0.1, "amp": 0.0, "stride": 0.75 * s,
		"lift": 0.0, "scale": s}


## A pedestrian as a downloaded person (a Rocketbox avatar, `doraware world assets`: people_dir; its
## clips walk / idle / phone, tools/blender/adapt_people.py), chosen by its look among the adults or
## the children, scaled to its height, turned to face +X; {} without such models.
## A person model's scene (loaded once per role; its clips looping, its rest height as meta "height").
func _person_scene(role: String) -> Node3D:
	if not _scenes.has(role):
		var doc := GLTFDocument.new()
		var state := GLTFState.new()
		if doc.append_from_file(str(_models[role].get("path", "")), state) != OK:
			push_error("traffic: cannot load the person model %s" % role)
			_scenes[role] = null
		else:
			var scene := doc.generate_scene(state)
			for ap in scene.find_children("*", "AnimationPlayer", true, false):
				for name in (ap as AnimationPlayer).get_animation_list():
					(ap as AnimationPlayer).get_animation(name).loop_mode = Animation.LOOP_LINEAR
			var top := 0.0                                 # its height (the rest pose's meshes)
			for n in scene.find_children("*", "MeshInstance3D", true, false):
				top = maxf(top, ((n as MeshInstance3D).get_aabb()).end.y)
			scene.set_meta("height", top if top > 0.5 else 1.7)
			_scenes[role] = scene
	return _scenes[role]


func _person_model(body: Node3D, spec: Dictionary) -> Dictionary:
	var h := float(spec.get("height", 1.7))
	var child := h < CHILD_HEIGHT
	var roles := []
	for role in _models:
		if str(role).begins_with("person_") and bool(_models[role].get("child", false)) == child:
			roles.append(str(role))
	if roles.is_empty():
		return {}
	roles.sort()
	var look := int(spec.get("look", 0))
	var role: String = roles[look % roles.size()]
	var proto := _person_scene(role)
	if proto == null:
		return {}
	var root := proto.duplicate() as Node3D
	var s := h / float(proto.get_meta("height", 1.7))
	root.transform = Transform3D(Basis(Vector3.UP, PI / 2.0).scaled(Vector3(s, s, s)), Vector3.ZERO)   # +Z -> +X
	body.add_child(root)
	var aps := root.find_children("*", "AnimationPlayer", true, false)
	var sks := root.find_children("*", "Skeleton3D", true, false)
	if aps.is_empty() or sks.is_empty():
		root.queue_free()
		return {}
	var ap := aps[0] as AnimationPlayer
	ap.play("walk")
	ap.seek(float(look % 97) * 0.013, true)                   # (not all in step)
	var sk := sks[0] as Skeleton3D
	var at := func(bone: String) -> Node3D:
		if sk.find_bone(bone) < 0:
			return root
		var ba := BoneAttachment3D.new()
		ba.bone_name = bone
		sk.add_child(ba)
		return ba
	var bip := sk.get_bone_name(0).left(5) if sk.get_bone_count() > 0 else "Bip01"   # (children: Bip02)
	var chest: Node3D = at.call(bip + " Spine2")
	if child:                                           # a school satchel (ランドセル)
		var bag := BoxMesh.new()
		bag.size = Vector3(0.24, 0.3, 0.16)
		var col: Color = [Color(0.5, 0.05, 0.06), Color(0.05, 0.05, 0.06), Color(0.32, 0.12, 0.08),
			Color(0.08, 0.12, 0.3)][(look >> 4) % 4]
		_mi(chest, bag, _mat("randoseru_%d" % ((look >> 4) % 4), col, 0.35, 0.0, true),
			Transform3D(Basis(), Vector3(0.0, 0.0, -0.17) / s))
	if rain and look % 10 < UMBRELLA_SHARE:
		_umbrella(chest, look)
	if not _meshes.has("phone"):
		var ph := BoxMesh.new()
		ph.size = Vector3(0.075, 0.15, 0.012)
		_meshes["phone"] = ph
	var phone := _mi(at.call(bip + " R Hand"), _meshes["phone"], _mat("phone", Color(0.04, 0.04, 0.05), 0.2, 0.3),
		Transform3D(Basis(), Vector3(0.08, 0.0, 0.0) / s))
	phone.visible = false
	if not _meshes.has("parcel"):
		var bx := BoxMesh.new()
		bx.size = Vector3(0.32, 0.24, 0.36)
		_meshes["parcel"] = bx
	var parcel := _mi(chest, _meshes["parcel"], _mat("parcel", Color(0.62, 0.45, 0.27), 0.9),
		Transform3D(Basis(), Vector3(0.0, -0.1, 0.3) / s))
	parcel.visible = false
	return {"anim": ap, "body": root, "phone": phone, "parcel": parcel, "phase": 0.0, "amp": 0.0, "stride": 0.75,
		"lift": 0.0, "scale": s}


## An umbrella held over the head (in the rain): a clear vinyl one (ビニール傘) for half the
## people, else a coloured one; its shaft by the right shoulder.
func _umbrella(chest: Node3D, look: int) -> void:
	var clear := (look / 10) % 2 == 0
	var canopy_mat: StandardMaterial3D
	if clear:
		canopy_mat = _mat("umbrella_clear", Color(0.92, 0.94, 0.96, 0.35), 0.15)
		canopy_mat.transparency = BaseMaterial3D.TRANSPARENCY_ALPHA
		canopy_mat.cull_mode = BaseMaterial3D.CULL_DISABLED
	else:
		var c: Color = [Color(0.05, 0.06, 0.12), Color(0.04, 0.04, 0.045), Color(0.45, 0.06, 0.08),
			Color(0.62, 0.55, 0.42), Color(0.1, 0.25, 0.18)][(look / 20) % 5]
		canopy_mat = _mat("umbrella_%s" % c.to_html(), c, 0.6)
		canopy_mat.cull_mode = BaseMaterial3D.CULL_DISABLED
	if not _meshes.has("umbrella_canopy"):
		var dome := SphereMesh.new()
		dome.radius = 0.5
		dome.height = 0.5
		dome.is_hemisphere = true
		dome.radial_segments = 16
		dome.rings = 4
		_meshes["umbrella_canopy"] = dome
		var shaft := CylinderMesh.new()
		shaft.top_radius = 0.008
		shaft.bottom_radius = 0.008
		shaft.height = 0.85
		shaft.radial_segments = 6
		_meshes["umbrella_shaft"] = shaft
	var top := Vector3(0.1, 0.78, 0.1)                   # (chest bone frame: x forward, the head above)
	_mi(chest, _meshes["umbrella_canopy"], canopy_mat, Transform3D(Basis().scaled(Vector3(1.0, 0.45, 1.0)), top))
	_mi(chest, _meshes["umbrella_shaft"], _mat("umbrella_shaft", Color(0.3, 0.3, 0.32), 0.4, 0.6),
		Transform3D(Basis(), top - Vector3(0, 0.42, 0)))


## A scooter (原付) and its rider in a helmet: wheels that turn, a body in a colour of the
## palette, a lit headlamp, a brake light and indicators driven like a car's.
func _scooter(body: Node3D, spec: Dictionary) -> Dictionary:
	var k := int(spec.get("color", 0))
	var paint_c: Color = [Color(0.85, 0.85, 0.83), Color(0.55, 0.06, 0.05), Color(0.06, 0.06, 0.07),
		Color(0.12, 0.25, 0.55), Color(0.85, 0.65, 0.1)][k % 5]
	var paint := _mat("scooter_%s" % paint_c.to_html(), paint_c, 0.3, 0.4, true)
	var trim := _mat("trim", Color(0.06, 0.06, 0.065), 0.7)
	var tyre := _mat("tyre", Color(0.04, 0.04, 0.045), 0.9)
	var root := Node3D.new()
	body.add_child(root)
	var r := 0.25
	var wheels := []
	var wheel := TorusMesh.new()
	wheel.inner_radius = 0.15
	wheel.outer_radius = r
	wheel.rings = 20
	wheel.ring_segments = 8
	for x in [-0.62, 0.62]:
		var w := _mi(root, wheel, tyre, Transform3D())
		w.position = Vector3(x, r, 0)
		w.rotation = Vector3(PI / 2.0, 0, 0)
		_mi(w, _sphere(0.1), _mat("rim", Color(0.62, 0.63, 0.65), 0.3, 0.8), Transform3D(Basis().scaled(Vector3(1, 0.4, 1)), Vector3.ZERO))
		wheels.append(w)
	for part in [[Vector3(0.9, 0.12, 0.34), Vector3(0.0, 0.33, 0), trim],           # the floorboard
			[Vector3(0.6, 0.38, 0.42), Vector3(-0.42, 0.55, 0), paint],             # the rear body
			[Vector3(0.12, 0.62, 0.44), Vector3(0.55, 0.62, 0), paint],              # the leg shield
			[Vector3(0.5, 0.08, 0.3), Vector3(-0.35, 0.78, 0), trim]]:               # the seat
		var b := BoxMesh.new()
		b.size = part[0]
		_mi(root, b, part[2], Transform3D(Basis(), part[1]))
	_mi(root, _capsule(0.025, 0.7), trim, Transform3D(Basis(Vector3.BACK, 0.35), Vector3(0.66, 0.65, 0)))   # the fork
	_mi(root, _capsule(0.02, 0.62), trim, Transform3D(Basis(Vector3.RIGHT, PI / 2.0), Vector3(0.55, 1.0, 0)))   # the bar
	var lamp := BoxMesh.new()
	lamp.size = Vector3(0.04, 0.1, 0.16)
	_mi(root, lamp, _light("head"), Transform3D(Basis(), Vector3(0.62, 0.92, 0)))
	var brake := [_mi(root, lamp, _light("brake_off"), Transform3D(Basis(), Vector3(-0.73, 0.62, 0)))]
	var small := BoxMesh.new()
	small.size = Vector3(0.05, 0.05, 0.06)
	var ind_l := []
	var ind_r := []
	for x in [0.6, -0.72]:
		ind_l.append(_mi(root, small, _light("ind_off"), Transform3D(Basis(), Vector3(x, 0.86 if x > 0 else 0.62, -0.2))))
		ind_r.append(_mi(root, small, _light("ind_off"), Transform3D(Basis(), Vector3(x, 0.86 if x > 0 else 0.62, 0.2))))
	# the rider: seated upright, feet on the board, hands on the bar, a helmet
	var look := k * 37 + 11
	var top := _mat("top_%d" % (look % TOPS.size()), TOPS[look % TOPS.size()], 0.9)
	var bottom := _mat("bot_%d" % ((look / 7) % BOTTOMS.size()), BOTTOMS[(look / 7) % BOTTOMS.size()], 0.9)
	var skin := _mat("skin_%d" % ((look / 31) % SKINS.size()), SKINS[(look / 31) % SKINS.size()], 0.7)
	var torso := Node3D.new()
	torso.position = Vector3(-0.3, 0.85, 0)
	torso.rotation.z = -0.1
	root.add_child(torso)
	_mi(torso, _capsule(0.15, 0.3), bottom, Transform3D(Basis().scaled(Vector3(0.7, 1.0, 1.0)), Vector3(0, 0.06, 0)))
	_mi(torso, _capsule(0.17, 0.5), top, Transform3D(Basis().scaled(Vector3(0.65, 1.0, 1.0)), Vector3(0, 0.33, 0)))
	_mi(torso, _capsule(0.045, 0.14), skin, Transform3D(Basis(), Vector3(0, 0.6, 0)))
	_mi(torso, _sphere(0.13), _mat("helmet_%d" % (k % 3), [Color(0.9, 0.9, 0.88), Color(0.05, 0.05, 0.06),
		Color(0.6, 0.08, 0.06)][k % 3], 0.25, 0.1, true), Transform3D(Basis().scaled(Vector3(1.0, 1.0, 0.9)), Vector3(0.02, 0.74, 0)))
	var visor := BoxMesh.new()
	visor.size = Vector3(0.02, 0.07, 0.16)
	_mi(torso, visor, _mat("glass", Color(0.05, 0.07, 0.09), 0.08, 0.3), Transform3D(Basis(), Vector3(0.13, 0.72, 0)))
	for z in [0.2, -0.2]:
		var sh := Node3D.new()
		sh.position = Vector3(0, 0.5, z)
		sh.rotation.z = 0.85
		torso.add_child(sh)
		_mi(sh, _capsule(0.05, 0.6), top, Transform3D(Basis(), Vector3(0, -0.28, 0)))
		var thigh := Node3D.new()
		thigh.position = Vector3(-0.3, 0.86, z * 0.5)
		thigh.rotation.z = PI / 2.0 - 0.15
		root.add_child(thigh)
		_mi(thigh, _capsule(0.075, 0.44), bottom, Transform3D(Basis(), Vector3(0, -0.2, 0)))
		var shin := Node3D.new()
		shin.position = Vector3(0, -0.42, 0)
		shin.rotation.z = -PI / 2.0 + 0.1
		thigh.add_child(shin)
		_mi(shin, _capsule(0.06, 0.42), bottom, Transform3D(Basis(), Vector3(0, -0.19, 0)))
	return {"wheels": wheels, "brake": brake, "ind_l": ind_l, "ind_r": ind_r, "r": r, "spin": 0.0}


## A cyclist: a city bicycle (wheels, frame, basket) and its rider seated on it, leaning
## forward, hands on the bar; the legs pedal and the wheels turn with its speed (_process).
func _cyclist(body: Node3D, spec: Dictionary) -> Dictionary:
	var look := int(spec.get("look", 0))
	var top := _mat("top_%d" % (look % TOPS.size()), TOPS[look % TOPS.size()], 0.9)
	var bottom := _mat("bot_%d" % ((look / 7) % BOTTOMS.size()), BOTTOMS[(look / 7) % BOTTOMS.size()], 0.9)
	var skin := _mat("skin_%d" % ((look / 31) % SKINS.size()), SKINS[(look / 31) % SKINS.size()], 0.7)
	var hair := _mat("hair_%d" % ((look / 113) % HAIRS.size()), HAIRS[(look / 113) % HAIRS.size()], 0.8)
	var frame_c: Color = [Color(0.85, 0.85, 0.83), Color(0.06, 0.06, 0.07), Color(0.55, 0.08, 0.07),
		Color(0.12, 0.22, 0.45), Color(0.55, 0.56, 0.58)][look % 5]
	var paint := _mat("bike_%s" % frame_c.to_html(), frame_c, 0.35, 0.5)
	var tyre := _mat("tyre", Color(0.04, 0.04, 0.045), 0.9)
	var root := Node3D.new()
	body.add_child(root)
	var wheels := []
	for x in [-0.55, 0.55]:
		var w := Node3D.new()
		w.position = Vector3(x, 0.335, 0)
		root.add_child(w)
		_mi(w, _torus(), tyre, Transform3D(Basis(Vector3.RIGHT, PI / 2.0), Vector3.ZERO))
		_mi(w, _bike_wheel_parts(), _mat("spokes", Color(0.72, 0.73, 0.75), 0.3, 0.8))   # rim, spokes, hub
		wheels.append(w)
		_mi(root, _bike_fender(), paint, Transform3D(Basis(), Vector3(x, 0.335, 0)))
	var crank := Vector3(-0.05, 0.3, 0)
	var seat := Vector3(-0.22, 0.88, 0)
	var head := Vector3(0.42, 0.82, 0)
	for t in [[crank, seat, 0.02], [crank, head, 0.022], [Vector3(-0.55, 0.335, 0), crank, 0.014],
			[Vector3(-0.55, 0.335, 0), seat - Vector3(0, 0.08, 0), 0.014], [Vector3(0.55, 0.335, 0), head, 0.018],
			[head, head + Vector3(-0.06, 0.2, 0), 0.018], [head + Vector3(-0.1, 0.2, -0.27), head + Vector3(-0.1, 0.2, 0.27), 0.014]]:
		var a: Vector3 = t[0]
		var b: Vector3 = t[1]
		var y := (b - a).normalized()
		var x := y.cross(Vector3.BACK).normalized() if absf(y.z) < 0.99 else Vector3.RIGHT
		_mi(root, _capsule(float(t[2]), a.distance_to(b) + 0.02), paint, Transform3D(Basis(x, y, x.cross(y)), (a + b) / 2.0))
	_mi(root, _bike_basket(), _mat("basket", Color(0.2, 0.2, 0.22), 0.45, 0.6), Transform3D(Basis(), head + Vector3(0.2, 0.08, 0)))
	var guard := BoxMesh.new()                               # the chain case (right side), crank to rear axle
	guard.size = Vector3(0.62, 0.11, 0.025)
	_mi(root, guard, paint, Transform3D(Basis(Vector3.BACK, 0.06), Vector3(-0.3, 0.32, 0.075)))
	var crank_node := Node3D.new()                           # the cranks and pedals (turned by _pedal)
	crank_node.position = crank
	root.add_child(crank_node)
	var steel := _mat("crank", Color(0.6, 0.6, 0.62), 0.35, 0.8)
	for k in 2:
		var side := -1.0 if k == 0 else 1.0
		var arm := BoxMesh.new()
		arm.size = Vector3(0.17, 0.025, 0.015)
		_mi(crank_node, arm, steel, Transform3D(Basis(Vector3.BACK, PI * k), Vector3(0.085 * (1 - 2 * k), 0, side * 0.1)))
		var pedal_box := BoxMesh.new()
		pedal_box.size = Vector3(0.09, 0.025, 0.1)
		_mi(crank_node, pedal_box, _mat("pedal", Color(0.1, 0.1, 0.1), 0.7), Transform3D(Basis(),
			Vector3(0.17 * (1 - 2 * k), 0, side * 0.15)))
	_mi(root, _shoe(), _mat("saddle", Color(0.05, 0.05, 0.05), 0.7), Transform3D(Basis(), seat + Vector3(0, 0.05, 0)))
	var grips := [head + Vector3(-0.1, 0.2, -0.25), head + Vector3(-0.1, 0.2, 0.25)]    # left, right
	var rig := _rider_model(root, spec, seat + Vector3(0, 0.05, 0), crank, grips)
	if not rig.is_empty():                                   # a downloaded person on the saddle
		rig["crank_node"] = crank_node
		var phase := float(look % 100) * 0.1
		_pedal(rig, phase)
		return {"bike": true, "rig": rig, "legs": [], "knees": [], "wheels": wheels, "body": root,
			"phase": phase, "amp": 0.0, "stride": 1.0}
	# the rider: hips on the saddle, the torso leaning forward to the bar
	var torso := Node3D.new()
	torso.position = seat + Vector3(0, 0.1, 0)
	torso.rotation.z = -0.35
	root.add_child(torso)
	_mi(torso, _capsule(0.15, 0.3), bottom, Transform3D(Basis().scaled(Vector3(0.7, 1.0, 1.0)), Vector3(0, 0.06, 0)))
	_mi(torso, _capsule(0.17, 0.5), top, Transform3D(Basis().scaled(Vector3(0.65, 1.0, 1.0)), Vector3(0, 0.33, 0)))
	_mi(torso, _capsule(0.045, 0.14), skin, Transform3D(Basis(), Vector3(0, 0.6, 0)))
	_mi(torso, _head_mesh(), skin, Transform3D(Basis(), Vector3(0.02, 0.72, 0)))
	_head_details(torso, look, skin, hair, Vector3(0.02, 0.72, 0))
	for z in [0.2, -0.2]:                                    # arms reaching to the bar
		var sh := Node3D.new()
		sh.position = Vector3(0, 0.5, z)
		sh.rotation.z = 1.25
		torso.add_child(sh)
		_mi(sh, _capsule(0.05, 0.56), top, Transform3D(Basis(), Vector3(0, -0.26, 0)))
		_mi(sh, _sphere(0.045), skin, Transform3D(Basis(), Vector3(0, -0.55, 0)))
	var legs := []
	var knees := []
	for z in [0.1, -0.1]:
		var hip := Node3D.new()
		hip.position = seat + Vector3(0, 0.08, z)
		root.add_child(hip)
		_mi(hip, _capsule(0.075, 0.44), bottom, Transform3D(Basis(), Vector3(0, -0.2, 0)))
		var knee := Node3D.new()
		knee.position = Vector3(0, -0.42, 0)
		hip.add_child(knee)
		_mi(knee, _capsule(0.06, 0.42), bottom, Transform3D(Basis(), Vector3(0, -0.19, 0)))
		_mi(knee, _shoe(), _mat("shoe", Color(0.08, 0.08, 0.08), 0.8), Transform3D(Basis(), Vector3(0.05, -0.4, 0)))
		legs.append(hip)
		knees.append(knee)
	return {"bike": true, "legs": legs, "knees": knees, "wheels": wheels, "body": root,
		"phase": float(look % 100) * 0.1, "amp": 0.0, "stride": 1.0}


const RIDER_LEAN := 0.32       # [rad] a cyclist's upper body forward from upright
const CRANK := 0.17            # [m] the pedal crank's length


## A downloaded adult person (by look) seated on a bicycle: its clips removed, its pelvis on the
## saddle; posed by _pedal (legs to the pedals, hands on the grips, the upper body leaning
## forward). {} if no person model is downloaded.
func _rider_model(root: Node3D, spec: Dictionary, saddle: Vector3, crank: Vector3, grips: Array) -> Dictionary:
	var roles := []
	for role in _models:
		if str(role).begins_with("person_") and not bool(_models[role].get("child", false)):
			roles.append(str(role))
	if roles.is_empty():
		return {}
	roles.sort()
	var look := int(spec.get("look", 0))
	var proto := _person_scene(roles[(look / 3) % roles.size()])
	if proto == null:
		return {}
	var model := proto.duplicate() as Node3D
	var h := clampf(float(spec.get("height", 1.7)), 1.55, 1.85)
	var s := h / float(proto.get_meta("height", 1.7))
	model.transform = Transform3D(Basis(Vector3.UP, PI / 2.0).scaled(Vector3(s, s, s)), Vector3.ZERO)   # +Z -> +X
	root.add_child(model)
	for ap in model.find_children("*", "AnimationPlayer", true, false):
		ap.get_parent().remove_child(ap)                    # (posed here, not by its clips)
		ap.free()
	var sks := model.find_children("*", "Skeleton3D", true, false)
	if sks.is_empty():
		model.queue_free()
		return {}
	var sk := sks[0] as Skeleton3D
	sk.reset_bone_poses()
	var bip := sk.get_bone_name(0).left(5)
	var b := {}
	for name in ["Pelvis", "Spine", "Spine1", "L Thigh", "L Calf", "L Foot", "R Thigh", "R Calf", "R Foot",
			"L Clavicle", "L UpperArm", "L Forearm", "L Hand", "R Clavicle", "R UpperArm", "R Forearm", "R Hand"]:
		b[name] = sk.find_bone(bip + " " + name)
		if b[name] < 0:
			model.queue_free()
			return {}
	var to_model := Transform3D()                            # skeleton space -> the model's root
	var n: Node = sk
	while n != model:
		to_model = (n as Node3D).transform * to_model
		n = n.get_parent()
	var to_body := model.transform * to_model
	var pelvis := to_body * sk.get_bone_global_rest(b["Pelvis"]).origin
	model.position += saddle + Vector3(0.0, 0.05, 0.0) - pelvis   # sitting on it
	to_body = model.transform * to_model
	var to_sk := to_body.affine_inverse()
	var rest := func(name: String) -> Transform3D:
		return sk.get_bone_global_rest(b[name])
	var fwd := (to_sk.basis * Vector3(1, 0, 0)).normalized()
	var up := (to_sk.basis * Vector3(0, 1, 0)).normalized()
	var lean := Basis(up.cross(fwd).normalized(), RIDER_LEAN)
	var sp: Transform3D = rest.call("Spine1")                 # the upper body leans about its lowest joint
	sk.set_bone_pose_rotation(b["Spine1"], ((rest.call("Spine") as Transform3D).basis.inverse() * lean * sp.basis)
		.get_rotation_quaternion())
	var rig := {"sk": sk, "b": b, "to_sk": to_sk, "fwd": fwd, "up": up, "lean": lean, "crank": crank,
		"grips": grips, "near": true}
	for side in ["L", "R"]:
		var t: Transform3D = rest.call(side + " Thigh")
		var c: Transform3D = rest.call(side + " Calf")
		var f: Transform3D = rest.call(side + " Foot")
		rig[side + "leg"] = [t.origin.distance_to(c.origin), c.origin.distance_to(f.origin)]
		var u: Transform3D = rest.call(side + " UpperArm")
		var e: Transform3D = rest.call(side + " Forearm")
		var w: Transform3D = rest.call(side + " Hand")
		rig[side + "arm"] = [u.origin.distance_to(e.origin), e.origin.distance_to(w.origin)]
		# the shoulder where the lean takes it, the arm's frame above it (clavicle) leaned with it
		rig[side + "shoulder"] = sp.origin + lean * (u.origin - sp.origin)
		rig[side + "clav"] = lean * (rest.call(side + " Clavicle") as Transform3D).basis
	_aim_arms(rig)
	return rig


## Two bones from `a` reaching `t` (lengths l1, l2), the joint between them bent towards `pole`.
static func _ik(a: Vector3, t: Vector3, l1: float, l2: float, pole: Vector3) -> Vector3:
	var d := clampf(a.distance_to(t), absf(l1 - l2) + 1e-3, (l1 + l2) * 0.999)
	var dir := (t - a).normalized()
	var ca := clampf((l1 * l1 + d * d - l2 * l2) / (2.0 * l1 * d), -1.0, 1.0)
	var perp := (pole - dir * pole.dot(dir)).normalized()
	return a + dir * l1 * ca + perp * l1 * sqrt(1.0 - ca * ca)


## Turn a bone (global rest basis `rest_basis`, already carried along by its parent's rotation
## `carried`) so that it points from `from` to `to`; returns its new global basis. `parent`: the
## parent's posed global basis (for the bone's local pose).
static func _point(sk: Skeleton3D, bone: int, parent: Basis, carried: Basis, rest_dir: Vector3, to_dir: Vector3) -> Basis:
	var have := (carried * rest_dir).normalized()
	var g := Basis(Quaternion(have, to_dir.normalized())) * carried * sk.get_bone_global_rest(bone).basis
	sk.set_bone_pose_rotation(bone, (parent.inverse() * g).get_rotation_quaternion())
	return g


## The rider's hands on the grips (elbows out and down), once: they stay there.
func _aim_arms(rig: Dictionary) -> void:
	var sk: Skeleton3D = rig.sk
	var b: Dictionary = rig.b
	for k in 2:
		var side: String = ["L", "R"][k]
		var u := sk.get_bone_global_rest(b[side + " UpperArm"])
		var e := sk.get_bone_global_rest(b[side + " Forearm"])
		var w := sk.get_bone_global_rest(b[side + " Hand"])
		var sh: Vector3 = rig[side + "shoulder"]
		var hand: Vector3 = rig.to_sk * (rig.grips[k] as Vector3)
		var outward: Vector3 = (rig.up as Vector3).cross(rig.fwd).normalized() * (1.0 if k == 0 else -1.0)   # (left: up x fwd)
		var pole: Vector3 = outward * 0.6 - (rig.up as Vector3) * 0.6 - (rig.fwd as Vector3) * 0.2
		var lens: Array = rig[side + "arm"]
		var elbow := _ik(sh, hand, lens[0], lens[1], pole)
		var lean: Basis = rig.lean
		var gu := _point(sk, b[side + " UpperArm"], rig[side + "clav"], lean, e.origin - u.origin, elbow - sh)
		var carried := gu * u.basis.inverse()                # the upper arm's turn from its rest
		_point(sk, b[side + " Forearm"], gu, carried, w.origin - e.origin, hand - elbow)


## The rider's legs on the pedals at crank angle `phase` (left; the right half a turn on).
func _pedal(rig: Dictionary, phase: float) -> void:
	if rig.has("crank_node"):
		(rig.crank_node as Node3D).rotation.z = phase       # (the left crank along +X at 0)
	var sk: Skeleton3D = rig.sk
	var b: Dictionary = rig.b
	var spine := sk.get_bone_global_rest(b["Spine"]).basis
	for k in 2:
		var side: String = ["L", "R"][k]
		var ph := phase + PI * k
		var c: Vector3 = rig.crank
		var pedal := c + Vector3(cos(ph) * CRANK, sin(ph) * CRANK, -0.11 if k == 0 else 0.11)
		var ankle: Vector3 = rig.to_sk * (pedal + Vector3(-0.04, 0.09, 0.0))
		var t := sk.get_bone_global_rest(b[side + " Thigh"])
		var cf := sk.get_bone_global_rest(b[side + " Calf"])
		var f := sk.get_bone_global_rest(b[side + " Foot"])
		var lens: Array = rig[side + "leg"]
		var knee := _ik(t.origin, ankle, lens[0], lens[1], rig.fwd)
		var gt := _point(sk, b[side + " Thigh"], spine, Basis(), cf.origin - t.origin, knee - t.origin)
		_point(sk, b[side + " Calf"], gt, gt * t.basis.inverse(), f.origin - cf.origin, ankle - knee)


## A face (eyes, brows, nose, mouth, ears) and a hairstyle by look (short, long, bob, a cap)
## on the head centred at `c` (local +X forward).
func _head_details(parent: Node3D, look: int, skin: Material, hair: Material, c: Vector3) -> void:
	# features on the head's surface (``_head_mesh``: its front at x ~ HEAD_FRONT at the eyes)
	var dark := _mat("eye", Color(0.05, 0.035, 0.025), 0.3)
	var white := _mat("eye_white", Color(0.78, 0.76, 0.72), 0.35)
	for z in [0.031, -0.031]:
		var ex := _head_front(0.022, z) - 0.006          # set into the face
		_mi(parent, _sphere(0.0105), white, Transform3D(Basis().scaled(Vector3(0.7, 0.75, 1.15)), c + Vector3(ex, 0.022, z)))
		_mi(parent, _sphere(0.0058), dark, Transform3D(Basis(), c + Vector3(ex + 0.0065, 0.022, z * 0.97)))
		var lid := BoxMesh.new()                         # an upper lid's shadow line
		lid.size = Vector3(0.004, 0.003, 0.024)
		_mi(parent, lid, _mat("lid", Color(0.18, 0.12, 0.1), 0.6), Transform3D(Basis(Vector3.RIGHT, -signf(z) * 0.12), c + Vector3(ex + 0.0075, 0.0305, z)))
		var brow := BoxMesh.new()
		brow.size = Vector3(0.006, 0.0045, 0.03)
		_mi(parent, brow, hair, Transform3D(Basis(Vector3.RIGHT, signf(z) * 0.12), c + Vector3(_head_front(0.042, z) + 0.002, 0.042, z * 1.05)))
		_mi(parent, _sphere(0.02), skin, Transform3D(Basis().scaled(Vector3(0.45, 1.05, 0.35)), c + Vector3(-0.005, 0.005, signf(z) * 0.078)))  # ears
	var nose := SphereMesh.new()                         # a ridge down from between the eyes, wider at its tip
	nose.radius = 0.5
	nose.height = 1.0
	nose.radial_segments = 12
	nose.rings = 6
	_mi(parent, nose, skin, Transform3D(Basis().scaled(Vector3(0.022, 0.05, 0.022)) * Basis(Vector3.BACK, 0.0),
		c + Vector3(_head_front(-0.002, 0.0) + 0.004, -0.002, 0)))
	var mouth := BoxMesh.new()
	mouth.size = Vector3(0.004, 0.0035, 0.034)
	_mi(parent, mouth, _mat("mouth", Color(0.38, 0.18, 0.16), 0.6), Transform3D(Basis(), c + Vector3(_head_front(-0.042, 0.0) + 0.001, -0.042, 0)))
	match look % 4:
		0:      # short
			_mi(parent, _sphere(0.106), hair, Transform3D(Basis().scaled(Vector3(1.0, 0.85, 0.9)), c + Vector3(-0.022, 0.05, 0)))
		1:      # long, down the back
			_mi(parent, _sphere(0.108), hair, Transform3D(Basis().scaled(Vector3(1.0, 0.9, 0.95)), c + Vector3(-0.02, 0.045, 0)))
			_mi(parent, _capsule(0.085, 0.3), hair, Transform3D(Basis().scaled(Vector3(0.6, 1.0, 1.0)), c + Vector3(-0.07, -0.08, 0)))
		2:      # a bob
			_mi(parent, _sphere(0.112), hair, Transform3D(Basis().scaled(Vector3(0.95, 0.95, 1.0)), c + Vector3(-0.03, 0.03, 0)))
		_:      # a cap
			var cap := _mat("cap_%d" % (look % 3), [Color(0.1, 0.12, 0.3), Color(0.8, 0.8, 0.78), Color(0.5, 0.1, 0.1)][look % 3], 0.7)
			_mi(parent, _sphere(0.108), cap, Transform3D(Basis().scaled(Vector3(1.0, 0.7, 0.95)), c + Vector3(-0.01, 0.06, 0)))
			var brim := BoxMesh.new()
			brim.size = Vector3(0.09, 0.012, 0.15)
			_mi(parent, brim, cap, Transform3D(Basis(), c + Vector3(0.1, 0.07, 0)))


## The head (+X forward, centred on the eyes' height minus 0.02): an egg narrowing to the
## jaw and chin, its back flatter down to the neck, the face a little forward of the sides.
const HEAD_H := 0.118           # [m] half height
func _head_mesh() -> Mesh:
	if _meshes.has("head"):
		return _meshes["head"]
	var st := SurfaceTool.new()
	st.begin(Mesh.PRIMITIVE_TRIANGLES)
	var nv := 18
	var nu := 28
	var pts := []
	for i in nv + 1:
		var phi := PI * float(i) / nv
		var row := []
		for j in nu:
			var th := TAU * float(j) / nu
			row.append(_head_point(phi, th))
		pts.append(row)
	for i in nv:
		for j in nu:
			var j2 := (j + 1) % nu
			var a: Vector3 = pts[i][j]
			var b: Vector3 = pts[i][j2]
			var c2: Vector3 = pts[i + 1][j]
			var d: Vector3 = pts[i + 1][j2]
			for tri in [[a, c2, b], [b, c2, d]]:
				for v in tri:
					st.add_vertex(v)
	st.generate_normals()
	_meshes["head"] = st.commit()
	return _meshes["head"]


static func _head_point(phi: float, th: float) -> Vector3:
	var t := (1.0 - cos(phi)) / 2.0                      # 0 at the crown, 1 under the chin
	var sp := sin(phi)
	var y := cos(phi) * HEAD_H
	var jaw := smoothstep(0.55, 1.0, t)
	var w := 0.074 * sp * (1.0 - 0.3 * jaw)               # half width: narrower at the jaw
	var front := 0.088 * pow(sp, 0.75) * (1.0 - 0.18 * jaw) # the face (forward), the chin less
	var back := 0.098 * sp * (1.0 - 0.4 * smoothstep(0.5, 1.0, t))   # the back of the head, flatter to the neck
	var c := cos(th)
	return Vector3(c * (front if c > 0.0 else back), y, sin(th) * w)


## [m] the head's front (x) at height y (from its centre) and side z: where features sit.
static func _head_front(y: float, z: float) -> float:
	var phi := acos(clampf(y / HEAD_H, -1.0, 1.0))
	var t := (1.0 - cos(phi)) / 2.0
	var jaw := smoothstep(0.55, 1.0, t)
	var front := 0.088 * pow(sin(phi), 0.75) * (1.0 - 0.18 * jaw)
	var w := 0.074 * sin(phi) * (1.0 - 0.3 * jaw)
	return front * sqrt(maxf(1.0 - (z / maxf(w, 1e-3)) * (z / maxf(w, 1e-3)), 0.0))


## A bicycle wheel's rim, 20 spokes and hub (wheel frame: in the XY plane, the axle along Z).
func _bike_wheel_parts() -> Mesh:
	if not _meshes.has("bike_spokes"):
		var st := SurfaceTool.new()
		var rim := TorusMesh.new()
		rim.inner_radius = 0.285
		rim.outer_radius = 0.302
		rim.rings = 24
		rim.ring_segments = 4
		st.append_from(rim, 0, Transform3D(Basis(Vector3.RIGHT, PI / 2.0), Vector3.ZERO))
		for k in 20:
			var spoke := CylinderMesh.new()
			spoke.top_radius = 0.0025
			spoke.bottom_radius = 0.0025
			spoke.height = 0.27
			spoke.radial_segments = 3
			spoke.rings = 1
			var a := TAU * k / 20.0
			var z := 0.02 if k % 2 == 0 else -0.02                # (laced from both hub flanges)
			st.append_from(spoke, 0, Transform3D(Basis(Vector3.BACK, a), Vector3(-sin(a), cos(a), 0) * 0.15 + Vector3(0, 0, z * 0.5)))
		var hub := CylinderMesh.new()
		hub.top_radius = 0.025
		hub.bottom_radius = 0.025
		hub.height = 0.08
		hub.radial_segments = 8
		st.append_from(hub, 0, Transform3D(Basis(Vector3.RIGHT, PI / 2.0), Vector3.ZERO))
		_meshes["bike_spokes"] = st.commit()
	return _meshes["bike_spokes"]


## A mudguard over a wheel's upper part (wheel frame, centred on its axle).
func _bike_fender() -> Mesh:
	if not _meshes.has("bike_fender"):
		var st := SurfaceTool.new()
		for k in 12:
			var a := deg_to_rad(20.0 + 140.0 * (k + 0.5) / 12.0)
			var seg := BoxMesh.new()
			seg.size = Vector3(0.075, 0.006, 0.055)
			st.append_from(seg, 0, Transform3D(Basis(Vector3.BACK, a - PI / 2.0), Vector3(cos(a), sin(a), 0) * 0.36))
		_meshes["bike_fender"] = st.commit()
	return _meshes["bike_fender"]


## A wire basket without a top (centred; +X forward).
func _bike_basket() -> Mesh:
	if not _meshes.has("bike_basket"):
		var st := SurfaceTool.new()
		for part in [[Vector3(0.3, 0.008, 0.36), Vector3(0, -0.12, 0)],
				[Vector3(0.008, 0.24, 0.36), Vector3(0.15, 0, 0)], [Vector3(0.008, 0.24, 0.36), Vector3(-0.15, 0, 0)],
				[Vector3(0.3, 0.24, 0.008), Vector3(0, 0, 0.18)], [Vector3(0.3, 0.24, 0.008), Vector3(0, 0, -0.18)]]:
			var bx := BoxMesh.new()
			bx.size = part[0]
			st.append_from(bx, 0, Transform3D(Basis(), part[1]))
		_meshes["bike_basket"] = st.commit()
	return _meshes["bike_basket"]


func _torus() -> Mesh:
	if not _meshes.has("bike_wheel"):
		var t := TorusMesh.new()
		t.inner_radius = 0.30
		t.outer_radius = 0.335
		t.rings = 20
		t.ring_segments = 6
		_meshes["bike_wheel"] = t
	return _meshes["bike_wheel"]


func _capsule(r: float, h: float) -> Mesh:
	var key := "cap_%.3f_%.3f" % [r, h]
	if not _meshes.has(key):
		var c := CapsuleMesh.new()
		c.radius = r
		c.height = h
		c.radial_segments = 8
		c.rings = 2
		_meshes[key] = c
	return _meshes[key]


func _sphere(r: float) -> Mesh:
	var key := "sph_%.3f" % r
	if not _meshes.has(key):
		var c := SphereMesh.new()
		c.radius = r
		c.height = r * 2.0
		c.radial_segments = 10
		c.rings = 6
		_meshes[key] = c
	return _meshes[key]


## A shoe (+X forward, centred): a rounded upper, lower at the toe, on a flat sole.
func _shoe() -> Mesh:
	if not _meshes.has("shoe"):
		var st := SurfaceTool.new()
		var upper := CapsuleMesh.new()
		upper.radius = 0.048
		upper.height = 0.25
		upper.radial_segments = 14
		upper.rings = 4
		# along X, flattened, the heel a little higher than the toe
		var b := Basis(Vector3.BACK, -PI / 2.0 + 0.06).scaled(Vector3(1.0, 1.0, 1.0))
		st.append_from(upper, 0, Transform3D(Basis().scaled(Vector3(1.0, 0.72, 1.0)) * b, Vector3(0.0, 0.004, 0.0)))
		var sole := BoxMesh.new()
		sole.size = Vector3(0.245, 0.018, 0.092)
		st.append_from(sole, 0, Transform3D(Basis(), Vector3(0.0, -0.026, 0.0)))
		_meshes["shoe"] = st.commit()
	return _meshes["shoe"]
