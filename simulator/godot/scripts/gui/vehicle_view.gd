## Visual car model attached to the physics body (display only): a lofted body
## (car_body.gd), wheels (steered and spinning), headlights, tail/brake lights,
## reverse lights and turn indicators driven by the simulated vehicle state.
## Vehicle local axes: +X forward, +Y up, -Z left; origin at the rear axle.
extends Node3D

const D = preload("res://scripts/gui/draw3d.gd")
const CarBody = preload("res://scripts/gui/car_body.gd")
const CAR_PAINT = preload("res://scripts/gui/car_paint.gdshader")

const PAINT := Color(0.16, 0.42, 0.86)
const CITY_PAINT := Color(0.20, 0.21, 0.23)     # dark grey metallic (the camera sees its bonnet)
const GLASS := Color(0.06, 0.08, 0.12)        # tinted and opaque: the body has no interior
const TRIM := Color(0.07, 0.07, 0.08)
const AMBER := Color(1.0, 0.58, 0.05)
const RED := Color(1.0, 0.08, 0.06)
const WHITE := Color(1.0, 0.98, 0.92)
const WHEEL_RADIUS := 0.33

var _front_pivots: Array[Node3D] = []
var _spinners: Array[Node3D] = []
var _spin := 0.0
var _left_mat: StandardMaterial3D
var _right_mat: StandardMaterial3D
var _brake_mat: StandardMaterial3D
var _reverse_mat: StandardMaterial3D


var _model_wheels := []          # with the Blender model: [node, front, base basis] per wheel


func build(vp: Dictionary, paint_color: Color = PAINT, models: Dictionary = {}) -> void:
	for c in get_children():
		c.free()
	_front_pivots.clear()
	_spinners.clear()
	_model_wheels.clear()
	var L: float = vp.wheel_base
	var T: float = vp.wheel_tread
	var fo: float = vp.front_overhang
	var ro: float = vp.rear_overhang
	var W: float = T + vp.left_overhang + vp.right_overhang
	var H: float = vp.get("vehicle_height", 1.5)
	var length := fo + L + ro
	var x_front := L + fo
	var x_rear := -ro
	var zc: float = -(vp.left_overhang - vp.right_overhang) / 2.0
	var paint := StandardMaterial3D.new()
	paint.albedo_color = paint_color
	paint.metallic = 0.55
	paint.roughness = 0.32
	paint.clearcoat_enabled = true       # car paint: a glossy clear coat over the metallic base
	paint.clearcoat = 0.8
	paint.clearcoat_roughness = 0.12
	var glass := StandardMaterial3D.new()
	glass.albedo_color = GLASS
	glass.metallic = 0.3
	glass.roughness = 0.08
	var trim := D.mat(TRIM)
	_brake_mat = D.mat(RED, false, 0.6)
	_reverse_mat = D.mat(WHITE, false, 0.0)
	_left_mat = D.mat(AMBER, false, 0.0)
	_right_mat = D.mat(AMBER, false, 0.0)
	if models.has("car_sedan") and _build_model(str(models["car_sedan"].get("path", "")), paint_color, L, length, W, H, ro, zc):
		return

	# body: a lofted sedan (car_body.gd) over the wheel base and overhangs
	var spec := CarBody.spec("sedan", x_rear, x_front, W - 0.02, H, [0.0, L], WHEEL_RADIUS, zc)
	var body := MeshInstance3D.new()
	body.mesh = CarBody.build(spec)
	var body_paint := ShaderMaterial.new()             # the same paint with panel gaps (car_paint.gdshader)
	body_paint.shader = CAR_PAINT
	body_paint.set_shader_parameter("paint", paint_color)
	body_paint.set_shader_parameter("doors", Vector4(x_rear + 1.05, x_rear + 2.25, x_front - 1.25, 0))
	body_paint.set_shader_parameter("ends", Vector2(x_rear + 0.85, x_front - 1.15))
	body_paint.set_shader_parameter("heights", Vector2(0.32, float(spec.belt)))
	body.set_surface_override_material(CarBody.PAINT, body_paint)
	body.set_surface_override_material(CarBody.GLASS, glass)
	body.set_surface_override_material(CarBody.TRIM, trim)
	add_child(body)
	for s in [-1.0, 1.0]:                        # door mirrors
		_part(Vector3(0.14, 0.11, 0.2), Vector3(x_front - 1.3, float(spec.belt) + 0.06, zc + s * (W / 2.0 + 0.04)), paint)

	# wheels: tyre + rim; the front pair is steered
	var tyre := D.mat(Color(0.05, 0.05, 0.055))
	var rim := StandardMaterial3D.new()
	rim.albedo_color = Color(0.72, 0.74, 0.77)
	rim.metallic = 0.8
	rim.roughness = 0.3
	for i in 4:
		var pivot := Node3D.new()
		pivot.position = Vector3(L if i >= 2 else 0.0, WHEEL_RADIUS, -T / 2.0 if i % 2 == 0 else T / 2.0)
		add_child(pivot)
		var spinner := Node3D.new()
		pivot.add_child(spinner)
		var t := _cylinder(WHEEL_RADIUS, 0.23, tyre)
		spinner.add_child(t)
		var r := _cylinder(WHEEL_RADIUS * 0.58, 0.245, rim)
		spinner.add_child(r)
		for k in 5:                                       # five spokes
			var spoke := D.box(Vector3(WHEEL_RADIUS * 0.58, 0.05, 0.25), rim)
			spoke.transform = Transform3D(Basis(Vector3.BACK, TAU * k / 5.0), Basis(Vector3.BACK, TAU * k / 5.0) * Vector3(WHEEL_RADIUS * 0.3, 0, 0))
			spinner.add_child(spoke)
		_spinners.append(spinner)
		if i >= 2:
			_front_pivots.append(pivot)

	# lamps
	var head := D.mat(WHITE, false, 2.5)
	_brake_mat = D.mat(RED, false, 0.6)
	_reverse_mat = D.mat(WHITE, false, 0.0)
	_left_mat = D.mat(AMBER, false, 0.0)
	_right_mat = D.mat(AMBER, false, 0.0)
	var y_front := float(spec.lamp_front)       # under the silhouette at the bumpers
	var y_rear := float(spec.lamp_rear)
	var half := W / 2.0 * CarBody.END_WIDTH      # the bumper faces are narrower in plan
	for s in [-1.0, 1.0]:
		var side_z: float = zc + s * (half - 0.30)
		_part(Vector3(0.04, 0.11, 0.36), Vector3(x_front + 0.0, y_front, side_z), head)
		_part(Vector3(0.04, 0.13, 0.38), Vector3(x_rear - 0.0, y_rear, side_z), _brake_mat)
		_part(Vector3(0.04, 0.07, 0.14), Vector3(x_rear - 0.0, y_rear - 0.13, zc + s * (half - 0.62)), _reverse_mat)
		var ind := _left_mat if s < 0.0 else _right_mat   # Godot local -Z is left
		var corner_z: float = zc + s * (half - 0.05)
		_part(Vector3(0.05, 0.08, 0.10), Vector3(x_front + 0.0, y_front, corner_z), ind)
		_part(Vector3(0.05, 0.08, 0.10), Vector3(x_rear - 0.0, y_rear, corner_z), ind)
		_part(Vector3(0.14, 0.05, 0.02), Vector3(L * 0.86, y_front + 0.06, zc + s * (W / 2.0 - 0.01)), ind)   # side repeater


## The Blender sedan (tools/blender/make_vehicles.py) scaled to the vehicle's size, its rear
## axle on the origin: paint with panel gaps, the lamps on the materials update_from drives,
## the wheels steered and spinning; false if it cannot be loaded.
func _build_model(path: String, paint_color: Color, L: float, length: float, W: float, H: float, ro: float,
		zc: float) -> bool:
	var doc := GLTFDocument.new()
	var state := GLTFState.new()
	if doc.append_from_file(path, state) != OK:
		push_error("vehicle: cannot load %s" % path)
		return false
	var model: Node3D = doc.generate_scene(state)
	var sx := length / 4.5                                # the sedan's length, height, width, wheel base
	var sy := H / 1.45
	var sz := W / 1.76
	model.scale = Vector3(sx, sy, sz)
	model.position = Vector3(1.35 * sx, 0, zc)            # its rear axle (x = -1.35) on the origin
	add_child(model)
	var paint := ShaderMaterial.new()
	paint.shader = CAR_PAINT
	paint.set_shader_parameter("paint", paint_color)
	paint.set_shader_parameter("doors", Vector4(-2.25 + 1.05, -2.25 + 2.2, 2.25 - 1.25, 0))
	paint.set_shader_parameter("ends", Vector2(-2.25 + 0.85, 2.25 - 1.15))
	paint.set_shader_parameter("heights", Vector2(0.32, 0.92))
	var head := D.mat(WHITE, false, 2.5)
	for n in model.find_children("*", "", true, false):
		var name := String(n.name)
		if n is MeshInstance3D:
			var mi := n as MeshInstance3D
			for i in mi.mesh.get_surface_count():
				var mat := mi.mesh.surface_get_material(i)
				if mat != null and mat.resource_name == "paint":
					mi.set_surface_override_material(i, paint)
				elif mat != null and mat.resource_name == "glass":
					mi.set_surface_override_material(i, CarBody.car_glass())
			if name.begins_with("lamp_brake"):
				mi.material_override = _brake_mat
			elif name.begins_with("lamp_head"):
				mi.material_override = head
			elif name.begins_with("ind_left"):
				mi.material_override = _left_mat
			elif name.begins_with("ind_right"):
				mi.material_override = _right_mat
		if name.begins_with("wheel_") and n is Node3D:
			_model_wheels.append([n, name.begins_with("wheel_f"), (n as Node3D).basis])   # its axle: local Y
	return true


## Called every rendered frame with the latest state reply.
func update_from(vehicle: Node, s: Dictionary, delta: float) -> void:
	rotation.z = float(s.get("pitch", 0.0))     # nose up on a grade (the body itself stays level)
	if _front_pivots.size() == 2:
		_front_pivots[0].rotation.y = vehicle.wheel_angles[0]
		_front_pivots[1].rotation.y = vehicle.wheel_angles[1]
	var v: float = s.v_local[0]
	_spin = fmod(_spin - v * delta / WHEEL_RADIUS, TAU)
	for sp in _spinners:
		sp.rotation.z = _spin
	for w in _model_wheels:                              # the model's wheels: steered (front) and spinning
		var steer: float = 0.0
		if w[1]:
			steer = vehicle.wheel_angles[0] if (w[0] as Node3D).position.z < 0.0 else vehicle.wheel_angles[1]
		(w[0] as Node3D).basis = Basis(Vector3.UP, steer) * (w[2] as Basis) * Basis(Vector3.UP, _spin)
	_left_mat.emission_energy_multiplier = 4.0 if vehicle.left_lamp_on else 0.0
	_left_mat.albedo_color = AMBER if vehicle.left_lamp_on else AMBER.darkened(0.55)
	_right_mat.emission_energy_multiplier = 4.0 if vehicle.right_lamp_on else 0.0
	_right_mat.albedo_color = AMBER if vehicle.right_lamp_on else AMBER.darkened(0.55)
	var gear := int(s.gear)
	var dir := 1 if gear == 4 else (-1 if gear == 2 else 0)
	var braking: bool = dir == 0 or bool(s.shifting) or float(s.accel_actual) * dir < -0.05
	_brake_mat.emission_energy_multiplier = 3.5 if braking else 0.5
	_reverse_mat.emission_energy_multiplier = 3.0 if gear == 2 else 0.0
	_reverse_mat.albedo_color = WHITE if gear == 2 else WHITE.darkened(0.6)


func _part(size: Vector3, pos: Vector3, material: Material) -> MeshInstance3D:
	var mi := D.box(size, material)
	mi.position = pos
	add_child(mi)
	return mi


static func _cylinder(radius: float, width: float, material: Material) -> MeshInstance3D:
	var mi := MeshInstance3D.new()
	var c := CylinderMesh.new()
	c.top_radius = radius
	c.bottom_radius = radius
	c.height = width
	c.radial_segments = 24
	c.material = material
	mi.mesh = c
	mi.rotation = Vector3(PI / 2.0, 0, 0)    # axis along the axle (local Z)
	return mi
