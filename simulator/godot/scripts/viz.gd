## GUI visualization (cosmetic only; never touches physics state).
## Ground grid, map bounds, obstacles, goal marker, vehicle body + steered
## wheels, planned path / trajectory window / MPC prediction / driven trail,
## and a HUD label. Created only when not running headless.
extends Node3D

const CameraRig = preload("res://scripts/camera_rig.gd")

var cam: Node3D
var hud: Label
var _scene_root: Node3D
var _path_mesh := ImmediateMesh.new()
var _planned_mesh := ImmediateMesh.new()
var _predicted_mesh := ImmediateMesh.new()
var _trail_mesh := ImmediateMesh.new()
var _trail: PackedVector3Array = []
var _front_wheels: Array[Node3D] = []
var _lamps_left: Array[MeshInstance3D] = []    # front + rear turn signal lamps per side
var _lamps_right: Array[MeshInstance3D] = []
var _lamp_on_mat := _mat(Color(1.0, 0.62, 0.0), true)
var _lamp_off_mat := _mat(Color(0.35, 0.22, 0.05))
var _viz_text := ""
var _path: Array = []
var _planned: Array = []
var _predicted: Array = []


func _ready() -> void:
	var env := WorldEnvironment.new()
	env.environment = Environment.new()
	env.environment.background_mode = Environment.BG_COLOR
	env.environment.background_color = Color(0.12, 0.13, 0.15)
	env.environment.ambient_light_source = Environment.AMBIENT_SOURCE_COLOR
	env.environment.ambient_light_color = Color(0.55, 0.55, 0.6)
	add_child(env)
	var sun := DirectionalLight3D.new()
	sun.rotation = Vector3(deg_to_rad(-55), deg_to_rad(30), 0)
	add_child(sun)
	for m in [_path_mesh, _planned_mesh, _predicted_mesh, _trail_mesh]:
		var mi := MeshInstance3D.new()
		mi.mesh = m
		add_child(mi)
	cam = CameraRig.new()
	add_child(cam)
	var layer := CanvasLayer.new()
	add_child(layer)
	hud = Label.new()
	hud.position = Vector2(12, 8)
	hud.add_theme_color_override("font_color", Color(1, 1, 1))
	hud.add_theme_color_override("font_outline_color", Color(0, 0, 0))
	hud.add_theme_constant_override("outline_size", 4)
	layer.add_child(hud)


static func _mat(color: Color, unshaded := false) -> StandardMaterial3D:
	var m := StandardMaterial3D.new()
	m.albedo_color = color
	if unshaded:
		m.shading_mode = BaseMaterial3D.SHADING_MODE_UNSHADED
	if color.a < 1.0:
		m.transparency = BaseMaterial3D.TRANSPARENCY_ALPHA
	return m


static func _box(size: Vector3, color: Color) -> MeshInstance3D:
	var mi := MeshInstance3D.new()
	var b := BoxMesh.new()
	b.size = size
	b.material = _mat(color)
	mi.mesh = b
	return mi


func build_scene(scene: Dictionary, vp: Dictionary, vehicle: Node3D) -> void:
	if _scene_root != null:
		_scene_root.free()
	_scene_root = Node3D.new()
	add_child(_scene_root)
	_trail.clear()
	_path = []
	_planned = []
	_predicted = []
	var bounds: Array = scene.get("bounds", [-20.0, 20.0, -20.0, 20.0])
	var x0 := float(bounds[0]); var x1 := float(bounds[1])
	var z0 := float(bounds[2]); var z1 := float(bounds[3])
	# ground + 1 m grid + bounds outline
	var ground := _box(Vector3(x1 - x0 + 20.0, 0.02, z1 - z0 + 20.0), Color(0.22, 0.24, 0.26))
	ground.position = Vector3((x0 + x1) / 2.0, -0.02, (z0 + z1) / 2.0)
	_scene_root.add_child(ground)
	var lines := ImmediateMesh.new()
	lines.surface_begin(Mesh.PRIMITIVE_LINES, _mat(Color(0.38, 0.4, 0.43), true))
	for gx in range(int(floor(x0)), int(ceil(x1)) + 1):
		lines.surface_add_vertex(Vector3(gx, 0.005, z0)); lines.surface_add_vertex(Vector3(gx, 0.005, z1))
	for gz in range(int(floor(z0)), int(ceil(z1)) + 1):
		lines.surface_add_vertex(Vector3(x0, 0.005, gz)); lines.surface_add_vertex(Vector3(x1, 0.005, gz))
	lines.surface_end()
	lines.surface_begin(Mesh.PRIMITIVE_LINE_STRIP, _mat(Color(1.0, 0.85, 0.2), true))
	for v in [Vector3(x0, 0.02, z0), Vector3(x1, 0.02, z0), Vector3(x1, 0.02, z1), Vector3(x0, 0.02, z1), Vector3(x0, 0.02, z0)]:
		lines.surface_add_vertex(v)
	lines.surface_end()
	var lmi := MeshInstance3D.new()
	lmi.mesh = lines
	_scene_root.add_child(lmi)
	# obstacles
	for ob in scene.get("obstacles", []):
		var h := float(ob.get("height", 1.5))
		var mi := _box(Vector3(float(ob.length), h, float(ob.width)), Color(0.7, 0.35, 0.3))
		mi.transform = Transform3D(Basis(Vector3.UP, float(ob.get("rot_y", 0.0))),
			Vector3(float(ob.x), h / 2.0, float(ob.z)))
		_scene_root.add_child(mi)
	# goal marker: footprint outline-ish flat box + arrow
	if scene.has("goal") and scene.goal != null:
		var g: Dictionary = scene.goal
		var marker := Node3D.new()
		marker.transform = Transform3D(Basis(Vector3.UP, float(g.get("rot_y", 0.0))),
			Vector3(float(g.x), 0.0, float(g.z)))
		var L: float = vp.get("wheel_base", 2.79)
		var len_: float = vp.get("front_overhang", 0.9) + L + vp.get("rear_overhang", 1.0)
		var wid: float = vp.get("wheel_tread", 1.6) + vp.get("left_overhang", 0.15) + vp.get("right_overhang", 0.15)
		var pad := _box(Vector3(len_, 0.01, wid), Color(0.2, 0.9, 0.3, 0.35))
		pad.position = Vector3((L + vp.get("front_overhang", 0.9) - vp.get("rear_overhang", 1.0)) / 2.0, 0.01, 0)
		marker.add_child(pad)
		var arrow := _box(Vector3(1.2, 0.03, 0.12), Color(0.2, 1.0, 0.3))
		arrow.position = Vector3(0.6, 0.03, 0)
		marker.add_child(arrow)
		_scene_root.add_child(marker)
	_build_vehicle_visual(vp, vehicle)
	cam.set_target(vehicle, Vector3((x0 + x1) / 2.0, 0, (z0 + z1) / 2.0), maxf(x1 - x0, z1 - z0))


func _build_vehicle_visual(vp: Dictionary, vehicle: Node3D) -> void:
	_front_wheels.clear()
	_lamps_left.clear()
	_lamps_right.clear()
	var L: float = vp.wheel_base
	var T: float = vp.wheel_tread
	var len_: float = vp.front_overhang + L + vp.rear_overhang
	var wid: float = T + vp.left_overhang + vp.right_overhang
	var h: float = vp.get("vehicle_height", 1.5)
	var body := _box(Vector3(len_, h * 0.6, wid), Color(0.25, 0.5, 0.9, 0.8))
	body.position = Vector3((L + vp.front_overhang - vp.rear_overhang) / 2.0, 0.35 + h * 0.3,
		-(vp.left_overhang - vp.right_overhang) / 2.0)
	vehicle.add_child(body)
	var nose := _box(Vector3(0.3, 0.05, wid * 0.6), Color(1, 1, 1))
	nose.position = Vector3(L + vp.front_overhang - 0.2, 0.36 + h * 0.6, 0)
	vehicle.add_child(nose)
	for i in 4:
		var pivot := Node3D.new()
		pivot.position = Vector3(L if i >= 2 else 0.0, 0.33, -T / 2.0 if i % 2 == 0 else T / 2.0)
		var wheel := MeshInstance3D.new()
		var cyl := CylinderMesh.new()
		cyl.top_radius = 0.33
		cyl.bottom_radius = 0.33
		cyl.height = 0.22
		cyl.material = _mat(Color(0.08, 0.08, 0.08))
		wheel.mesh = cyl
		wheel.rotation = Vector3(PI / 2.0, 0, 0)
		pivot.add_child(wheel)
		vehicle.add_child(pivot)
		if i >= 2:
			_front_wheels.append(pivot)
	# turn signal lamps at the four corners (Godot local -Z = left)
	var x_front: float = L + vp.front_overhang - 0.05
	var x_rear: float = -vp.rear_overhang + 0.05
	var z_left: float = -(T / 2.0 + vp.left_overhang) + 0.12
	var z_right: float = T / 2.0 + vp.right_overhang - 0.12
	for corner in [[x_front, z_left, true], [x_rear, z_left, true], [x_front, z_right, false], [x_rear, z_right, false]]:
		var lamp := _box(Vector3(0.14, 0.12, 0.24), Color(0.35, 0.22, 0.05))
		lamp.position = Vector3(corner[0], 0.35 + h * 0.45, corner[1])
		lamp.material_override = _lamp_off_mat
		vehicle.add_child(lamp)
		if corner[2]:
			_lamps_left.append(lamp)
		else:
			_lamps_right.append(lamp)


func update_vehicle(vehicle: Node3D, s: Dictionary) -> void:
	if _front_wheels.size() == 2:
		_front_wheels[0].rotation.y = vehicle.wheel_angles[0]
		_front_wheels[1].rotation.y = vehicle.wheel_angles[1]
	for lamp in _lamps_left:
		lamp.material_override = _lamp_on_mat if vehicle.left_lamp_on else _lamp_off_mat
	for lamp in _lamps_right:
		lamp.material_override = _lamp_on_mat if vehicle.right_lamp_on else _lamp_off_mat
	var gear_names := {0: "NONE", 1: "P", 2: "R", 3: "N", 4: "D"}
	var turn_names := {0: "-", 1: "LEFT", 2: "RIGHT"}
	var signals: String = "HAZARD" if s.hazard_lights else ""
	if int(s.turn_indicator) != 0:
		signals += (" + " if signals != "" else "") + "turn " + str(turn_names.get(int(s.turn_indicator), "?"))
	hud.text = "t = %.2f s   v = %+.2f m/s   steer = %+.1f deg   accel = %+.2f m/s2   gear = %s%s   signals = %s\ncamera: [1] top  [2] chase  [3] free (WASD/QE + right mouse)\n%s" % [
		s.time, s.v_local[0], rad_to_deg(s.steer), s.accel_actual,
		gear_names.get(s.gear, "?"), " (shifting)" if s.shifting else "", signals if signals != "" else "off",
		_viz_text]


static func _strip(mesh: ImmediateMesh, pts: Array, color: Color, y: float) -> void:
	if pts.size() < 2:
		return
	mesh.surface_begin(Mesh.PRIMITIVE_LINE_STRIP, _mat(color, true))
	for q in pts:
		if q is Vector3:
			mesh.surface_add_vertex(Vector3(q.x, y, q.z))
		else:
			mesh.surface_add_vertex(Vector3(float(q[0]), y, float(q[1])))
	mesh.surface_end()


func update_viz(msg: Dictionary) -> void:
	if msg.has("path"):
		_path = msg.path
		_path_mesh.clear_surfaces()
		_strip(_path_mesh, _path, Color(0.6, 0.6, 0.65), 0.03)
	_planned = msg.get("planned", [])
	_predicted = msg.get("predicted", [])
	_viz_text = str(msg.get("text", ""))
	_planned_mesh.clear_surfaces()
	_strip(_planned_mesh, _planned, Color(0.2, 0.8, 1.0), 0.05)
	_predicted_mesh.clear_surfaces()
	_strip(_predicted_mesh, _predicted, Color(1.0, 0.3, 0.9), 0.07)


func add_trail_point(x: float, z: float) -> void:
	var v := Vector3(x, 0.04, z)
	if _trail.is_empty() or _trail[_trail.size() - 1].distance_to(v) > 0.05:
		_trail.append(v)
		_trail_mesh.clear_surfaces()
		_strip(_trail_mesh, Array(_trail), Color(1.0, 0.6, 0.1), 0.04)
