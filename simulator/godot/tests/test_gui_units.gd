## Unit tests of GUI scripts that need no window (run headless):
##   godot --headless --path simulator/godot --script res://tests/test_gui_units.gd -- --glb=<file>
## Prints "PASS <n>" or the failures and exits with 0 / 1 (tests/integration/test_godot_gui_units.py).
extends SceneTree

const Operator = preload("res://scripts/gui/operator.gd")
const WorldView = preload("res://scripts/gui/world_view.gd")
const CameraRig = preload("res://scripts/gui/camera_rig.gd")

var failures: Array[String] = []
var checks := 0


func check(ok: bool, what: String) -> void:
	checks += 1
	if not ok:
		failures.append(what)


var _ran := false


## Runs on the first frame: the root is not in the tree yet in _init() / _initialize().
func _process(_delta: float) -> bool:
	if _ran:
		return false
	_ran = true
	_run()
	return false


func _run() -> void:
	_test_operator()
	await _test_camera()
	_test_gltf()
	if failures.is_empty():
		print("PASS %d" % checks)
		quit(0)
	else:
		for f in failures:
			print("FAIL ", f)
		quit(1)


func _test_operator() -> void:
	var op := Operator.new()
	op.advance({"up": true}, 0.25)
	check(is_equal_approx(op.accelerator, 0.4), "accelerator builds up (%f)" % op.accelerator)
	op.advance({"up": true, "down": true}, 0.1)
	check(op.brake > 0.0 and op.accelerator < 0.4, "brake pressed: accelerator released")
	op.advance({"space": true}, 0.01)
	check(op.brake == 1.0, "space = full brake")
	op.advance({}, 1.0)
	check(op.brake == 0.0 and op.accelerator == 0.0, "pedals return to zero")
	op.advance({"left": true}, 0.5)
	check(op.steering > 0.4 and op.steering < 0.5, "left steers +left (%f)" % op.steering)
	op.advance({"left": true}, 5.0)
	check(op.steering == 1.0, "steering is limited to full lock")
	op.advance({}, 0.3)
	check(op.steering < 1.0 and op.steering > 0.0, "the wheel returns towards the centre")
	op.advance({}, 5.0)
	check(op.steering == 0.0, "the wheel stops at the centre")
	op.advance({"right": true}, 0.5)
	check(op.steering < 0.0, "right steers -right")
	check(op.gear == Operator.GEAR_NONE, "no gear selected before a key")
	check(op.press(KEY_D) and op.gear == Operator.GEAR_DRIVE, "D selects drive")
	check(op.press(KEY_R) and op.gear == Operator.GEAR_REVERSE, "R selects reverse")
	op.press(KEY_Z)
	check(op.turn_indicator == Operator.TURN_LEFT, "Z: left indicator")
	op.press(KEY_Z)
	check(op.turn_indicator == Operator.TURN_OFF, "Z again cancels")
	op.press(KEY_C)
	op.press(KEY_X)
	check(op.turn_indicator == Operator.TURN_RIGHT and op.hazard_lights, "C: right indicator, X: hazard")
	op.letters_enabled = false
	check(not op.press(KEY_P) and op.gear == Operator.GEAR_REVERSE, "letter keys belong to the free camera")
	op.reset()
	check(op.gear == Operator.GEAR_NONE and not op.hazard_lights and op.steering == 0.0, "reset")
	op.free()


func _press(rig: Node, button: int, pressed: bool) -> void:
	var e := InputEventMouseButton.new()
	e.button_index = button
	e.pressed = pressed
	rig._unhandled_input(e)


func _move(rig: Node, rel: Vector2, mask: int, shift := false) -> void:
	var e := InputEventMouseMotion.new()
	e.relative = rel
	e.button_mask = mask
	e.shift_pressed = shift
	rig._unhandled_input(e)


func _key(rig: Node, key: int) -> void:
	var e := InputEventKey.new()
	e.keycode = key
	e.pressed = true
	rig._unhandled_input(e)


## Ground point (x, z) under the screen point `at` of the orthographic top view.
func _under(rig: Node, at: Vector2) -> Vector2:
	var p: Vector3 = rig.cam.project_ray_origin(at)
	return Vector2(p.x, p.z)


func _elevation(v: Vector3) -> float:
	return asin(v.y / v.length())


func _test_camera() -> void:
	var rig := CameraRig.new()
	root.add_child(rig)
	var car := Node3D.new()
	root.add_child(car)
	car.global_transform = Transform3D(Basis(Vector3.UP, 0.7), Vector3(12, 0, -5))
	rig.set_target(car, Vector3.ZERO, Vector2(400, 300))
	var settle := 10.0    # one _process step of this length reaches the goal (easing 1 - e^-60)
	# chase: drag orbits around the look point, the camera's key resets the default view
	rig.set_mode(CameraRig.Mode.CHASE)
	rig._process(0.0)
	var home: Transform3D = rig.cam.global_transform
	var look := car.global_position + car.global_basis.x * 2.5 + Vector3(0, 0.5, 0)
	_press(rig, MOUSE_BUTTON_LEFT, true)
	_move(rig, Vector2(120, 40), MOUSE_BUTTON_MASK_LEFT)
	_press(rig, MOUSE_BUTTON_LEFT, false)
	rig._process(settle)
	var moved: Transform3D = rig.cam.global_transform
	check(moved.origin.distance_to(home.origin) > 2.0, "chase: drag orbits the camera")
	check(absf(moved.origin.distance_to(look) - home.origin.distance_to(look)) < 1e-3, "chase: orbit keeps the distance")
	_move(rig, Vector2(300, 0), MOUSE_BUTTON_MASK_LEFT)
	rig._process(settle)
	check(rig.cam.global_transform.origin.is_equal_approx(moved.origin), "chase: no drag after the release")
	_key(rig, KEY_2)
	rig._process(0.0)
	check(rig.cam.global_transform.origin.is_equal_approx(home.origin), "chase: its key again resets the view")
	_press(rig, MOUSE_BUTTON_WHEEL_UP, true)
	rig._process(settle)
	check(rig.cam.global_transform.origin.distance_to(look) < home.origin.distance_to(look), "chase: wheel up comes closer")
	# chase / overview: the elevation stays above the horizontal however far one drags
	_press(rig, MOUSE_BUTTON_RIGHT, true)
	_move(rig, Vector2(0, -5000), MOUSE_BUTTON_MASK_RIGHT)
	rig._process(settle)
	var el := _elevation(rig.cam.global_position - look)
	check(absf(el - CameraRig.MIN_ELEVATION) < 1e-3, "chase: the orbit stops just above the horizontal (%f)" % el)
	_move(rig, Vector2(0, 100), MOUSE_BUTTON_MASK_RIGHT)
	rig._process(settle)
	el = _elevation(rig.cam.global_position - look)
	check(absf(el - CameraRig.MIN_ELEVATION - 100 * CameraRig.ROTATE_RATE) < 1e-3, "chase: no dead zone after the limit (%f)" % el)
	_move(rig, Vector2.ZERO, 0)   # released outside the window
	_move(rig, Vector2(0, 100), MOUSE_BUTTON_MASK_RIGHT)
	check(rig._drag == -1, "a drag ends when its button is no longer held")
	# chase: a world wall between the vehicle and the camera moves the camera in front of it,
	# a scripted actor does not
	_key(rig, KEY_2)
	rig._process(0.0)
	var clear: float = rig.cam.global_position.distance_to(look)
	var eye_dir: Vector3 = (rig.cam.global_position - look).normalized()
	for group in ["actor", "world"]:
		var wall := StaticBody3D.new()
		wall.collision_layer = 1
		wall.add_to_group(group)
		var cs := CollisionShape3D.new()
		var box := BoxShape3D.new()
		box.size = Vector3(20, 20, 0.2)   # the face towards the camera 0.1 m before the centre
		cs.shape = box
		wall.add_child(cs)
		root.add_child(wall)
		wall.global_transform = Transform3D(Basis.looking_at(eye_dir), look + eye_dir * clear * 0.5)
		await physics_frame      # the body enters the physics space
		await physics_frame
		rig._process(settle)
		var d: float = rig.cam.global_position.distance_to(look)
		if group == "actor":
			check(absf(d - clear) < 1e-3, "chase: an actor does not move the camera (%f, %f)" % [d, clear])
		else:
			check(absf(d - (clear * 0.5 - 0.1 - CameraRig.WALL_GAP)) < 1e-3, "chase: the camera stays in front of a wall (%f, %f)" % [d, clear])
		wall.free()
	await physics_frame
	rig._process(settle)
	check(absf(rig.cam.global_position.distance_to(look) - clear) < 1e-3, "chase: back out without the wall")
	# top: wheel zooms about the cursor, a drag moves the map with the mouse
	_key(rig, KEY_1)
	rig._process(0.0)
	var at := Vector2(rig._viewport_size().x * 0.8, rig._viewport_size().y * 0.3)
	var p0 := _under(rig, at)
	var s0: float = rig.cam.size
	rig.zoom(0.5, at)
	rig._process(settle)
	check(is_equal_approx(rig.cam.size, s0 * 0.5), "top: zoom halves the size")
	check(_under(rig, at).distance_to(p0) < 1e-2, "top: the point under the cursor stays (%s, %s)" % [_under(rig, at), p0])
	var q0 := _under(rig, at)
	_press(rig, MOUSE_BUTTON_LEFT, true)
	_move(rig, Vector2(-60, 25), MOUSE_BUTTON_MASK_LEFT)
	_press(rig, MOUSE_BUTTON_LEFT, false)
	rig._process(settle)
	check(_under(rig, at + Vector2(-60, 25)).distance_to(q0) < 1e-2, "top: the map follows the mouse")
	_key(rig, KEY_1)
	rig._process(0.0)
	check(is_equal_approx(rig.cam.size, s0) and _under(rig, at).distance_to(p0) < 1e-3, "top: its key again resets the view")
	# overview: orbit keeps the focus in the middle, middle drag pans it
	_key(rig, KEY_4)
	rig._process(0.0)
	var ov: Transform3D = rig.cam.global_transform
	_press(rig, MOUSE_BUTTON_LEFT, true)
	_move(rig, Vector2(200, 0), MOUSE_BUTTON_MASK_LEFT)
	_press(rig, MOUSE_BUTTON_LEFT, false)
	rig._process(settle)
	check(absf(rig.cam.global_position.y - ov.origin.y) < 1e-2 and rig.cam.global_position.distance_to(ov.origin) > 10.0,
		"overview: a horizontal drag turns about the vertical")
	var before: Vector3 = rig.cam.global_position
	_press(rig, MOUSE_BUTTON_MIDDLE, true)
	_move(rig, Vector2(0, 50), MOUSE_BUTTON_MASK_MIDDLE)
	_press(rig, MOUSE_BUTTON_MIDDLE, false)
	rig._process(settle)
	var shift: Vector3 = rig.cam.global_position - before
	var ahead := -rig.cam.global_basis.z
	check(absf(shift.y) < 1e-3 and shift.dot(Vector3(ahead.x, 0, ahead.z)) > 1.0, "overview: dragging down pans the view ahead")
	# free fly: drag looks, the wheel moves along the view
	_key(rig, KEY_3)
	rig._process(0.0)
	var yaw: float = rig._yaw
	var pos: Vector3 = rig.cam.global_position
	var fwd := -rig.cam.global_basis.z
	_press(rig, MOUSE_BUTTON_WHEEL_UP, true)
	rig._process(0.0)
	check((rig.cam.global_position - pos).normalized().is_equal_approx(fwd.normalized()), "free: wheel up moves forward")
	_press(rig, MOUSE_BUTTON_LEFT, true)
	_move(rig, Vector2(100, 0), MOUSE_BUTTON_MASK_LEFT)
	_press(rig, MOUSE_BUTTON_LEFT, false)
	check(rig._yaw < yaw, "free: dragging right turns right")
	rig.free()
	car.free()


func _test_gltf() -> void:
	var path := ""
	for a in OS.get_cmdline_user_args():
		if a.begins_with("--glb="):
			path = a.substr(6)
	if path == "":
		return
	var node: Node3D = WorldView._load_gltf(path)
	check(node != null, "glTF loads at runtime")
	if node == null:
		return
	var meshes := node.find_children("*", "MeshInstance3D", true, false)
	check(meshes.size() >= 1, "glTF has meshes")
	var textured := false
	for mi in meshes:
		var mesh: Mesh = (mi as MeshInstance3D).mesh
		for i in mesh.get_surface_count():
			var m := mesh.surface_get_material(i) as BaseMaterial3D
			if m != null and m.albedo_texture != null:
				textured = true
				check(m.albedo_texture.get_image().has_mipmaps(), "atlas textures get mipmaps")
				check(m.texture_filter == BaseMaterial3D.TEXTURE_FILTER_LINEAR_WITH_MIPMAPS_ANISOTROPIC,
					"anisotropic filtering")
	check(textured, "the building layer is textured")
	var facades := 0
	for mi in meshes:
		var mesh: Mesh = (mi as MeshInstance3D).mesh
		for i in mesh.get_surface_count():
			var sm := mesh.surface_get_material(i) as ShaderMaterial
			if sm != null and sm.resource_name.begins_with("wall_"):
				facades += 1
				check(sm.shader.code.contains("cull_disabled"), "facades are double sided")
	check(facades > 0, "untextured walls get the generated facade")
	node.free()
	var roads_path := ""
	for a in OS.get_cmdline_user_args():
		if a.begins_with("--roads="):
			roads_path = a.substr(8)
	if roads_path == "":
		return
	var roads: Node3D = WorldView._load_gltf(roads_path)
	var kerbs := 0
	for mi in roads.find_children("*", "MeshInstance3D", true, false):
		var mesh: Mesh = (mi as MeshInstance3D).mesh
		for i in mesh.get_surface_count():
			var m := mesh.surface_get_material(i) as BaseMaterial3D
			if m != null and m.resource_name == "road_sidewalk":
				kerbs += 1
				check(m.cull_mode == BaseMaterial3D.CULL_DISABLED, "kerbs stay double sided")
				check(m.detail_enabled, "road surfaces get their grain")
	check(kerbs > 0, "the sidewalk layer is loaded")
	roads.free()
	var terrain_path := ""
	for a in OS.get_cmdline_user_args():
		if a.begins_with("--terrain="):
			terrain_path = a.substr(10)
	if terrain_path == "":
		return
	var terrain: Node3D = WorldView._load_gltf(terrain_path)
	var painted := 0
	for mi in terrain.find_children("*", "MeshInstance3D", true, false):
		var mesh: Mesh = (mi as MeshInstance3D).mesh
		for i in mesh.get_surface_count():
			var m := mesh.surface_get_material(i) as BaseMaterial3D
			if m != null and m.resource_name.begins_with("terrain_"):
				painted += 1
				check(m.albedo_texture != null and m.albedo_texture.get_image().has_mipmaps(),
					"the painted terrain keeps its texture, with mipmaps")
				check(m.detail_enabled and m.detail_uv_layer == BaseMaterial3D.DETAIL_UV_2 and m.uv2_triplanar
					and not m.uv1_triplanar, "the terrain grain is a detail layer on UV2, the paint on UV1")
	check(painted > 0, "the terrain layer is loaded")
	terrain.free()
