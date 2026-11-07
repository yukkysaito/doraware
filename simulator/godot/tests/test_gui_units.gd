## Unit tests of GUI scripts that need no window (run headless):
##   godot --headless --path simulator/godot --script res://tests/test_gui_units.gd -- --glb=<file>
## Prints "PASS <n>" or the failures and exits with 0 / 1 (tests/integration/test_godot_gui_units.py).
extends SceneTree

const Operator = preload("res://scripts/gui/operator.gd")
const WorldView = preload("res://scripts/gui/world_view.gd")
const CameraRig = preload("res://scripts/gui/camera_rig.gd")
const Menu = preload("res://scripts/gui/menu.gd")
const StreetView = preload("res://scripts/gui/street_view.gd")
const TrafficView = preload("res://scripts/gui/traffic_view.gd")
const Traffic = preload("res://scripts/sim/traffic.gd")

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
	await _test_menu()
	_test_gltf()
	_test_street()
	_test_traffic()
	_test_environment()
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
	op.paused = true
	check(not op.press(KEY_N) and op.gear == Operator.GEAR_REVERSE, "keys are ignored while the menu is open")
	check(not op.snapshot()["active"], "no operator in control while the menu is open")
	op.paused = false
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
	# chase: a world wall or a tall actor (bus, truck) between the vehicle and the camera moves
	# the camera in front of it, a low actor (a car, a person) does not
	_key(rig, KEY_2)
	rig._process(0.0)
	var clear: float = rig.cam.global_position.distance_to(look)
	var eye_dir: Vector3 = (rig.cam.global_position - look).normalized()
	for what in ["low actor", "tall actor", "world"]:
		var wall := StaticBody3D.new()
		wall.collision_layer = 1
		wall.add_to_group("world" if what == "world" else "actor")
		var cs := CollisionShape3D.new()
		var box := BoxShape3D.new()
		var tall := {"low actor": 1.5, "tall actor": 3.0}.get(what, 20.0) as float
		box.size = Vector3(20, tall, 0.2)   # the face towards the camera 0.1 m before the centre
		cs.shape = box
		wall.add_child(cs)
		root.add_child(wall)
		wall.global_transform = Transform3D(Basis.looking_at(eye_dir), look + eye_dir * clear * 0.5)
		await physics_frame      # the body enters the physics space
		await physics_frame
		rig._process(settle)
		var d: float = rig.cam.global_position.distance_to(look)
		if what == "low actor":
			check(absf(d - clear) < 1e-3, "chase: a low actor does not move the camera (%f, %f)" % [d, clear])
		else:
			check(absf(d - (clear * 0.5 - 0.1 - CameraRig.WALL_GAP)) < 1e-3,
				"chase: the camera stays in front of a %s (%f, %f)" % [what, d, clear])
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


func _buttons(node: Node, text: String) -> Array:
	return node.find_children("*", "Button", true, false).filter(func(b): return (b as Button).text == text)


func _read_json(path: String):
	return JSON.parse_string(FileAccess.get_file_as_string(path))


func _test_menu() -> void:
	var dir := OS.get_temp_dir().path_join("doraware_menu_test_%d" % OS.get_process_id())
	DirAccess.make_dir_recursive_absolute(dir)
	var catalog := dir.path_join("catalog.json")
	var choice := dir.path_join("choice.json")
	var f := FileAccess.open(catalog, FileAccess.WRITE)
	f.store_string(JSON.stringify({"worlds": [
		{"name": "a", "title": "A", "prepared": true, "spawns": ["s1", "s2"], "attribution": ["credit A"]},
		{"name": "b", "title": "B", "prepared": false, "spawns": [], "dataset": "D", "terms": "T"}],
		"scenarios": [{"id": "B2", "source": "parking", "title": "Parking B2", "config": ""},
		{"id": "R3", "source": "road", "title": "R3: pedestrian", "config": "configs/road.yaml"}]}))
	f.close()
	# menu mode: Drive for the prepared world, Prepare (with its data and terms shown) for the other
	var status := dir.path_join("status.json")
	var menu := Menu.new(catalog, choice, status, false)
	var closed := [0]
	menu.closed.connect(func(): closed[0] += 1)
	root.add_child(menu)
	await process_frame
	check(_buttons(menu, "Drive").size() == 1 and _buttons(menu, "Prepare").size() == 1, "menu: Drive / Prepare per world")
	var texts := menu.find_children("*", "Label", true, false).map(func(l): return (l as Label).text)
	check(texts.any(func(t): return "credit A" in t), "menu: a prepared world shows its attribution")
	check(texts.any(func(t): return "Terms: T" in t), "menu: an unprepared world shows the data's terms")
	(_buttons(menu, "Prepare")[0] as Button).pressed.emit()
	var asked = _read_json(choice)
	check(asked is Dictionary and asked.get("action") == "prepare" and asked.get("world") == "b"
		and int(asked.get("request", 0)) == 1 and closed[0] == 0, "menu: Prepare asks the app and the menu stays")
	check(not FileAccess.file_exists(choice + ".part"), "menu: the choice is renamed into place")
	await process_frame
	check(_buttons(menu, "Preparing ...").size() == 1, "menu: the world shows it is being prepared")
	# an old status (another request) is not taken for this one; this request's end is
	for st in [{"world": "b", "request": 0, "state": "failed", "log": ["old"]},
			{"world": "b", "request": 1, "state": "done", "log": ["done"]}]:
		var sf := FileAccess.open(status, FileAccess.WRITE)
		sf.store_string(JSON.stringify(st))
		sf.close()
		menu._process(1.0)
		await process_frame
		var still := _buttons(menu, "Preparing ...").size() == 1
		check(still if int(st["request"]) == 0 else not still,
			"menu: status of request %d %s" % [st["request"], "ignored" if int(st["request"]) == 0 else "ends it"])
	(_buttons(menu, "Drive")[0] as Button).pressed.emit()
	check(_read_json(choice) == {"action": "drive", "world": "a", "spawn": "s1"} and closed[0] == 1,
		"menu: Drive writes the world and spawn point and closes")
	check(menu._parking.item_count == 1 and menu._road.item_count == 1, "menu: scenarios by source")
	menu._watch(menu._road, 0)
	check(_read_json(choice) == {"action": "watch", "scenario": "R3", "config": "configs/road.yaml"},
		"menu: watching a road scenario names its config")
	menu.free()
	await process_frame
	# over a run: no Prepare (worlds are prepared in the main menu), Main menu and Resume
	var over := Menu.new(catalog, choice, "", true)
	var resumed := [0]
	over.resumed.connect(func(): resumed[0] += 1)
	root.add_child(over)
	await process_frame
	check(_buttons(over, "Prepare").is_empty() and _buttons(over, "Drive").size() == 1, "Esc menu: no Prepare")
	(_buttons(over, "Resume  (Esc)")[0] as Button).pressed.emit()
	check(resumed[0] == 1, "Esc menu: Resume")
	(_buttons(over, "Main menu")[0] as Button).pressed.emit()
	check(_read_json(choice) == {"action": "menu"}, "Esc menu: Main menu")
	over.free()
	await process_frame
	# closing a run's window tells the app to end (not to show the menu)
	var gui = load("res://scripts/gui/gui.gd").new()
	root.add_child(gui)
	await process_frame
	gui.set_menu(catalog, choice)
	var quits := [0]
	gui.quit_requested.connect(func(): quits[0] += 1)
	gui.operator.enabled = true
	gui.operator.accelerator = 0.7
	gui.toggle_menu()                          # Esc
	check(gui._menu != null and gui.operator.paused and not gui.rig.input_enabled
		and gui.operator.accelerator == 0.0, "Esc: the menu opens, operator paused (pedals released), camera off")
	gui.toggle_menu()                          # Esc again (or Resume)
	await process_frame
	check(gui._menu == null and not gui.operator.paused and gui.rig.input_enabled, "Esc again: back to driving")
	gui.toggle_menu()
	(_buttons(gui._menu, "Main menu")[0] as Button).pressed.emit()
	check(quits[0] == 1 and _read_json(choice) == {"action": "menu"}, "a choice in the Esc menu ends the run")
	gui._notification(Node.NOTIFICATION_WM_CLOSE_REQUEST)
	check(_read_json(choice) == {"action": "quit"}, "closing a run's window: quit")
	gui.free()
	await process_frame
	DirAccess.remove_absolute(catalog)
	DirAccess.remove_absolute(choice)
	DirAccess.remove_absolute(status)
	DirAccess.remove_absolute(dir)


## Street furniture: signal lamps light by the group's state; pedestrian green flashes.
func _test_street() -> void:
	var sv := StreetView.new()
	root.add_child(sv)
	sv.build({"trees": [[1.0, 2.0, "zelkova", 1.0, 0.0], [5.0, 2.0, "ginkgo", 1.1, 0.5]], "lights": [[0.0, 0.0, 0.0]],
		"signals": [{"group": "J1x", "kind": "vehicle", "x": 0.0, "y": 5.2, "z": 0.0, "rot_y": 0.0, "pole": [0.0, 4.0]},
			{"group": "J1x", "kind": "pedestrian", "x": 2.0, "y": 2.4, "z": 2.0, "rot_y": 1.0, "pole": [2.0, 2.0]}]})
	check(sv.find_children("*", "MultiMeshInstance3D", true, false).size() >= 4, "trees, pits and lights are instanced")
	var heads: Array = sv._lamps["J1x"]
	sv.update_signals({"J1x": [2, 2]})
	var veh: Array = heads[0]["lamps"]
	var ped: Array = heads[1]["lamps"]
	var lit := func(mi: MeshInstance3D) -> bool: return (mi.material_override as StandardMaterial3D).emission_enabled
	check(not lit.call(veh[0]) and not lit.call(veh[1]) and lit.call(veh[2]), "red: only the red lamp is lit")
	check(lit.call(ped[0]) and not lit.call(ped[1]), "pedestrian red: the standing figure")
	sv.update_signals({"J1x": [0, 0]})
	check(lit.call(veh[0]) and not lit.call(veh[2]), "green: the green lamp (on the driver's left)")
	check(veh[0].position.z > veh[2].position.z, "green is left of red seen from the driver (+Z of the head)")
	check(lit.call(ped[1]) and not lit.call(ped[0]), "walk: the walking figure")
	sv.update_signals({"J1x": [0, 1]})
	check(sv._flashing.has(ped[1]), "the walking figure flashes before red")
	sv.update_signals({"J1x": [1, 2]})
	check(lit.call(veh[1]) and sv._flashing.is_empty(), "yellow; flashing stops at red")
	sv.free()


## Time of day and weather: night lights the windows and the street lights, rain wets the roads.
func _test_environment() -> void:
	var sv := StreetView.new()
	root.add_child(sv)
	sv.build({"lights": [[0.0, 0.0, 0.0], [10.0, 0.0, 0.0]]}, true)
	check(sv.find_children("*", "OmniLight3D", true, false).size() == 2, "a light per street light at night")
	sv.build({"lights": [[0.0, 0.0, 0.0]]}, false)
	check(sv.find_children("*", "OmniLight3D", true, false).is_empty(), "no street lights by day")
	sv.free()
	var glb := ""
	for a in OS.get_cmdline_user_args():
		if a.begins_with("--glb="):
			glb = a.substr(6)
	if glb == "":
		return
	var wv := WorldView.new()
	root.add_child(wv)
	wv.build({"bounds": [-50, 50, -50, 50], "world": {"layers": [{"kind": "buildings", "file": glb}]},
		"environment": {"time_of_day": "night", "weather": "rain"}}, {}, Transform3D())
	check(wv.sun.light_energy < 0.1, "night: moonlight only")
	var lit := false
	for mi in wv.find_children("*", "MeshInstance3D", true, false):
		var mesh: Mesh = (mi as MeshInstance3D).mesh
		for i in mesh.get_surface_count():
			var m := mesh.surface_get_material(i)
			if m is ShaderMaterial and m.resource_name.begins_with("wall_"):
				lit = lit or float((m as ShaderMaterial).get_shader_parameter("lit")) == 1.0
	check(lit, "night: the windows are lit")
	wv.build({"bounds": [-50, 50, -50, 50], "world": {"layers": [{"kind": "buildings", "file": glb}]}}, {},
		Transform3D())
	check(wv.sun.light_energy > 2.0 and wv.sun.shadow_opacity == 1.0, "day again: the sun is back")
	wv.free()


## Traffic: kinematic bodies at their poses (interpolated within a step) with models.
func _test_traffic() -> void:
	var t := Traffic.new()
	root.add_child(t)
	t.setup({"vehicles": [{"id": 0, "kind": "bus", "cls": 3, "length": 9.0, "width": 2.3, "height": 3.0, "color": 5}],
		"pedestrians": [{"id": 0, "height": 1.7, "look": 9}],
		"v": [[10.0, -2.0, 0.5, 3.0, 1]], "p": [[1.0, 1.0, 0.0, 1.2, 0.15]]})
	check(t.vehicles[0].position.is_equal_approx(Vector3(10.0, 0.0, -2.0)), "vehicles start at their first pose")
	check(is_equal_approx(t.pedestrians[0].position.y, 0.15), "pedestrians stand on the sidewalk's height")
	t.set_target({"v": [[14.0, -2.0, 0.5, 3.0, 0]], "p": [[2.0, 1.0, 0.0, 1.2, 0.0]]}, 2)
	t.advance()
	check(is_equal_approx(t.vehicles[0].position.x, 12.0), "half way after the first of two steps")
	t.advance()
	check(is_equal_approx(t.vehicles[0].position.x, 14.0) and t.pedestrians[0].position.y == 0.0,
		"at the target after the chunk")
	var tv := TrafficView.new()
	root.add_child(tv)
	tv.build(t)
	check(t.vehicles[0].find_children("*", "MeshInstance3D", true, false).size() > 8, "a bus model on the bus")
	check(t.pedestrians[0].find_children("*", "MeshInstance3D", true, false).size() >= 8, "a person on the pedestrian")
	tv._process(0.1)
	check(tv._cars[0].brake[0].material_override == tv._light("brake_off"), "brake lights follow the state")
	tv.free()
	t.free()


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
			var m := mesh.surface_get_material(i)
			if m != null and m.resource_name == "road_sidewalk":
				kerbs += 1
				check(m is ShaderMaterial and (m as ShaderMaterial).shader.code.contains("cull_disabled"),
					"sidewalks are paved (paving.gdshader) and their kerbs stay double sided")
			elif m != null and m.resource_name == "road_carriageway":
				check(m is ShaderMaterial and (m as ShaderMaterial).shader.code.contains("manhole"),
					"carriageways get the asphalt (asphalt.gdshader: grain, patches, cracks, manholes)")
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
