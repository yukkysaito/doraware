## Unit tests of GUI scripts that need no window (run headless):
##   godot --headless --path simulator/godot --script res://tests/test_gui_units.gd -- --glb=<file>
## Prints "PASS <n>" or the failures and exits with 0 / 1 (tests/integration/test_godot_gui_units.py).
extends SceneTree

const Operator = preload("res://scripts/gui/operator.gd")
const WorldView = preload("res://scripts/gui/world_view.gd")

var failures: Array[String] = []
var checks := 0


func check(ok: bool, what: String) -> void:
	checks += 1
	if not ok:
		failures.append(what)


func _init() -> void:
	_test_operator()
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
	node.free()
