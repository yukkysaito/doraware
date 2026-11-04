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
