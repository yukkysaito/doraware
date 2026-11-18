## The segmentation view of the vehicle camera (GUI only, display side: it only reads the
## scene). Its own World3D holds a twin of every drawn mesh of the scene (sharing the mesh
## resources), each surface in the flat, unlit colour of its semantic class: the red channel
## is the class id (CLASSES; interfaces.sensing.SemanticClass), the sky is SKY; green and blue
## hold the instance number (INSTANCE_*: a traffic object, an actor, the ego; 0 for the rest). A world
## layer's surfaces are classed by their material's name, the street furniture by the
## builder that made it (street_view.gd `seg` meta), the traffic by its kind, the vehicle as
## EGO, the scenario's actors by their class. The twins of moving things (traffic, vehicle,
## actors) follow their source at every frame the camera renders; leaf cards are left out
## (a crown is its dense core).
extends SubViewport

const CLASSES := {"none": 0, "road": 1, "sidewalk": 2, "building": 3, "wall": 4, "pole": 5,
	"traffic_light": 6, "traffic_sign": 7, "vegetation": 8, "terrain": 9, "sky": 10, "pedestrian": 11,
	"rider": 12, "car": 13, "truck": 14, "bus": 15, "two_wheeler": 16, "road_line": 17, "ego": 18,
	"static": 19, "obstacle": 20}
const SEG_SHADER := """
shader_type spatial;
render_mode unshaded, CULL, fog_disabled, shadows_disabled;
uniform float code = 0.0;
INST_DECL                               // the object's instance number (0: none)
float lin(float b) {       // a byte stored as given: the inverse of the output's sRGB encoding
	float c = b / 255.0;
	return c <= 0.04045 ? c / 12.92 : pow((c + 0.055) / 1.055, 2.4);
}
void fragment() {
	float hi = floor(inst / 256.0);
	ALBEDO = vec3(lin(code), lin(hi), lin(inst - hi * 256.0));   // R: class, G and B: instance
}
"""
# A city model's terrain carries its roads painted in (worlds/plugins/plateau/style.py PAINT, sRGB):
# each pixel takes the class of the nearest paint colour of its texture.
const TERRAIN_SHADER := """
shader_type spatial;
render_mode unshaded, cull_disabled, fog_disabled, shadows_disabled;
uniform sampler2D paint : filter_linear;
float lin(float b) {
	float c = b / 255.0;
	return c <= 0.04045 ? c / 12.92 : pow((c + 0.055) / 1.055, 2.4);
}
void fragment() {
	vec3 c = texture(paint, UV).rgb;          // (sRGB bytes as stored: the sampler is not source_color)
	vec3 ref[5] = vec3[](vec3(0.25, 0.255, 0.27), vec3(0.32, 0.325, 0.34), vec3(0.63, 0.61, 0.57),
		vec3(0.36, 0.45, 0.30), vec3(0.50, 0.50, 0.49));
	float cls[5] = float[](1.0, 1.0, 2.0, 9.0, 9.0);   // carriageway, parking: road; sidewalk; median, ground: terrain
	float best = 1e3;
	float code = 9.0;
	for (int i = 0; i < 5; i++) {
		float d = distance(c, ref[i]);
		if (d < best) { best = d; code = cls[i]; }
	}
	ALBEDO = vec3(lin(code), 0.0, 0.0);
}
"""
const DISCARD_SHADER := """
shader_type spatial;
render_mode unshaded;
void fragment() { discard; }
"""
const INSTANCE_ACTOR := 50000      # + actor id (ground truth ACTOR_ID_OFFSET + it); traffic object k: k + 1
const INSTANCE_EGO := 65535
# ObjectClass (interfaces.perception) of traffic and actors -> class
const OBJECT_CLASS := {1: "car", 2: "truck", 3: "bus", 4: "two_wheeler", 5: "two_wheeler", 6: "pedestrian",
	7: "obstacle"}

var cam := Camera3D.new()
var built := false
var _mats := {}
var _moving: Array = []          # [source, twin] pairs whose twin follows its source
var _shaders := {}                # [both sides, with an instance number] -> Shader: only an object's twins
                                  # use an instance uniform (Godot's buffer of them is far too small for all)
var _with_inst := false           # the twin being made has an instance number
var _discard: ShaderMaterial


func setup(px: Vector2i, lens: Callable) -> void:
	size = px
	own_world_3d = true
	render_target_update_mode = SubViewport.UPDATE_DISABLED
	msaa_3d = Viewport.MSAA_DISABLED
	screen_space_aa = Viewport.SCREEN_SPACE_AA_DISABLED
	use_taa = false
	use_debanding = false
	lens.call(cam)
	var env := Environment.new()
	env.background_mode = Environment.BG_COLOR
	var c := CLASSES.sky / 255.0
	env.background_color = Color(c, 0, 0)          # the background is stored as given (not sRGB-encoded)
	env.tonemap_mode = Environment.TONE_MAPPER_LINEAR
	cam.environment = env
	add_child(cam)
	for both in [false, true]:
		for with_inst in [false, true]:
			var sh := Shader.new()
			sh.code = SEG_SHADER.replace("CULL", "cull_disabled" if both else "cull_back").replace("INST_DECL",
				"instance uniform float inst = 0.0;" if with_inst else "const float inst = 0.0;")
			_shaders[[both, with_inst]] = sh
	_discard = ShaderMaterial.new()
	var d := Shader.new()
	d.code = DISCARD_SHADER
	_discard.shader = d


## The twins of the scene (once, at the first frame: the world is loaded by then).
func build(gui: Node, vehicle: Node3D) -> void:
	built = true
	_twin_tree(gui.world, "", false)
	if gui.scene_traffic != null:
		var t: Node = gui.scene_traffic
		for i in t.vehicles.size():
			_twin_tree(t.vehicles[i], OBJECT_CLASS.get(int(t.vehicle_specs[i].get("cls", 1)), "car"), true, i + 1)
		for j in t.pedestrians.size():
			_twin_tree(t.pedestrians[j], "rider" if bool(t.pedestrian_specs[j].get("bike", false)) else "pedestrian",
				true, t.vehicles.size() + j + 1)
	_twin_tree(vehicle, "ego", true, INSTANCE_EGO)
	for a in gui.scene_actors:
		_twin_tree(a, OBJECT_CLASS.get(int(a.cls), "obstacle"), true, INSTANCE_ACTOR + int(a.actor_id))


## Render with the coming frame from the camera's pose; moving twins follow their sources.
func arm(xf: Transform3D) -> void:
	cam.global_transform = xf
	for p in _moving:
		var src: GeometryInstance3D = p[0]
		var tw: GeometryInstance3D = p[1]
		if is_instance_valid(src):
			tw.global_transform = src.global_transform
			tw.visible = src.is_visible_in_tree()
	render_target_update_mode = SubViewport.UPDATE_ONCE


func _twin_tree(root: Node, cls: String, moving: bool, inst := 0) -> void:
	if root == null:
		return
	var stack: Array = [[root, cls]]
	while not stack.is_empty():
		var item: Array = stack.pop_back()
		var n: Node = item[0]
		var c: String = str(n.get_meta("seg")) if n.has_meta("seg") else item[1]
		if n is GeometryInstance3D and (n as VisualInstance3D).layers & 1 != 0:
			_twin(n, c, moving, inst)
		for ch in n.get_children():
			if ch is SubViewport:
				continue
			stack.append([ch, c])


func _twin(g: GeometryInstance3D, cls: String, moving: bool, inst := 0) -> void:
	_with_inst = inst > 0
	var tw: GeometryInstance3D = null
	if g is MeshInstance3D and (g as MeshInstance3D).mesh != null:
		var mi := MeshInstance3D.new()
		var mesh: Mesh = (g as MeshInstance3D).mesh
		mi.mesh = mesh
		for i in mesh.get_surface_count():
			mi.set_surface_override_material(i, _surface_mat(g, mesh, i, cls))
		tw = mi
	elif g is MultiMeshInstance3D and (g as MultiMeshInstance3D).multimesh != null:
		var src: MultiMesh = (g as MultiMeshInstance3D).multimesh
		var mmi := MultiMeshInstance3D.new()
		if src.mesh != null and _has_cutout(src.mesh):            # leaf cards: a copy without them
			var mm := MultiMesh.new()
			mm.transform_format = src.transform_format
			mm.use_colors = src.use_colors
			mm.use_custom_data = src.use_custom_data
			var mesh: Mesh = src.mesh.duplicate()
			for i in mesh.get_surface_count():
				mesh.surface_set_material(i, _surface_mat(g, src.mesh, i, cls))
			mm.mesh = mesh
			mm.instance_count = src.instance_count
			mm.buffer = src.buffer
			mmi.multimesh = mm
		else:
			mmi.multimesh = src
			var mo: Material = g.material_override
			if mo == null and src.mesh != null and src.mesh.get_surface_count() > 0:
				mo = src.mesh.surface_get_material(0)
			mmi.material_override = _class_mat(_class_of(g, cls, ""), _double_sided(mo))
		tw = mmi
	if tw == null:
		return
	tw.cast_shadow = GeometryInstance3D.SHADOW_CASTING_SETTING_OFF
	if inst > 0:
		tw.set_instance_shader_parameter("inst", float(inst))
	tw.extra_cull_margin = g.extra_cull_margin
	tw.custom_aabb = g.custom_aabb
	add_child(tw)
	tw.global_transform = g.global_transform
	tw.visible = g.is_visible_in_tree()
	if moving:
		_moving.append([g, tw])


func _surface_mat(g: GeometryInstance3D, mesh: Mesh, i: int, cls: String) -> Material:
	var m: Material = null
	if g is MeshInstance3D:
		m = (g as MeshInstance3D).get_active_material(i)
	if m == null:
		m = mesh.surface_get_material(i)
	if _cutout(m):
		return _discard
	if m is BaseMaterial3D and m.resource_name.begins_with("terrain_") and (m as BaseMaterial3D).albedo_texture != null:
		return _terrain_mat((m as BaseMaterial3D).albedo_texture)
	return _class_mat(_class_of(g, cls, m.resource_name if m != null else ""), _double_sided(m))


static func _double_sided(m: Material) -> bool:
	if m is BaseMaterial3D:
		return (m as BaseMaterial3D).cull_mode == BaseMaterial3D.CULL_DISABLED
	if m is ShaderMaterial and (m as ShaderMaterial).shader != null:
		return (m as ShaderMaterial).shader.code.contains("cull_disabled")
	return false


static func _cutout(m: Material) -> bool:
	return m is ShaderMaterial and (m as ShaderMaterial).shader != null and \
		(m as ShaderMaterial).shader.code.contains("ALPHA_SCISSOR_THRESHOLD")


static func _has_cutout(mesh: Mesh) -> bool:
	for i in mesh.get_surface_count():
		if _cutout(mesh.surface_get_material(i)):
			return true
	return false


## A node's class: its subtree's (`cls`), else its surface material's name, else its layer's.
func _class_of(g: Node, cls: String, mat_name: String) -> String:
	if cls != "":
		return cls
	var m := mat_name
	if m.begins_with("marking"):
		return "road_line"
	if m in ["road_carriageway", "road_parking"] or m.begins_with("road_surface"):
		return "road"
	if m in ["deck_carriageway"]:
		return "road"
	if m in ["deck_concrete"]:          # piers and the decks' sides
		return "static"
	if m in ["deck_parapet"]:
		return "wall"
	if m in ["road_sidewalk", "kerb", "tactile", "ground_paving", "deck_sidewalk", "deck_median", "road_median"]:
		return "sidewalk"
	if m in ["ground_grass", "ground_garden", "ground_path"] or m.begins_with("terrain"):
		return "terrain"
	if m in ["ground_hedge", "hedge"]:
		return "vegetation"
	if m in ["fence", "block_wall"]:
		return "wall"
	if m.begins_with("sign_busstop") or m.begins_with("sign_timetable"):
		return "traffic_sign"
	if m.begins_with("bench") or m.begins_with("shelter") or m.begins_with("vending") or m in ["sign_vending", "recycle_bin"]:
		return "static"
	if m.begins_with("urban_") or m.begins_with("wall_") or m.begins_with("roof") or m.begins_with("awning") \
			or m.begins_with("sign_") or m.begins_with("facade") or m in ["cornice", "balcony"]:
		return "building"
	var p: Node = g
	while p != null:                                 # a world layer: roads, buildings, terrain, ...
		var name := str(p.name)                      # (a second layer of a kind gets a decorated name)
		if name.contains("building"):
			return "building"
		if name.contains("road") or name.contains("bridge"):
			return "road"
		if name.contains("terrain") or name.contains("ground") or name.contains("blocks"):
			return "terrain"
		p = p.get_parent()
	return "static"


func _terrain_mat(tex: Texture2D) -> ShaderMaterial:
	var key := "terrain/%d" % tex.get_instance_id()
	if not _mats.has(key):
		var sh: Shader = _mats.get("terrain_shader")
		if sh == null:
			sh = Shader.new()
			sh.code = TERRAIN_SHADER
			_mats["terrain_shader"] = sh
		var m := ShaderMaterial.new()
		m.shader = sh
		m.set_shader_parameter("paint", tex)
		_mats[key] = m
	return _mats[key]


func _class_mat(cls: String, both_sides := false) -> ShaderMaterial:
	var key := cls + ("/2" if both_sides else "") + ("/i" if _with_inst else "")
	if not _mats.has(key):
		var m := ShaderMaterial.new()
		m.shader = _shaders[[both_sides, _with_inst]]
		m.set_shader_parameter("code", float(CLASSES.get(cls, CLASSES.static)))
		_mats[key] = m
	return _mats[key]
