## Static scene of the GUI: sky and light, ground, 1 m / 5 m grid, map bounds,
## obstacles, the goal bay and the start marker. Rebuilt on every reset.
## A scene with a world (a city model, worlds/manifest.py) shows its meshes
## (glTF, loaded at runtime) on an urban ground instead of the grid.
## Display only: the physics bodies are created by main.gd.
extends Node3D

const D = preload("res://scripts/gui/draw3d.gd")

const ASPHALT := Color(0.20, 0.21, 0.23)
const SURROUND := Color(0.13, 0.14, 0.15)
const GRID_MINOR := Color(1, 1, 1, 0.045)
const GRID_MAJOR := Color(1, 1, 1, 0.11)
const BOUNDS := Color(0.98, 0.80, 0.25)
const OBSTACLE := Color(0.52, 0.52, 0.54)
const OBSTACLE_EDGE := Color(0.25, 0.24, 0.23)
const GOAL := Color(0.30, 0.95, 0.55)
const PAINT := Color(0.93, 0.94, 0.95)

const CITY_GROUND := Color(0.29, 0.30, 0.27)
const CLEAR_HAZE := 0.0012                 # [1/m] clear days' haze (contrast 89 % at 100 m, 55 % at 500 m)
const FOG_DENSITY := 0.028                # [1/m] the fog's (contrast exp(-d x): half in 25 m, 6 % at 100 m)
const OVERLAY := 2                      # visual layer of overlays (markers, grid): the sensor camera skips it
const FACADE = preload("res://scripts/gui/facade.gdshader")
const CITY_SKY = preload("res://scripts/gui/sky.gdshader")
const PAVING = preload("res://scripts/gui/paving.gdshader")
const WEAR = preload("res://scripts/gui/wear.gdshader")
const BLOCK_WALL = preload("res://scripts/gui/block_wall.gdshader")
const VENDING = preload("res://scripts/gui/vending.gdshader")
const ASPHALT_SHADER = preload("res://scripts/gui/asphalt.gdshader")
const PAINT_SHADER = preload("res://scripts/gui/paint.gdshader")
const GLASS_TINTS := {"wall_glass_bronze": Vector3(1.35, 1.05, 0.75), "wall_glass_green": Vector3(0.8, 1.2, 1.05),
	"wall_glass_silver": Vector3(1.5, 1.5, 1.5)}   # curtain walls' glass tints (the town's glass styles)
const ROOF_SHADER = preload("res://scripts/gui/roof.gdshader")
const HEDGE = preload("res://scripts/gui/hedge.gdshader")
const HEDGE_LEAF = preload("res://scripts/gui/hedge_leaf.gdshader")
const SIGN = preload("res://scripts/gui/sign.gdshader")

var grid: MeshInstance3D
var failed_layers: Array[String] = []   # world layers that could not be loaded (shown by the HUD)
var sun: DirectionalLight3D
var env_res: Environment
var sky_mat: ProceduralSkyMaterial
var _sky: Sky
var _city_sky := ShaderMaterial.new()
var _root: Node3D
var environment := {"time_of_day": "day", "weather": "clear"}   # a world's look (simulation.environment)


func _ready() -> void:
	var env := WorldEnvironment.new()
	var e := Environment.new()
	sky_mat = ProceduralSkyMaterial.new()
	sky_mat.sky_top_color = Color(0.32, 0.42, 0.58)
	sky_mat.sky_horizon_color = Color(0.66, 0.70, 0.76)
	sky_mat.ground_horizon_color = Color(0.40, 0.42, 0.45)
	sky_mat.ground_bottom_color = Color(0.12, 0.13, 0.14)
	sky_mat.sun_angle_max = 20.0
	_sky = Sky.new()
	_sky.sky_material = sky_mat
	_city_sky.shader = CITY_SKY
	var noise := FastNoiseLite.new()          # clouds: fixed seed, the same sky in every run
	noise.seed = 7
	noise.noise_type = FastNoiseLite.TYPE_SIMPLEX_SMOOTH
	noise.fractal_type = FastNoiseLite.FRACTAL_FBM
	noise.fractal_octaves = 5
	noise.frequency = 0.008
	var tex := NoiseTexture2D.new()
	tex.width = 512
	tex.height = 512
	tex.seamless = true
	tex.generate_mipmaps = true
	tex.noise = noise
	_city_sky.set_shader_parameter("cloud_noise", tex)
	e.background_mode = Environment.BG_SKY
	e.sky = _sky
	e.ambient_light_source = Environment.AMBIENT_SOURCE_SKY
	e.ambient_light_energy = 0.75
	e.tonemap_mode = Environment.TONE_MAPPER_LINEAR   # overlay colours must match the legend
	e.glow_enabled = true
	e.glow_intensity = 0.6
	e.glow_bloom = 0.05
	e.glow_hdr_threshold = 1.2
	e.ssao_enabled = true            # Forward+ only; ignored by the compatibility renderer
	e.ssao_radius = 1.2
	e.ssao_intensity = 1.6
	e.fog_enabled = true
	e.fog_light_color = Color(0.62, 0.66, 0.72)
	e.fog_density = 0.0007
	env.environment = e
	env_res = e
	add_child(env)
	sun = DirectionalLight3D.new()
	sun.rotation = Vector3(deg_to_rad(-52), deg_to_rad(35), 0)
	sun.light_energy = 1.0
	sun.light_color = Color(1.0, 0.97, 0.92)
	sun.shadow_enabled = true
	sun.shadow_blur = 1.5
	sun.directional_shadow_max_distance = 80.0
	add_child(sun)


func build(scene: Dictionary, vp: Dictionary, start: Transform3D) -> void:
	failed_layers.clear()
	if _root != null:
		_root.free()
	_root = Node3D.new()
	add_child(_root)
	var bounds: Array = scene.get("bounds", [-20.0, 20.0, -20.0, 20.0])
	var x0 := float(bounds[0])
	var x1 := float(bounds[1])
	var z0 := float(bounds[2])
	var z1 := float(bounds[3])
	var cx := (x0 + x1) / 2.0
	var cz := (z0 + z1) / 2.0
	var world: Dictionary = scene.get("world", {})
	environment = scene.get("environment", {"time_of_day": "day", "weather": "clear"})
	if not world.is_empty():
		_build_world(world, Vector4(x0, x1, z0, z1))
		_apply_environment()
	else:
		_build_lot(x0, x1, z0, z1, cx, cz)
		_lot_look()
	_build_obstacles_and_markers(scene, vp, start)


## City model: urban ground below the world's meshes (below the lowest terrain,
## if the world has terrain), longer shadows, no grid.
func _build_world(world: Dictionary, b: Vector4) -> void:
	grid = null
	_load_textures(world.get("textures", {}))
	var ground := D.box(Vector3(b.y - b.x + 600.0, 0.02, b.w - b.z + 600.0), _ground_mat(CITY_GROUND))
	ground.set_meta("seg", "terrain")                 # the semantic class (gui/seg_view.gd)
	var ground_y := -0.03
	failed_layers.clear()
	for layer in world.get("layers", []):
		var node := _load_gltf(str(layer.get("file", "")))
		if node != null:
			node.name = str(layer.get("kind", "layer"))
			_root.add_child(node)
			if str(layer.get("kind", "")) == "terrain":
				for mi in node.find_children("*", "MeshInstance3D", true, false):
					var box: AABB = (mi as MeshInstance3D).global_transform * (mi as MeshInstance3D).get_aabb()
					ground_y = minf(ground_y, box.position.y - 0.05)
		else:
			failed_layers.append(str(layer.get("file", "")).get_file())
	ground.position = Vector3((b.x + b.y) / 2.0, ground_y, (b.z + b.w) / 2.0)
	_root.add_child(ground)
	_city_look()


## Time of day and weather of a city world (display and the camera only): evening (a low,
## warm sun), night (moonlight, lit windows; street lights by street_view.gd), cloudy
## (overcast, soft shadows), rain (overcast, haze, wet roads; the streaks by gui.gd), fog (overcast,
## a grey fog over everything and the sky: contrast halves in about 25 m, gone by about 100 m).
func _apply_environment() -> void:
	var e := env_res
	var tod := str(environment.get("time_of_day", "day"))
	var weather := str(environment.get("weather", "clear"))
	_city_sky.set_shader_parameter("cloud_cover", 0.55)
	_city_sky.set_shader_parameter("energy", 1.35)
	_city_sky.set_shader_parameter("cloud_light", 1.0)
	_city_sky.set_shader_parameter("cloud_tint", Color(1, 1, 1))
	_city_sky.set_shader_parameter("zenith_color", Color(0.20, 0.38, 0.70))
	_city_sky.set_shader_parameter("horizon_color", Color(0.70, 0.77, 0.86))
	sun.shadow_opacity = 1.0
	if tod == "evening":
		sun.rotation = Vector3(deg_to_rad(-9), deg_to_rad(-62), 0)
		sun.light_color = Color(1.0, 0.62, 0.36)
		sun.light_energy = 1.5
		_city_sky.set_shader_parameter("zenith_color", Color(0.22, 0.27, 0.48))
		_city_sky.set_shader_parameter("horizon_color", Color(0.98, 0.60, 0.40))
		_city_sky.set_shader_parameter("cloud_light", 0.8)
		_city_sky.set_shader_parameter("cloud_tint", Color(1.0, 0.72, 0.58))   # lit by the low sun
		e.ambient_light_energy = 0.55
		e.fog_light_color = Color(0.85, 0.62, 0.50)
	elif tod == "night":
		sun.rotation = Vector3(deg_to_rad(-40), deg_to_rad(30), 0)
		sun.light_color = Color(0.55, 0.65, 1.0)
		sun.light_energy = 0.08
		_city_sky.set_shader_parameter("zenith_color", Color(0.004, 0.007, 0.02))
		_city_sky.set_shader_parameter("horizon_color", Color(0.03, 0.035, 0.06))
		_city_sky.set_shader_parameter("energy", 0.6)
		_city_sky.set_shader_parameter("cloud_light", 0.07)                    # dark, faintly lit from below
		_city_sky.set_shader_parameter("cloud_tint", Color(1.0, 0.80, 0.62))   # by the city's sodium glow
		e.ambient_light_energy = 0.12
		e.ambient_light_color = Color(0.35, 0.40, 0.55)
		e.tonemap_exposure = 1.25
		e.glow_intensity = 0.9
		e.glow_hdr_threshold = 0.9
		e.fog_light_color = Color(0.06, 0.07, 0.10)
	if weather == "clear" and tod != "night":           # a light haze: the far blocks take the sky's colour
		e.fog_density = CLEAR_HAZE
	if weather in ["cloudy", "rain", "fog"]:
		_city_sky.set_shader_parameter("cloud_cover", 1.0)
		sun.light_energy *= 0.4
		sun.shadow_opacity = 0.45
		e.fog_density = 0.0006
		if tod == "day":
			_city_sky.set_shader_parameter("zenith_color", Color(0.42, 0.46, 0.52))
			_city_sky.set_shader_parameter("horizon_color", Color(0.66, 0.68, 0.70))
	if weather == "rain":
		e.fog_density = 0.0016
	if weather == "fog":
		e.fog_density = FOG_DENSITY
		e.fog_sky_affect = 1.0                  # the sky is fog too
		e.fog_aerial_perspective = 0.0
		e.fog_light_color = Color(0.70, 0.72, 0.74) if tod == "day" else e.fog_light_color
		sun.shadow_opacity = 0.25
	var night := 1.0 if tod == "night" else (0.35 if tod == "evening" else 0.0)
	var wet := 1.0 if weather == "rain" else 0.0
	for mi in _root.find_children("*", "MeshInstance3D", true, false):
		var mesh: Mesh = (mi as MeshInstance3D).mesh
		if mesh == null:
			continue
		for i in mesh.get_surface_count():
			var m := mesh.surface_get_material(i)
			if m == null:
				continue
			var n := m.resource_name
			if m is ShaderMaterial and (n.begins_with("wall_") or n.begins_with("urban_") or n == "sign_vending"):
				(m as ShaderMaterial).set_shader_parameter("lit", night)
			elif m is ShaderMaterial and (n == "road_sidewalk" or n == "ground_paving" or n == "road_carriageway"
					or n == "road_parking" or n.begins_with("marking_") or n == "roof_flat" or n == "road_surface_wear"):
				(m as ShaderMaterial).set_shader_parameter("wet", wet)
			elif m is BaseMaterial3D and wet > 0.0 and (n.begins_with("road_") or n.begins_with("marking_")
					or n == "kerb" or n == "tactile"):
				var b := m as BaseMaterial3D
				b.roughness = 0.18
				b.albedo_color = b.albedo_color.darkened(0.3)
				b.metallic_specular = 0.7


## Parking lot / road scenes: linear tone mapping so the overlay colours match the legend.
## Restores every setting _city_look() changes (the GUI may show both kinds of scene).
func _lot_look() -> void:
	var e := env_res
	sun.shadow_opacity = 1.0
	e.tonemap_mode = Environment.TONE_MAPPER_LINEAR
	e.tonemap_exposure = 1.0
	e.glow_intensity = 0.6
	e.glow_hdr_threshold = 1.2
	e.adjustment_enabled = false
	e.ssil_enabled = false
	e.sdfgi_enabled = false
	e.ssao_radius = 1.2
	e.ssao_intensity = 1.6
	e.ssao_detail = 0.5
	e.fog_density = 0.0007
	e.fog_light_color = Color(0.62, 0.66, 0.72)
	e.fog_aerial_perspective = 0.0
	e.fog_sky_affect = 1.0
	e.ssr_enabled = false
	e.ambient_light_energy = 0.75
	e.ambient_light_color = Color(0, 0, 0)
	e.ambient_light_sky_contribution = 1.0
	sun.shadow_blur = 1.5
	sun.light_energy = 1.0
	sun.light_color = Color(1.0, 0.97, 0.92)
	sun.rotation = Vector3(deg_to_rad(-52), deg_to_rad(35), 0)
	sun.directional_shadow_max_distance = 80.0
	_sky.sky_material = sky_mat
	sky_mat.sky_energy_multiplier = 1.0
	sky_mat.sky_top_color = Color(0.32, 0.42, 0.58)
	sky_mat.sky_horizon_color = Color(0.66, 0.70, 0.76)


## City worlds: filmic (AgX) tone mapping, a brighter sun, contact shadows between
## buildings (SSAO) and bounced light (SSIL), city-scale shadows and distance haze.
## Only the driven path is overlaid, so exact overlay colours matter less here.
func _city_look() -> void:
	var e := env_res
	e.tonemap_mode = Environment.TONE_MAPPER_AGX
	e.tonemap_exposure = 0.92
	e.glow_intensity = 0.25
	e.glow_hdr_threshold = 2.5          # bloom only on real highlights, not on a sunlit roof
	e.adjustment_enabled = true
	e.adjustment_contrast = 1.18
	e.adjustment_saturation = 1.12
	e.ambient_light_color = Color(0.66, 0.67, 0.70)
	e.ambient_light_sky_contribution = 0.5     # shade between buildings: lit by the sky, greyish blue
	e.ssao_radius = 2.5
	e.ssao_intensity = 2.2
	e.ssao_detail = 0.6
	e.ssil_enabled = true            # Forward+ only
	e.sdfgi_enabled = true           # light bounced off streets and walls into the shade (Forward+ only)
	e.sdfgi_use_occlusion = true
	e.sdfgi_cascades = 4
	e.sdfgi_min_cell_size = 0.4
	e.sdfgi_energy = 1.7               # (with SDFGI the sky light in the shade comes through it)
	e.ssil_radius = 6.0
	e.ssil_intensity = 0.6
	e.ambient_light_energy = 0.95       # (daylight shade is about a third of the sunlit, not black)
	e.fog_density = 0.0004
	e.fog_light_color = Color(0.70, 0.76, 0.84)
	e.fog_aerial_perspective = 0.7
	e.fog_sky_affect = 0.15            # haze on the buildings, not a uniform sky (the sky would be all fog)
	e.ssr_enabled = true               # reflections of the street in glass and paint (Forward+ only)
	e.ssr_max_steps = 48
	sun.light_energy = 2.7
	sun.light_color = Color(1.0, 0.95, 0.86)
	sun.rotation = Vector3(deg_to_rad(-38), deg_to_rad(-42), 0)
	sun.shadow_blur = 1.0
	sun.directional_shadow_max_distance = 260.0
	_sky.sky_material = _city_sky     # clouds (sky.gdshader)


## A glTF file (absolute path) as a scene; null with an error on failure.
static func _load_gltf(path: String) -> Node3D:
	var doc := GLTFDocument.new()
	var state := GLTFState.new()
	var err := doc.append_from_file(path, state)
	if err != OK:
		push_error("world: cannot load %s (error %d)" % [path, err])
		return null
	var node: Node3D = doc.generate_scene(state)
	var done := {}
	for mi in node.find_children("*", "MeshInstance3D", true, false):
		(mi as MeshInstance3D).cast_shadow = GeometryInstance3D.SHADOW_CASTING_SETTING_ON
		var mesh: Mesh = (mi as MeshInstance3D).mesh
		for i in mesh.get_surface_count():
			var m := mesh.surface_get_material(i) as BaseMaterial3D
			if m == null:
				continue
			if not done.has(m):
				_sharpen(m)
				var mn := m.resource_name
				if mn.begins_with("wall_") or mn.begins_with("urban_"):
					done[m] = _facade(m)
				elif mn.begins_with("marking_"):
					done[m] = _paint(m)
				elif mn == "roof_flat":
					done[m] = _roof(m)
				elif mn == "block_wall":                         # the houses' block walls: joints
					var bm := ShaderMaterial.new()
					bm.shader = BLOCK_WALL
					bm.set_shader_parameter("base_color", m.albedo_color)
					bm.resource_name = mn
					done[m] = bm
				elif mn == "road_surface_wear":                  # the lanes' wheel paths
					var wm := ShaderMaterial.new()
					wm.shader = WEAR
					wm.resource_name = mn
					done[m] = wm
				elif mn == "road_sidewalk" or mn == "ground_paving":
					done[m] = _paving(m)
				elif mn == "road_carriageway" or mn == "road_parking":
					done[m] = _asphalt(m)
				elif mn.begins_with("road_") or mn.begins_with("deck_") or mn == "kerb" or mn == "tactile":
					done[m] = _surface(m)
				elif mn == "ground_hedge":
					var hm := ShaderMaterial.new()
					hm.shader = HEDGE
					hm.set_shader_parameter("base_color", m.albedo_color)
					hm.resource_name = mn
					done[m] = hm
				elif mn.begins_with("ground_"):
					done[m] = _grass(m)
				elif mn == "sign_vending":                      # a vending machine's display
					var vm := ShaderMaterial.new()
					vm.shader = VENDING
					vm.resource_name = mn
					done[m] = vm
				elif mn.begins_with("sign_"):
					done[m] = _sign(m)
				elif m.resource_name.begins_with("terrain_"):
					done[m] = _terrain(m)
				else:
					done[m] = m
			mesh.surface_set_material(i, done[m])
			if (done[m] as Material).resource_name == "ground_hedge":
				_hedge_clumps(mi as MeshInstance3D, i, done[m])
	return node


## Leaves over a hedge surface's top and sides (GUI only): small leaf cards scattered on its
## faces (seeded, so the same each run), facing out at random tilts, breaking the clipped box's
## straight outline; the box under them (HEDGE) is the dark inside seen through the gaps.
static func _hedge_clumps(mi: MeshInstance3D, surface: int, mat: Material) -> void:
	var arr := mi.mesh.surface_get_arrays(surface)
	var v: PackedVector3Array = arr[Mesh.ARRAY_VERTEX]
	var idx: PackedInt32Array = arr[Mesh.ARRAY_INDEX] if arr[Mesh.ARRAY_INDEX] != null else PackedInt32Array()
	if idx.is_empty():
		for k in v.size():
			idx.append(k)
	var rng := RandomNumberGenerator.new()
	rng.seed = 7341
	var xfs: Array[Transform3D] = []
	for t in range(0, idx.size() - 2, 3):
		var a := v[idx[t]]
		var b := v[idx[t + 1]]
		var c := v[idx[t + 2]]
		var cr := (b - a).cross(c - a)
		var area := cr.length() / 2.0
		if area < 1e-4:
			continue
		var nrm := -cr.normalized()                  # (Godot's front faces wind clockwise)
		var dens := 70.0 if nrm.y > 0.7 else (45.0 if absf(nrm.y) < 0.3 else 0.0)   # top, sides (not the bottom)
		var count := int(area * dens + rng.randf())
		for _k in count:
			var r1 := rng.randf()
			var r2 := rng.randf()
			if r1 + r2 > 1.0:
				r1 = 1.0 - r1
				r2 = 1.0 - r2
			var p := a + (b - a) * r1 + (c - a) * r2
			var face := (nrm + Vector3(rng.randf_range(-0.7, 0.7), rng.randf_range(-0.4, 0.7), rng.randf_range(-0.7, 0.7))).normalized()
			var side := face.cross(Vector3.UP if absf(face.y) < 0.9 else Vector3.RIGHT).normalized().rotated(face, rng.randf() * TAU)
			var s := rng.randf_range(0.8, 1.2)
			var basis := Basis(side, face.cross(side), face).scaled(Vector3(s, s, s))   # (the quad faces +z: out)
			xfs.append(Transform3D(basis, p + nrm * rng.randf_range(-0.02, 0.08)))
	if xfs.is_empty():
		return
	var card := QuadMesh.new()
	card.size = Vector2(0.35, 0.35)
	var leaf := ShaderMaterial.new()
	leaf.shader = HEDGE_LEAF
	leaf.set_shader_parameter("base_color", (mat as ShaderMaterial).get_shader_parameter("base_color"))
	leaf.resource_name = "ground_hedge"
	var mm := MultiMesh.new()
	mm.transform_format = MultiMesh.TRANSFORM_3D
	mm.mesh = card
	mm.instance_count = xfs.size()
	for k in xfs.size():
		mm.set_instance_transform(k, xfs[k])
	var clumps := MultiMeshInstance3D.new()
	clumps.name = "hedge_clumps"
	clumps.multimesh = mm
	clumps.material_override = leaf
	clumps.set_meta("seg", "vegetation")             # (seg_view: a multimesh has no surface material name)
	mi.add_child(clumps)


## Photo textures offered with the world (worlds/textures.py: role -> {albedo, normal, rough,
## scale}): loaded once (mipmapped), with each albedo's mean colour (the shaders tint by it,
## so the generated colours stay). Without them the surfaces stay procedural.
static var textures := {}           # role -> {albedo, rough, normal: Texture2D, scale, mean: Vector3}


static func _load_textures(spec: Dictionary) -> void:
	for role in spec:
		if textures.has(role):
			continue
		var t := {"scale": float(spec[role].get("scale", 2.0))}
		for k in ["albedo", "rough", "normal"]:
			if k == "normal" and str(spec[role].get(k, "")) == "":
				continue                         # (optional)
			var img := Image.load_from_file(str(spec[role].get(k, "")))
			if img == null or img.is_empty():
				push_error("world: cannot load texture %s" % str(spec[role].get(k, "")))
				t = {}
				break
			if k == "albedo":
				var small := img.duplicate() as Image
				small.resize(1, 1, Image.INTERPOLATE_TRILINEAR)
				var c := small.get_pixel(0, 0).srgb_to_linear()
				t["mean"] = Vector3(c.r, c.g, c.b)
			img.generate_mipmaps()
			t[k] = ImageTexture.create_from_image(img)
		if not t.is_empty():
			textures[role] = t


## A photo texture into a shader (use_tex, tex_albedo, tex_rough, tex_scale, tex_mean; with its
## normal map tex_normal and use_normal).
static func _apply_texture(sm: ShaderMaterial, role: String) -> void:
	var t: Dictionary = textures.get(role, {})
	if t.is_empty():
		return
	sm.set_shader_parameter("use_tex", 1.0)
	if t.has("normal"):
		sm.set_shader_parameter("tex_normal", t.normal)
		sm.set_shader_parameter("use_normal", 1.0)
	sm.set_shader_parameter("tex_albedo", t.albedo)
	sm.set_shader_parameter("tex_rough", t.rough)
	sm.set_shader_parameter("tex_scale", t.scale)
	sm.set_shader_parameter("tex_mean", t.mean)


## The photo texture of a wall style (generated worlds: wall_<style>).
static func _wall_role(name: String) -> String:
	var style := name.trim_prefix("wall_")
	if style in ["brick", "red_brick", "terracotta"]:
		return "brick"
	if style in ["concrete", "dark", "slate", "granite", "stone"]:
		return "concrete"
	if style == "tile":
		return "tiles"
	if style.begins_with("glass"):
		return ""
	return "plaster"


## Road and pavement surfaces: fine grain and large-scale wear in world space.
static func _surface(m: BaseMaterial3D) -> Material:
	var g := _ground_mat(m.albedo_color)
	g.resource_name = m.resource_name
	g.cull_mode = m.cull_mode           # kerbs are double sided, like the converter's material
	g.roughness = 0.9 if m.resource_name != "road_carriageway" else 0.82
	return g


## Terrain with the painted road surfaces: the same fine grain as the other
## ground surfaces as a detail layer (triplanar on UV2, so the painted texture
## keeps its own UV).
static func _terrain(m: BaseMaterial3D) -> Material:
	var g := _ground_mat(Color.WHITE)
	g.resource_name = m.resource_name
	g.albedo_texture = m.albedo_texture
	g.texture_filter = m.texture_filter
	g.uv1_triplanar = false
	g.uv1_scale = Vector3.ONE
	g.detail_uv_layer = BaseMaterial3D.DETAIL_UV_2
	g.uv2_triplanar = true
	g.uv2_scale = Vector3(0.5, 0.5, 0.5)
	g.roughness = 0.88
	return g


## Walls without a photo texture: procedural storeys, framed windows and shop fronts (facade.gdshader);
## generated worlds name glass curtain walls (wall_glass) and houses (wall_house_*); a town's urban
## walls are urban_<style>_<window type>, their bays laid out per wall (UV.x, meshkit.facade_u).
static func _facade(m: BaseMaterial3D) -> Material:
	var sm := ShaderMaterial.new()
	sm.shader = FACADE
	sm.set_shader_parameter("wall_color", m.albedo_color)
	var name := m.resource_name
	if name.begins_with("urban_"):
		if name.ends_with("_rear"):                  # its ground storey off the street side: no shop front
			sm.set_shader_parameter("shopfront", 0.0)
			name = name.trim_suffix("_rear")
		var k := name.rfind("_")
		sm.set_shader_parameter("grid", 1.0)
		sm.set_shader_parameter("windows", float(name.substr(k + 1).to_int()))
		sm.resource_name = m.resource_name
		_apply_texture(sm, _wall_role("wall_" + name.substr(6, k - 6)))
		return sm
	if m.resource_name.begins_with("wall_glass"):
		sm.set_shader_parameter("glazing", 1.0)
		sm.set_shader_parameter("glass_tint", GLASS_TINTS.get(m.resource_name, Vector3.ONE))
		sm.set_shader_parameter("storey", 3.8)
		sm.set_shader_parameter("bay", 1.6)
	elif m.resource_name.begins_with("wall_house"):
		sm.set_shader_parameter("storey", 2.9)
		sm.set_shader_parameter("bay", 3.4)
		sm.set_shader_parameter("shopfront", 0.0)
		if m.resource_name.hash() % 3 != 0:      # most houses: siding (the rest: their plaster)
			sm.set_shader_parameter("siding", 1.0)
	sm.resource_name = m.resource_name
	_apply_texture(sm, _wall_role(m.resource_name))
	return sm


## Road markings: paint worn thin in patches and chipped (paint.gdshader).
static func _paint(m: BaseMaterial3D) -> Material:
	var sm := ShaderMaterial.new()                  # worn in patches (paint.gdshader)
	sm.shader = PAINT_SHADER
	sm.set_shader_parameter("base_color", m.albedo_color)
	sm.resource_name = m.resource_name
	return sm


## Flat roofs: weathered concrete pavers with grime and water stains (roof.gdshader).
static func _roof(m: BaseMaterial3D) -> Material:
	var sm := ShaderMaterial.new()
	sm.shader = ROOF_SHADER
	sm.set_shader_parameter("base_color", m.albedo_color)
	sm.resource_name = m.resource_name
	return sm


## Sidewalks and plazas: interlocking paving blocks (paving.gdshader).
static func _paving(m: BaseMaterial3D) -> Material:
	var sm := ShaderMaterial.new()
	sm.shader = PAVING
	sm.set_shader_parameter("base_color", m.albedo_color)
	sm.resource_name = m.resource_name
	_apply_texture(sm, "paving")
	return sm


## Carriageways and parking lots: asphalt with patches, cracks, stains and manholes
## (asphalt.gdshader).
static func _asphalt(m: BaseMaterial3D) -> Material:
	var sm := ShaderMaterial.new()
	sm.shader = ASPHALT_SHADER
	sm.set_shader_parameter("base_color", m.albedo_color)
	sm.resource_name = m.resource_name
	_apply_texture(sm, "asphalt")
	return sm


## Signboards: lit panels (a little emission, so they read in the shade too).
static func _sign(m: BaseMaterial3D) -> Material:
	var s := ShaderMaterial.new()                   # the board lit a little, lettered (sign.gdshader)
	s.shader = SIGN
	s.resource_name = m.resource_name
	s.set_shader_parameter("board", Color(m.albedo_color.r, m.albedo_color.g, m.albedo_color.b))
	return s


## Lawns and gardens: grass colour with a coarse mottle.
static func _grass(m: BaseMaterial3D) -> Material:
	var g := _ground_mat(m.albedo_color)
	g.resource_name = m.resource_name
	g.uv1_scale = Vector3(0.25, 0.25, 0.25)
	g.roughness = 0.95
	return g


## Facades are seen at grazing angles: mipmaps + anisotropic filtering.
static func _sharpen(m: BaseMaterial3D) -> void:
	m.texture_filter = BaseMaterial3D.TEXTURE_FILTER_LINEAR_WITH_MIPMAPS_ANISOTROPIC
	var tex := m.albedo_texture
	if tex == null:
		return
	var img := tex.get_image()
	if img != null and not img.has_mipmaps():
		img.generate_mipmaps()
		m.albedo_texture = ImageTexture.create_from_image(img)


## Parking lot look: asphalt inside the map bounds, a 1 m / 5 m grid, painted bounds.
func _build_lot(x0: float, x1: float, z0: float, z1: float, cx: float, cz: float) -> void:
	# ground: darker surroundings, asphalt inside the map bounds
	var outer := D.box(Vector3(x1 - x0 + 200.0, 0.02, z1 - z0 + 200.0), _ground_mat(SURROUND))
	outer.position = Vector3(cx, -0.03, cz)
	outer.set_meta("seg", "terrain")
	_root.add_child(outer)
	var inner := D.box(Vector3(x1 - x0, 0.02, z1 - z0), _ground_mat(ASPHALT))
	inner.position = Vector3(cx, -0.015, cz)
	inner.set_meta("seg", "road")                     # the lot: drivable
	_root.add_child(inner)

	# grid (1 m minor, 5 m major) and the map bounds as a painted double line
	var gb := D.Batch.new()
	for gx in range(int(ceil(x0)), int(floor(x1)) + 1):
		gb.ribbon([Vector2(gx, z0), Vector2(gx, z1)], 0.035 if gx % 5 == 0 else 0.02, 0.004,
			GRID_MAJOR if gx % 5 == 0 else GRID_MINOR)
	for gz in range(int(ceil(z0)), int(floor(z1)) + 1):
		gb.ribbon([Vector2(x0, gz), Vector2(x1, gz)], 0.035 if gz % 5 == 0 else 0.02, 0.004,
			GRID_MAJOR if gz % 5 == 0 else GRID_MINOR)
	grid = _commit(gb)
	var bb := D.Batch.new()
	for off in [0.0, 0.25]:
		bb.ribbon([Vector2(x0 - off, z0 - off), Vector2(x1 + off, z0 - off), Vector2(x1 + off, z1 + off),
			Vector2(x0 - off, z1 + off), Vector2(x0 - off, z0 - off)], 0.1, 0.006, BOUNDS)
	_commit(bb)


func _build_obstacles_and_markers(scene: Dictionary, vp: Dictionary, start: Transform3D) -> void:
	# obstacles: concrete blocks with a dark top outline for readability from above
	var ob_mat := StandardMaterial3D.new()
	ob_mat.albedo_color = OBSTACLE
	ob_mat.roughness = 0.92
	var eb := D.Batch.new()
	for ob in scene.get("obstacles", []):
		var h := float(ob.get("height", 1.5))
		var rot := float(ob.get("rot_y", 0.0))
		var size := Vector3(float(ob.length), h, float(ob.width))
		var mi := D.box(size, ob_mat)
		mi.transform = Transform3D(Basis(Vector3.UP, rot), Vector3(float(ob.x), h / 2.0, float(ob.z)))
		mi.set_meta("seg", "static")
		_root.add_child(mi)
		eb.rect_outline(Vector3(float(ob.x), 0.0, float(ob.z)), rot, size.x, size.z, 0.05, h + 0.004, OBSTACLE_EDGE)
	_commit(eb)

	# goal bay: painted footprint, translucent fill, heading chevrons and a label
	var length: float = vp.get("front_overhang", 0.9) + vp.get("wheel_base", 2.79) + vp.get("rear_overhang", 1.0)
	var width: float = vp.get("wheel_tread", 1.6) + vp.get("left_overhang", 0.15) + vp.get("right_overhang", 0.15)
	var fx: float = (vp.get("wheel_base", 2.79) + vp.get("front_overhang", 0.9) - vp.get("rear_overhang", 1.0)) / 2.0
	var fz: float = -(vp.get("left_overhang", 0.15) - vp.get("right_overhang", 0.15)) / 2.0
	if scene.has("goal") and scene.goal != null:
		var g: Dictionary = scene.goal
		var gxf := Transform3D(Basis(Vector3.UP, float(g.get("rot_y", 0.0))), Vector3(float(g.x), 0.0, float(g.z)))
		_add_footprint(gxf, length, width, fx, fz, GOAL, true, "GOAL")
	_add_footprint(start, length, width, fx, fz, Color(0.75, 0.78, 0.82, 0.8), false, "START")


func _add_footprint(xf: Transform3D, length: float, width: float, fx: float, fz: float, color: Color,
		goal: bool, label: String) -> void:
	var center := xf * Vector3(fx, 0.0, fz)
	var rot := xf.basis.get_euler().y
	var b := D.Batch.new()
	b.rect_outline(center, rot, length + 0.3, width + 0.3, 0.1, 0.008, PAINT if goal else color,
		0.0 if goal else 0.25)
	# chevrons along the heading
	var fwd := xf.basis.x
	var left := -xf.basis.z
	for k in 2:
		var tip := center + fwd * (0.3 + 0.55 * k)
		b.ribbon([tip - fwd * 0.45 + left * 0.45, tip, tip - fwd * 0.45 - left * 0.45], 0.12, 0.009,
			Color(color.r, color.g, color.b, 0.9))
	_commit(b)
	if goal:
		var fill := D.box(Vector3(length + 0.2, 0.004, width + 0.2), D.mat(Color(color.r, color.g, color.b, 0.16), true))
		fill.transform = Transform3D(Basis(Vector3.UP, rot), center + Vector3(0, 0.003, 0))
		fill.cast_shadow = GeometryInstance3D.SHADOW_CASTING_SETTING_OFF
		fill.layers = OVERLAY
		_root.add_child(fill)
	var l := Label3D.new()
	l.text = label
	l.billboard = BaseMaterial3D.BILLBOARD_ENABLED
	l.fixed_size = true
	l.pixel_size = 0.0011
	l.font_size = 30
	l.outline_size = 8
	l.modulate = Color(color.r, color.g, color.b, 1.0)
	l.outline_modulate = Color(0, 0, 0, 0.75)
	l.position = center + Vector3(0, 1.9, 0)
	l.no_depth_test = goal            # the goal label stays visible; the start label is occluded
	l.layers = OVERLAY
	_root.add_child(l)


func _commit(b) -> MeshInstance3D:
	var m := ArrayMesh.new()
	b.commit(m, D.vertex_color_mat())
	var mi := MeshInstance3D.new()
	mi.mesh = m
	mi.cast_shadow = GeometryInstance3D.SHADOW_CASTING_SETTING_OFF
	mi.layers = OVERLAY
	_root.add_child(mi)
	return mi


static func _ground_mat(color: Color) -> StandardMaterial3D:
	var m := StandardMaterial3D.new()
	m.albedo_color = color
	m.roughness = 0.95
	var noise := FastNoiseLite.new()
	noise.frequency = 0.9
	var tex := NoiseTexture2D.new()
	tex.noise = noise
	tex.seamless = true
	tex.width = 256
	tex.height = 256
	m.detail_enabled = true
	m.detail_albedo = tex
	m.detail_blend_mode = BaseMaterial3D.BLEND_MODE_MUL
	m.uv1_triplanar = true
	m.uv1_scale = Vector3(0.5, 0.5, 0.5)
	return m
