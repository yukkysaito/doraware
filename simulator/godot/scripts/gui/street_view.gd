## Street furniture of a world (its `furniture`, worlds/plugins/town/furniture.py),
## display only: street trees (instanced, swaying crowns), tree pits, street lights,
## utility poles with their wires, parked bicycles, fire hydrants, litter bins, air conditioner
## units (CC0 models when downloaded),
## and the signal heads of the junctions, whose lamps show the simulated signal
## states (`update_signals`: group -> [vehicle state, pedestrian state];
## src/doraware/simulation/traffic/network.py codes). Japanese style: horizontal
## vehicle heads (green, yellow, red from the driver's left), pedestrian heads with a
## red standing and a green walking figure (flashing before it turns red).
extends Node3D

const KERB := 0.15
const GREEN := 0
const YELLOW := 1
const WALK := 0
const FLASH := 1

const TREE_SHADER := """
shader_type spatial;
render_mode cull_disabled;
uniform float sway = 0.05;
varying vec3 wpos;
void vertex() {
	wpos = (MODEL_MATRIX * vec4(VERTEX, 1.0)).xyz;
	float h = max(VERTEX.y - 2.0, 0.0);
	float ph = MODEL_MATRIX[3].x * 0.31 + MODEL_MATRIX[3].z * 0.17;
	VERTEX.x += sin(TIME * 1.3 + ph) * sway * h * 0.12;
	VERTEX.z += cos(TIME * 1.1 + ph * 1.3) * sway * h * 0.08;
}
float hash(vec3 p) { return fract(sin(dot(p, vec3(12.9898, 78.233, 37.719))) * 43758.5453); }
float vnoise(vec3 p) {          // value noise: leaf clumps
	vec3 i = floor(p);
	vec3 f = fract(p);
	f = f * f * (3.0 - 2.0 * f);
	return mix(mix(mix(hash(i), hash(i + vec3(1, 0, 0)), f.x), mix(hash(i + vec3(0, 1, 0)), hash(i + vec3(1, 1, 0)), f.x), f.y),
		mix(mix(hash(i + vec3(0, 0, 1)), hash(i + vec3(1, 0, 1)), f.x), mix(hash(i + vec3(0, 1, 1)), hash(i + vec3(1, 1, 1)), f.x), f.y), f.z);
}
void fragment() {
	float clump = vnoise(wpos * 2.2) * 0.6 + vnoise(wpos * 7.0) * 0.4;
	float leaf = hash(floor(wpos * 14.0));
	ALBEDO = COLOR.rgb * (0.55 + 0.55 * clump) * (0.85 + 0.25 * leaf);
	NORMAL = normalize(NORMAL + (vec3(vnoise(wpos * 5.0), vnoise(wpos * 5.0 + 7.1), vnoise(wpos * 5.0 + 3.3)) - 0.5) * 0.9);
	ROUGHNESS = 0.85;
	SPECULAR = 0.25;
}
void light() {
	// leaves pass light on: the far side of a leaf glows, and a crown's own shadow is not black
	// (light scattered between the leaves); street lamps keep their falloff
	float ndl = dot(NORMAL, LIGHT);
	float wrap = max(ndl, 0.0) + max(-ndl, 0.0) * 0.3;
	float att = LIGHT_IS_DIRECTIONAL ? mix(0.18, 1.0, ATTENUATION) : ATTENUATION;
	DIFFUSE_LIGHT += wrap * att * LIGHT_COLOR / PI;
}
"""

const LEAF_SHADER := """
shader_type spatial;
render_mode cull_disabled;
uniform float sway = 0.05;
uniform float leaves = 12.0;          // leaves across a card (a 1 m card: about 8 cm leaves)
varying vec3 wpos;
void vertex() {
	wpos = (MODEL_MATRIX * vec4(VERTEX, 1.0)).xyz;
	float h = max(VERTEX.y - 2.0, 0.0);
	float ph = MODEL_MATRIX[3].x * 0.31 + MODEL_MATRIX[3].z * 0.17;
	VERTEX.x += sin(TIME * 1.3 + ph) * sway * h * 0.12 + sin(TIME * 3.1 + VERTEX.y * 2.0) * 0.01;
	VERTEX.z += cos(TIME * 1.1 + ph * 1.3) * sway * h * 0.08;
}
// an integer hash of a cell and a salt: the same in every pass (a sin() hash differed between the depth
// prepass and the colour pass, so whole leaves were kept in one and cut in the other: black leaves)
float hash(vec2 c, uint salt) {
	uvec2 q = uvec2(ivec2(c) + ivec2(32768));
	uint h = q.x * 1597334677u ^ q.y * 3812015801u ^ salt * 2654435761u;
	h ^= h >> 15u; h *= 2246822519u; h ^= h >> 13u; h *= 3266489917u; h ^= h >> 16u;
	return float(h >> 8u) / 16777216.0;
}
void fragment() {
	// leaves: one per cell of the card, pointed at a random angle, a midrib, each tilted its own way
	vec2 q = UV * leaves;
	vec2 c = floor(q);
	float best = 1e3;
	float shade = 1.0;
	vec2 tilt = vec2(0.0);
	for (int dx = -1; dx <= 1; dx++) {
		for (int dy = -1; dy <= 1; dy++) {
			vec2 cc = c + vec2(float(dx), float(dy));
			vec2 o = vec2(hash(cc, 1u), hash(cc, 2u)) * 0.8 + 0.1;
			float a = hash(cc, 3u) * 6.2832;
			vec2 d = q - cc - o;
			d = vec2(cos(a) * d.x + sin(a) * d.y, -sin(a) * d.x + cos(a) * d.y);
			float e = length(d / vec2(0.55, 0.27 * clamp(1.0 - 0.9 * d.x / 0.55, 0.15, 1.3)));   // (a pointed tip)
			if (e < best) {
				best = e;
				shade = 0.72 + 0.5 * hash(cc, 4u) - 0.12 * smoothstep(0.05, 0.0, abs(d.y));
				tilt = vec2(hash(cc, 5u), hash(cc, 6u)) - 0.5;
			}
		}
	}
	float edge = length(UV - 0.5) * 2.0;                 // thinner towards the card's edge
	if (best > 1.0 - 0.35 * edge * edge) { discard; }
	if (!FRONT_FACING) { NORMAL = -NORMAL; }            // a card seen from behind keeps the crown's outward normal
	NORMAL = normalize(NORMAL + (TANGENT * tilt.x + BINORMAL * tilt.y) * 1.2);
	ALBEDO = COLOR.rgb * shade * (0.62 + 0.25 * UV.y) * vec3(1.0 + 0.12 * tilt.x, 1.0, 1.0 - 0.1 * tilt.x);
	ROUGHNESS = 0.55;                                   // (a waxy leaf: some sheen)
	SPECULAR = 0.3;
}
void light() {
	// leaves pass light on: the far side of a leaf glows, and a crown's own shadow is not black
	// (light scattered between the leaves); street lamps keep their falloff
	float ndl = dot(NORMAL, LIGHT);
	float wrap = max(ndl, 0.0) + max(-ndl, 0.0) * 0.3;
	float att = LIGHT_IS_DIRECTIONAL ? mix(0.18, 1.0, ATTENUATION) : ATTENUATION;
	DIFFUSE_LIGHT += wrap * att * LIGHT_COLOR / PI;
}
"""

var _lamps := {}            # group -> [{"kind", "lamps": [MeshInstance3D...]}]
var _flashing: Array = []   # pedestrian green lamps flashing now
var _blink := 0.0
var _mats := {}


func build(furniture: Dictionary, night := false, models: Dictionary = {}) -> void:
	for c in get_children():
		c.free()
	_lamps.clear()
	_flashing.clear()
	var n := get_child_count()
	_build_trees(furniture.get("trees", []))
	n = _tag(n, "vegetation")
	_build_lights(furniture.get("lights", []), models)
	_build_bollards(furniture.get("bollards", []), models)
	n = _tag(n, "pole")
	_build_doors(furniture.get("doors", []), models)
	n = _tag(n, "building")
	if night:
		_light_up(furniture.get("lights", []))
	n = _tag(n, "pole")
	_build_poles(furniture.get("poles", []), furniture.get("wires", []))
	n = _tag(n, "pole")
	for s in furniture.get("signals", []):
		_build_signal(s)
	n = _tag(n, "traffic_light")
	_build_road_signs(furniture.get("road_signs", []))
	_build_guide_signs(furniture.get("guide_signs", []))
	n = _tag(n, "traffic_sign")
	_build_bicycles(furniture.get("bicycles", []))
	_build_props(furniture, models)
	_build_shrines(furniture.get("shrines", []))
	n = _tag(n, "static")
	_build_facades(furniture.get("facades", []), models)
	_tag(n, "building")


## The semantic class of the children added since child `from` (sensor_camera.gd segmentation).
func _tag(from: int, cls: String) -> int:
	for i in range(from, get_child_count()):
		get_child(i).set_meta("seg", cls)
	return get_child_count()


func _process(delta: float) -> void:
	_blink += delta
	var on := fmod(_blink, 0.7) < 0.35
	for lamp in _flashing:
		lamp.material_override = _lamp_mat("walk", on)


## States of every signal group (only the changed ones need to be given).
func update_signals(states: Dictionary) -> void:
	for g in states:
		var st: Array = states[g]
		for head in _lamps.get(g, []):
			var lamps: Array = head["lamps"]
			if head["kind"] == "vehicle":
				var v := int(st[0])
				lamps[0].material_override = _lamp_mat("green", v == GREEN)
				lamps[1].material_override = _lamp_mat("yellow", v == YELLOW)
				lamps[2].material_override = _lamp_mat("red", v > YELLOW)
			else:
				var p := int(st[1])
				lamps[0].material_override = _lamp_mat("stop", p > FLASH)
				lamps[1].material_override = _lamp_mat("walk", p == WALK)
				if p == FLASH:
					if not _flashing.has(lamps[1]):
						_flashing.append(lamps[1])
				else:
					_flashing.erase(lamps[1])


func _lamp_mat(kind: String, lit: bool) -> StandardMaterial3D:
	var key := kind + ("1" if lit else "0")
	if _mats.has(key):
		return _mats[key]
	var colors := {"green": Color(0.15, 1.0, 0.72), "yellow": Color(1.0, 0.68, 0.08), "red": Color(1.0, 0.12, 0.08),
		"walk": Color(0.2, 1.0, 0.75), "stop": Color(1.0, 0.15, 0.1)}
	var c: Color = colors[kind]
	var m := StandardMaterial3D.new()
	if lit:
		m.albedo_color = c
		m.emission_enabled = true
		m.emission = c
		m.emission_energy_multiplier = 3.5
	else:
		m.albedo_color = c.darkened(0.82)
		m.roughness = 0.3
		m.metallic = 0.2
	_mats[key] = m
	return m


static func _mat(c: Color, rough := 0.8, metal := 0.0) -> StandardMaterial3D:
	var m := StandardMaterial3D.new()
	m.albedo_color = c
	m.roughness = rough
	m.metallic = metal
	return m


## --------------------------------------------------------------- trees
const TREE_VARIANTS := 3     # crown shapes per kind (a tree takes one by its position)


func _build_trees(trees: Array) -> void:
	var by_kind := {}
	for t in trees:
		var key := "%s/%d" % [str(t[2]), _tree_variant(t)]
		if not by_kind.has(key):
			by_kind[key] = []
		by_kind[key].append(t)
	var bark := _mat(Color(0.28, 0.24, 0.20), 0.95)
	var pit := ShaderMaterial.new()                       # a tree grate over the soil
	pit.shader = load("res://scripts/gui/tree_grate.gdshader")
	var crown_mat := ShaderMaterial.new()
	var sh := Shader.new()
	sh.code = TREE_SHADER
	crown_mat.shader = sh
	var leaf_mat := ShaderMaterial.new()
	var lsh := Shader.new()
	lsh.code = LEAF_SHADER
	leaf_mat.shader = lsh
	var pits := []
	for key in by_kind:
		var list: Array = by_kind[key]
		var kind: String = key.get_slice("/", 0)
		var spec := _tree_spec(kind, key.get_slice("/", 1).to_int())
		var trunk := CylinderMesh.new()
		trunk.top_radius = spec.trunk_r * 0.7
		trunk.bottom_radius = spec.trunk_r
		trunk.height = spec.trunk_h + 1.0
		trunk.radial_segments = 8
		trunk.rings = 1
		_multi(trunk, bark, list, Vector3(0, (spec.trunk_h + 1.0) / 2.0 + KERB, 0), false)
		_multi(_branches(spec), bark, list, Vector3(0, KERB, 0), false)
		var crown := _crown(key, spec)
		crown.surface_set_material(0, crown_mat)        # the dense inside
		crown.surface_set_material(1, leaf_mat)         # leaf cards round it
		_multi(crown, null, list, Vector3(0, KERB, 0), true, spec.colors)
		for t in list:                                  # (a tree on a lawn has no pit: lawn flag 1)
			if t.size() < 6 or int(t[5]) == 0:
				pits.append(t)
	var pit_mesh := BoxMesh.new()
	pit_mesh.size = Vector3(1.3, 0.02, 1.3)
	_multi(pit_mesh, pit, pits, Vector3(0, KERB + 0.006, 0), false, [], true)


static func _tree_variant(t: Array) -> int:
	return int(absf(floor(float(t[0]) * 0.731 + float(t[1]) * 1.379))) % TREE_VARIANTS


## A kind's trunk, colours and crown: clumps of leaves ([x, y, z, r], tree frame, y up) at the
## ends of its main branches, placed per variant (seeded): a ginkgo narrow and upright, a
## zelkova a wide vase, a cherry low and spreading, a pine in loose layers; gaps between the
## clumps let the sky through, as in a real crown.
func _tree_spec(kind: String, variant: int) -> Dictionary:
	var rng := RandomNumberGenerator.new()
	rng.seed = hash("%s/%d" % [kind, variant])
	var blobs := []
	match kind:
		"ginkgo":            # columnar: a leader with short side branches up its length
			var h := 3.2
			for k in 15:             # irregular clumps round the leader, narrowing to the top (not a stack)
				var f := k / 14.0
				var y := 3.8 + f * 5.6 + rng.randf_range(-0.35, 0.35)
				var spread := rng.randf_range(0.3, 1.25) * (1.0 - 0.6 * f)
				var a := rng.randf() * TAU
				blobs.append([cos(a) * spread, y, sin(a) * spread, rng.randf_range(0.75, 1.15) * (1.2 - 0.5 * f)])
			blobs.append([0, 10.2 + rng.randf_range(-0.2, 0.2), 0, 0.6])
			return {"trunk_h": h, "trunk_r": 0.17, "colors": [Color(0.42, 0.62, 0.16), Color(0.50, 0.66, 0.18)],
				"blobs": blobs, "fork": h}
		"cherry":            # low, wide and spreading from a short trunk
			var h := 2.0
			for k in 7:
				var a := TAU * k / 7.0 + rng.randf_range(-0.3, 0.3)
				var d := rng.randf_range(1.8, 2.8)
				blobs.append([cos(a) * d, 4.0 + rng.randf_range(-0.3, 0.6), sin(a) * d, rng.randf_range(1.1, 1.5)])
			blobs.append([0, 5.3, 0, 1.6])
			return {"trunk_h": h, "trunk_r": 0.2, "colors": [Color(0.30, 0.50, 0.15), Color(0.36, 0.55, 0.20)],
				"blobs": blobs, "fork": h}
		"pine":              # loose layers on a leaning trunk
			var h := 3.0
			for k in 5:
				var a := rng.randf() * TAU
				var d := rng.randf_range(0.6, 1.5)
				blobs.append([cos(a) * d, 4.2 + k * 0.9, sin(a) * d, rng.randf_range(0.8, 1.2) * (1.1 - k * 0.08)])
			return {"trunk_h": h, "trunk_r": 0.2, "colors": [Color(0.12, 0.28, 0.12), Color(0.16, 0.30, 0.14)],
				"blobs": blobs, "fork": h}
		_:                   # zelkova (欅): a vase, branches fanning up and out from a fork
			var h := 2.8
			for k in 8:
				var a := TAU * k / 8.0 + rng.randf_range(-0.35, 0.35)
				var d := rng.randf_range(1.6, 2.6)
				blobs.append([cos(a) * d, rng.randf_range(5.6, 7.0), sin(a) * d, rng.randf_range(1.2, 1.6)])
			for k in 3:
				var a := rng.randf() * TAU
				blobs.append([cos(a) * 0.7, rng.randf_range(7.2, 8.0), sin(a) * 0.7, rng.randf_range(1.2, 1.5)])
			return {"trunk_h": h, "trunk_r": 0.22, "colors": [Color(0.22, 0.42, 0.12), Color(0.28, 0.46, 0.15)],
				"blobs": blobs, "fork": h}


## The main branches: tapered from the trunk's fork to each clump (most of the way in, so
## they show between the clumps and below the crown).
func _branches(spec: Dictionary) -> ArrayMesh:
	var st := SurfaceTool.new()
	st.begin(Mesh.PRIMITIVE_TRIANGLES)
	var base := Vector3(0, float(spec.fork), 0)
	for b in spec.blobs:
		var tip := Vector3(b[0], b[1], b[2])
		tip = base + (tip - base) * 0.8
		var axis := tip - base
		if axis.length() < 0.5:
			continue
		var r0 := float(spec.trunk_r) * 0.5
		var r1 := r0 * 0.35
		var u := axis.cross(Vector3.UP if absf(axis.normalized().y) < 0.95 else Vector3.RIGHT).normalized()
		var v := axis.cross(u).normalized()
		var sides := 5
		for k in sides:
			var a0 := TAU * k / sides
			var a1 := TAU * (k + 1) / sides
			var d0 := u * cos(a0) + v * sin(a0)
			var d1 := u * cos(a1) + v * sin(a1)
			var q := [base + d0 * r0, base + d1 * r0, tip + d1 * r1, tip + d0 * r1]
			for i in [0, 1, 2, 0, 2, 3]:
				st.set_normal((d0 if i in [0, 3] else d1))
				st.add_vertex(q[i])
	return st.commit()


## A crown: noisy spheres merged into one mesh (the dense, darker inside; vertex colours
## varied per vertex) and leaf cards round them (surface 1: LEAF_SHADER cuts the leaves out).
func _crown(key: String, spec: Dictionary) -> ArrayMesh:
	var st := SurfaceTool.new()
	st.begin(Mesh.PRIMITIVE_TRIANGLES)
	var noise := FastNoiseLite.new()
	noise.seed = key.hash() & 0xffff
	noise.frequency = 0.9
	var rng := RandomNumberGenerator.new()
	rng.seed = key.hash()
	for b in spec.blobs:
		var c := Vector3(b[0], b[1], b[2])
		var r := float(b[3])
		var sphere := SphereMesh.new()              # (well inside the leaves: the shade between them)
		sphere.radius = r * 0.72
		sphere.height = r * 0.72 * 1.7
		sphere.radial_segments = 18
		sphere.rings = 10
		var arr := sphere.get_mesh_arrays()
		var verts: PackedVector3Array = arr[Mesh.ARRAY_VERTEX]
		var idx: PackedInt32Array = arr[Mesh.ARRAY_INDEX]
		var out_v := PackedVector3Array()
		for v in verts:
			var k := 1.0 + 0.26 * noise.get_noise_3dv((c + v) * 0.7) + 0.08 * noise.get_noise_3dv((c + v) * 3.0)   # (lumpy, not a ball)
			out_v.append(c + v * k)
		for i in range(0, idx.size(), 3):
			var a := out_v[idx[i]]
			var bb := out_v[idx[i + 1]]
			var cc := out_v[idx[i + 2]]
			var n := (bb - a).cross(cc - a).normalized()
			if n.dot((a + bb + cc) / 3.0 - c) < 0.0:
				var tmp := bb
				bb = cc
				cc = tmp
				n = -n
			for p in [a, bb, cc]:
				var shade := 0.78 + 0.22 * clampf((p.y - c.y) / r, -1.0, 1.0)
				st.set_color(Color(shade, shade, shade))
				st.set_normal(((p - c).normalized() * 0.85 + n * 0.15).normalized())
				st.add_vertex(p)
	var mesh := st.commit()
	var lt := SurfaceTool.new()                         # leaf cards
	lt.begin(Mesh.PRIMITIVE_TRIANGLES)
	for b in spec.blobs:
		var c := Vector3(b[0], b[1], b[2])
		var r := float(b[3])
		for i in int(60 * r * r):
			var dir := Vector3(rng.randf_range(-1, 1), rng.randf_range(-0.7, 1), rng.randf_range(-1, 1)).normalized()
			var p := c + Vector3(dir.x, dir.y * 0.85, dir.z) * r * sqrt(rng.randf_range(0.3, 1.5))   # (through the clump; some out)
			var size := rng.randf_range(0.7, 1.2)
			var nrm := (dir + Vector3(rng.randf_range(-0.5, 0.5), rng.randf_range(-0.3, 0.6), rng.randf_range(-0.5, 0.5))).normalized()
			var t1 := nrm.cross(Vector3.UP if absf(nrm.y) < 0.9 else Vector3.RIGHT).normalized().rotated(nrm, rng.randf() * TAU)
			var t2 := nrm.cross(t1)
			var q := [p - t1 * size * 0.5 - t2 * size * 0.5, p + t1 * size * 0.5 - t2 * size * 0.5,
				p + t1 * size * 0.5 + t2 * size * 0.5, p - t1 * size * 0.5 + t2 * size * 0.5]
			var uv := [Vector2(0, 0), Vector2(1, 0), Vector2(1, 1), Vector2(0, 1)]
			var depth := clampf((p - c).length() / r, 0.0, 1.2)   # (the inner leaves in the crown's shade)
			var shade := (0.8 + 0.25 * clampf((p.y - c.y) / r, -1.0, 1.0)) * (0.45 + 0.55 * depth)
			for k in [0, 1, 2, 0, 2, 3]:
				lt.set_color(Color(shade, shade, shade))
				lt.set_normal((dir * 0.6 + nrm * 0.4).normalized())
				lt.set_uv(uv[k])
				lt.add_vertex(q[k])
	lt.generate_tangents()                              # (each leaf tilts its normal along the card)
	lt.commit(mesh)
	return mesh


## Instances of `mesh` at `items` ([x, z, _, scale, yaw]; trees: [x, z, kind, scale, yaw]).
func _multi(mesh: Mesh, mat: Material, items: Array, offset: Vector3, colored: bool,
		colors: Array = [], no_shadow := false) -> void:
	var mm := MultiMesh.new()
	mm.transform_format = MultiMesh.TRANSFORM_3D
	mm.use_colors = colored
	mm.mesh = mesh
	mm.instance_count = items.size()
	for i in items.size():
		var t: Array = items[i]
		var sc := float(t[3]) if t.size() > 3 else 1.0
		var rot := float(t[4]) if t.size() > 4 else 0.0
		var b := Basis(Vector3.UP, rot).scaled(Vector3(sc, sc, sc))
		mm.set_instance_transform(i, Transform3D(b, Vector3(float(t[0]), 0, float(t[1])) + offset))
		if colored:
			var c0: Color = colors[0]
			var c1: Color = colors[1]
			mm.set_instance_color(i, c0.lerp(c1, fposmod(float(t[0]) * 0.37 + float(t[1]) * 0.61, 1.0)))
	var mi := MultiMeshInstance3D.new()
	mi.multimesh = mm
	mi.material_override = mat
	if no_shadow:
		mi.cast_shadow = GeometryInstance3D.SHADOW_CASTING_SETTING_OFF
	add_child(mi)


## --------------------------------------------------------------- street lights
func _build_lights(lights: Array, models: Dictionary = {}) -> void:
	if lights.is_empty():
		return
	if models.has("street_light") and _build_model_lights(lights, models):
		return
	var st := SurfaceTool.new()
	st.begin(Mesh.PRIMITIVE_TRIANGLES)
	_append(st, _cyl(0.07, 0.1, 8.2), Transform3D(Basis(), Vector3(0, 4.1 + KERB, 0)))
	var arm := BoxMesh.new()
	arm.size = Vector3(1.9, 0.08, 0.08)
	_append(st, arm, Transform3D(Basis(), Vector3(0.9, 8.15 + KERB, 0)))
	var head := BoxMesh.new()
	head.size = Vector3(0.75, 0.14, 0.32)
	_append(st, head, Transform3D(Basis(), Vector3(1.75, 8.1 + KERB, 0)))
	var mesh := st.commit()
	var items := []
	for l in lights:
		items.append([l[0], l[1], 0.0, 1.0, l[2]])          # (_multi: x, z, -, scale, yaw)
	_multi(mesh, _mat(Color(0.48, 0.50, 0.52), 0.5, 0.6), items, Vector3.ZERO, false)


## Street lights as the Blender model (tools/blender/make_props.py; its arm along local +X like
## the generated one), banners on the arterials' (light[3] = 1; one of BANNER_COLOURS per light);
## false if the model cannot be loaded.
const BANNER_COLOURS := [Color(0.62, 0.05, 0.06), Color(0.04, 0.20, 0.52), Color(0.05, 0.38, 0.18),
	Color(0.85, 0.42, 0.04), Color(0.45, 0.10, 0.40)]


func _build_model_lights(lights: Array, models: Dictionary) -> bool:
	var xfs := []
	var flagged := []
	for l in lights:
		var xf := Transform3D(Basis(Vector3.UP, float(l[2])), Vector3(float(l[0]), KERB, float(l[1])))
		xfs.append(xf)
		if l.size() > 3 and int(l[3]) == 1:
			flagged.append(xf)
	if not _instance_parts(str(models["street_light"].get("path", "")), xfs, []):
		return false
	if models.has("banner") and not flagged.is_empty():
		var colours := []
		for xf in flagged:
			var o: Vector3 = xf.origin
			colours.append(BANNER_COLOURS[int(absf(floor(o.x * 0.37 + o.z * 0.61))) % BANNER_COLOURS.size()])
		_instance_parts(str(models["banner"].get("path", "")), flagged, colours)
	return true


## Bollards (車止め) beside the crosswalks: the Blender model, else simple posts.
func _build_bollards(rows: Array, models: Dictionary) -> void:
	if rows.is_empty():
		return
	var xfs := []
	for r in rows:
		xfs.append(Transform3D(Basis(), Vector3(float(r[0]), KERB, float(r[1]))))
	if models.has("bollard") and _instance_parts(str(models["bollard"].get("path", "")), xfs, []):
		return
	_instance_mesh(_cyl(0.06, 0.06, 0.8), _mat(Color(0.7, 0.71, 0.72), 0.3, 0.8), xfs, Vector3(0, 0.4, 0))


## Doors on the buildings' street walls: entrances and house doors, the Blender models of
## `doraware world assets` (+X along the wall, +Z out of it); without them: none (the facade
## shader's shop fronts and windows stay).
func _build_doors(rows: Array, models: Dictionary) -> void:
	var by_kind := {"entrance": [], "house": []}
	for r in rows:
		var d := Vector3(float(r[2]), 0.0, float(r[3])).normalized()
		var basis := Basis(d, Vector3.UP, Vector3(-d.z, 0.0, d.x))
		by_kind[str(r[4])].append(Transform3D(basis, Vector3(float(r[0]), KERB, float(r[1]))))
	for kind in by_kind:
		var role := "entrance" if kind == "entrance" else "house_door"
		if models.has(role) and not by_kind[kind].is_empty():
			_instance_parts(str(models[role].get("path", "")), by_kind[kind], [])
	_build_noren(by_kind["entrance"])


const NOREN_SHARE := 0.2      # share of the urban entrances with a noren (暖簾) hung over the door
const NOREN_COLOURS := [Color(0.08, 0.12, 0.3), Color(0.45, 0.06, 0.06), Color(0.9, 0.88, 0.82), Color(0.12, 0.25, 0.15)]


## Noren over some entrances (door transforms: x along the wall, z out of it): a rod and three
## cloth panels split from the bottom, by the door's place.
func _build_noren(doors: Array) -> void:
	var rods := []
	var cloths := []
	var cols := []
	for xf in doors:
		var t: Transform3D = xf
		var hsh := fposmod(sin(t.origin.x * 3.17 + t.origin.z * 11.3) * 43758.5453, 1.0)
		if hsh >= NOREN_SHARE:
			continue
		var col: Color = NOREN_COLOURS[int(hsh * 1000.0) % NOREN_COLOURS.size()]
		rods.append(t * Transform3D(Basis(Vector3(0, 0, 1), PI / 2.0), Vector3(0.0, 2.25, 0.22)))
		for k in 3:
			cloths.append(t * Transform3D(Basis().scaled(Vector3(0.52, 0.75, 1.0)),
				Vector3(-0.54 + 0.54 * k, 2.25 - 0.375, 0.22)))
			cols.append(col)
	if rods.is_empty():
		return
	_instance_mesh(_cyl(0.02, 0.02, 1.75), _mat(Color(0.35, 0.25, 0.15), 0.6), rods, Vector3.ZERO)
	var cloth := BoxMesh.new()
	cloth.size = Vector3(1.0, 1.0, 0.012)
	var mm := MultiMesh.new()
	mm.transform_format = MultiMesh.TRANSFORM_3D
	mm.use_colors = true
	mm.mesh = cloth
	mm.instance_count = cloths.size()
	for i in cloths.size():
		mm.set_instance_transform(i, cloths[i])
		mm.set_instance_color(i, cols[i])
	var mi := MultiMeshInstance3D.new()
	mi.multimesh = mm
	var cm := StandardMaterial3D.new()
	cm.vertex_color_use_as_albedo = true
	cm.roughness = 0.95
	mi.material_override = cm
	add_child(mi)


## A glTF model's meshes at every transform (one MultiMesh each); its tinted parts (nodes named
## trim* or banner*) in `colours` per transform (white without). False if it cannot be loaded.
func _instance_parts(path: String, xfs: Array, colours: Array) -> bool:
	var parts := _model_parts(path)
	if parts.is_empty():
		return false
	var tint_mat := StandardMaterial3D.new()
	tint_mat.vertex_color_use_as_albedo = true
	tint_mat.roughness = 0.85
	tint_mat.cull_mode = BaseMaterial3D.CULL_DISABLED      # banners: both sides
	for p in parts:
		var mm := MultiMesh.new()
		mm.transform_format = MultiMesh.TRANSFORM_3D
		mm.use_colors = p[2]
		mm.mesh = p[0]
		mm.instance_count = xfs.size()
		for i in xfs.size():
			mm.set_instance_transform(i, (xfs[i] as Transform3D) * (p[1] as Transform3D))
			if p[2]:
				mm.set_instance_color(i, colours[i] if i < colours.size() else Color.WHITE)
		var mi := MultiMeshInstance3D.new()
		mi.multimesh = mm
		if p[2]:
			mi.material_override = tint_mat
		add_child(mi)
	return true


## Utility poles (concrete, a crossarm, a transformer on every third) and sagging wires.
func _build_poles(poles: Array, wires: Array) -> void:
	if poles.is_empty():
		return
	var st := SurfaceTool.new()
	st.begin(Mesh.PRIMITIVE_TRIANGLES)
	_append(st, _cyl(0.12, 0.17, 11.5), Transform3D(Basis(), Vector3(0, 5.75 + KERB, 0)))
	var arm := BoxMesh.new()
	arm.size = Vector3(0.1, 0.1, 1.6)
	_append(st, arm, Transform3D(Basis(), Vector3(0, 10.6 + KERB, 0)))
	_append(st, arm, Transform3D(Basis(), Vector3(0, 9.9 + KERB, 0)))
	var items := []
	var with_tf := []
	for k in poles.size():
		var p: Array = poles[k]
		items.append([p[0], p[1], 0.0, 1.0, p[2]])          # (_multi: x, z, -, scale, yaw)
		if k % 3 == 1:
			with_tf.append([p[0], p[1], 0.0, 1.0, p[2]])
	_multi(st.commit(), _mat(Color(0.55, 0.55, 0.53), 0.85), items, Vector3.ZERO, false)
	var tf := CylinderMesh.new()
	tf.top_radius = 0.3
	tf.bottom_radius = 0.3
	tf.height = 1.0
	tf.radial_segments = 12
	_multi(tf, _mat(Color(0.40, 0.42, 0.42), 0.6, 0.3), with_tf, Vector3(0, 8.4 + KERB, 0), false)
	# wires: each span between two poles, three cables with a sag, as thin segments
	var seg := CylinderMesh.new()
	seg.top_radius = 0.02
	seg.bottom_radius = 0.02
	seg.height = 1.0
	seg.radial_segments = 4
	seg.rings = 1
	var mm := MultiMesh.new()
	mm.transform_format = MultiMesh.TRANSFORM_3D
	mm.mesh = seg
	var xfs: Array[Transform3D] = []
	for w in wires:
		var a: Array = poles[int(w[0])]
		var b: Array = poles[int(w[1])]
		var side := Vector3(-sin(float(a[2])), 0, -cos(float(a[2])))     # across the road (local Z of the pole)
		# high voltage on the crossarms, low voltage below, telecom cables lower still (thick, black:
		# the ones seen from the street)
		for cable: Array in [[10.65, 0.7, 1.0], [10.65, -0.7, 1.0], [9.95, 0.6, 1.0], [8.7, 0.25, 1.3],
				[8.5, -0.25, 1.3], [6.3, 0.2, 2.2], [5.9, 0.25, 2.6], [5.6, -0.15, 1.8]]:
			var h: float = cable[0]
			var off: float = cable[1]
			var thick: float = cable[2]
			var p0: Vector3 = Vector3(float(a[0]), h + KERB, float(a[1])) + side * off
			var p1: Vector3 = Vector3(float(b[0]), h + KERB, float(b[1])) + side * off
			var prev: Vector3 = p0
			for i in range(1, 9):
				var f := i / 8.0
				var q: Vector3 = p0.lerp(p1, f) - Vector3(0, (0.45 + 0.1 * thick) * 4.0 * f * (1.0 - f), 0)
				var d: Vector3 = q - prev
				var basis := Basis(Quaternion(Vector3.UP, d.normalized())) * Basis.from_scale(Vector3(thick, d.length(), thick))
				xfs.append(Transform3D(basis, (prev + q) / 2.0))
				prev = q
	mm.instance_count = xfs.size()
	for i in xfs.size():
		mm.set_instance_transform(i, xfs[i])
	var mi := MultiMeshInstance3D.new()
	mi.multimesh = mm
	mi.material_override = _mat(Color(0.05, 0.05, 0.05), 0.6)
	mi.cast_shadow = GeometryInstance3D.SHADOW_CASTING_SETTING_OFF
	add_child(mi)


## Night: every street light's lamp glows and lights the street below it.
func _light_up(lights: Array) -> void:
	var glow := StandardMaterial3D.new()
	glow.albedo_color = Color(1.0, 0.9, 0.75)
	glow.emission_enabled = true
	glow.emission = Color(1.0, 0.86, 0.66)
	glow.emission_energy_multiplier = 6.0
	var lens := BoxMesh.new()
	lens.size = Vector3(0.6, 0.03, 0.26)
	for l in lights:
		var r := float(l[2])
		var head := Vector3(float(l[0]), 0, float(l[1])) + Vector3(cos(r), 0, -sin(r)) * 1.75
		var mi := MeshInstance3D.new()
		mi.mesh = lens
		mi.material_override = glow
		mi.transform = Transform3D(Basis(Vector3.UP, r), head + Vector3(0, 8.02 + KERB, 0))
		add_child(mi)
		var o := OmniLight3D.new()
		o.position = head + Vector3(0, 7.8 + KERB, 0)
		o.light_color = Color(1.0, 0.86, 0.66)
		o.light_energy = 5.0
		o.omni_range = 30.0             # down to the middle of the junction (a lamp 7.8 m up)
		o.omni_attenuation = 0.8
		o.shadow_enabled = false
		add_child(o)


static func _cyl(top: float, bottom: float, h: float) -> CylinderMesh:
	var c := CylinderMesh.new()
	c.top_radius = top
	c.bottom_radius = bottom
	c.height = h
	c.radial_segments = 10
	c.rings = 1
	return c


static func _append(st: SurfaceTool, mesh: Mesh, xf: Transform3D) -> void:
	st.append_from(mesh, 0, xf)


## --------------------------------------------------------------- road signs
const SIGN_PLATE := 2.25     # [m] a road sign's plate centre above the sidewalk (its post 2.6 m)


## Road signs on posts ([x, z, yaw, kind]: the face looks along yaw): a speed limit
## (``speed_<km/h>``: a red ring, the number in blue), a crosswalk (``crosswalk``: a blue square,
## a white triangle with a walker) or a roundabout (``roundabout``: a blue disc, a white ring of arrows).
func _build_road_signs(signs: Array) -> void:
	if signs.is_empty():
		return
	var grey := _mat(Color(0.62, 0.63, 0.64), 0.45, 0.6)
	var red := _mat(Color(0.78, 0.06, 0.06), 0.5)
	var white := _mat(Color(0.93, 0.93, 0.92), 0.5)
	var blue := _mat(Color(0.04, 0.22, 0.62), 0.5)
	var dark := _mat(Color(0.05, 0.08, 0.2), 0.6)
	var axis_x := Basis(Vector3(0, 0, 1), -PI / 2.0)            # a disc's axis (y) along the face (+x)
	var face := Basis(Vector3.UP, PI / 2.0)                      # a flat (xy) part turned to face +x
	for r in signs:
		var kind := str(r[3])
		var root := Node3D.new()
		root.transform = Transform3D(Basis(Vector3.UP, float(r[2])), Vector3(float(r[0]), KERB, float(r[1])))
		add_child(root)
		_part(root, _cyl(0.03, 0.03, 2.6), grey, Transform3D(Basis(), Vector3(0, 1.3, 0))).set_meta("seg", "pole")
		var c := Vector3(0.05, SIGN_PLATE, 0)
		if kind == "crosswalk":
			var plate := BoxMesh.new()
			plate.size = Vector3(0.015, 0.6, 0.6)
			_part(root, plate, blue, Transform3D(Basis(), c))
			var back := BoxMesh.new()
			back.size = Vector3(0.004, 0.6, 0.6)
			_part(root, back, grey, Transform3D(Basis(), c - Vector3(0.009, 0, 0)))
			var tri := PrismMesh.new()
			tri.size = Vector3(0.5, 0.44, 0.004)
			_part(root, tri, white, Transform3D(face, c + Vector3(0.009, -0.02, 0)))
			for part in [[Vector3(0.012, 0.03, 0.0), Vector3(0.004, 0.13, 0.035)],      # the walker:
					[Vector3(0.012, 0.13, 0.0), Vector3(0.004, 0.05, 0.05)],             # body, head,
					[Vector3(0.012, -0.08, 0.03), Vector3(0.004, 0.1, 0.03)],           # legs apart
					[Vector3(0.012, -0.08, -0.03), Vector3(0.004, 0.1, 0.03)]]:
				var b := BoxMesh.new()
				b.size = part[1]
				_part(root, b, dark, Transform3D(Basis(), c + part[0]))
			continue
		var disc := _cyl(0.3, 0.3, 0.015)
		disc.radial_segments = 24
		_part(root, disc, red if kind.begins_with("speed_") else blue, Transform3D(axis_x, c))
		var back_disc := _cyl(0.3, 0.3, 0.004)
		back_disc.radial_segments = 24
		_part(root, back_disc, grey, Transform3D(axis_x, c - Vector3(0.009, 0, 0)))
		if kind.begins_with("speed_"):
			var inner := _cyl(0.235, 0.235, 0.004)
			inner.radial_segments = 24
			_part(root, inner, white, Transform3D(axis_x, c + Vector3(0.008, 0, 0)))
			var label := Label3D.new()
			label.text = kind.trim_prefix("speed_")
			label.font_size = 96
			label.pixel_size = 0.0028
			label.modulate = Color(0.06, 0.16, 0.55)
			label.outline_size = 0
			label.shaded = true
			label.double_sided = false
			label.transform = Transform3D(face, c + Vector3(0.012, 0, 0))
			root.add_child(label)
		else:                                                  # a roundabout: three arrows round a ring
			var ring := TorusMesh.new()
			ring.inner_radius = 0.12
			ring.outer_radius = 0.16
			ring.rings = 24
			ring.ring_segments = 6
			_part(root, ring, white, Transform3D(Basis(Vector3(0, 0, 1), -PI / 2.0) * Basis().scaled(Vector3(1.0, 0.1, 1.0)),
					c + Vector3(0.01, 0, 0)))
			for k in 3:
				var a := TAU * k / 3.0
				var head := PrismMesh.new()
				head.size = Vector3(0.12, 0.1, 0.004)
				var at := c + Vector3(0.012, cos(a) * 0.14, sin(a) * 0.14)
				_part(root, head, white, Transform3D(face * Basis(Vector3(0, 0, 1), a + PI), at))


## Overhead guide signs ([x, z, yaw, arm, left, straight, right]): a post at the kerb, an arm
## over the lanes and a blue board (white border) facing along yaw with an arrow each way that
## has a place, the place's name at its end (a CJK system font when there is one).
func _build_guide_signs(signs: Array) -> void:
	if signs.is_empty():
		return
	var grey := _mat(Color(0.62, 0.63, 0.64), 0.45, 0.6)
	var white := _mat(Color(0.95, 0.95, 0.94), 0.5)
	var blue := _mat(Color(0.03, 0.2, 0.58), 0.5)
	var font := SystemFont.new()
	font.font_names = PackedStringArray(["Noto Sans CJK JP", "Noto Sans JP", "IPAGothic", "TakaoGothic", "Sans"])
	var face := Basis(Vector3.UP, PI / 2.0)
	for r in signs:
		var root := Node3D.new()
		root.transform = Transform3D(Basis(Vector3.UP, float(r[2])), Vector3(float(r[0]), KERB, float(r[1])))
		add_child(root)
		var arm := -float(r[3])                                # (map left of the face: -z here)
		_part(root, _cyl(0.12, 0.14, 7.0), grey, Transform3D(Basis(), Vector3(0, 3.5, 0))).set_meta("seg", "pole")
		var beam := BoxMesh.new()                              # (post and arm: poles, the board: a sign)
		beam.size = Vector3(0.18, 0.18, absf(arm) + 1.6)
		_part(root, beam, grey, Transform3D(Basis(), Vector3(-0.15, 6.75, (arm + signf(arm) * 1.6) / 2.0))).set_meta(
				"seg", "pole")
		var c := Vector3(0.0, 5.75, arm)
		var back := BoxMesh.new()                              # a grey metal back, the face in front
		back.size = Vector3(0.06, 1.9, 3.7)
		_part(root, back, grey, Transform3D(Basis(), c - Vector3(0.03, 0, 0)))
		var border := BoxMesh.new()
		border.size = Vector3(0.006, 1.9, 3.7)
		_part(root, border, white, Transform3D(Basis(), c + Vector3(0.003, 0, 0)))
		var board := BoxMesh.new()
		board.size = Vector3(0.006, 1.78, 3.58)
		_part(root, board, blue, Transform3D(Basis(), c + Vector3(0.007, 0, 0)))
		var front := c + Vector3(0.012, -0.2, 0)
		var names: Array = [str(r[4]), str(r[5]), str(r[6])]        # left, straight, right as seen
		var bar := func(size: Vector3, at: Vector3) -> void:
			var b := BoxMesh.new()
			b.size = size
			_part(root, b, white, Transform3D(Basis(), at))
		bar.call(Vector3(0.01, 0.5, 0.12), front + Vector3(0, -0.25, 0))       # the approach's stem
		for k in 3:
			if names[k] == "":
				continue
			var dir: Vector3 = [Vector3(0, 0, 1), Vector3(0, 1, 0), Vector3(0, 0, -1)][k]     # +z: the viewer's left
			var tip: Vector3 = front + dir * (0.5 if k == 1 else 0.55)
			bar.call(Vector3(0.01, 0.12 + 0.38 * absf(dir.y), 0.12 + 0.43 * absf(dir.z)),
					front + dir * (0.25 if k == 1 else 0.27))
			var head := PrismMesh.new()
			head.size = Vector3(0.32, 0.22, 0.01)
			var turn := 0.0 if k == 1 else (PI / 2.0 if k == 0 else -PI / 2.0)
			_part(root, head, white, Transform3D(face * Basis(Vector3(0, 0, 1), turn), tip))
			var at: Vector3 = [front + Vector3(0, 0.22, 1.2), front + Vector3(0, 0.82, 0), front + Vector3(0, 0.22, -1.2)][k]
			var parts: PackedStringArray = names[k].split(" ")
			for li in parts.size():                            # the kanji, the romaji smaller below
				var label := Label3D.new()
				label.text = parts[li]
				label.font = font
				label.font_size = 96 if li == 0 else 60
				label.pixel_size = 0.0027
				label.modulate = Color(0.97, 0.97, 0.97)
				label.outline_size = 0
				label.shaded = true
				label.double_sided = false
				label.transform = Transform3D(face, at + Vector3(0.01, 0.1 - 0.24 * li, 0))
				root.add_child(label)


## Shrines ([x, z, yaw]: the torii, facing along yaw; buildings in furniture.py SHRINE): a
## vermilion torii (two pillars, the black-topped kasagi, the nuki tie beam, a plaque) and,
## 5 m behind it, a small hall on a stone base with a pitched roof and an offering box.
func _build_shrines(rows: Array) -> void:
	if rows.is_empty():
		return
	var red := _mat(Color(0.78, 0.16, 0.07), 0.55)
	var black := _mat(Color(0.06, 0.05, 0.05), 0.6)
	var wood := _mat(Color(0.42, 0.28, 0.16), 0.75)
	var stone := _mat(Color(0.52, 0.51, 0.48), 0.9)
	var roof := _mat(Color(0.2, 0.22, 0.24), 0.7, 0.2)
	var bx := func(size: Vector3) -> BoxMesh:
		var m := BoxMesh.new()
		m.size = size
		return m
	for r in rows:
		var root := Node3D.new()
		root.transform = Transform3D(Basis(Vector3.UP, float(r[2])), Vector3(float(r[0]), KERB, float(r[1])))
		add_child(root)
		for side in [-1.0, 1.0]:                              # the pillars (+x: the way it faces)
			_part(root, _cyl(0.16, 0.18, 3.3), red, Transform3D(Basis(), Vector3(0, 1.65, side * 1.6)))
			_part(root, _cyl(0.22, 0.24, 0.25), black, Transform3D(Basis(), Vector3(0, 0.12, side * 1.6)))
		_part(root, bx.call(Vector3(0.32, 0.18, 4.8)), black, Transform3D(Basis(), Vector3(0, 3.48, 0)))   # kasagi
		_part(root, bx.call(Vector3(0.3, 0.2, 4.4)), red, Transform3D(Basis(), Vector3(0, 3.3, 0)))       # shimaki
		_part(root, bx.call(Vector3(0.18, 0.18, 4.0)), red, Transform3D(Basis(), Vector3(0, 2.75, 0)))     # nuki
		_part(root, bx.call(Vector3(0.08, 0.5, 0.36)), black, Transform3D(Basis(), Vector3(0.05, 3.0, 0)))  # plaque
		var h := Vector3(-5.0, 0, 0)                          # the hall behind it, facing it
		_part(root, bx.call(Vector3(2.0, 0.4, 2.4)), stone, Transform3D(Basis(), h + Vector3(0, 0.2, 0)))
		_part(root, bx.call(Vector3(1.4, 1.3, 1.8)), wood, Transform3D(Basis(), h + Vector3(0, 1.05, 0)))
		for side in [-1.0, 1.0]:                              # the roof's two slopes (ridge along z)
			_part(root, bx.call(Vector3(1.25, 0.08, 2.3)), roof,
				Transform3D(Basis(Vector3(0, 0, 1), side * 0.5), h + Vector3(side * 0.52, 1.98, 0)))
		_part(root, bx.call(Vector3(0.5, 0.45, 0.8)), wood, Transform3D(Basis(), h + Vector3(1.1, 0.62, 0)))   # offering box
		for side in [-1.0, 1.0]:                              # a pair of stone lanterns by the path
			var at := Vector3(-1.8, 0, side * 2.6)
			_part(root, bx.call(Vector3(0.3, 0.9, 0.3)), stone, Transform3D(Basis(), at + Vector3(0, 0.45, 0)))
			_part(root, bx.call(Vector3(0.5, 0.35, 0.5)), stone, Transform3D(Basis(), at + Vector3(0, 1.07, 0)))
			_part(root, bx.call(Vector3(0.6, 0.12, 0.6)), stone, Transform3D(Basis(), at + Vector3(0, 1.3, 0)))


## --------------------------------------------------------------- props
## Fire hydrants, the park's litter bins and air conditioner units on walls: the CC0 models
## of `doraware world assets` (models: role -> glTF) instanced, else simple shapes.
func _build_props(f: Dictionary, models: Dictionary) -> void:
	var kerb := func(rows: Array, extra_rot := 0.0) -> Array:
		var out := []
		for r in rows:
			out.append(Transform3D(Basis(Vector3.UP, float(r[2]) + extra_rot), Vector3(float(r[0]), KERB, float(r[1]))))
		return out
	var hydrants: Array = kerb.call(f.get("hydrants", []), PI / 2.0)
	var boxes: Array = kerb.call(f.get("post_boxes", []))      # red post boxes, their slot to the sidewalk (+x)
	if not boxes.is_empty():
		var red := _mat(Color(0.72, 0.05, 0.04), 0.35)
		var black := _mat(Color(0.04, 0.04, 0.04), 0.6)
		var body := BoxMesh.new()
		body.size = Vector3(0.42, 1.05, 0.5)
		_instance_mesh(body, red, boxes, Vector3(0, 0.78, 0))
		var cap := _cyl(0.21, 0.21, 0.5)                         # its rounded top: a drum across, half
		cap.radial_segments = 16                                 # of it over the body
		var caps := []
		for xf in boxes:
			caps.append((xf as Transform3D) * Transform3D(Basis(Vector3(1, 0, 0), PI / 2.0), Vector3(0, 1.3, 0)))
		_instance_mesh(cap, red, caps, Vector3.ZERO)
		var foot := BoxMesh.new()
		foot.size = Vector3(0.26, 0.26, 0.3)
		_instance_mesh(foot, _mat(Color(0.2, 0.2, 0.2), 0.7), boxes, Vector3(0, 0.13, 0))
		var slot := BoxMesh.new()
		slot.size = Vector3(0.01, 0.05, 0.3)
		_instance_mesh(slot, black, boxes, Vector3(0.212, 1.1, 0))
		var plate := BoxMesh.new()
		plate.size = Vector3(0.01, 0.16, 0.2)
		_instance_mesh(plate, _mat(Color(0.95, 0.95, 0.93), 0.5), boxes, Vector3(0.212, 0.85, 0))
	var bins: Array = kerb.call(f.get("bins", []))
	var aircons := []
	for r in f.get("aircons", []):
		aircons.append(Transform3D(Basis(Vector3.UP, float(r[3]) + PI / 2.0), Vector3(float(r[0]), float(r[2]), float(r[1]))))
	var pipes := []                                   # each unit's pipe cover (配管カバー) up the wall beside it
	for r in f.get("aircons", []):
		var yaw := float(r[3])
		var out := Vector3(cos(yaw), 0.0, -sin(yaw))         # (map -> Godot: z = -y)
		var along := Vector3(-sin(yaw), 0.0, -cos(yaw))
		var base := Vector3(float(r[0]), float(r[2]), float(r[1])) - out * 0.25 + along * 0.5
		pipes.append(Transform3D(Basis(Vector3.UP, yaw), base + Vector3(0, 0.95, 0)))
	if not pipes.is_empty():
		var cover := BoxMesh.new()
		cover.size = Vector3(0.07, 1.5, 0.09)
		_instance_mesh(cover, _mat(Color(0.82, 0.79, 0.72), 0.7), pipes, Vector3.ZERO)
	for item in [["hydrant", hydrants], ["trash_can", bins], ["aircon", aircons]]:
		var xfs: Array = item[1]
		if xfs.is_empty():
			continue
		if models.has(item[0]) and _instance_model(models[item[0]], xfs):
			continue
		match str(item[0]):                                 # fallbacks
			"hydrant":
				_instance_mesh(_cyl(0.11, 0.13, 0.75), _mat(Color(0.7, 0.08, 0.06), 0.5), xfs, Vector3(0, 0.375, 0))
			"trash_can":
				var bx := BoxMesh.new()
				bx.size = Vector3(0.42, 0.85, 0.42)
				_instance_mesh(bx, _mat(Color(0.1, 0.28, 0.18), 0.6), xfs, Vector3(0, 0.425, 0))
			"aircon":
				var ac := BoxMesh.new()
				ac.size = Vector3(0.8, 0.6, 0.3)
				_instance_mesh(ac, _mat(Color(0.82, 0.82, 0.8), 0.6), xfs, Vector3(0, 0.3, 0))


func _instance_mesh(mesh: Mesh, mat: Material, xfs: Array, offset: Vector3) -> void:
	var mm := MultiMesh.new()
	mm.transform_format = MultiMesh.TRANSFORM_3D
	mm.mesh = mesh
	mm.instance_count = xfs.size()
	for i in xfs.size():
		var xf: Transform3D = xfs[i]
		mm.set_instance_transform(i, xf * Transform3D(Basis(), offset))
	var mi := MultiMeshInstance3D.new()
	mi.multimesh = mm
	mi.material_override = mat
	add_child(mi)


## A glTF model ({path, centre, exclude}) at every transform (one MultiMesh per mesh of it,
## its own materials): nodes whose names contain an `exclude` part left out (the file's
## other variants), the node `centre` at the origin; false if it cannot be loaded.
func _instance_model(spec: Dictionary, xfs: Array) -> bool:
	var doc := GLTFDocument.new()
	var state := GLTFState.new()
	if doc.append_from_file(str(spec.get("path", "")), state) != OK:
		push_error("street: cannot load model %s" % str(spec.get("path", "")))
		return false
	var scene: Node3D = doc.generate_scene(state)
	var shift := Vector3.ZERO
	var c := scene.find_child(str(spec.get("centre", "")), true, false)
	if c is Node3D:
		shift = -(c as Node3D).position
	for mi in scene.find_children("*", "MeshInstance3D", true, false):
		var m := mi as MeshInstance3D
		var skip := false
		for part in spec.get("exclude", []):
			if String(m.name).contains(str(part)) or String(m.get_parent().name).contains(str(part)):
				skip = true
		if skip:
			continue
		var local := Transform3D()
		var n: Node = m
		while n != null and n != scene:
			local = (n as Node3D).transform * local
			n = n.get_parent()
		local = Transform3D(Basis(), shift) * local
		var mm := MultiMesh.new()
		mm.transform_format = MultiMesh.TRANSFORM_3D
		mm.mesh = m.mesh
		mm.instance_count = xfs.size()
		for i in xfs.size():
			var xf: Transform3D = xfs[i]
			mm.set_instance_transform(i, xf * local)
		var inst := MultiMeshInstance3D.new()
		inst.multimesh = mm
		add_child(inst)
	scene.free()
	return true


## --------------------------------------------------------------- facades
## Urban facades: the Blender trims of `doraware world assets` (facade_window_<type>, facade_shop,
## facade_shop_classic;
## tools/blender/make_facades.py) on every whole bay the facade shader draws a window in (rows:
## [x0, z0, x1, z1, bottom, top, window type, margin, bays, r, g, b], the wall from its start to its
## end facing right of that, as meshkit.facade_u lays the bays out), each storey where the trim fits
## on the wall; the ground floor is a shop front. Tinted to the wall, instanced per 60 m chunk and
## drawn within FACADE_RANGE (farther, the shader's windows alone). Without the models: nothing.
const FACADE_BAY := 3.0        # [m] buildings.BAY (facade.gdshader's bay)
const FACADE_STOREY := 3.2     # [m] buildings.STOREY
const FACADE_RANGE := 180.0    # [m]
const FACADE_CHUNK := 60.0     # [m]
const FACADE_VARIANTS := {0: ["balcony", "parapet", "box"], 1: ["louver"], 2: ["fins"], 3: ["balustrade", "arch"]}   # buildings.FACADE_VARIANTS (after "")
const SHUTTER_SHARE := 0.18   # shop front bays with the shutter down
const FACADE_LIFT := 0.004     # [m] off the wall: a trim's faces in the wall's plane flickered against it


func _build_facades(rows: Array, models: Dictionary) -> void:
	if rows.is_empty():
		return
	var parts := {}            # kind -> [[mesh, local transform, tinted], ...]
	var extent := {}           # kind -> Vector2(lowest, highest) [m] above the storey's floor
	for kind in ["window_0", "window_1", "window_2", "window_3", "shop", "shop_classic"]:
		var spec: Dictionary = models.get("facade_" + kind, {})
		if spec.is_empty():
			return
		parts[kind] = _model_parts(str(spec.get("path", "")))
		if parts[kind].is_empty():
			return
		var lo := INF
		var hi := -INF
		for p in parts[kind]:
			var box: AABB = (p[1] as Transform3D) * (p[0] as Mesh).get_aabb()
			lo = minf(lo, box.position.y)
			hi = maxf(hi, box.end.y)
		extent[kind] = Vector2(lo, hi)
	var variant_kinds := ["shop_shutter"]       # the variants (optional: else the type's own trims)
	for t in FACADE_VARIANTS:
		for v in FACADE_VARIANTS[t]:
			variant_kinds.append("window_%d_%s" % [t, v])
	for vk in variant_kinds:
		var vs: Dictionary = models.get("facade_" + vk, {})
		if vs.is_empty():
			continue
		var vp := _model_parts(str(vs.get("path", "")))
		if vp.is_empty():
			continue
		parts[vk] = vp
		var vlo := INF
		var vhi := -INF
		for p in vp:
			var vb: AABB = (p[1] as Transform3D) * (p[0] as Mesh).get_aabb()
			vlo = minf(vlo, vb.position.y)
			vhi = maxf(vhi, vb.end.y)
		extent[vk] = Vector2(vlo, vhi)
	var trim_mat := StandardMaterial3D.new()
	trim_mat.vertex_color_use_as_albedo = true
	trim_mat.roughness = 0.72
	var chunks := {}           # "kind/cx/cz" -> [kind, transforms, colours]
	var laundry := []          # balcony bays with washing out
	for r in rows:
		var a := Vector3(float(r[0]), 0.0, float(r[1]))
		var b := Vector3(float(r[2]), 0.0, float(r[3]))
		var d := (b - a).normalized()
		var basis := Basis(d, Vector3.UP, Vector3(-d.z, 0.0, d.x))       # x along, z out of the wall
		var bottom := float(r[4])
		var top := float(r[5])
		var wall := Color(float(r[9]), float(r[10]), float(r[11]))
		var tint := wall.lerp(Color(0.70, 0.68, 0.64), 0.55)   # linear, as the wall colours
		for j in range(int(floor(bottom / FACADE_STOREY)), int(ceil(top / FACADE_STOREY)) + 1):
			var kind := "window_%d" % int(r[6])
			var variant := int(r[12]) if r.size() > 12 else 0
			var names: Array = FACADE_VARIANTS.get(int(r[6]), [])
			if variant > 0 and variant <= names.size() and parts.has("%s_%s" % [kind, names[variant - 1]]):
				kind = "%s_%s" % [kind, names[variant - 1]]
			if j == 0 and (r.size() < 14 or int(r[13]) == 1):   # the ground floor on the street side: a shop
				kind = "shop_classic" if int(r[6]) == 3 else "shop"     # front (classic facades: an arcade)
			var y := j * FACADE_STOREY
			var e: Vector2 = extent[kind]
			if y + e.x < bottom - 0.2 or y + e.y > top + 0.02:
				continue                     # the trim would stand off the wall
			for k in int(r[8]):
				var o := a + d * (float(r[7]) + (k + 0.5) * FACADE_BAY) + Vector3(0.0, y, 0.0) \
					+ basis.z * FACADE_LIFT
				var bk := kind                 # a shop closed for the day (its shutter down) now and then
				if kind == "shop" and parts.has("shop_shutter") and (r.size() < 14 or int(r[13]) == 1) and fposmod(sin(o.x * 12.9898 + o.z * 78.233) * 43758.5453, 1.0) < SHUTTER_SHARE:
					bk = "shop_shutter"
				var key := "%s/%d/%d" % [bk, int(floor(o.x / FACADE_CHUNK)), int(floor(o.z / FACADE_CHUNK))]
				if not chunks.has(key):
					chunks[key] = [bk, [], []]
				chunks[key][1].append(Transform3D(basis, o))
				chunks[key][2].append(tint)
				if bk.ends_with("_balcony") and j >= 1 and fposmod(sin(o.x * 7.31 + o.y * 3.7 + o.z * 5.17) * 43758.5453, 1.0) < LAUNDRY_SHARE:
					laundry.append(Transform3D(basis, o))   # washing hung out on this balcony
	if not laundry.is_empty() and parts.has("window_0_balcony"):
		var depth := 0.0                           # the balcony's depth out of the wall
		for p in parts["window_0_balcony"]:
			depth = maxf(depth, ((p[1] as Transform3D) * (p[0] as Mesh).get_aabb()).end.z)
		_build_laundry(laundry, clampf(depth * 0.55, 0.3, 0.8))
	for key in chunks:
		var c: Array = chunks[key]
		var centre := Vector3.ZERO                 # the chunk's node there: its visibility range counts from it
		for xf in c[1]:
			centre += (xf as Transform3D).origin
		centre /= float(c[1].size())
		for p in parts[c[0]]:
			var mm := MultiMesh.new()
			mm.transform_format = MultiMesh.TRANSFORM_3D
			mm.use_colors = p[2]
			mm.mesh = p[0]
			mm.instance_count = c[1].size()
			for i in c[1].size():
				var xf: Transform3D = c[1][i]
				mm.set_instance_transform(i, Transform3D(xf.basis, xf.origin - centre) * (p[1] as Transform3D))
				if p[2]:
					mm.set_instance_color(i, c[2][i])
			var mi := MultiMeshInstance3D.new()
			mi.multimesh = mm
			mi.position = centre
			if p[2]:
				mi.material_override = trim_mat
			mi.visibility_range_end = FACADE_RANGE
			add_child(mi)


const LAUNDRY_SHARE := 0.22    # share of the balconies with washing hung out
const LAUNDRY_COLOURS := [Color(0.92, 0.92, 0.9), Color(0.75, 0.82, 0.92), Color(0.9, 0.75, 0.78), Color(0.3, 0.35, 0.5),
	Color(0.85, 0.8, 0.6), Color(0.55, 0.62, 0.5), Color(0.95, 0.95, 0.95), Color(0.2, 0.2, 0.22)]


## Washing on the balconies (bay transforms: x along the wall, z out of it, at the storey's floor):
## a pole across the bay and a few shirts, towels and sheets under it, seeded by their place.
func _build_laundry(bays: Array, out: float) -> void:
	var pole := _cyl(0.015, 0.015, FACADE_BAY * 0.85)
	var pole_xfs := []
	var cloth_xfs := []
	var cloth_cols := []
	for xf in bays:
		var t: Transform3D = xf
		pole_xfs.append(t * Transform3D(Basis(Vector3(0, 0, 1), PI / 2.0), Vector3(0.0, 2.15, out)))
		var seed := absi(int(t.origin.x * 13.0 + t.origin.y * 7.0 + t.origin.z * 17.0))
		var n := 2 + seed % 4
		for k in n:
			var w: float = [0.45, 0.55, 0.35, 0.9][(seed / (k + 3)) % 4]
			var h: float = [0.6, 0.75, 0.5, 1.1][(seed / (k + 3)) % 4]
			var x := -FACADE_BAY * 0.38 + (k + 0.5) * FACADE_BAY * 0.76 / float(n)
			cloth_xfs.append(t * Transform3D(Basis(Vector3.UP, 0.08 * float(k % 3 - 1)).scaled(Vector3(w, h, 1.0)),
				Vector3(x, 2.13 - h / 2.0, out)))
			cloth_cols.append(LAUNDRY_COLOURS[(seed + k * 5) % LAUNDRY_COLOURS.size()])
	_instance_mesh(pole, _mat(Color(0.7, 0.72, 0.74), 0.35, 0.7), pole_xfs, Vector3.ZERO)
	var cloth := BoxMesh.new()
	cloth.size = Vector3(1.0, 1.0, 0.015)
	var mm := MultiMesh.new()
	mm.transform_format = MultiMesh.TRANSFORM_3D
	mm.use_colors = true
	mm.mesh = cloth
	mm.instance_count = cloth_xfs.size()
	for i in cloth_xfs.size():
		mm.set_instance_transform(i, cloth_xfs[i])
		mm.set_instance_color(i, cloth_cols[i])
	var mi := MultiMeshInstance3D.new()
	mi.multimesh = mm
	var cm := StandardMaterial3D.new()
	cm.vertex_color_use_as_albedo = true
	cm.roughness = 0.95
	mi.material_override = cm
	mi.visibility_range_end = FACADE_RANGE
	add_child(mi)


## The meshes of a glTF model: [[mesh, its transform in the model, tinted (a node named trim*)]].
func _model_parts(path: String) -> Array:
	var doc := GLTFDocument.new()
	var state := GLTFState.new()
	if doc.append_from_file(path, state) != OK:
		push_error("street: cannot load model %s" % path)
		return []
	var scene: Node3D = doc.generate_scene(state)
	var out := []
	for mi in scene.find_children("*", "MeshInstance3D", true, false):
		var m := mi as MeshInstance3D
		var local := Transform3D()
		var n: Node = m
		while n != null and n != scene:
			local = (n as Node3D).transform * local
			n = n.get_parent()
		var tinted := false
		for prefix in ["trim", "banner"]:
			tinted = tinted or String(m.name).begins_with(prefix) or String(m.get_parent().name).begins_with(prefix)
		out.append([m.mesh, local, tinted])
	scene.free()
	return out


## --------------------------------------------------------------- bicycles
## Parked city bicycles (ママチャリ): wheels, a frame in one of a few colours, saddle,
## handlebar and a front basket; instanced. Local +X is the bicycle's front.
const BIKE_COLOURS := [Color(0.85, 0.85, 0.83), Color(0.06, 0.06, 0.07), Color(0.55, 0.56, 0.58),
	Color(0.55, 0.08, 0.07), Color(0.12, 0.22, 0.45), Color(0.75, 0.62, 0.40)]


func _build_bicycles(bikes: Array) -> void:
	if bikes.is_empty():
		return
	var wheel := TorusMesh.new()
	wheel.inner_radius = 0.30
	wheel.outer_radius = 0.335
	wheel.rings = 20
	wheel.ring_segments = 6
	var st := SurfaceTool.new()
	st.begin(Mesh.PRIMITIVE_TRIANGLES)
	var side := Basis(Vector3.RIGHT, PI / 2.0)              # the torus axis across the bicycle
	for x in [-0.55, 0.55]:
		_append(st, wheel, Transform3D(side, Vector3(x, 0.335 + KERB, 0)))
	var tyres := st.commit()
	var fr := SurfaceTool.new()
	fr.begin(Mesh.PRIMITIVE_TRIANGLES)
	var tube := func(a: Vector3, b: Vector3, r: float) -> void:
		var c := _cyl(r, r, a.distance_to(b))
		var y := (b - a).normalized()
		var x := y.cross(Vector3.BACK).normalized() if absf(y.z) < 0.99 else Vector3.RIGHT
		_append(fr, c, Transform3D(Basis(x, y, x.cross(y)), (a + b) / 2.0 + Vector3(0, KERB, 0)))
	var rear := Vector3(-0.55, 0.335, 0)
	var front := Vector3(0.55, 0.335, 0)
	var crank := Vector3(-0.05, 0.3, 0)
	var seat := Vector3(-0.22, 0.85, 0)
	var head := Vector3(0.42, 0.8, 0)
	tube.call(crank, seat, 0.018)                           # seat tube
	tube.call(crank, head, 0.02)                            # step-through down tube
	tube.call(rear, crank, 0.012)                           # chain stay
	tube.call(rear, seat - Vector3(0, 0.08, 0), 0.012)      # seat stay
	tube.call(front, head, 0.016)                           # fork
	tube.call(head, head + Vector3(-0.06, 0.22, 0), 0.016)  # stem
	tube.call(head + Vector3(-0.1, 0.22, -0.28), head + Vector3(-0.1, 0.22, 0.28), 0.012)   # handlebar
	var saddle := BoxMesh.new()
	saddle.size = Vector3(0.26, 0.06, 0.16)
	_append(fr, saddle, Transform3D(Basis(), seat + Vector3(0, 0.05 + KERB, 0)))
	var basket := BoxMesh.new()
	basket.size = Vector3(0.3, 0.24, 0.36)
	_append(fr, basket, Transform3D(Basis(), head + Vector3(0.2, 0.08 + KERB, 0)))
	var frame := fr.commit()
	var mm_t := MultiMesh.new()
	mm_t.transform_format = MultiMesh.TRANSFORM_3D
	mm_t.mesh = tyres
	mm_t.instance_count = bikes.size()
	var mm_f := MultiMesh.new()
	mm_f.transform_format = MultiMesh.TRANSFORM_3D
	mm_f.use_colors = true
	mm_f.mesh = frame
	mm_f.instance_count = bikes.size()
	for i in bikes.size():
		var b: Array = bikes[i]
		var xf := Transform3D(Basis(Vector3.UP, float(b[2])), Vector3(float(b[0]), 0, float(b[1])))
		mm_t.set_instance_transform(i, xf)
		mm_f.set_instance_transform(i, xf)
		var k := int(absf(float(b[0]) * 7.3 + float(b[1]) * 3.1)) % BIKE_COLOURS.size()
		mm_f.set_instance_color(i, BIKE_COLOURS[k])
	var mt := MultiMeshInstance3D.new()
	mt.multimesh = mm_t
	mt.material_override = _mat(Color(0.04, 0.04, 0.045), 0.9)
	add_child(mt)
	var mf := MultiMeshInstance3D.new()
	mf.multimesh = mm_f
	var paint := _mat(Color.WHITE, 0.35, 0.5)
	paint.vertex_color_use_as_albedo = true
	mf.material_override = paint
	add_child(mf)


## --------------------------------------------------------------- signals
func _build_signal(s: Dictionary) -> void:
	var grey := _mat(Color(0.33, 0.35, 0.37), 0.55, 0.4)
	var dark := _mat(Color(0.06, 0.065, 0.07), 0.6)
	var pole := Vector3(float(s.pole[0]), 0, float(s.pole[1]))
	var head := Vector3(float(s.x), float(s.y), float(s.z))
	var rot := float(s.rot_y)
	var node := Node3D.new()
	add_child(node)
	var lamps := []
	if str(s.kind) == "vehicle":
		var ph := head.y + 0.8
		_part(node, _cyl(0.11, 0.14, ph), grey, Transform3D(Basis(), pole + Vector3(0, ph / 2.0, 0)))
		var d := Vector2(head.x - pole.x, head.z - pole.z)
		var arm := BoxMesh.new()
		arm.size = Vector3(d.length() + 0.3, 0.12, 0.12)
		var arm_rot := atan2(-d.y, d.x)
		_part(node, arm, grey, Transform3D(Basis(Vector3.UP, arm_rot),
			Vector3((pole.x + head.x) / 2.0, head.y + 0.42, (pole.z + head.z) / 2.0)))
		var h := Node3D.new()
		h.transform = Transform3D(Basis(Vector3.UP, rot), head + Vector3(0, 0.2, 0))
		node.add_child(h)
		var box := BoxMesh.new()
		box.size = Vector3(0.30, 0.46, 1.32)
		_part(h, box, grey, Transform3D())
		var face := BoxMesh.new()
		face.size = Vector3(0.02, 0.40, 1.24)
		_part(h, face, dark, Transform3D(Basis(), Vector3(0.155, 0, 0)))
		var disc := CylinderMesh.new()
		disc.top_radius = 0.15
		disc.bottom_radius = 0.15
		disc.height = 0.03
		disc.radial_segments = 20
		var visor := BoxMesh.new()
		visor.size = Vector3(0.22, 0.02, 0.36)
		for k in 3:
			var z := 0.42 * (1 - k)           # green on the driver's left (+Z), red on the right
			var lamp := _part(h, disc, _lamp_mat(["green", "yellow", "red"][k], false),
				Transform3D(Basis(Vector3.FORWARD, PI / 2.0), Vector3(0.175, 0, z)))
			lamps.append(lamp)
			_part(h, visor, grey, Transform3D(Basis(Vector3.FORWARD, -0.25), Vector3(0.27, 0.19, z)))
	else:
		var ph := head.y + 1.1
		_part(node, _cyl(0.06, 0.08, ph), grey, Transform3D(Basis(), pole + Vector3(0, ph / 2.0 + KERB, 0)))
		var h := Node3D.new()
		h.transform = Transform3D(Basis(Vector3.UP, rot), head + Vector3(0, KERB, 0))
		node.add_child(h)
		var box := BoxMesh.new()
		box.size = Vector3(0.24, 0.86, 0.40)
		_part(h, box, grey, Transform3D(Basis(), Vector3(0.12, 0, 0)))
		var panel := BoxMesh.new()
		panel.size = Vector3(0.02, 0.32, 0.30)
		lamps.append(_part(h, panel, _lamp_mat("stop", false), Transform3D(Basis(), Vector3(0.25, 0.19, 0))))
		lamps.append(_part(h, panel, _lamp_mat("walk", false), Transform3D(Basis(), Vector3(0.25, -0.19, 0))))
	if not _lamps.has(str(s.group)):
		_lamps[str(s.group)] = []
	_lamps[str(s.group)].append({"kind": str(s.kind), "lamps": lamps})


func _part(parent: Node3D, mesh: Mesh, mat: Material, xf: Transform3D) -> MeshInstance3D:
	var mi := MeshInstance3D.new()
	mi.mesh = mesh
	mi.material_override = mat
	mi.transform = xf
	parent.add_child(mi)
	return mi
