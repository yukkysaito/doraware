## A skinned human body for the display (GUI only): one mesh shared by every pedestrian
## (tubes along the bones with elliptical sections, weights blended across the joints, so
## limbs bend smoothly), a Skeleton3D per person driven by `pose` (hips, knees, shoulders,
## elbows, the bounce of the walk). Surfaces: 0 legs and pelvis (bottom clothes), 1 torso and
## upper arms (top), 2 neck (skin), 3 forearms (skin with short sleeves, else top). Axes: +X
## forward, +Y up, +Z the person's right; the origin on the ground between the feet.
extends RefCounted

const BOTTOM := 0
const TOP := 1
const SKIN := 2
const FOREARM := 3
const RING := 12                     # points round a section
const BONES := ["hips", "spine", "chest", "neck", "head",
	"thigh_l", "shin_l", "thigh_r", "shin_r", "upper_arm_l", "forearm_l", "upper_arm_r", "forearm_r"]
const PARENT := {"spine": "hips", "chest": "spine", "neck": "chest", "head": "neck",
	"thigh_l": "hips", "shin_l": "thigh_l", "thigh_r": "hips", "shin_r": "thigh_r",
	"upper_arm_l": "chest", "forearm_l": "upper_arm_l", "upper_arm_r": "chest", "forearm_r": "upper_arm_r"}

static var _mesh: ArrayMesh = null


## Each bone's head in the rest pose (body space).
static func joints() -> Dictionary:
	var j := {"hips": Vector3(0, 0.92, 0), "spine": Vector3(0, 1.06, 0), "chest": Vector3(0, 1.28, 0),
		"neck": Vector3(0, 1.48, 0), "head": Vector3(0, 1.56, 0)}
	for s in [["l", -1.0], ["r", 1.0]]:
		var z: float = s[1]
		j["thigh_" + s[0]] = Vector3(0, 0.9, 0.095 * z)
		j["shin_" + s[0]] = Vector3(0, 0.48, 0.095 * z)
		j["upper_arm_" + s[0]] = Vector3(0, 1.43, 0.205 * z)
		j["forearm_" + s[0]] = Vector3(0, 1.15, 0.205 * z)
	return j


## (bone, from, to, radius from, radius to, depth scale (x), surface) of every tube.
static func _segments() -> Array:
	var j := joints()
	var out := [["hips", Vector3(0, 0.84, 0), Vector3(0, 1.08, 0), 0.15, 0.14, 0.7, BOTTOM],
		["spine", Vector3(0, 1.06, 0), Vector3(0, 1.3, 0), 0.14, 0.165, 0.68, TOP],
		["chest", Vector3(0, 1.28, 0), Vector3(0, 1.49, 0), 0.18, 0.12, 0.62, TOP],
		["neck", Vector3(0, 1.46, 0), Vector3(0, 1.57, 0), 0.05, 0.045, 1.0, SKIN]]
	for s in ["l", "r"]:
		out.append(["thigh_" + s, j["thigh_" + s], j["shin_" + s] + Vector3(0, 0.02, 0), 0.085, 0.064, 1.0, BOTTOM])
		out.append(["shin_" + s, j["shin_" + s] + Vector3(0, 0.02, 0), j["shin_" + s] + Vector3(0, -0.42, 0),
			0.063, 0.045, 1.0, BOTTOM])
		out.append(["upper_arm_" + s, j["upper_arm_" + s], j["forearm_" + s] + Vector3(0, 0.01, 0), 0.055, 0.046, 1.0, TOP])
		out.append(["forearm_" + s, j["forearm_" + s] + Vector3(0, 0.01, 0), j["forearm_" + s] + Vector3(0, -0.27, 0),
			0.045, 0.035, 1.0, FOREARM])
	return out


## The shared skinned mesh (built once).
static func mesh() -> ArrayMesh:
	if _mesh != null:
		return _mesh
	var idx := {}
	for i in BONES.size():
		idx[BONES[i]] = i
	var surf := {}
	for seg in _segments():
		var bone: String = seg[0]
		var a: Vector3 = seg[1]
		var b: Vector3 = seg[2]
		var parent: int = idx.get(PARENT.get(bone, bone), idx[bone])
		var k: int = seg[6]
		if not surf.has(k):
			surf[k] = {"v": PackedVector3Array(), "n": PackedVector3Array(), "b": PackedInt32Array(),
				"w": PackedFloat32Array(), "i": PackedInt32Array()}
		var d: Dictionary = surf[k]
		var axis := (b - a).normalized()
		var side := Vector3.BACK if absf(axis.z) < 0.9 else Vector3.RIGHT
		var u := axis.cross(side).normalized()      # forward-ish (x) of the section
		var w := u.cross(axis).normalized()
		var rings := 6
		var base: int = d.v.size()
		for r in rings + 1:
			var t := float(r) / rings
			var rad := lerpf(float(seg[3]), float(seg[4]), t)
			var cap := 1.0
			if r == 0 or r == rings:
				cap = 0.55                              # rounded ends (into the next segment)
			var c := a.lerp(b, t)
			var blend := clampf(0.5 - t / 0.4, 0.0, 0.5)   # near its start: shared with the parent bone
			for q in RING:
				var ang := TAU * float(q) / RING
				var off := u * cos(ang) * rad * float(seg[5]) * cap + w * sin(ang) * rad * cap
				d.v.append(c + off)
				d.n.append(off.normalized())
				d.b.append_array(PackedInt32Array([idx[bone], parent, 0, 0]))
				d.w.append_array(PackedFloat32Array([1.0 - blend, blend, 0.0, 0.0]))
		for r in rings:
			for q in RING:
				var q2 := (q + 1) % RING
				var p0: int = base + r * RING + q
				var p1: int = base + r * RING + q2
				var p2: int = base + (r + 1) * RING + q
				var p3: int = base + (r + 1) * RING + q2
				d.i.append_array(PackedInt32Array([p0, p2, p1, p1, p2, p3]))
		for end in [0, rings]:                      # caps
			var ci: int = d.v.size()
			var cp: Vector3 = a if end == 0 else b
			d.v.append(cp)
			d.n.append(-axis if end == 0 else axis)
			d.b.append_array(PackedInt32Array([idx[bone], parent, 0, 0]))
			d.w.append_array(PackedFloat32Array([1.0, 0.0, 0.0, 0.0]))
			for q in RING:
				var q2 := (q + 1) % RING
				var e0: int = base + end * RING + q
				var e1: int = base + end * RING + q2
				if end == 0:
					d.i.append_array(PackedInt32Array([ci, e0, e1]))
				else:
					d.i.append_array(PackedInt32Array([ci, e1, e0]))
	_mesh = ArrayMesh.new()
	for k in [BOTTOM, TOP, SKIN, FOREARM]:
		var d: Dictionary = surf[k]
		var arr := []
		arr.resize(Mesh.ARRAY_MAX)
		arr[Mesh.ARRAY_VERTEX] = d.v
		arr[Mesh.ARRAY_NORMAL] = d.n
		arr[Mesh.ARRAY_BONES] = d.b
		arr[Mesh.ARRAY_WEIGHTS] = d.w
		arr[Mesh.ARRAY_INDEX] = d.i
		_mesh.add_surface_from_arrays(Mesh.PRIMITIVE_TRIANGLES, arr)
	return _mesh


## A skeleton in the rest pose (bone rests relative to their parents) under `parent`.
static func skeleton(parent: Node3D) -> Skeleton3D:
	var sk := Skeleton3D.new()
	var j := joints()
	for name in BONES:
		var i := sk.add_bone(name)
		if PARENT.has(name):
			sk.set_bone_parent(i, sk.find_bone(PARENT[name]))
			sk.set_bone_rest(i, Transform3D(Basis(), j[name] - j[PARENT[name]]))
		else:
			sk.set_bone_rest(i, Transform3D(Basis(), j[name]))
	sk.reset_bone_poses()
	parent.add_child(sk)
	return sk


## The walk: `swing` [rad] of the hips (left forward when positive), the knees' bend of the
## swinging leg, the arms opposite, the elbows a little bent.
static func pose(sk: Skeleton3D, swing: float, knee_l: float, knee_r: float, elbow_l: float, elbow_r: float) -> void:
	# bone indices: their order in BONES (skeleton() adds them so)
	sk.set_bone_pose_rotation(5, Quaternion(Vector3.BACK, swing))           # thigh_l
	sk.set_bone_pose_rotation(7, Quaternion(Vector3.BACK, -swing))          # thigh_r
	sk.set_bone_pose_rotation(6, Quaternion(Vector3.BACK, -knee_l))         # shin_l
	sk.set_bone_pose_rotation(8, Quaternion(Vector3.BACK, -knee_r))         # shin_r
	sk.set_bone_pose_rotation(9, Quaternion(Vector3.BACK, -swing * 0.7))    # upper_arm_l
	sk.set_bone_pose_rotation(11, Quaternion(Vector3.BACK, swing * 0.7))    # upper_arm_r
	sk.set_bone_pose_rotation(10, Quaternion(Vector3.BACK, elbow_l))        # forearm_l
	sk.set_bone_pose_rotation(12, Quaternion(Vector3.BACK, elbow_r))        # forearm_r
