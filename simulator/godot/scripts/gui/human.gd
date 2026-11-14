## A skinned human body for the display (GUI only): one mesh shared by every pedestrian
## (continuous tubes with rounded sections through the joints, weights blended across them, so
## limbs bend smoothly; hands), a Skeleton3D per person driven by `pose` (hips, knees, shoulders,
## elbows, the bounce of the walk). Surfaces: 0 legs and pelvis (bottom clothes), 1 torso and
## upper arms (top), 2 neck and hands (skin), 3 forearms (skin with short sleeves, else top). Axes: +X
## forward, +Y up, +Z the person's right; the origin on the ground between the feet.
extends RefCounted

const BOTTOM := 0
const TOP := 1
const SKIN := 2
const FOREARM := 3
const RING := 20                     # points round a section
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
		j["thigh_" + s[0]] = Vector3(0, 0.9, 0.092 * z)
		j["shin_" + s[0]] = Vector3(0, 0.48, 0.092 * z)
		j["upper_arm_" + s[0]] = Vector3(0, 1.43, 0.19 * z)
		j["forearm_" + s[0]] = Vector3(0, 1.15, 0.19 * z)
	return j


## The body's tubes: [surface, x (forward offset), z (side), superellipse exponent (2: an
## ellipse; more: boxier), cap the start, cap the end, sections]; a section is [y, half depth
## (x), half width (z), {bone: weight}]. One tube runs on through a joint (weights blended
## there), so the pelvis, waist and chest, the thigh and shin, the upper arm and forearm show
## no seams; a tube that changes surface (top / bottom clothes, sleeve, hand) repeats the
## section there.
static func _tubes() -> Array:
	var out := [
		[BOTTOM, 0.0, 0.0, 2.6, true, false, [[0.70, 0.070, 0.080, {"hips": 1.0}], [0.75, 0.090, 0.118, {"hips": 1.0}],   # (the crotch between the thighs,
			[0.81, 0.104, 0.150, {"hips": 1.0}], [0.88, 0.112, 0.162, {"hips": 1.0}],      # tapering gently: not a dark shelf) [0.96, 0.110, 0.158, {"hips": 1.0}],
			[1.04, 0.102, 0.146, {"hips": 0.6, "spine": 0.4}]]],
		[TOP, 0.0, 0.0, 2.8, false, true, [[1.04, 0.106, 0.151, {"hips": 0.6, "spine": 0.4}],
			[1.12, 0.100, 0.142, {"spine": 1.0}], [1.21, 0.106, 0.152, {"spine": 0.5, "chest": 0.5}],
			[1.30, 0.112, 0.160, {"chest": 1.0}], [1.38, 0.110, 0.166, {"chest": 1.0}], [1.43, 0.100, 0.160, {"chest": 1.0}],
			[1.47, 0.080, 0.125, {"chest": 1.0}], [1.495, 0.058, 0.075, {"chest": 0.7, "neck": 0.3}]]],
		[SKIN, 0.005, 0.0, 2.0, false, true, [[1.44, 0.050, 0.052, {"chest": 0.6, "neck": 0.4}],
			[1.52, 0.046, 0.048, {"neck": 1.0}], [1.60, 0.043, 0.045, {"neck": 0.5, "head": 0.5}]]]]
	for side in [["l", -1.0], ["r", 1.0]]:
		var n: String = side[0]
		var z: float = side[1]
		var th := "thigh_" + n
		var sh := "shin_" + n
		var ua := "upper_arm_" + n
		var fa := "forearm_" + n
		out.append([BOTTOM, 0.0, 0.092 * z, 2.0, true, true, [[0.92, 0.055, 0.050, {"hips": 0.5, th: 0.5}],   # (its top inside the pelvis, closed)
			[0.88, 0.072, 0.066, {"hips": 0.3, th: 0.7}],
			[0.82, 0.080, 0.080, {th: 1.0}], [0.72, 0.073, 0.073, {th: 1.0}], [0.59, 0.065, 0.064, {th: 1.0}],
			[0.50, 0.062, 0.060, {th: 0.5, sh: 0.5}], [0.42, 0.062, 0.059, {sh: 1.0}], [0.30, 0.057, 0.056, {sh: 1.0}],
			[0.17, 0.055, 0.054, {sh: 1.0}], [0.085, 0.055, 0.054, {sh: 1.0}]]])
		out.append([TOP, 0.0, 0.190 * z, 2.0, false, false, [[1.45, 0.040, 0.040, {"chest": 0.6, ua: 0.4}],   # (inside the shoulder)
			[1.42, 0.054, 0.054, {"chest": 0.2, ua: 0.8}], [1.39, 0.057, 0.056, {ua: 1.0}], [1.32, 0.053, 0.052, {ua: 1.0}], [1.21, 0.048, 0.047, {ua: 0.8, fa: 0.2}],
			[1.15, 0.046, 0.045, {ua: 0.5, fa: 0.5}]]])
		out.append([FOREARM, 0.0, 0.190 * z, 2.0, false, false, [[1.15, 0.046, 0.045, {ua: 0.5, fa: 0.5}],
			[1.08, 0.045, 0.043, {fa: 1.0}], [0.98, 0.040, 0.038, {fa: 1.0}], [0.90, 0.031, 0.029, {fa: 1.0}]]])
		out.append([SKIN, 0.0, 0.190 * z, 2.0, false, true, [[0.905, 0.030, 0.026, {fa: 1.0}],    # the hand
			[0.86, 0.044, 0.022, {fa: 1.0}], [0.80, 0.046, 0.021, {fa: 1.0}], [0.745, 0.038, 0.017, {fa: 1.0}],
			[0.715, 0.022, 0.012, {fa: 1.0}]]])
	return out


## A point of a superellipse section at angle `a` (half sizes hx, hz, exponent p).
static func _round(a: float, hx: float, hz: float, p: float) -> Vector2:
	var c := cos(a)
	var s := sin(a)
	return Vector2(signf(c) * pow(absf(c), 2.0 / p) * hx, signf(s) * pow(absf(s), 2.0 / p) * hz)


## The shared skinned mesh (built once): every tube's sections joined, domed caps, smooth
## normals (accumulated over the faces), two bones per vertex at most.
static func mesh() -> ArrayMesh:
	if _mesh != null:
		return _mesh
	var idx := {}
	for i in BONES.size():
		idx[BONES[i]] = i
	var surf := {}
	for k in [BOTTOM, TOP, SKIN, FOREARM]:
		surf[k] = {"v": PackedVector3Array(), "b": PackedInt32Array(), "w": PackedFloat32Array(), "i": PackedInt32Array()}
	for tube in _tubes():
		var d: Dictionary = surf[tube[0]]
		var x0: float = tube[1]
		var z0: float = tube[2]
		var p: float = tube[3]
		var secs: Array = tube[6]
		var base: int = d.v.size()
		var tris := PackedInt32Array()
		for sec in secs:
			var bw := _weights(sec[3], idx)
			for q in RING:
				var e := _round(TAU * float(q) / RING, float(sec[1]), float(sec[2]), p)
				d.v.append(Vector3(x0 + e.x, float(sec[0]), z0 + e.y))
				d.b.append_array(bw[0])
				d.w.append_array(bw[1])
		for r in secs.size() - 1:
			for q in RING:
				var q2 := (q + 1) % RING
				var p0: int = base + r * RING + q
				var p1: int = base + r * RING + q2
				var p2: int = base + (r + 1) * RING + q
				var p3: int = base + (r + 1) * RING + q2
				tris.append_array(PackedInt32Array([p0, p2, p1, p1, p2, p3]))
		# outward: the first face's normal away from the tube's axis (else the other winding)
		var v0: Vector3 = d.v[tris[0]]
		var nf: Vector3 = (d.v[tris[1]] - v0).cross(d.v[tris[2]] - v0)
		var outward: Vector3 = v0 - Vector3(x0, v0.y, z0)
		if nf.dot(outward) < 0.0:
			for t in range(0, tris.size(), 3):
				var tmp: int = tris[t + 1]
				tris[t + 1] = tris[t + 2]
				tris[t + 2] = tmp
		for end in [[0, bool(tube[4])], [secs.size() - 1, bool(tube[5])]]:   # domed caps
			if not end[1]:
				continue
			var r: int = end[0]
			var sec: Array = secs[r]
			var nb: Array = secs[1] if r == 0 else secs[secs.size() - 2]
			var dir := signf(float(sec[0]) - float(nb[0]))     # outward: away from the next section in
			var y := float(sec[0]) + dir * 0.5 * minf(float(sec[1]), float(sec[2]))
			var ci: int = d.v.size()
			d.v.append(Vector3(x0, y, z0))
			var bw := _weights(sec[3], idx)
			d.b.append_array(bw[0])
			d.w.append_array(bw[1])
			for q in RING:
				var e0: int = base + r * RING + q
				var e1: int = base + r * RING + (q + 1) % RING
				var a: Vector3 = d.v[ci]
				var f: Vector3 = (d.v[e0] - a).cross(d.v[e1] - a)
				if f.y * dir > 0.0:
					tris.append_array(PackedInt32Array([ci, e0, e1]))
				else:
					tris.append_array(PackedInt32Array([ci, e1, e0]))
		d.i.append_array(tris)
	_mesh = ArrayMesh.new()
	for k in [BOTTOM, TOP, SKIN, FOREARM]:
		var d: Dictionary = surf[k]
		var nrm := PackedVector3Array()
		nrm.resize(d.v.size())
		for t in range(0, d.i.size(), 3):
			var a: Vector3 = d.v[d.i[t]]
			var f: Vector3 = (d.v[d.i[t + 1]] - a).cross(d.v[d.i[t + 2]] - a)
			for k2 in 3:
				nrm[d.i[t + k2]] += f
		for n in nrm.size():
			nrm[n] = nrm[n].normalized() if nrm[n].length() > 1e-12 else Vector3.UP
		var arr := []
		arr.resize(Mesh.ARRAY_MAX)
		arr[Mesh.ARRAY_VERTEX] = d.v
		arr[Mesh.ARRAY_NORMAL] = nrm
		arr[Mesh.ARRAY_BONES] = d.b
		arr[Mesh.ARRAY_WEIGHTS] = d.w
		arr[Mesh.ARRAY_INDEX] = d.i
		_mesh.add_surface_from_arrays(Mesh.PRIMITIVE_TRIANGLES, arr)
	return _mesh


## Bone indices and weights (4 per vertex) of a section's {bone: weight}.
static func _weights(w: Dictionary, idx: Dictionary) -> Array:
	var b := PackedInt32Array([0, 0, 0, 0])
	var x := PackedFloat32Array([0.0, 0.0, 0.0, 0.0])
	var k := 0
	for name in w:
		b[k] = idx[name]
		x[k] = float(w[name])
		k += 1
	return [b, x]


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


## Standing with a phone: the right arm held forward and the forearm up in front of the chest,
## the head bent to it (after `pose`).
static func phone(sk: Skeleton3D) -> void:
	sk.set_bone_pose_rotation(11, Quaternion(Vector3.BACK, 0.3) * Quaternion(Vector3.RIGHT, 0.45))    # upper_arm_r
	sk.set_bone_pose_rotation(12, Quaternion(Vector3.BACK, 1.3))            # forearm_r
	sk.set_bone_pose_rotation(4, Quaternion(Vector3.BACK, -0.4))            # head


## Standing: the head turns slowly to look about now and then, the weight shifts from one leg to
## the other (after `pose`; `t` [s] its own clock).
static func idle(sk: Skeleton3D, t: float) -> void:
	var look := sin(t * 0.37) * 0.6 * clampf(sin(t * 0.11) * 2.0, 0.0, 1.0)   # [rad] looks about at times
	sk.set_bone_pose_rotation(4, Quaternion(Vector3.UP, look))               # head
	var sway := sin(t * 0.23) * 0.04
	sk.set_bone_pose_rotation(0, Quaternion(Vector3.RIGHT, sway))            # hips
	sk.set_bone_pose_rotation(2, Quaternion(Vector3.RIGHT, -sway * 0.7))     # chest (upright)


## Holding the hand of the one beside it (a child and a grown-up): that arm out sideways to it,
## a child's raised more (to the grown-up's hand), the elbow a little bent (after `pose`).
static func hold(sk: Skeleton3D, left: bool, child: bool) -> void:
	var out := 0.75 if child else 0.22                                     # [rad] sideways
	var bone := 9 if left else 11                                          # upper_arm_l / _r
	sk.set_bone_pose_rotation(bone, Quaternion(Vector3.RIGHT, out if left else -out)
		* Quaternion(Vector3.BACK, 0.15))
	sk.set_bone_pose_rotation(bone + 1, Quaternion(Vector3.BACK, 0.25))     # forearm


## Carrying a box in both arms: the upper arms forward, the forearms level under it (after `pose`).
static func carry(sk: Skeleton3D) -> void:
	sk.set_bone_pose_rotation(9, Quaternion(Vector3.BACK, 0.45))            # upper_arm_l
	sk.set_bone_pose_rotation(11, Quaternion(Vector3.BACK, 0.45))           # upper_arm_r
	sk.set_bone_pose_rotation(10, Quaternion(Vector3.BACK, 1.1))            # forearm_l
	sk.set_bone_pose_rotation(12, Quaternion(Vector3.BACK, 1.1))            # forearm_r


## The walk: `swing` [rad] of the hips (left forward when positive), the knees' bend of the
## swinging leg, the arms opposite, the elbows a little bent.
static func pose(sk: Skeleton3D, swing: float, knee_l: float, knee_r: float, elbow_l: float, elbow_r: float) -> void:
	# bone indices: their order in BONES (skeleton() adds them so)
	for b in [0, 2, 4]:                                                     # hips, chest, head upright
		sk.set_bone_pose_rotation(b, Quaternion.IDENTITY)                   # (the idle / phone poses turn them)
	sk.set_bone_pose_rotation(5, Quaternion(Vector3.BACK, swing))           # thigh_l
	sk.set_bone_pose_rotation(7, Quaternion(Vector3.BACK, -swing))          # thigh_r
	sk.set_bone_pose_rotation(6, Quaternion(Vector3.BACK, -knee_l))         # shin_l
	sk.set_bone_pose_rotation(8, Quaternion(Vector3.BACK, -knee_r))         # shin_r
	sk.set_bone_pose_rotation(9, Quaternion(Vector3.BACK, -swing * 0.7))    # upper_arm_l
	sk.set_bone_pose_rotation(11, Quaternion(Vector3.BACK, swing * 0.7))    # upper_arm_r
	sk.set_bone_pose_rotation(10, Quaternion(Vector3.BACK, elbow_l))        # forearm_l
	sk.set_bone_pose_rotation(12, Quaternion(Vector3.BACK, elbow_r))        # forearm_r
