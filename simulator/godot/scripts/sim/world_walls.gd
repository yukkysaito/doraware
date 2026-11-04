## Static walls of a world (worlds/manifest.py `collision`): vertical walls along
## the building footprints (from below their base to their top) and the barriers
## of bridge and elevated decks, in one static body with one concave shape
## (deterministic, built once per reset). Contacts with it count as collisions
## (group "world", body name "building").
extends StaticBody3D


## `walls`: `{"points": [[X, Z], ...], "bottom": [Y, ...], "top": [Y, ...], "closed": bool}`
## in the Godot frame (frame.py world_request).
func setup(walls: Array) -> void:
	name = "building"
	collision_layer = 1
	collision_mask = 0
	add_to_group("world")
	var faces := PackedVector3Array()
	for w in walls:
		var pts: Array = w.points
		var bottom: Array = w.bottom
		var top: Array = w.top
		var n: int = pts.size()
		var segments: int = n if bool(w.get("closed", true)) else n - 1
		for i in segments:
			var j := (i + 1) % n
			var a: Array = pts[i]
			var b: Array = pts[j]
			var a0 := Vector3(float(a[0]), float(bottom[i]), float(a[1]))
			var b0 := Vector3(float(b[0]), float(bottom[j]), float(b[1]))
			var a1 := Vector3(float(a[0]), float(top[i]), float(a[1]))
			var b1 := Vector3(float(b[0]), float(top[j]), float(b[1]))
			faces.append_array([a0, b0, b1, a0, b1, a1])
	if faces.is_empty():
		return
	var shape := ConcavePolygonShape3D.new()
	shape.backface_collision = true      # walls block from both sides
	shape.set_faces(faces)
	var cs := CollisionShape3D.new()
	cs.shape = shape
	add_child(cs)
