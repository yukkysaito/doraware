## Static walls of a world (worlds/manifest.py `collision`): a vertical wall
## along every edge of every building footprint, in one static body with one
## concave shape (deterministic, built once per reset). Contacts with it count
## as collisions (group "world", body name "building").
extends StaticBody3D

const WALL_HEIGHT := 3.0     # [m] above the vehicle's collision box (planar dynamics)


## `polygons`: Godot-frame wall loops `[[X, Z], ...]` (outer rings and holes of the
## footprints; frame.py world_request).
func setup(polygons: Array) -> void:
	name = "building"
	collision_layer = 1
	collision_mask = 0
	add_to_group("world")
	var faces := PackedVector3Array()
	for poly in polygons:
		var n: int = poly.size()
		for i in n:
			var a: Array = poly[i]
			var b: Array = poly[(i + 1) % n]
			var a0 := Vector3(float(a[0]), 0.0, float(a[1]))
			var b0 := Vector3(float(b[0]), 0.0, float(b[1]))
			var a1 := a0 + Vector3(0.0, WALL_HEIGHT, 0.0)
			var b1 := b0 + Vector3(0.0, WALL_HEIGHT, 0.0)
			faces.append_array([a0, b0, b1, a0, b1, a1])
	if faces.is_empty():
		return
	var shape := ConcavePolygonShape3D.new()
	shape.backface_collision = true      # walls block from both sides
	shape.set_faces(faces)
	var cs := CollisionShape3D.new()
	cs.shape = shape
	add_child(cs)
