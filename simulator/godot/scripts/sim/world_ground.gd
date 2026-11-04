## Drivable ground of a world (worlds/manifest.py `ground`): the terrain and the
## tops of bridge and elevated decks as one static concave shape on its own
## collision layer. Nothing collides with it; the vehicle only casts rays at it
## to follow its height (vehicle.gd). Built once per reset (deterministic).
extends StaticBody3D

const LAYER := 4          # collision layer of the ground (walls and bodies use 1 and 2)


## `path`: little-endian float32 triangles (n, 3 vertices, 3) in the Godot frame.
## Returns the number of triangles (0 = could not be read, reported).
func setup(path: String) -> int:
	name = "ground"
	collision_layer = LAYER
	collision_mask = 0
	var f := FileAccess.open(path, FileAccess.READ)
	if f == null:
		push_error("world ground: cannot read %s (%d)" % [path, FileAccess.get_open_error()])
		return 0
	var floats := f.get_buffer(f.get_length()).to_float32_array()
	f.close()
	if floats.size() == 0 or floats.size() % 9 != 0:
		push_error("world ground: %s is not a list of float32 triangles" % path)
		return 0
	var faces := PackedVector3Array()
	faces.resize(floats.size() / 3)
	for i in faces.size():
		faces[i] = Vector3(floats[3 * i], floats[3 * i + 1], floats[3 * i + 2])
	var shape := ConcavePolygonShape3D.new()
	shape.backface_collision = true      # rays hit it from above and below
	shape.set_faces(faces)
	var cs := CollisionShape3D.new()
	cs.shape = shape
	add_child(cs)
	return faces.size() / 3
