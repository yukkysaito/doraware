## The world's traffic (NPC vehicles and pedestrians, src/doraware/simulation/traffic):
## kinematic boxes the sim bridge moves. Each `step` request carries their poses at
## the end of its physics steps; every step moves them linearly towards those poses
## (like the actors, before Jolt integrates the step), so a state at time T shows the
## traffic at T. Contacts with the ego vehicle count as collisions (group "actor").
## Rows (Godot frame): vehicles [X, Z, rot_y, speed, lights, Y], pedestrians [X, Z, rot_y, speed, Y, activity]
## (Y: the road under a vehicle (a city model's lane graph), the ground under a pedestrian, e.g. a
## raised sidewalk; below HIDDEN_BELOW: aboard a bus,
## the body out of the way under the ground; activity: for the GUI, 1 a look at the phone, 2 talking,
## 3 carrying a parcel).
extends Node3D

var vehicles: Array[AnimatableBody3D] = []
var pedestrians: Array[AnimatableBody3D] = []
var vehicle_specs: Array = []
var pedestrian_specs: Array = []
var vehicle_rows: Array = []        # the latest rows (the GUI reads speeds and lights)
var pedestrian_rows: Array = []
var signals: Dictionary = {}        # group -> [vehicle state, pedestrian state]
var _from: Array[Vector3] = []      # (x, z, rot_y) per body at the start of the chunk
var _to: Array[Vector3] = []
var _y: PackedFloat64Array = []     # height of each body's ground (pedestrians on sidewalks)
var _n := 1
var _k := 0
const HIDDEN_BELOW := -10.0     # [m] a pedestrian row's Y below this: aboard a bus (simulation/traffic HIDDEN_Z)
var step_dt := 0.01                 # [s] the physics step (main.gd sets it): velocities of the chunk


func setup(spec: Dictionary) -> void:
	vehicle_specs = spec.get("vehicles", [])
	pedestrian_specs = spec.get("pedestrians", [])
	for v in vehicle_specs:
		vehicles.append(_body("npc_%s_%d" % [str(v.get("kind", "car")), int(v.id)],
			Vector3(float(v.length), float(v.height), float(v.width))))
	for p in pedestrian_specs:
		var size := Vector3(1.8, float(p.height) + 0.15, 0.6) if bool(p.get("bike", false)) \
			else Vector3(0.5, float(p.height), 0.5)            # a cyclist's box (model.py BIKE_SIZE)
		pedestrians.append(_body("pedestrian_%d" % int(p.id), size))
	set_target(spec, 1)
	for i in _to.size():
		_from[i] = _to[i]
	_k = 0
	_n = 1
	advance()
	for b in vehicles + pedestrians:   # into the world at their first pose: no spurious contact at the origin
		add_child(b)


func _body(body_name: String, size: Vector3) -> AnimatableBody3D:
	var b := AnimatableBody3D.new()
	b.name = body_name
	b.sync_to_physics = false
	b.collision_layer = 1
	b.collision_mask = 0
	var shape := CollisionShape3D.new()
	var box := BoxShape3D.new()
	box.size = size
	shape.shape = box
	shape.position = Vector3(0.0, size.y / 2.0, 0.0)
	b.add_child(shape)
	b.add_to_group("actor")
	return b


## Poses at the end of the next `n` physics steps (`msg`: the rows; `signals` if they changed).
func set_target(msg: Dictionary, n: int) -> void:
	vehicle_rows = msg.get("v", vehicle_rows)
	pedestrian_rows = msg.get("p", pedestrian_rows)
	if msg.has("signals"):
		signals = msg["signals"]
	var count := vehicles.size() + pedestrians.size()
	if _to.size() != count:
		_to.resize(count)
		_from.resize(count)
	for i in count:
		_from[i] = _pose_of(i)
	_y.resize(count)
	for i in mini(vehicle_rows.size(), vehicles.size()):
		var r: Array = vehicle_rows[i]
		_to[i] = Vector3(float(r[0]), float(r[1]), float(r[2]))
		_y[i] = float(r[5]) if r.size() > 5 else 0.0     # the road's height (a city model's lane graph)
	for j in mini(pedestrian_rows.size(), pedestrians.size()):
		var r: Array = pedestrian_rows[j]
		var i := vehicles.size() + j
		var y := float(r[4]) if r.size() > 4 else 0.0
		_to[i] = Vector3(float(r[0]), float(r[1]), float(r[2]))
		if (y < HIDDEN_BELOW) != (_y[i] < HIDDEN_BELOW):
			_from[i] = _to[i]               # boarding or leaving a bus: there at once, no sweep across
		_y[i] = y
	_n = maxi(n, 1)
	_k = 0


## The velocity (Godot world frame) of one of the bodies during the current chunk: it
## moves linearly from its pose at the chunk's start to its target; zero for others.
func velocity_of(body: Object) -> Vector3:
	var i := vehicles.find(body)
	if i < 0:
		i = pedestrians.find(body)
		if i < 0:
			return Vector3.ZERO
		i += vehicles.size()
	if i >= _to.size():
		return Vector3.ZERO
	var span := float(_n) * step_dt
	return Vector3(_to[i].x - _from[i].x, 0.0, _to[i].y - _from[i].y) / span


func _pose_of(i: int) -> Vector3:
	var b: AnimatableBody3D = vehicles[i] if i < vehicles.size() else pedestrians[i - vehicles.size()]
	return Vector3(b.position.x, b.position.z, b.rotation.y)


## One physics step of the chunk: every body to its interpolated pose.
func advance() -> void:
	_k = mini(_k + 1, _n)
	var f := float(_k) / float(_n)
	for i in _to.size():
		var a := _from[i]
		var b := _to[i]
		var rot := a.z + wrapf(b.z - a.z, -PI, PI) * f
		var body: AnimatableBody3D = vehicles[i] if i < vehicles.size() else pedestrians[i - vehicles.size()]
		body.transform = Transform3D(Basis(Vector3.UP, rot), Vector3(lerpf(a.x, b.x, f), _y[i], lerpf(a.y, b.y, f)))
