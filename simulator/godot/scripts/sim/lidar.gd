## A rotating LiDAR on the ego vehicle, simulated by ray casts into the physics world
## (deterministic, headless too): world walls (buildings, trunks, poles), obstacles,
## actors, traffic, the world's ground, or (a world without one) the level plane y = 0.
## One scan is taken at an instant (no motion during the sweep), at the end of the
## step that asks for it. Points in the sensor frame (x forward, y left, z up),
## with a semantic label per point (doraware.interfaces.sensing.PointLabel). Optional
## noise: Gaussian range noise (`range_noise` [m], 1 sigma) and random dropout of returns
## (`dropout`), from the reset's seed: the same seed gives the same noise.
## Weather (`weather`, simulation.environment.weather; clear and cloudy: none): in fog (visibility
## FOG_VISIBILITY) and rain the beams are attenuated both ways (Beer-Lambert, extinction from the
## visibility by Koschmieder): a return is kept with the probability that its echo, falling off
## with the square of the range too, still reaches the clear-air detection threshold (set by
## `range`), so far returns thin out; the fog or the drops also scatter some beams back near the
## sensor (false returns, label UNKNOWN); in the rain the wet road reflects grazing beams away
## (fewer ground returns at grazing incidence). Clear air draws nothing: its scans are unchanged.
extends RefCounted

const UNKNOWN := 0
const GROUND := 1
const STATIC := 2
const VEHICLE := 3
const PEDESTRIAN := 4
const OBSTACLE := 5
const GROUND_LAYER := 4                  # world_ground.gd

var channels := 16
var fov_up := 10.0                       # [deg]
var fov_down := -25.0
var azimuth_step := 0.5                  # [deg]
var max_range := 100.0                   # [m]
var range_noise := 0.0                   # [m] 1 sigma
var dropout := 0.0                       # probability a return is lost
var _rng := RandomNumberGenerator.new()
var weather := "clear"
const FOG_VISIBILITY := 100.0            # [m] the GUI's fog (world_view.gd: about 100 m)
const RAIN_EXTINCTION := 0.002           # [1/m] heavy rain (~10 mm/h; visibility about 2 km)
const FOG_BACKSCATTER := 0.03            # share of the beams a fog scatters back ...
const RAIN_BACKSCATTER := 0.004          # ... or the drops: a false return within BACKSCATTER_RANGE
const BACKSCATTER_RANGE := Vector2(1.0, 12.0)
const WET_GRAZING := 0.15                # sin of the incidence below which the wet road reflects a beam away ...
const WET_LOSS := 0.6                    # ... this share of the time
var level_ground := true                 # no world ground: rays that hit nothing meet the plane y = 0
var mount := Vector3(1.4, 1.9, 0.0)      # Godot vehicle-local (x forward, y up, z right) of the sensor
var _dirs := PackedVector3Array()        # unit directions, sensor frame in Godot axes
var _rings := PackedByteArray()


func setup(cfg: Dictionary, seed: int = 0) -> void:
	range_noise = float(cfg.get("range_noise", 0.0))
	dropout = float(cfg.get("dropout", 0.0))
	weather = str(cfg.get("weather", "clear"))
	_rng.seed = hash(seed) ^ 0x5eed1da7
	channels = int(cfg.get("channels", channels))
	fov_up = float(cfg.get("fov_up", fov_up))
	fov_down = float(cfg.get("fov_down", fov_down))
	azimuth_step = float(cfg.get("azimuth_step", azimuth_step))
	max_range = float(cfg.get("range", max_range))
	var m: Array = cfg.get("mount", [1.4, 0.0, 1.9])            # base_link x, y, z
	mount = Vector3(float(m[0]), float(m[2]), -float(m[1]))
	_dirs.clear()
	_rings.clear()
	var n_az := int(round(360.0 / azimuth_step))
	for r in channels:
		var e := deg_to_rad(fov_down + (fov_up - fov_down) * (float(r) / maxf(channels - 1, 1)))
		for k in n_az:
			var a := deg_to_rad(k * azimuth_step)
			# sensor frame (x fwd, y left, z up) -> Godot local (x, z up, -y)
			_dirs.append(Vector3(cos(e) * cos(a), sin(e), -cos(e) * sin(a)))
			_rings.append(r)


## A scan from `vehicle` (its global transform): {"n", "xyz": base64 float32 x,y,z (sensor frame,
## x fwd, y left, z up), "label": base64 uint8, "ring": base64 uint8, "pose": [X, Y, Z, rot_y]}.
func scan(vehicle: Node3D, space: PhysicsDirectSpaceState3D) -> Dictionary:
	var xf := vehicle.global_transform                         # as the state's pose: the body after the step
	if vehicle is CollisionObject3D:
		xf = PhysicsServer3D.body_get_state((vehicle as CollisionObject3D).get_rid(),
			PhysicsServer3D.BODY_STATE_TRANSFORM)
	var origin := xf * mount
	var basis := xf.basis
	var q := PhysicsRayQueryParameters3D.new()
	q.collision_mask = 1 | GROUND_LAYER
	q.hit_back_faces = true
	var xyz := PackedFloat32Array()
	var labels := PackedByteArray()
	var rings := PackedByteArray()
	var inv := basis.inverse()
	for i in _dirs.size():
		var d: Vector3 = basis * _dirs[i]
		q.from = origin
		q.to = origin + d * max_range
		var hit := space.intersect_ray(q)
		var p: Vector3
		var label := UNKNOWN
		if not hit.is_empty():
			p = hit.position
			label = _label(hit.collider)
		elif level_ground and d.y < -1e-4 and -origin.y / d.y <= max_range:   # the level ground plane
			p = origin + d * (-origin.y / d.y)
			label = GROUND
		else:
			continue
		if dropout > 0.0 and _rng.randf() < dropout:
			continue
		if weather == "fog" or weather == "rain":
			var r := (p - origin).length()
			var alpha := 3.912 / FOG_VISIBILITY if weather == "fog" else RAIN_EXTINCTION
			var echo := exp(-2.0 * alpha * r) * (max_range * max_range) / maxf(r * r, 1e-6)
			var back := FOG_BACKSCATTER if weather == "fog" else RAIN_BACKSCATTER
			if _rng.randf() < back:                                  # scattered back by the fog / a drop
				var rb := lerpf(BACKSCATTER_RANGE.x, BACKSCATTER_RANGE.y, _rng.randf())
				if rb < r:
					p = origin + d * rb
					label = UNKNOWN
					echo = 1.0
			if echo < 1.0 and _rng.randf() > echo:                   # too weak to detect: lost
				continue
			if weather == "rain" and label == GROUND and -d.y < WET_GRAZING and _rng.randf() < WET_LOSS:
				continue                                             # the wet road: reflected away
		if range_noise > 0.0:
			p = origin + (p - origin) * (1.0 + _rng.randfn(0.0, range_noise) / maxf((p - origin).length(), 1e-6))
		var loc := inv * (p - origin)                              # Godot local -> sensor (x, -z, y)
		xyz.append(loc.x)
		xyz.append(-loc.z)
		xyz.append(loc.y)
		labels.append(label)
		rings.append(_rings[i])
	return {"n": labels.size(), "xyz": Marshalls.raw_to_base64(xyz.to_byte_array()),
		"label": Marshalls.raw_to_base64(labels), "ring": Marshalls.raw_to_base64(rings),
		"pose": [origin.x, origin.y, origin.z, basis.get_euler().y]}


func _label(c: Object) -> int:
	if not (c is Node):
		return UNKNOWN
	var n := c as Node
	if n.name == "ground":
		return GROUND
	if n.is_in_group("world"):
		return STATIC
	if n.is_in_group("obstacle"):
		return OBSTACLE
	if n.is_in_group("actor"):
		var s := String(n.name)
		if s.begins_with("pedestrian_"):
			return PEDESTRIAN
		if s.begins_with("npc_"):
			return VEHICLE
		var cls := int(n.get("cls")) if n.get("cls") != null else 0
		return PEDESTRIAN if cls == 6 else (VEHICLE if cls >= 1 and cls <= 4 else OBSTACLE)
	return UNKNOWN
