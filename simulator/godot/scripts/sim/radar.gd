## A front radar on the ego vehicle, simulated by ray casts into the physics world
## (deterministic, headless too): a fan of rays (azimuth x elevation) from the mount;
## every ray that hits something within range is a detection with its range, azimuth,
## elevation and range rate (the radial speed of the hit point relative to the sensor:
## the target's velocity, from `velocity_of`, minus the sensor's own, along the ray;
## negative = closing). The ground and the level plane are not reported (a radar sees
## little of a flat road at grazing angles), nor the ego vehicle itself. One scan is
## taken at an instant, at the end of the step that asks for it. Noise from the reset's
## seed: Gaussian on range [m], azimuth and elevation [deg] and range rate [m/s], and
## random dropout of detections.
extends RefCounted

const Lidar = preload("res://scripts/sim/lidar.gd")

var fov_azimuth := 90.0                  # [deg] total, centred ahead
var fov_elevation := 10.0                # [deg] total, centred on the horizon
var azimuth_step := 1.0                  # [deg]
var elevation_rows := 3
var max_range := 150.0                   # [m]
var range_noise := 0.0                   # [m] 1 sigma
var azimuth_noise := 0.0                 # [deg]
var elevation_noise := 0.0               # [deg]
var range_rate_noise := 0.0              # [m/s]
var dropout := 0.0
var mount := Vector3(3.6, 0.5, 0.0)      # Godot vehicle-local (x forward, y up, z right)
var _rng := RandomNumberGenerator.new()
var _dirs := PackedVector3Array()        # unit directions, Godot vehicle-local axes
var _labeler = Lidar.new()               # the same semantic labels as the LiDAR's


func setup(cfg: Dictionary, seed: int = 0) -> void:
	fov_azimuth = float(cfg.get("fov_azimuth", fov_azimuth))
	fov_elevation = float(cfg.get("fov_elevation", fov_elevation))
	azimuth_step = float(cfg.get("azimuth_step", azimuth_step))
	elevation_rows = int(cfg.get("elevation_rows", elevation_rows))
	max_range = float(cfg.get("range", max_range))
	range_noise = float(cfg.get("range_noise", 0.0))
	azimuth_noise = float(cfg.get("azimuth_noise", 0.0))
	elevation_noise = float(cfg.get("elevation_noise", 0.0))
	range_rate_noise = float(cfg.get("range_rate_noise", 0.0))
	dropout = float(cfg.get("dropout", 0.0))
	_rng.seed = hash(seed) ^ 0x7ada7
	var m: Array = cfg.get("mount", [3.6, 0.0, 0.5])            # base_link x, y, z
	mount = Vector3(float(m[0]), float(m[2]), -float(m[1]))
	_dirs.clear()
	var n_az := int(floor(fov_azimuth / azimuth_step + 1e-6)) + 1
	for r in elevation_rows:
		var e := deg_to_rad(-fov_elevation / 2.0 + fov_elevation * (float(r) / maxf(elevation_rows - 1, 1)))
		for k in n_az:
			var a := deg_to_rad(-fov_azimuth / 2.0 + k * azimuth_step)   # + left
			_dirs.append(Vector3(cos(e) * cos(a), sin(e), -cos(e) * sin(a)))


## A scan from `vehicle`; `velocity_of(collider) -> Vector3` gives a hit body's velocity
## (Godot world frame). {"n", "range", "azimuth", "elevation", "range_rate": base64 float32
## (azimuth + left, elevation + up, radians), "label": base64 uint8, "pose": [X, Y, Z, rot_y]}.
func scan(vehicle: Node3D, space: PhysicsDirectSpaceState3D, velocity_of: Callable) -> Dictionary:
	var xf := vehicle.global_transform
	var v_sensor := Vector3.ZERO
	if vehicle is CollisionObject3D:
		var rid := (vehicle as CollisionObject3D).get_rid()
		xf = PhysicsServer3D.body_get_state(rid, PhysicsServer3D.BODY_STATE_TRANSFORM)
		var st := PhysicsServer3D.body_get_direct_state(rid)
		if st != null:
			v_sensor = st.get_velocity_at_local_position(xf.basis * mount)
	var origin := xf * mount
	var basis := xf.basis
	var q := PhysicsRayQueryParameters3D.new()
	q.collision_mask = 1                                     # not the world ground (layer 4)
	q.hit_back_faces = true
	if vehicle is CollisionObject3D:
		q.exclude = [(vehicle as CollisionObject3D).get_rid()]
	var rng_out := PackedFloat32Array()
	var az_out := PackedFloat32Array()
	var el_out := PackedFloat32Array()
	var rate_out := PackedFloat32Array()
	var labels := PackedByteArray()
	var inv := basis.inverse()
	for i in _dirs.size():
		var d: Vector3 = basis * _dirs[i]
		q.from = origin
		q.to = origin + d * max_range
		var hit := space.intersect_ray(q)
		if hit.is_empty():
			continue
		var label: int = _labeler._label(hit.collider)
		if label == Lidar.GROUND:
			continue
		if dropout > 0.0 and _rng.randf() < dropout:
			continue
		var rel: Vector3 = hit.position - origin
		var r := rel.length()
		var u := rel / maxf(r, 1e-6)
		var v_target: Vector3 = velocity_of.call(hit.collider)
		var rate := (v_target - v_sensor).dot(u)
		var loc := inv * rel                                    # Godot local -> sensor (x, -z, y)
		var az := atan2(-loc.z, loc.x)
		var el := atan2(loc.y, sqrt(loc.x * loc.x + loc.z * loc.z))
		if range_noise > 0.0:
			r += _rng.randfn(0.0, range_noise)
		if azimuth_noise > 0.0:
			az += deg_to_rad(_rng.randfn(0.0, azimuth_noise))
		if elevation_noise > 0.0:
			el += deg_to_rad(_rng.randfn(0.0, elevation_noise))
		if range_rate_noise > 0.0:
			rate += _rng.randfn(0.0, range_rate_noise)
		rng_out.append(maxf(r, 0.0))
		az_out.append(az)
		el_out.append(el)
		rate_out.append(rate)
		labels.append(label)
	return {"n": labels.size(), "range": Marshalls.raw_to_base64(rng_out.to_byte_array()),
		"azimuth": Marshalls.raw_to_base64(az_out.to_byte_array()),
		"elevation": Marshalls.raw_to_base64(el_out.to_byte_array()),
		"range_rate": Marshalls.raw_to_base64(rate_out.to_byte_array()),
		"label": Marshalls.raw_to_base64(labels),
		"pose": [origin.x, origin.y, origin.z, basis.get_euler().y]}
