## Cameras (GUI only). The mouse works in every view: drag with the left or right
## button to rotate, with the middle button (or Shift + left) to pan, and turn the
## wheel to zoom. Pressing the key of the current camera again resets its view.
##   [1] top: orthographic, over the map (drag pans, the wheel zooms at the cursor)
##   [2] chase: behind the vehicle, smoothed (drag orbits around it, wheel = distance;
##       moved in front of a building, the ground or a bus / truck that would hide the vehicle)
##   [3] free fly: WASD + Q/E (Shift: faster), drag to look, middle drag pans,
##       the wheel moves forward / back
##   [4] overview: perspective view of the whole map, following the vehicle
##       (drag orbits, middle drag pans, wheel = distance)
## Without mouse input every view is the default one (screenshots).
extends Node3D

const SensorCamera = preload("res://scripts/gui/sensor_camera.gd")

enum Mode { TOP, CHASE, FREE, OVERVIEW }

const FREE_SPEED := 8.0           # [m/s], x4 with Shift
const ROTATE_RATE := 0.005        # [rad/px]
const LOOK_RATE := 0.004          # [rad/px], free fly
const WHEEL_STEP := 0.9           # zoom factor per wheel notch
const MIN_ELEVATION := 0.03       # orbit limits above the horizontal [rad]
const MAX_ELEVATION := 1.5
const OCCLUDERS := 1 | 4          # collision layers of the world walls (and actors, skipped) and the ground
const WALL_GAP := 0.3             # [m] the chase camera keeps in front of an occluder
const TALL_ACTOR := 2.2           # [m] actors at least this tall (buses, trucks) block the chase camera too;
                                  # lower ones (cars, people) pass between without making it jump

var mode := Mode.CHASE
var cam := Camera3D.new()
var _target: Node3D
var _center := Vector3.ZERO
var _extent := 30.0
var _map_size := Vector2(30.0, 30.0)   # map extent along X and Z
var _snap := true          # jump to the next pose instead of easing (mode change, screenshots)
var _drag := -1            # mouse button held for a drag, -1: none
var input_enabled := true  # false while the app's menu is open (gui.gd): keys and mouse are the menu's
# User view of each camera (reset_view() restores the defaults).
var _top_zoom := 1.0
var _top_pan := Vector3.ZERO
var _chase_dist := 8.0
var _chase_orbit := Vector2.ZERO       # (azimuth, elevation) added to the default [rad]
var _over_zoom := 1.0
var _over_pan := Vector3.ZERO
var _over_orbit := Vector2.ZERO
var _yaw := 0.0
var _pitch := -0.5


func _ready() -> void:
	cam.far = 2000.0
	cam.near = 0.05
	cam.cull_mask &= ~SensorCamera.DEPTH_LAYER      # not the depth camera's screen quad
	add_child(cam)
	cam.current = true


func set_target(target: Node3D, center: Vector3, map_size: Vector2) -> void:
	_target = target
	_center = center
	_map_size = Vector2(maxf(map_size.x, 5.0), maxf(map_size.y, 5.0))
	_extent = maxf(_map_size.x, _map_size.y)
	for m in [Mode.TOP, Mode.CHASE, Mode.OVERVIEW]:
		_reset(m)
	_snap = true


## Screen band left free by the HUD in the top view (fractions of the height).
const TOP_BAND := Vector2(0.20, 0.82)


func _viewport_size() -> Vector2:
	var vp := get_viewport().get_visible_rect().size
	return Vector2(maxf(vp.x, 1.0), maxf(vp.y, 1.0))


## Orthographic size (vertical world extent of the screen) that fits the map
## into the band between the HUD panels, with a margin.
func _top_fit() -> float:
	var vp := _viewport_size()
	var aspect := vp.x / vp.y
	var band := TOP_BAND.y - TOP_BAND.x
	return maxf(_map_size.y * 1.06 / band, _map_size.x * 1.04 / aspect)


## Camera position that puts the map centre in the middle of the band
## (screen down = world +Z in the top view).
func _top_center(size: float) -> Vector3:
	var offset := ((TOP_BAND.x + TOP_BAND.y) / 2.0 - 0.5) * size
	return _center - Vector3(0, 0, offset)


## Point of the ground plane at the middle of the screen in the top view.
func _top_view_center(zoom: float) -> Vector3:
	return _top_center(_top_fit() * zoom) + _top_pan


func set_mode(m: int) -> void:
	if m == Mode.FREE:
		_yaw = cam.global_rotation.y
		_pitch = cam.global_rotation.x
	mode = m
	_snap = true


## Put the free camera at `pos` looking along (rot_y, rot_x) (screenshots from a given pose).
func set_free_pose(pos: Vector3, rot_y: float, rot_x: float) -> void:
	cam.global_position = pos
	_yaw = rot_y
	_pitch = rot_x
	if mode == Mode.FREE:
		cam.global_rotation = Vector3(_pitch, _yaw, 0.0)


## Restore the default view of the current camera (free fly: keep the pose).
func reset_view() -> void:
	_reset(mode)
	_snap = true


func _reset(m: int) -> void:
	match m:
		Mode.TOP:
			_top_zoom = 1.0
			_top_pan = Vector3.ZERO
		Mode.CHASE:
			_chase_dist = 8.0
			_chase_orbit = Vector2.ZERO
		Mode.OVERVIEW:
			_over_zoom = 1.0
			_over_pan = Vector3.ZERO
			_over_orbit = Vector2.ZERO


func _unhandled_input(event: InputEvent) -> void:
	if not input_enabled:
		_drag = -1
		return
	if event is InputEventKey and event.pressed and not event.echo:
		var m: int = {KEY_1: Mode.TOP, KEY_2: Mode.CHASE, KEY_3: Mode.FREE, KEY_4: Mode.OVERVIEW}.get(event.keycode, -1)
		if m == mode:
			reset_view()
		elif m >= 0:
			set_mode(m)
	elif event is InputEventMouseButton:
		var b: int = event.button_index
		if b == MOUSE_BUTTON_WHEEL_UP or b == MOUSE_BUTTON_WHEEL_DOWN:
			if event.pressed:
				var notches: float = event.factor if event.factor > 0.0 else 1.0
				zoom(pow(WHEEL_STEP, notches if b == MOUSE_BUTTON_WHEEL_UP else -notches), event.position)
		elif b == MOUSE_BUTTON_LEFT or b == MOUSE_BUTTON_RIGHT or b == MOUSE_BUTTON_MIDDLE:
			if event.pressed and _drag < 0:
				_drag = b
			elif not event.pressed and b == _drag:
				_drag = -1
	elif event is InputEventMouseMotion and _drag >= 0:
		if not (event.button_mask & (1 << (_drag - 1))):   # released outside the window
			_drag = -1
			return
		drag(event.relative, _drag == MOUSE_BUTTON_MIDDLE
				or (_drag == MOUSE_BUTTON_LEFT and event.shift_pressed))
	elif event is InputEventMagnifyGesture:
		zoom(1.0 / maxf(event.factor, 0.01), event.position)


## Mouse drag by `rel` pixels: rotate, or pan when `pan`.
func drag(rel: Vector2, pan: bool) -> void:
	var vp := _viewport_size()
	match mode:
		Mode.TOP:   # the map follows the mouse (screen right = +X, down = +Z)
			_top_pan -= Vector3(rel.x, 0, rel.y) * (_top_fit() * _top_zoom / vp.y)
		Mode.CHASE:
			_chase_orbit += Vector2(-rel.x, rel.y) * ROTATE_RATE
		Mode.OVERVIEW:
			if pan:
				var right := Vector3(cam.global_basis.x.x, 0, cam.global_basis.x.z).normalized()
				var ahead := Vector3(-cam.global_basis.z.x, 0, -cam.global_basis.z.z).normalized()
				var dist := _overview_offset().length()
				var k := 2.0 * dist * tan(deg_to_rad(cam.fov) / 2.0) / vp.y
				_over_pan += (-right * rel.x + ahead * rel.y) * k
			else:
				_over_orbit += Vector2(-rel.x, rel.y) * ROTATE_RATE
		Mode.FREE:
			var basis := Basis.from_euler(Vector3(_pitch, _yaw, 0))
			if pan:
				cam.global_position += (-basis.x * rel.x + basis.y * rel.y) * FREE_SPEED * 0.004
			else:
				_yaw -= rel.x * LOOK_RATE
				_pitch = clampf(_pitch - rel.y * LOOK_RATE, -1.5, 1.5)


## Zoom by `f` (< 1: in), in the top view about the screen point `at`.
func zoom(f: float, at: Vector2) -> void:
	match mode:
		Mode.TOP:   # keep the ground point under the cursor where it is
			var vp := _viewport_size()
			var u := (at - vp / 2.0) / vp.y
			var z1 := clampf(_top_zoom * f, 0.01, 5.0)
			var s0 := _top_fit() * _top_zoom
			var s1 := _top_fit() * z1
			var before := _top_view_center(_top_zoom) + Vector3(u.x, 0, u.y) * s0
			var after := _top_view_center(z1) + Vector3(u.x, 0, u.y) * s1
			_top_pan += before - after
			_top_zoom = z1
		Mode.CHASE:
			_chase_dist = clampf(_chase_dist * f, 3.0, 120.0)
		Mode.OVERVIEW:
			_over_zoom = clampf(_over_zoom * f, 0.02, 5.0)
		Mode.FREE:
			var basis := Basis.from_euler(Vector3(_pitch, _yaw, 0))
			cam.global_position -= basis.z * (1.0 - f) * 5.0 * FREE_SPEED


## `off` turned by `orbit` (azimuth about the vertical, elevation added) with the
## elevation kept in [MIN_ELEVATION, MAX_ELEVATION]; returns [offset, clamped orbit].
static func _orbit_offset(off: Vector3, orbit: Vector2) -> Array:
	if orbit == Vector2.ZERO:
		return [off, orbit]
	var h := Vector2(off.x, off.z)
	var base := atan2(off.y, h.length())
	orbit.y = clampf(orbit.y, MIN_ELEVATION - base, MAX_ELEVATION - base)
	var el := base + orbit.y
	var d := h.normalized().rotated(orbit.x)
	var r := off.length()
	return [Vector3(d.x, 0, d.y) * r * cos(el) + Vector3.UP * r * sin(el), orbit]


## `off` shortened so that the camera at `from + off` stays in front of the first
## world wall or ground between it and `from` (scripted actors do not count).
## A read-only ray query of the physics space; nothing is written to it.
func _unblocked(from: Vector3, off: Vector3) -> Vector3:
	var space := get_world_3d().direct_space_state
	if space == null:
		return off
	var q := PhysicsRayQueryParameters3D.create(from, from + off, OCCLUDERS)
	q.hit_back_faces = true
	for i in 8:
		var hit := space.intersect_ray(q)
		if hit.is_empty():
			return off
		var body: Object = hit.collider
		if body is Node and (body as Node).is_in_group("actor") and _height(body as Node) < TALL_ACTOR:
			q.exclude = q.exclude + [hit.rid]
			continue
		var d := maxf(from.distance_to(hit.position) - WALL_GAP, 0.5)
		return off.normalized() * minf(d, off.length())
	return off


## An actor body's box height (traffic.gd: one box shape); 0 if unknown.
static func _height(body: Node) -> float:
	for c in body.get_children():
		if c is CollisionShape3D and (c as CollisionShape3D).shape is BoxShape3D:
			return ((c as CollisionShape3D).shape as BoxShape3D).size.y
	return 0.0


func _overview_offset() -> Vector3:
	var o: Array = _orbit_offset(Vector3(-_extent * 0.08, _extent * 0.55, _extent * 0.62) * _over_zoom, _over_orbit)
	return o[0]


func _process(delta: float) -> void:
	var goal := cam.global_transform
	var has_target := _target != null and is_instance_valid(_target)
	match mode:
		Mode.TOP:
			cam.projection = Camera3D.PROJECTION_ORTHOGONAL
			cam.size = _top_fit() * _top_zoom
			goal = Transform3D(Basis.from_euler(Vector3(-PI / 2.0, 0, 0)), _top_view_center(_top_zoom) + Vector3(0, 120, 0))
		Mode.CHASE:
			cam.projection = Camera3D.PROJECTION_PERSPECTIVE
			cam.fov = 55.0
			if has_target:
				var xf := _target.global_transform
				var fwd := xf.basis.x
				var look := xf.origin + fwd * 2.5 + Vector3(0, 0.5, 0)
				var eye := xf.origin - fwd * _chase_dist + Vector3(0, _chase_dist * 0.55, 0)
				var o: Array = _orbit_offset(eye - look, _chase_orbit)
				_chase_orbit = o[1]
				goal = Transform3D(Basis(), look + _unblocked(look, o[0])).looking_at(look, Vector3.UP)
		Mode.OVERVIEW:
			cam.projection = Camera3D.PROJECTION_PERSPECTIVE
			cam.fov = 45.0
			var focus := (_center.lerp(_target.global_position, 0.35) if has_target else _center) + _over_pan
			var o: Array = _orbit_offset(Vector3(-_extent * 0.08, _extent * 0.55, _extent * 0.62) * _over_zoom, _over_orbit)
			_over_orbit = o[1]
			goal = Transform3D(Basis(), focus + o[0]).looking_at(focus, Vector3.UP)
		Mode.FREE:
			cam.projection = Camera3D.PROJECTION_PERSPECTIVE
			cam.fov = 60.0
			var basis := Basis.from_euler(Vector3(_pitch, _yaw, 0))
			var mv := Vector3.ZERO
			if Input.is_key_pressed(KEY_W): mv -= basis.z
			if Input.is_key_pressed(KEY_S): mv += basis.z
			if Input.is_key_pressed(KEY_A): mv -= basis.x
			if Input.is_key_pressed(KEY_D): mv += basis.x
			if Input.is_key_pressed(KEY_E): mv += Vector3.UP
			if Input.is_key_pressed(KEY_Q): mv -= Vector3.UP
			if not input_enabled:
				mv = Vector3.ZERO
			var speed := FREE_SPEED * (4.0 if Input.is_key_pressed(KEY_SHIFT) else 1.0)
			goal = Transform3D(basis, cam.global_position + mv * speed * delta)
			_snap = true
	if _snap:
		cam.global_transform = goal
		_snap = false
	else:
		var k := 1.0 - exp(-delta * 6.0)
		cam.global_transform = cam.global_transform.interpolate_with(goal, k)
