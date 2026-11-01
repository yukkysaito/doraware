## Cameras (GUI only): [1] top-down over the map, [2] chase / follow,
## [3] free fly (WASD + Q/E, hold right mouse button to look, wheel = speed).
## Top-down: mouse wheel zooms.
extends Node3D

enum Mode { TOP, CHASE, FREE }

var mode := Mode.CHASE
var cam := Camera3D.new()
var _target: Node3D
var _center := Vector3.ZERO
var _extent := 30.0
var _top_size := 30.0
var _yaw := 0.0
var _pitch := -0.5
var _free_speed := 8.0


func _ready() -> void:
	cam.far = 2000.0
	add_child(cam)
	cam.current = true


func set_target(target: Node3D, center: Vector3, extent: float) -> void:
	_target = target
	_center = center
	_extent = maxf(extent, 5.0)
	_top_size = _extent * 1.1


func _unhandled_input(event: InputEvent) -> void:
	if event is InputEventKey and event.pressed:
		match event.keycode:
			KEY_1: mode = Mode.TOP
			KEY_2: mode = Mode.CHASE
			KEY_3:
				mode = Mode.FREE
				_yaw = cam.global_rotation.y
				_pitch = cam.global_rotation.x
	elif event is InputEventMouseMotion and mode == Mode.FREE \
			and Input.is_mouse_button_pressed(MOUSE_BUTTON_RIGHT):
		_yaw -= event.relative.x * 0.004
		_pitch = clampf(_pitch - event.relative.y * 0.004, -1.5, 1.5)
	elif event is InputEventMouseButton and event.pressed:
		var f := 0.9 if event.button_index == MOUSE_BUTTON_WHEEL_UP else (1.1 if event.button_index == MOUSE_BUTTON_WHEEL_DOWN else 1.0)
		_top_size *= f
		_free_speed /= f


func _process(delta: float) -> void:
	match mode:
		Mode.TOP:
			cam.projection = Camera3D.PROJECTION_ORTHOGONAL
			cam.size = _top_size
			cam.global_transform = Transform3D(Basis.from_euler(Vector3(-PI / 2.0, 0, 0)),
				_center + Vector3(0, 100, 0))
		Mode.CHASE:
			cam.projection = Camera3D.PROJECTION_PERSPECTIVE
			cam.fov = 60.0
			if _target != null and is_instance_valid(_target):
				var xf := _target.global_transform
				var fwd := xf.basis.x
				var eye := xf.origin - fwd * 7.0 + Vector3(0, 4.0, 0)
				var look := xf.origin + fwd * 3.0
				cam.global_transform = Transform3D(Basis(), eye).looking_at(look, Vector3.UP)
		Mode.FREE:
			cam.projection = Camera3D.PROJECTION_PERSPECTIVE
			var basis := Basis.from_euler(Vector3(_pitch, _yaw, 0))
			var mv := Vector3.ZERO
			if Input.is_key_pressed(KEY_W): mv -= basis.z
			if Input.is_key_pressed(KEY_S): mv += basis.z
			if Input.is_key_pressed(KEY_A): mv -= basis.x
			if Input.is_key_pressed(KEY_D): mv += basis.x
			if Input.is_key_pressed(KEY_E): mv += Vector3.UP
			if Input.is_key_pressed(KEY_Q): mv -= Vector3.UP
			cam.global_transform = Transform3D(basis, cam.global_position + mv * _free_speed * delta)
