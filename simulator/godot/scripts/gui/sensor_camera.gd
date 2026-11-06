## A camera on the ego vehicle (GUI only: it needs the renderer). A step that asks for a
## frame arms it (`arm`, from the GUI's _process: after the physics step, before this
## frame is drawn, so every transform is up to date); it renders with that frame, and the
## state reply of the next physics tick reads it (`frame`). So a frame shows the scene at
## the end of the step that asked for it. It only reads the simulation.
extends SubViewport

var fov_deg := 75.0
var quality := 0.85
var mount := Vector3(1.8, 1.45, 0.0)      # Godot vehicle-local (x forward, y up, z right)
var cam := Camera3D.new()
var _pose := [0.0, 0.0, 0.0, 0.0]


func setup(cfg: Dictionary) -> void:
	size = Vector2i(int(cfg.get("width", 640)), int(cfg.get("height", 360)))
	fov_deg = float(cfg.get("fov_deg", fov_deg))
	quality = float(cfg.get("quality", quality))
	var m: Array = cfg.get("mount", [1.8, 0.0, 1.45])
	mount = Vector3(float(m[0]), float(m[2]), -float(m[1]))
	render_target_update_mode = SubViewport.UPDATE_DISABLED
	cam.keep_aspect = Camera3D.KEEP_WIDTH
	cam.fov = fov_deg
	cam.near = 0.1
	cam.far = 2000.0
	cam.current = true
	cam.cull_mask = 0xFFFFF & ~2         # not the overlays (world_view.gd OVERLAY)
	add_child(cam)


## Place the camera on the vehicle and render it with the coming frame.
func arm(vehicle: Node3D) -> void:
	var xf := _body_transform(vehicle)
	var origin := xf * mount
	cam.global_transform = Transform3D(xf.basis * Basis(Vector3.UP, -PI / 2.0), origin)
	_pose = [origin.x, origin.y, origin.z, xf.basis.get_euler().y]
	render_target_update_mode = SubViewport.UPDATE_ONCE


## The vehicle's pose in the physics server (the node's transform follows it a step later).
static func _body_transform(vehicle: Node3D) -> Transform3D:
	if vehicle is CollisionObject3D:
		return PhysicsServer3D.body_get_state((vehicle as CollisionObject3D).get_rid(),
			PhysicsServer3D.BODY_STATE_TRANSFORM)
	return vehicle.global_transform


## {"jpeg": base64, "width", "height", "fov" [rad], "pose": [X, Y, Z, rot_y]} of the armed frame.
func frame() -> Dictionary:
	var img := get_texture().get_image()
	return {"jpeg": Marshalls.raw_to_base64(img.save_jpg_to_buffer(quality)), "width": size.x, "height": size.y,
		"fov": deg_to_rad(fov_deg), "pose": _pose}
