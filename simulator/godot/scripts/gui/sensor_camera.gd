## A camera on the ego vehicle (GUI only: it needs the renderer). A step that asks for a
## frame arms it (`arm`, from the GUI's _process: after the physics step, before this
## frame is drawn, so every transform is up to date); it renders with that frame, and the
## state reply of the next physics tick reads it (`frame`). So a frame shows the scene at
## the end of the step that asked for it. It only reads the simulation.
## With `depth`, a second view from the same pose renders the distance along the optical
## axis of every pixel (a full-screen quad reads the depth buffer, DEPTH_SHADER) into its red
## and green channels as centimetres (high, low byte; 0: nothing within DEPTH_MAX), in a
## plain environment (no tone mapping, glow or fog to change the code).
## With `segmentation`, a third view (seg_view.gd, its own world of class-coloured twins)
## renders each pixel's semantic class from the same pose.
extends SubViewport

const SegView = preload("res://scripts/gui/seg_view.gd")

const DEPTH_LAYER := 1 << 19             # visual layer of the depth view's screen quad (no other camera sees it)
const DEPTH_MAX := 655.35                # [m] the largest depth a 16-bit centimetre code holds
const DEPTH_SHADER := """
shader_type spatial;
render_mode unshaded, depth_draw_never, depth_test_disabled, cull_disabled, fog_disabled, shadows_disabled;
uniform sampler2D depth_tex : hint_depth_texture, filter_nearest;
uniform float max_depth = 655.35;

vec3 to_linear(vec3 c) {   // the inverse of the output's sRGB encoding: the stored bytes are the code
	return mix(c / 12.92, pow((c + 0.055) / 1.055, vec3(2.4)), step(vec3(0.04045), c));
}

void vertex() {
	POSITION = vec4(VERTEX.xy, 1.0, 1.0);    // the quad covers the screen
}

void fragment() {
	float d = texture(depth_tex, SCREEN_UV).r;
	vec4 v = INV_PROJECTION_MATRIX * vec4(SCREEN_UV * 2.0 - 1.0, d, 1.0);
	float z = -v.z / v.w;
	float cm = (d <= 0.0 || z > max_depth) ? 0.0 : clamp(round(z * 100.0), 1.0, 65535.0);
	float hi = floor(cm / 256.0);
	ALBEDO = to_linear(vec3(hi, cm - hi * 256.0, 0.0) / 255.0);
}
"""

var fov_deg := 75.0
var quality := 0.85
var mount := Vector3(1.8, 1.45, 0.0)      # Godot vehicle-local (x forward, y up, z right)
var cam := Camera3D.new()
var depth_view: SubViewport = null
var depth_cam: Camera3D = null
var seg: SubViewport = null
var _pose := [0.0, 0.0, 0.0, 0.0]


func setup(cfg: Dictionary) -> void:
	size = Vector2i(int(cfg.get("width", 640)), int(cfg.get("height", 360)))
	fov_deg = float(cfg.get("fov_deg", fov_deg))
	quality = float(cfg.get("quality", quality))
	var m: Array = cfg.get("mount", [1.8, 0.0, 1.45])
	mount = Vector3(float(m[0]), float(m[2]), -float(m[1]))
	render_target_update_mode = SubViewport.UPDATE_DISABLED
	_lens(cam)
	cam.cull_mask = 0xFFFFF & ~2 & ~DEPTH_LAYER   # not the overlays (world_view.gd OVERLAY), not the depth quad
	if bool(cfg.get("auto_exposure", false)):    # like a real camera: brighter in the dark, darker in glare
		var att := CameraAttributesPractical.new()
		att.auto_exposure_enabled = true
		att.auto_exposure_speed = float(cfg.get("exposure_speed", 2.0))
		att.auto_exposure_scale = 0.4
		att.auto_exposure_min_sensitivity = 50.0
		att.auto_exposure_max_sensitivity = 1600.0
		cam.attributes = att
	add_child(cam)
	if bool(cfg.get("depth", false)):
		_setup_depth()
	if bool(cfg.get("segmentation", false)):
		seg = SegView.new()
		add_child(seg)
		seg.setup(size, _lens)


func _lens(c: Camera3D) -> void:
	c.keep_aspect = Camera3D.KEEP_WIDTH
	c.fov = fov_deg
	c.near = 0.1
	c.far = 2000.0
	c.current = true


## The depth view: the same size and lens, a plain environment, the screen quad.
func _setup_depth() -> void:
	depth_view = SubViewport.new()
	depth_view.size = size
	depth_view.render_target_update_mode = SubViewport.UPDATE_DISABLED
	depth_view.msaa_3d = Viewport.MSAA_DISABLED
	depth_view.screen_space_aa = Viewport.SCREEN_SPACE_AA_DISABLED
	depth_view.use_taa = false
	depth_view.use_debanding = false
	add_child(depth_view)
	depth_cam = Camera3D.new()
	_lens(depth_cam)
	depth_cam.cull_mask = 0xFFFFF & ~2       # the world and the quad
	var env := Environment.new()
	env.background_mode = Environment.BG_COLOR
	env.background_color = Color(0, 0, 0)
	env.tonemap_mode = Environment.TONE_MAPPER_LINEAR
	depth_cam.environment = env
	depth_view.add_child(depth_cam)
	var quad := MeshInstance3D.new()
	var mesh := QuadMesh.new()
	mesh.size = Vector2(2, 2)
	var mat := ShaderMaterial.new()
	var sh := Shader.new()
	sh.code = DEPTH_SHADER
	mat.shader = sh
	mat.set_shader_parameter("max_depth", DEPTH_MAX)
	mesh.material = mat
	quad.mesh = mesh
	quad.layers = DEPTH_LAYER
	quad.extra_cull_margin = 16384.0          # never culled: it is placed on the screen by its shader
	quad.cast_shadow = GeometryInstance3D.SHADOW_CASTING_SETTING_OFF
	depth_cam.add_child(quad)


## Place the camera on the vehicle and render it with the coming frame.
func arm(vehicle: Node3D) -> void:
	var xf := _body_transform(vehicle)
	var origin := xf * mount
	cam.global_transform = Transform3D(xf.basis * Basis(Vector3.UP, -PI / 2.0), origin)
	_pose = [origin.x, origin.y, origin.z, xf.basis.get_euler().y]
	render_target_update_mode = SubViewport.UPDATE_ONCE
	if depth_view != null:
		depth_cam.global_transform = cam.global_transform
		depth_view.render_target_update_mode = SubViewport.UPDATE_ONCE
	if seg != null:
		if not seg.built:
			seg.build(get_parent(), vehicle)
		seg.arm(cam.global_transform)


## The vehicle's pose in the physics server (the node's transform follows it a step later).
static func _body_transform(vehicle: Node3D) -> Transform3D:
	if vehicle is CollisionObject3D:
		return PhysicsServer3D.body_get_state((vehicle as CollisionObject3D).get_rid(),
			PhysicsServer3D.BODY_STATE_TRANSFORM)
	return vehicle.global_transform


## {"jpeg": base64, "width", "height", "fov" [rad], "pose": [X, Y, Z, rot_y]} of the armed frame;
## with the depth view also "depth": base64 of the gzipped big-endian 16-bit centimetre codes
## (row-major, the image's top row first); with segmentation "segmentation": the gzipped
## RGB bytes (red: the class, seg_view.gd CLASSES; green and blue: the instance), likewise.
func frame() -> Dictionary:
	var img := get_texture().get_image()
	var out := {"jpeg": Marshalls.raw_to_base64(img.save_jpg_to_buffer(quality)), "width": size.x,
		"height": size.y, "fov": deg_to_rad(fov_deg), "pose": _pose}
	if depth_view != null:
		var d := depth_view.get_texture().get_image()
		d.convert(Image.FORMAT_RG8)
		out["depth"] = Marshalls.raw_to_base64(d.get_data().compress(FileAccess.COMPRESSION_GZIP))
	if seg != null:
		var s := seg.get_texture().get_image()
		s.convert(Image.FORMAT_RGB8)
		out["segmentation"] = Marshalls.raw_to_base64(s.get_data().compress(FileAccess.COMPRESSION_GZIP))
	return out
