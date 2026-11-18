## GUI root (created only when not headless). Composes the static world, the
## car model, the overlays (planned path, trajectory window, controller
## prediction, driven path), the cameras and the HUD. It only reads the
## simulation: nothing here changes physics, so GUI and headless runs are
## bit-identical.
extends Node

const D = preload("res://scripts/gui/draw3d.gd")
const WorldView = preload("res://scripts/gui/world_view.gd")
const VehicleView = preload("res://scripts/gui/vehicle_view.gd")
const CameraRig = preload("res://scripts/gui/camera_rig.gd")
const Hud = preload("res://scripts/gui/hud.gd")
const Operator = preload("res://scripts/gui/operator.gd")
const Menu = preload("res://scripts/gui/menu.gd")
const StreetView = preload("res://scripts/gui/street_view.gd")
const TrafficView = preload("res://scripts/gui/traffic_view.gd")
const SensorCamera = preload("res://scripts/gui/sensor_camera.gd")

signal quit_requested         # a choice in the menu (Esc) ends the run: close the window normally

const PATH_FWD := Color(0.35, 0.65, 1.0, 0.85)
const PATH_REV := Color(1.0, 0.62, 0.22, 0.85)
const TRAJ := Color(0.25, 0.92, 1.0, 0.75)
const PRED := Color(1.0, 0.35, 0.85, 0.95)
const TRAIL := Color(1.0, 0.85, 0.35, 0.65)
const GEAR_REVERSE := 2
## Perceived object colours by ObjectClass (interfaces/perception.py)
const CLASS_COLORS := [Color(0.80, 0.80, 0.80), Color(0.30, 0.75, 1.0), Color(0.35, 0.55, 1.0),
	Color(0.55, 0.45, 1.0), Color(1.0, 0.55, 0.85), Color(0.35, 1.0, 0.75), Color(1.0, 0.85, 0.25),
	Color(0.85, 0.65, 0.40), Color(1.0, 0.45, 0.35)]
const CLASS_NAMES := ["unknown", "car", "truck", "bus", "motorcycle", "bicycle", "pedestrian", "animal",
	"static"]

var world := WorldView.new()
var street := StreetView.new()      # street furniture and signal lamps of a world
var traffic_view := TrafficView.new()   # models of the world's traffic
var car: Node3D = null      # car model, rebuilt under each new physics body
var rig := CameraRig.new()
var hud := Hud.new()
var operator := Operator.new()   # keyboard driving (enabled by the reset request)
var info: Dictionary = {}

var _path_mesh := ArrayMesh.new()
var _traj_mesh := ArrayMesh.new()
var _pred_mesh := ArrayMesh.new()
var _trail_mesh := ArrayMesh.new()
var _objects_mesh := ArrayMesh.new()
var _lanes_mesh := ArrayMesh.new()
var _lanes_mi: MeshInstance3D = null   # the lane map overlay (off over a world: it paints its own roads)
var _object_labels := Node3D.new()
var _points_mesh := ArrayMesh.new()       # the last LiDAR scan (sim/lidar.gd), [L] toggles it
var _points_mi := MeshInstance3D.new()
var _radar_mesh := ArrayMesh.new()        # the last radar scan (sim/radar.gd), [V] toggles it
var _radar_mi := MeshInstance3D.new()
const POINT_COLORS := [Color(0.8, 0.8, 0.8), Color(0.35, 0.4, 0.45), Color(0.3, 0.85, 1.0), Color(1.0, 0.75, 0.2),
	Color(1.0, 0.3, 0.5), Color(0.7, 0.5, 1.0)]
var _trail: Array[Vector3] = []           # world points of the rear axle
var _overlay_mat := D.vertex_color_mat()
var _shots: Array = []        # pending screenshots: [path, camera]
const SHOT_SETTLE_POSED := 45 # frames before a shot from a camera put somewhere else (SDFGI is black there at first)
var _shot_frames := 0
var _shot_restore := -1
var _shot_hud := true          # the HUD's visibility before a shot without it
var _menu_files := []         # [catalog, choice] when the app gave the run a menu (Esc)
var _menu: CanvasLayer = null


func _ready() -> void:
	add_child(world)
	world.add_child(street)
	add_child(traffic_view)
	world.add_child(_object_labels)
	for m in [_lanes_mesh, _path_mesh, _trail_mesh, _traj_mesh, _pred_mesh, _objects_mesh]:
		var mi := MeshInstance3D.new()
		mi.mesh = m
		mi.cast_shadow = GeometryInstance3D.SHADOW_CASTING_SETTING_OFF
		mi.layers = WorldView.OVERLAY
		world.add_child(mi)
		if m == _lanes_mesh:
			_lanes_mi = mi
	_points_mi.layers = WorldView.OVERLAY
	_points_mi.mesh = _points_mesh
	_points_mi.cast_shadow = GeometryInstance3D.SHADOW_CASTING_SETTING_OFF
	var pm := StandardMaterial3D.new()
	pm.shading_mode = BaseMaterial3D.SHADING_MODE_UNSHADED
	pm.vertex_color_use_as_albedo = true
	pm.use_point_size = true
	pm.point_size = 2.5
	_points_mi.material_override = pm
	world.add_child(_points_mi)
	_radar_mi.layers = WorldView.OVERLAY
	_radar_mi.mesh = _radar_mesh
	_radar_mi.cast_shadow = GeometryInstance3D.SHADOW_CASTING_SETTING_OFF
	var rm := pm.duplicate() as StandardMaterial3D
	rm.point_size = 9.0
	rm.no_depth_test = true            # detections behind a car's surface still show
	_radar_mi.material_override = rm
	world.add_child(_radar_mi)
	add_child(rig)
	add_child(hud)
	add_child(operator)


## The app's menu behind Esc (main.gd, `--menu`): pick another world or scenario.
func set_menu(catalog: String, choice: String) -> void:
	_menu_files = [catalog, choice]


## Closing the window with the app's menu set: tell the app to end (not to show the menu).
func _notification(what: int) -> void:
	if what == NOTIFICATION_WM_CLOSE_REQUEST and not _menu_files.is_empty():
		Menu.write_choice(_menu_files[1], {"action": "quit"})


func toggle_menu() -> void:
	if _menu != null:
		_menu.queue_free()
		_menu = null
		operator.set_paused(false)
		rig.input_enabled = true
		return
	if _menu_files.is_empty():
		return
	_menu = Menu.new(_menu_files[0], _menu_files[1], "", true)
	_menu.resumed.connect(toggle_menu)
	_menu.closed.connect(func(): quit_requested.emit())
	add_child(_menu)
	operator.set_paused(true)  # no operator in control while the menu is open: teleop brakes to a stop
	rig.input_enabled = false  # keys and mouse are the menu's


func _unhandled_input(event: InputEvent) -> void:
	if event is InputEventKey and event.pressed and not event.echo and event.keycode == KEY_ESCAPE:
		toggle_menu()
		get_viewport().set_input_as_handled()
		return
	if _menu != null:
		return
	if event is InputEventKey and event.pressed and not event.echo:
		match event.keycode:
			KEY_G:
				if world.grid != null:
					world.grid.visible = not world.grid.visible
			KEY_H:
				hud.toggle_help()
			KEY_L:
				_points_mi.visible = not _points_mi.visible
			KEY_M:
				_lanes_mi.visible = not _lanes_mi.visible
			KEY_V:
				_radar_mi.visible = not _radar_mi.visible


## Reset: rebuild the world, the car model and the actor models for the new scene.
func build_scene(scene: Dictionary, vp: Dictionary, vehicle: Node3D, actors: Array = [],
		keyboard_operator: bool = false, traffic: Node = null) -> void:
	scene_actors = actors
	scene_traffic = traffic
	world.build(scene, vp, vehicle.global_transform)
	# the lane map stands in for a road surface; a world has its own roads and markings
	# (the overlay over them drew every lane edge, also those crossing the junctions)
	_lanes_mi.visible = scene.get("world", {}).is_empty()
	var env: Dictionary = scene.get("environment", {})
	var night: bool = str(env.get("time_of_day", "day")) == "night" and not scene.get("world", {}).is_empty()
	street.build(scene.get("world", {}).get("furniture", {}), night or str(env.get("time_of_day", "")) == "evening",
		scene.get("world", {}).get("models", {}))
	var raining: bool = str(env.get("weather", "clear")) == "rain" and not scene.get("world", {}).is_empty()
	traffic_view.build(traffic, night, scene.get("world", {}).get("models", {}), raining)
	_set_rain(raining)
	if traffic != null:
		street.update_signals(traffic.signals)
	operator.enabled = keyboard_operator
	operator.reset()
	hud.set_manual(keyboard_operator)
	var w: Dictionary = scene.get("world", {})
	var credits: Array = w.get("attribution", []).duplicate()
	if bool(w.get("estimated", false)):
		credits.append("一部の地形・高架・橋の高さと橋脚は推定 / Some terrain, elevated road and bridge heights and the piers are estimated (not in the data)")
	if not world.failed_layers.is_empty():   # never show a partial city silently
		credits.append("WARNING: world layers failed to load (see simulator.log): %s"
			% ", ".join(PackedStringArray(world.failed_layers)))
	hud.set_credits(credits)
	if not w.is_empty():
		get_window().title = "doraware · %s" % str(w.get("title", w.get("name", "")))
	# the car model lives under the physics body, which main.gd frees on every reset:
	# build a new one for the new body
	car = VehicleView.new()
	vehicle.add_child(car)
	var city: bool = not scene.get("world", {}).is_empty()   # in a city: a test car's dark grey, not the lot's blue
	car.build(vp, VehicleView.CITY_PAINT if city else VehicleView.PAINT, scene.get("world", {}).get("models", {}))
	if night:                          # the low beams on the road (the origin is the rear axle)
		var front := float(vp.get("wheel_base", 2.7)) + float(vp.get("front_overhang", 0.9))
		var half := float(vp.get("wheel_tread", 1.5)) / 2.0
		for z in [half - 0.1, -half + 0.1]:
			TrafficView.headlight(car, Vector3(front + 0.25, 0.7, z), 55.0, 18.0, true)   # (ahead of its own body: shadows)
	for a in actors:
		_build_actor_visual(a)
	_trail.clear()
	info = {}
	for m in [_path_mesh, _traj_mesh, _pred_mesh, _trail_mesh, _objects_mesh, _lanes_mesh]:
		m.clear_surfaces()
	for l in _object_labels.get_children():
		l.free()
	var bounds: Array = scene.get("bounds", [-20.0, 20.0, -20.0, 20.0])
	var x0 := float(bounds[0])
	var x1 := float(bounds[1])
	var z0 := float(bounds[2])
	var z1 := float(bounds[3])
	rig.set_target(vehicle, Vector3((x0 + x1) / 2.0, 0, (z0 + z1) / 2.0), Vector2(x1 - x0, z1 - z0))
	hud.set_limits(float(vp.get("max_acceleration", 1.5)), float(vp.get("max_deceleration", 3.0)))


var sensor_camera: SubViewport = null
var scene_actors: Array = []        # the scenario's actor bodies (the segmentation camera classes them)
var scene_traffic: Node = null      # sim/traffic.gd of the scene, or null
var _rain: GPUParticles3D = null


## Rain streaks around the viewing camera (display only).
func _set_rain(on: bool) -> void:
	if _rain != null:
		_rain.queue_free()
		_rain = null
	if not on:
		return
	_rain = GPUParticles3D.new()
	_rain.amount = 6000
	_rain.lifetime = 1.2
	_rain.visibility_aabb = AABB(Vector3(-30, -20, -30), Vector3(60, 40, 60))
	var pm := ParticleProcessMaterial.new()
	pm.emission_shape = ParticleProcessMaterial.EMISSION_SHAPE_BOX
	pm.emission_box_extents = Vector3(25, 1, 25)
	pm.direction = Vector3(0.1, -1, 0)
	pm.spread = 3.0
	pm.initial_velocity_min = 14.0
	pm.initial_velocity_max = 18.0
	pm.gravity = Vector3(0, -9.8, 0)
	_rain.process_material = pm
	var streak := QuadMesh.new()
	streak.size = Vector2(0.012, 0.45)
	var sm := StandardMaterial3D.new()
	sm.shading_mode = BaseMaterial3D.SHADING_MODE_UNSHADED
	sm.transparency = BaseMaterial3D.TRANSPARENCY_ALPHA
	sm.albedo_color = Color(0.75, 0.8, 0.9, 0.35)
	sm.billboard_mode = BaseMaterial3D.BILLBOARD_FIXED_Y
	sm.distance_fade_mode = BaseMaterial3D.DISTANCE_FADE_PIXEL_ALPHA   # (right in front of the lens a
	sm.distance_fade_min_distance = 1.5                                # streak would be a thick white rod:
	sm.distance_fade_max_distance = 6.0                                # faded in from 1.5 to 6 m)
	streak.material = sm
	_rain.draw_pass_1 = streak
	_rain.layers = 1
	add_child(_rain)


## The vehicle camera of a reset (`camera` config), or none.
func setup_camera(cfg: Dictionary) -> void:
	if sensor_camera != null:
		sensor_camera.queue_free()
		sensor_camera = null
	if cfg.is_empty():
		return
	sensor_camera = SensorCamera.new()
	add_child(sensor_camera)
	sensor_camera.setup(cfg)


var _arm_vehicle: Node3D = null


## A step asked for a frame: render the camera with the coming frame (placed in _process,
## after the physics step), read it with `camera_frame` at the next state reply.
func request_camera_frame(vehicle: Node3D) -> void:
	_arm_vehicle = vehicle


func camera_frame() -> Dictionary:
	return sensor_camera.frame() if sensor_camera != null else {}


## A LiDAR scan (state `lidar`): points coloured by their label, in the world.
func update_points(scan: Dictionary) -> void:
	_points_mesh.clear_surfaces()
	var xyz := Marshalls.base64_to_raw(str(scan.get("xyz", ""))).to_float32_array()
	var labels := Marshalls.base64_to_raw(str(scan.get("label", "")))
	if labels.is_empty():
		return
	var pose: Array = scan.get("pose", [0, 0, 0, 0])
	var xf := Transform3D(Basis(Vector3.UP, float(pose[3])), Vector3(float(pose[0]), float(pose[1]), float(pose[2])))
	var verts := PackedVector3Array()
	var cols := PackedColorArray()
	verts.resize(labels.size())
	cols.resize(labels.size())
	for i in labels.size():
		verts[i] = xf * Vector3(xyz[3 * i], xyz[3 * i + 2], -xyz[3 * i + 1])
		cols[i] = POINT_COLORS[mini(labels[i], POINT_COLORS.size() - 1)]
	var arr := []
	arr.resize(Mesh.ARRAY_MAX)
	arr[Mesh.ARRAY_VERTEX] = verts
	arr[Mesh.ARRAY_COLOR] = cols
	_points_mesh.add_surface_from_arrays(Mesh.PRIMITIVE_POINTS, arr)


## The last radar scan (sim/radar.gd) as large points: red closing, blue opening (beyond
## 0.5 m/s of range rate), white standing.
func update_radar(scan: Dictionary) -> void:
	_radar_mesh.clear_surfaces()
	var rr := Marshalls.base64_to_raw(str(scan.get("range", ""))).to_float32_array()
	if rr.is_empty():
		return
	var az := Marshalls.base64_to_raw(str(scan.get("azimuth", ""))).to_float32_array()
	var el := Marshalls.base64_to_raw(str(scan.get("elevation", ""))).to_float32_array()
	var rate := Marshalls.base64_to_raw(str(scan.get("range_rate", ""))).to_float32_array()
	var pose: Array = scan.get("pose", [0, 0, 0, 0])
	var xf := Transform3D(Basis(Vector3.UP, float(pose[3])), Vector3(float(pose[0]), float(pose[1]), float(pose[2])))
	var verts := PackedVector3Array()
	var cols := PackedColorArray()
	for i in rr.size():
		var c := cos(el[i])
		verts.append(xf * Vector3(rr[i] * c * cos(az[i]), rr[i] * sin(el[i]), -rr[i] * c * sin(az[i])))
		cols.append(Color(1.0, 0.25, 0.2) if rate[i] < -0.5 else (Color(0.3, 0.55, 1.0) if rate[i] > 0.5
			else Color(0.95, 0.95, 0.95)))
	var arr := []
	arr.resize(Mesh.ARRAY_MAX)
	arr[Mesh.ARRAY_VERTEX] = verts
	arr[Mesh.ARRAY_COLOR] = cols
	_radar_mesh.add_surface_from_arrays(Mesh.PRIMITIVE_POINTS, arr)


## Signal states of the world's traffic (group -> [vehicle, pedestrian]; those that changed).
func update_signals(states: Dictionary) -> void:
	street.update_signals(states)


## `viz` request: overlays and HUD values (map data already in the Godot frame).
func update_overlay(msg: Dictionary) -> void:
	if msg.has("path"):
		_draw_path(msg.path, msg.get("path_gear", []))
	if msg.has("lanes"):
		_draw_lanes(msg.lanes)
	if msg.has("objects"):
		_draw_objects(msg.objects)
	_set_ribbon(_traj_mesh, msg.get("planned", []), 0.22, 0.03, TRAJ)
	_set_ribbon(_pred_mesh, msg.get("predicted", []), 0.07, 0.045, PRED)
	var scenario := str(msg.get("info", {}).get("scenario", ""))
	if scenario != "" and scenario != str(info.get("scenario", "")):
		get_window().title = "doraware · %s" % scenario
	info = msg.get("info", {})


## Trail of the rear axle point; `y`: its height (on a world's ground).
func add_trail_point(x: float, z: float, y: float = 0.0) -> void:
	var v := Vector3(x, y, z)
	if _trail.is_empty() or D.to_xz(_trail[_trail.size() - 1]).distance_to(Vector2(x, z)) > 0.05:
		_trail.append(v)
		_set_ribbon(_trail_mesh, _trail, 0.05, 0.02, TRAIL)


func update_vehicle(vehicle: Node, s: Dictionary) -> void:
	var dt := get_process_delta_time()
	if is_instance_valid(car) and car.get_parent() == vehicle:
		car.update_from(vehicle, s, dt)
	operator.letters_enabled = rig.mode != CameraRig.Mode.FREE
	hud.update_from(vehicle, s, info, dt, operator.snapshot() if operator.enabled else {})


## Save the next rendered frame(s) from `camera` (-1 = current) to `path`; `with_hud`
## false: the scene alone (no HUD, no overlays: paths, markers, labels); `pose` [X, Y, Z, rot_y,
## rot_x]: the free camera put there first.
func queue_screenshot(path: String, camera: int, with_hud := true, pose: Array = []) -> void:
	if path != "":
		_shots.append([path, camera, with_hud, pose])


func _process(_delta: float) -> void:
	if _rain != null:
		var c := get_viewport().get_camera_3d()
		if c != null:
			_rain.global_position = c.global_position + Vector3(0, 12, 0)
	if _arm_vehicle != null:
		if sensor_camera != null and is_instance_valid(_arm_vehicle):
			sensor_camera.arm(_arm_vehicle)
		_arm_vehicle = null
	if _shots.is_empty():
		return
	var shot: Array = _shots[0]
	if _shot_frames == 0:
		_shot_restore = rig.mode
		if int(shot[1]) >= 0:
			rig.set_mode(int(shot[1]))
		var pose: Array = shot[3] if shot.size() > 3 else []
		if pose.size() == 5:
			rig.set_free_pose(Vector3(float(pose[0]), float(pose[1]), float(pose[2])), float(pose[3]), float(pose[4]))
		_shot_hud = hud.visible
		if not bool(shot[2]):
			hud.visible = false
			rig.cam.cull_mask &= ~WorldView.OVERLAY
		_shot_frames = 3          # let the camera, lights and HUD settle
		if pose.size() == 5:
			_shot_frames = SHOT_SETTLE_POSED   # a jump: the global illumination (SDFGI) re-converges
		return
	_shot_frames -= 1
	if _shot_frames == 0:
		get_viewport().get_texture().get_image().save_png(str(shot[0]))
		_shots.pop_front()
		if _shot_restore >= 0:
			rig.set_mode(_shot_restore)
		hud.visible = _shot_hud
		rig.cam.cull_mask |= WorldView.OVERLAY


## Lane map: road surface per lane (route lanes slightly lighter), white
## boundary lines and a dashed centre line.
func _draw_lanes(lanes: Array) -> void:
	_lanes_mesh.clear_surfaces()
	var b := D.Batch.new()
	for lane in lanes:
		var on_route := bool(lane.get("route", false))
		b.band(lane.left, lane.right, 0.002, Color(0.30, 0.33, 0.38, 0.9) if on_route else Color(0.17, 0.18, 0.2, 0.9))
	for lane in lanes:
		for side in ["left", "right"]:
			b.ribbon(lane[side], 0.12, 0.007, Color(0.93, 0.94, 0.95, 0.95))
		b.dashed(lane.center, 0.08, 0.006, Color(1, 1, 1, 0.35))
	b.commit(_lanes_mesh, _overlay_mat)


## Visual model of a scripted actor, attached to its kinematic body (origin:
## box centre on the ground): vehicles reuse the car model, other classes are
## simple shapes in their class colour.
func _build_actor_visual(a: Node3D) -> void:
	var cls := clampi(int(a.cls), 0, CLASS_COLORS.size() - 1)
	var c: Color = CLASS_COLORS[cls]
	var size: Vector3 = a.size
	if cls == 1 and not traffic_view.actor_car(a, int(a.actor_id), size.x, size.z, size.y,
			a.is_stationary()).is_empty():
		return                          # a car of the traffic's kinds: its model (parked: lamps off)
	if cls >= 1 and cls <= 3:          # car, truck, bus
		var L := size.x
		var vp := {"wheel_base": L * 0.6, "front_overhang": L * 0.22, "rear_overhang": L * 0.18,
			"wheel_tread": maxf(size.z - 0.3, 0.5), "left_overhang": 0.15, "right_overhang": 0.15,
			"vehicle_height": size.y}
		var view := VehicleView.new()
		view.position = Vector3(-(vp.wheel_base + vp.front_overhang - vp.rear_overhang) / 2.0, 0, 0)
		a.add_child(view)
		var paint := c.darkened(0.15)
		if cls == 1:                    # cars in the colours of a street (traffic_view.gd)
			paint = TrafficView._pick(TrafficView.PALETTE, int(a.actor_id) * 7919 + 13)
		view.build(vp, paint)
		return
	var mi := MeshInstance3D.new()
	if cls >= 4 and cls <= 7:          # motorcycle, bicycle, pedestrian, animal
		var cap := CapsuleMesh.new()
		cap.radius = minf(size.x, size.z) / 2.0
		cap.height = maxf(size.y, cap.radius * 2.0)
		mi.mesh = cap
	else:
		var box := BoxMesh.new()
		box.size = size
		mi.mesh = box
	mi.material_override = D.mat(c)
	mi.position = Vector3(0, size.y / 2.0, 0)
	a.add_child(mi)


## Perceived objects (a perception component wired into the sim bridge): box
## outlines at the ground and the top, coloured by class, with "#id class" labels.
func _draw_objects(objects: Array) -> void:
	_objects_mesh.clear_surfaces()
	for l in _object_labels.get_children():
		l.free()
	var b := D.Batch.new()
	for o in objects:
		var cls := clampi(int(o.get("cls", 0)), 0, CLASS_COLORS.size() - 1)
		var c: Color = CLASS_COLORS[cls]
		var center := Vector3(float(o.x), 0.0, float(o.z))
		var h := float(o.get("height", 1.5))
		var bottom := float(o.get("y", h / 2.0)) - h / 2.0
		for y in [bottom + 0.03, bottom + h + 0.02]:
			b.rect_outline(center, float(o.rot_y), float(o.length), float(o.width), 0.06, y, c)
		var l := Label3D.new()
		l.layers = WorldView.OVERLAY
		var oid := int(o.get("id", -1))
		l.text = ("#%d " % oid if oid >= 0 else "") + str(CLASS_NAMES[cls])
		l.billboard = BaseMaterial3D.BILLBOARD_ENABLED
		l.fixed_size = true
		l.pixel_size = 0.0008
		l.font_size = 24
		l.outline_size = 6
		l.modulate = c
		l.position = center + Vector3(0, bottom + h + 0.4, 0)
		_object_labels.add_child(l)
	b.commit(_objects_mesh, _overlay_mat)


func _set_ribbon(mesh: ArrayMesh, pts: Array, width: float, y: float, color: Color) -> void:
	mesh.clear_surfaces()
	var b := D.Batch.new()
	b.ribbon(pts, width, y, color)
	b.commit(mesh, _overlay_mat)


## Planned path: one ribbon per direction segment, coloured by gear, with a
## ring at every cusp (gear change).
func _draw_path(pts: Array, gears: Array) -> void:
	_path_mesh.clear_surfaces()
	var b := D.Batch.new()
	var seg: Array = []
	var seg_gear := -1
	for i in pts.size():
		var g := int(gears[i]) if i < gears.size() else 4
		if seg_gear != -1 and g != seg_gear:
			b.ribbon(seg, 0.16, 0.012, PATH_REV if seg_gear == GEAR_REVERSE else PATH_FWD)
			var c := D.to_xz(pts[i - 1])
			var ring: Array = []
			for k in 17:
				ring.append(c + Vector2(cos(TAU * k / 16.0), sin(TAU * k / 16.0)) * 0.22)
			b.ribbon(ring, 0.07, 0.014, Color(1, 1, 1, 0.9))
			seg = [pts[i - 1]]
		seg.append(pts[i])
		seg_gear = g
	b.ribbon(seg, 0.16, 0.012, PATH_REV if seg_gear == GEAR_REVERSE else PATH_FWD)
	b.commit(_path_mesh, _overlay_mat)
