## Simulator entry point: TCP protocol handling and deterministic lockstep.
##
## Lockstep: physics advances only on `step` requests. Each physics tick that
## has steps left applies the command and lets Jolt integrate exactly one step.
## When no steps are left, the pending `state` reply is sent and the tick waits
## for the next request:
##   * headless: blocks inside _physics_process until a request arrives,
##   * GUI: waits at most a few ms, then deactivates the physics server for the
##     tick (PhysicsServer3D.set_active(false)) so the window keeps rendering.
## Sim time = step count * dt, independent of wall clock and render rate.
##
## Menu mode (`--menu=<catalog> --choice=<file>` without `--port`): the app's menu
## only (gui/menu.gd), no simulation. With `--menu` and a port, the run's GUI shows
## the same menu on Esc; a choice there ends the run (the window closes normally).
extends Node3D

const Protocol = preload("res://scripts/protocol.gd")
const Vehicle = preload("res://scripts/sim/vehicle.gd")
const Actor = preload("res://scripts/sim/actor.gd")
const WorldWalls = preload("res://scripts/sim/world_walls.gd")
const WorldGround = preload("res://scripts/sim/world_ground.gd")
const Traffic = preload("res://scripts/sim/traffic.gd")
const Lidar = preload("res://scripts/sim/lidar.gd")
const Radar = preload("res://scripts/sim/radar.gd")
const Gui = preload("res://scripts/gui/gui.gd")
const Menu = preload("res://scripts/gui/menu.gd")

const GUI_WAIT_USEC := 4000
const POLL_DELAY_USEC := 20

var proto := Protocol.new()
var headless := true
var vehicle: RigidBody3D = null
var gui: Node = null                   # GUI only (display; never touches physics)
var obstacles: Array[Node] = []
var actors: Array[Node] = []
var dt := 0.01
var step_count := 0
var steps_left := 0
var command: Dictionary = {}
var reply_pending := false
var contacts := 0
var contact_names: Array[String] = []
var quitting := false
var _chunk_t0 := 0
var last_state: Dictionary = {}
var world_walls: Node = null           # static walls of the scene's world (buildings, deck barriers)
var world_ground: Node = null          # drivable ground of the scene's world (terrain, decks)
var traffic: Node = null               # the world's NPC vehicles and pedestrians (sim/traffic.gd)
var lidar: RefCounted = null           # sim/lidar.gd when the reset configured one
var scan_pending := false              # the current step asked for a scan at its end
var radar: RefCounted = null           # sim/radar.gd when the reset configured one
var radar_pending := false             # the current step asked for a radar scan at its end
var sense_pending := false             # ... or for any sensor (the camera too)
var camera_on := false                 # GUI: the reset configured a vehicle camera
var frames_drawn := 0                  # GUI: frames rendered (RenderingServer.frame_post_draw)
var camera_after := -1                 # the reply waits until a frame after this one is drawn (-1: no wait)
var camera_wait := 0
const CAMERA_WAIT_TICKS := 200         # physics ticks to wait for a drawn frame before replying without it
var reset_error := ""                  # why the last reset could not build the scene ("" = fine)
var keyboard_operator := false         # report the GUI keyboard's controls with each state


func _ready() -> void:
	headless = DisplayServer.get_name() == "headless"
	var args := _parse_args()
	print("doraware_sim: physics engine = ", ProjectSettings.get_setting("physics/3d/physics_engine"),
		", headless = ", headless)
	var port := int(args.get("port", "0"))
	if not headless and port <= 0 and args.has("menu"):
		var menu := Menu.new(str(args["menu"]), str(args.get("choice", "")), str(args.get("status", "")))
		menu.closed.connect(func(): get_tree().quit())
		add_child(menu)
		get_window().title = "doraware"
		quitting = true                    # no simulation in menu mode
		return
	if not headless:
		RenderingServer.frame_post_draw.connect(func(): frames_drawn += 1)
		gui = Gui.new()
		add_child(gui)
		if args.has("menu"):
			gui.set_menu(str(args["menu"]), str(args.get("choice", "")))
			gui.quit_requested.connect(_quit)
	var host: String = args.get("host", "127.0.0.1")
	if port <= 0 or not proto.connect_to(host, port, float(args.get("connect_timeout", "30"))):
		push_error("doraware_sim: cannot connect to %s:%d" % [host, port])
		quitting = true
		get_tree().quit(2)


func _parse_args() -> Dictionary:
	var out := {}
	for a in OS.get_cmdline_user_args():
		if a.begins_with("--") and a.contains("="):
			var kv := a.substr(2).split("=", true, 1)
			out[kv[0]] = kv[1]
	return out


func _physics_process(_delta: float) -> void:
	if quitting:
		return
	if steps_left > 0:
		_do_step()
		return
	if reply_pending and camera_after >= 0 and frames_drawn <= camera_after:
		camera_wait += 1
		if camera_wait < CAMERA_WAIT_TICKS:
			return                         # the camera's frame of this step is not drawn yet
		push_warning("doraware_sim: no frame drawn for the camera (window hidden?): reply without it")
		camera_after = -2                  # the reply goes without the frame
	if reply_pending:
		_send_state()
		reply_pending = false
	var t0 := Time.get_ticks_usec()
	while true:
		var msg = proto.poll_message()
		if msg == null:
			if not proto.connected:
				print("doraware_sim: bridge disconnected, quitting")
				_quit()
				return
			if not headless and Time.get_ticks_usec() - t0 > GUI_WAIT_USEC:
				PhysicsServer3D.set_active(false)   # no physics in this tick
				return
			OS.delay_usec(POLL_DELAY_USEC)
			continue
		match str(msg.get("type", "")):
			"step":
				command = msg.get("command", {})
				steps_left = int(msg.get("n", 1))
				scan_pending = bool(msg.get("sense", false)) and lidar != null
				radar_pending = bool(msg.get("sense", false)) and radar != null
				sense_pending = bool(msg.get("sense", false))
				if traffic != null and msg.has("traffic"):
					traffic.set_target(msg["traffic"], steps_left)
					if gui != null and msg["traffic"].has("signals"):
						gui.update_signals(msg["traffic"]["signals"])
				_chunk_t0 = Time.get_ticks_usec()
				if vehicle == null:
					push_error("doraware_sim: step before reset")
					steps_left = 0
				if steps_left <= 0:
					if sense_pending and camera_on and vehicle != null:
						reply_pending = true             # sensors now (the first tick): the camera's frame
						gui.request_camera_frame(vehicle)  # is drawn first, as at the end of a step
						camera_after = frames_drawn
						return
					_send_state()                        # (the LiDAR scans in _send_state)
					continue
				PhysicsServer3D.set_active(true)
				_do_step()
				return
			"reset":
				_reset(msg)
				_send_state()
			"viz":
				if gui != null:
					gui.update_overlay(msg)
			"screenshot":   # GUI only: save a rendered frame from the given camera
				if gui != null:
					gui.queue_screenshot(str(msg.get("path", "")), int(msg.get("camera", -1)), bool(msg.get("hud", true)),
						msg.get("pose", []))
			"quit":
				_quit()
				return
			_:
				push_error("doraware_sim: unknown request %s" % str(msg.get("type")))


func _do_step() -> void:
	for a in actors:
		a.move_to((step_count + 1) * dt)     # actors at the pose of the end of this step
	if traffic != null:
		traffic.advance()
	vehicle.physics_step(command)
	step_count += 1
	steps_left -= 1
	if steps_left == 0:
		reply_pending = true   # sent at the next tick, after Jolt integrated this step
		if sense_pending and camera_on:
			gui.request_camera_frame(vehicle)   # drawn with this frame, read by the reply
			camera_after = frames_drawn         # the reply waits for that frame's draw


func _process(_delta: float) -> void:
	if gui != null and vehicle != null and not last_state.is_empty():
		gui.update_vehicle(vehicle, last_state)


func _quit() -> void:
	quitting = true
	proto.close()
	get_tree().quit()


func _send_state() -> void:
	var s: Dictionary = vehicle.state_fields() if vehicle != null else {}
	s["type"] = "state"
	s["step"] = step_count
	s["time"] = step_count * dt
	s["contacts"] = contacts
	s["contact_names"] = contact_names
	if reset_error != "":
		s["error"] = reset_error        # the scene is not what was requested: the client refuses it
	var poses := []
	for a in actors:
		poses.append([a.actor_id, a.position.x, a.position.z, a.rotation.y])
	s["actors"] = poses
	s["step_wall_time"] = (Time.get_ticks_usec() - _chunk_t0) * 1e-6
	if keyboard_operator and gui != null:
		s["operator"] = gui.operator.snapshot()
	if sense_pending and camera_on and vehicle != null and camera_after != -2:
		s["camera"] = gui.camera_frame()      # rendered after the step (gui.request_camera_frame)
	camera_after = -1
	camera_wait = 0
	sense_pending = false
	if radar_pending and vehicle != null:
		s["radar"] = radar.scan(vehicle, get_world_3d().direct_space_state, _velocity_of)
		radar_pending = false
		if gui != null:
			gui.update_radar(s["radar"])
	if scan_pending and vehicle != null:
		s["lidar"] = lidar.scan(vehicle, get_world_3d().direct_space_state)
		scan_pending = false
		if gui != null:
			gui.update_points(s["lidar"])
	proto.send(s)
	last_state = s
	if gui != null and vehicle != null:
		gui.add_trail_point(s.x, s.z, s.y)


func _reset(msg: Dictionary) -> void:
	_chunk_t0 = Time.get_ticks_usec()
	var hz := float(msg.get("physics_hz", 100.0))
	dt = 1.0 / hz
	Engine.physics_ticks_per_second = int(round(hz))
	step_count = 0
	steps_left = 0
	reply_pending = false
	camera_after = -1
	camera_wait = 0
	contacts = 0
	contact_names = []
	command = {}
	# rebuild the physics world from scratch (determinism across resets)
	if vehicle != null:
		vehicle.free()
		vehicle = null
	for o in obstacles:
		o.free()
	obstacles.clear()
	for a in actors:
		a.free()
	actors.clear()
	if world_walls != null:
		world_walls.free()
		world_walls = null
	if world_ground != null:
		world_ground.free()
		world_ground = null
	if traffic != null:
		traffic.free()
		traffic = null
	reset_error = ""
	var scene: Dictionary = msg.get("scene", {})
	var world: Dictionary = scene.get("world", {})
	if not world.is_empty():
		world_walls = WorldWalls.new()
		world_walls.setup(world.get("walls", []))
		add_child(world_walls)
		if str(world.get("ground", "")) != "":
			world_ground = WorldGround.new()
			if world_ground.setup(str(world.ground)) == 0:
				reset_error = "world ground %s could not be read" % str(world.ground)
			add_child(world_ground)
	keyboard_operator = bool(msg.get("keyboard_operator", false)) and gui != null
	lidar = null
	scan_pending = false
	radar = null
	radar_pending = false
	if msg.has("radar"):
		radar = Radar.new()
		radar.setup(msg["radar"], int(msg.get("seed", 0)))
	if msg.has("lidar"):
		lidar = Lidar.new()
		lidar.setup(msg["lidar"], int(msg.get("seed", 0)))
		lidar.level_ground = world_ground == null
	camera_on = msg.has("camera") and gui != null
	if msg.has("camera") and gui == null:
		reset_error = "the camera needs the GUI's renderer (run with --gui)"
	if gui != null:
		gui.setup_camera(msg.get("camera", {}))
	var i := 0
	for ob in scene.get("obstacles", []):
		obstacles.append(_make_obstacle(ob, i))
		i += 1
	for spec in scene.get("actors", []):
		var actor := Actor.new()
		actor.setup(spec)          # pose before entering the world: no spurious contact at the origin
		add_child(actor)
		actors.append(actor)
	if scene.has("traffic"):
		traffic = Traffic.new()
		traffic.name = "traffic"
		add_child(traffic)
		traffic.step_dt = dt
		traffic.setup(scene["traffic"])     # first poses before the vehicle enters: no spurious contact
	var init: Dictionary = msg.get("initial", {})
	vehicle = Vehicle.new()
	vehicle.name = "ego"
	vehicle.setup(msg.get("vehicle", {}), msg.get("actuator", {}), dt, int(msg.get("seed", 0)),
		float(init.get("x", 0.0)), float(init.get("z", 0.0)), float(init.get("rot_y", 0.0)),
		int(init.get("gear", Vehicle.GEAR_PARK)), world_ground != null)
	add_child(vehicle)
	if world_ground != null and reset_error == "" and not vehicle.follow_ground():
		reset_error = "no world ground below the start pose"
	if world_ground != null and reset_error == "" and (not obstacles.is_empty() or not actors.is_empty()
			or (traffic != null and not traffic.vehicles.is_empty())):
		# they stand at height 0, not on the world's ground: refuse rather than simulate a different scene
		# (pedestrians are fine: their rows carry the height of their ground, simulation/traffic/city.py)
		reset_error = "obstacles, actors and traffic vehicles do not follow a world's ground yet (docs/worlds.md, limitations)"
	if reset_error != "":
		push_error("doraware_sim: " + reset_error)
	vehicle.body_entered.connect(_on_body_entered)
	if gui != null:
		gui.build_scene(scene, msg.get("vehicle", {}), vehicle, actors, keyboard_operator, traffic)


func _make_obstacle(ob: Dictionary, idx: int) -> StaticBody3D:
	var body := StaticBody3D.new()
	body.name = "obstacle_%d" % idx
	body.collision_layer = 1
	body.collision_mask = 0
	var h := float(ob.get("height", 1.5))
	var size := Vector3(float(ob.length), h, float(ob.width))
	body.transform = Transform3D(Basis(Vector3.UP, float(ob.get("rot_y", 0.0))),
		Vector3(float(ob.x), 0.0, float(ob.z)))
	var shape := CollisionShape3D.new()
	var box := BoxShape3D.new()
	box.size = size
	shape.shape = box
	shape.position = Vector3(0.0, h / 2.0, 0.0)
	body.add_child(shape)
	body.add_to_group("obstacle")
	add_child(body)
	return body


func _on_body_entered(body: Node) -> void:
	if body.is_in_group("obstacle") or body.is_in_group("actor") or body.is_in_group("world"):
		contacts += 1
		if not contact_names.has(String(body.name)):
			contact_names.append(String(body.name))


## A body's velocity (Godot world frame) for the radar's range rate: scripted actors from
## their script, the traffic from its chunk's motion, everything else stands.
func _velocity_of(c: Object) -> Vector3:
	if c != null and c.has_method("velocity_at"):
		return c.velocity_at(step_count * dt)
	if traffic != null:
		return traffic.velocity_of(c)
	return Vector3.ZERO
