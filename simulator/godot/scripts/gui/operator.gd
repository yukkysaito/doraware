## Keyboard operator (GUI only): the positions of a car's controls, read from
## the keyboard, reported with every `state` reply as `operator`
## (OperatorInput, interfaces/control.py). It never touches the simulation:
## the teleop node turns the controls into ordinary commands.
##
##   Up / Down        accelerator / brake (pressure builds while held)
##   Space            full brake
##   Left / Right     steering wheel (returns to centre when released)
##   P  R  N  D       gear selector (a shift needs a standstill, as on a real car)
##   Z / C            left / right indicator (press again to cancel)
##   X                hazard lights
## Letter keys are left to the free-fly camera while it is active ([3]).
extends Node

enum { GEAR_NONE = 0, GEAR_PARK = 1, GEAR_REVERSE = 2, GEAR_NEUTRAL = 3, GEAR_DRIVE = 4 }
enum { TURN_OFF = 0, TURN_LEFT = 1, TURN_RIGHT = 2 }

const PEDAL_RISE := 1.6        # [1/s] pedal travel per second while a key is held
const PEDAL_FALL := 6.0        # [1/s] release
const STEER_RATE := 0.9        # [1/s] wheel travel while a key is held (full lock in ~1.1 s)
const STEER_RETURN := 1.4      # [1/s] self-centring when released

var enabled := false
var letters_enabled := true    # false while the free-fly camera uses the letter keys
var paused := false            # the app's menu is open (Esc): not in control, keys ignored
var steering := 0.0
var accelerator := 0.0
var brake := 0.0
var gear := GEAR_NONE          # no selection yet: keep the vehicle's gear
var turn_indicator := TURN_OFF
var hazard_lights := false


## The app's menu opens / closes (Esc): not in control meanwhile; the pedals are released
## (keys held when it opened must not still press them when driving resumes).
func set_paused(p: bool) -> void:
	paused = p
	if p:
		accelerator = 0.0
		brake = 0.0


func reset() -> void:
	steering = 0.0
	accelerator = 0.0
	brake = 0.0
	gear = GEAR_NONE
	turn_indicator = TURN_OFF
	hazard_lights = false


## Advance the analogue controls by `delta` [s] for the held keys
## (`keys`: up, down, left, right, space -> bool). Pure: unit-tested.
func advance(keys: Dictionary, delta: float) -> void:
	if keys.get("space", false):
		brake = 1.0
	elif keys.get("down", false):
		brake = minf(brake + PEDAL_RISE * delta, 1.0)
	else:
		brake = maxf(brake - PEDAL_FALL * delta, 0.0)
	if keys.get("up", false) and brake == 0.0:
		accelerator = minf(accelerator + PEDAL_RISE * delta, 1.0)
	else:
		accelerator = maxf(accelerator - PEDAL_FALL * delta, 0.0)
	var dir := (1.0 if keys.get("left", false) else 0.0) - (1.0 if keys.get("right", false) else 0.0)
	if dir != 0.0:
		steering = clampf(steering + dir * STEER_RATE * delta, -1.0, 1.0)
	elif steering > 0.0:
		steering = maxf(steering - STEER_RETURN * delta, 0.0)
	else:
		steering = minf(steering + STEER_RETURN * delta, 0.0)


## A key press (edge): gear selector, indicator lever, hazard switch.
## Returns true if the key was used.
func press(keycode: int) -> bool:
	if not letters_enabled or paused:
		return false
	match keycode:
		KEY_P: gear = GEAR_PARK
		KEY_R: gear = GEAR_REVERSE
		KEY_N: gear = GEAR_NEUTRAL
		KEY_D: gear = GEAR_DRIVE
		KEY_Z: turn_indicator = TURN_OFF if turn_indicator == TURN_LEFT else TURN_LEFT
		KEY_C: turn_indicator = TURN_OFF if turn_indicator == TURN_RIGHT else TURN_RIGHT
		KEY_X: hazard_lights = not hazard_lights
		_: return false
	return true


func snapshot() -> Dictionary:
	return {"steering": steering, "accelerator": accelerator, "brake": brake, "gear": gear,
		"turn_indicator": turn_indicator, "hazard_lights": hazard_lights,
		"active": enabled and not paused and get_window().has_focus(), "device": "keyboard"}


func _process(delta: float) -> void:
	if not enabled or paused:
		return
	advance({"up": Input.is_key_pressed(KEY_UP), "down": Input.is_key_pressed(KEY_DOWN),
		"left": Input.is_key_pressed(KEY_LEFT), "right": Input.is_key_pressed(KEY_RIGHT),
		"space": Input.is_key_pressed(KEY_SPACE)}, delta)


func _unhandled_input(event: InputEvent) -> void:
	if enabled and event is InputEventKey and event.pressed and not event.echo:
		if press(event.keycode):
			get_viewport().set_input_as_handled()
