## The app's menu (GUI only; `doraware` without a command, src/doraware/app/main.py):
## drive a city (a prepared world and spawn point; prepare one after seeing its data
## and terms) or watch a scenario. Shown on its own (menu mode: no simulation) or over
## a run with Esc. A choice is written as JSON to the `choice` file and the window
## closes; the app starts the run. It never touches the simulation.
##   catalog: {"worlds": [{name, title, prepared, spawns, generated, dataset, terms, url, attribution}],
##             "scenarios": [{id, source, title, config}]}
##   choice:  {"action": "drive", "world", "spawn"} | {"action": "watch", "scenario", "config"}
##            | {"action": "prepare", "world", "request"} (menu mode: the menu stays) | {"action": "menu"}
##            (a run's window writes {"action": "quit"} when it is closed: gui.gd)
##   status:  {"world", "request", "state": "running" | "done" | "failed", "log": [...]} (menu mode, read)
## Choices are written atomically (`<choice>.part`, renamed).
extends CanvasLayer

signal closed                 # the user chose something to run: close the window
signal resumed                # (over a run) back to driving

const Hud = preload("res://scripts/gui/hud.gd")
const STATUS_POLL := 0.25     # [s]

var catalog_path := ""
var choice_path := ""
var status_path := ""
var over_run := false         # shown over a run (Esc), else the window's only content
var catalog: Dictionary = {}

var _root := Control.new()
var _worlds := VBoxContainer.new()
var _parking := ItemList.new()
var _road := ItemList.new()
var _town := ItemList.new()
var _status: Label
var _tabs := TabContainer.new()
var _poll := 0.0
var _preparing := ""
var _request := 0             # id of the last prepare request: only its status counts


func _init(catalog_file: String, choice_file: String, status_file := "", is_over_run := false) -> void:
	catalog_path = catalog_file
	choice_path = choice_file
	status_path = status_file
	over_run = is_over_run
	layer = 10


func _ready() -> void:
	_root.set_anchors_preset(Control.PRESET_FULL_RECT)
	add_child(_root)
	var shade := ColorRect.new()
	shade.color = Color(0.02, 0.03, 0.05, 0.55 if over_run else 1.0)
	shade.set_anchors_preset(Control.PRESET_FULL_RECT)
	_root.add_child(shade)
	if not over_run:
		_root.add_child(_backdrop())
	var center := CenterContainer.new()
	center.set_anchors_preset(Control.PRESET_FULL_RECT)
	_root.add_child(center)
	var panel := Hud._panel(16)
	panel.custom_minimum_size = Vector2(860, 560)
	center.add_child(panel)
	var v := VBoxContainer.new()
	v.add_theme_constant_override("separation", 10)
	panel.add_child(v)
	var head := HBoxContainer.new()
	var title := Hud._style_label(Label.new(), 30, Hud.TEXT)
	title.text = "doraware"
	head.add_child(title)
	var sub := Hud._style_label(Label.new(), 14, Hud.MUTED)
	sub.text = "   drive a city or watch a scenario"
	sub.size_flags_vertical = Control.SIZE_SHRINK_END
	head.add_child(sub)
	var spacer := Control.new()
	spacer.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	head.add_child(spacer)
	if over_run:
		head.add_child(_button("Resume  (Esc)", func(): resumed.emit()))
		head.add_child(_button("Main menu", func(): _choose({"action": "menu"})))
	v.add_child(head)
	_tabs.size_flags_vertical = Control.SIZE_EXPAND_FILL
	v.add_child(_tabs)
	var drive := ScrollContainer.new()
	drive.name = "Drive a city"
	drive.horizontal_scroll_mode = ScrollContainer.SCROLL_MODE_DISABLED
	_worlds.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	_worlds.add_theme_constant_override("separation", 8)
	drive.add_child(_worlds)
	_tabs.add_child(drive)
	var watch := HBoxContainer.new()
	watch.name = "Watch a scenario"
	watch.add_theme_constant_override("separation", 12)
	for pair in [["Parking", _parking], ["Road", _road], ["Town (autonomous, parking)", _town]]:
		var col := VBoxContainer.new()
		col.size_flags_horizontal = Control.SIZE_EXPAND_FILL
		var l := Hud._style_label(Label.new(), 14, Hud.MUTED)
		l.text = pair[0]
		col.add_child(l)
		var list: ItemList = pair[1]
		list.size_flags_vertical = Control.SIZE_EXPAND_FILL
		list.item_activated.connect(func(i): _watch(list, i))
		col.add_child(list)
		col.add_child(_button("Watch", func():
			var sel := list.get_selected_items()
			if not sel.is_empty():
				_watch(list, sel[0]), true))
		watch.add_child(col)
	_tabs.add_child(watch)
	_status = Hud._style_label(Label.new(), 12, Hud.MUTED)
	_status.autowrap_mode = TextServer.AUTOWRAP_WORD_SMART
	v.add_child(_status)
	var keys := Hud._style_label(Label.new(), 12, Hud.MUTED)
	keys.text = ("Close the window to quit." + ("   Esc: back to the drive." if over_run else ""))
	v.add_child(keys)
	reload()


## Backdrop of the menu mode: a dark gradient (no simulation, no world loaded).
func _backdrop() -> Control:
	var tex := GradientTexture2D.new()
	var g := Gradient.new()
	g.set_color(0, Color(0.07, 0.10, 0.15))
	g.set_color(1, Color(0.02, 0.03, 0.05))
	tex.gradient = g
	tex.fill_from = Vector2(0.5, 0.0)
	tex.fill_to = Vector2(0.5, 1.0)
	var r := TextureRect.new()
	r.texture = tex
	r.stretch_mode = TextureRect.STRETCH_SCALE
	r.set_anchors_preset(Control.PRESET_FULL_RECT)
	return r


func _button(text: String, on_press: Callable, primary := false) -> Button:
	var b := Button.new()
	b.text = text
	b.focus_mode = Control.FOCUS_NONE
	b.size_flags_vertical = Control.SIZE_SHRINK_CENTER
	b.custom_minimum_size = Vector2(96, 34)
	for state in ["normal", "hover", "pressed", "disabled"]:
		var st := StyleBoxFlat.new()
		var base := Hud.ACCENT if primary else Color(1, 1, 1, 0.10)
		st.bg_color = base.lightened(0.15) if state == "hover" else (base.darkened(0.2) if state == "pressed" else base)
		if state == "disabled":
			st.bg_color = Color(1, 1, 1, 0.05)
		st.set_corner_radius_all(8)
		st.content_margin_left = 14
		st.content_margin_right = 14
		b.add_theme_stylebox_override(state, st)
	b.add_theme_color_override("font_color", Color(0.02, 0.05, 0.08) if primary else Hud.TEXT)
	b.add_theme_color_override("font_hover_color", Color(0.02, 0.05, 0.08) if primary else Hud.TEXT)
	b.pressed.connect(on_press)
	return b


## (Re)read the catalog and rebuild the lists.
func reload() -> void:
	var data = JSON.parse_string(FileAccess.get_file_as_string(catalog_path)) if catalog_path != "" else null
	catalog = data if data is Dictionary else {}
	for c in _worlds.get_children():
		c.queue_free()
	for w in catalog.get("worlds", []):
		_worlds.add_child(_world_row(w))
	_parking.clear()
	_road.clear()
	_town.clear()
	for s in catalog.get("scenarios", []):
		var src := str(s.get("source", ""))
		var list := _parking if src == "parking" else (_town if src == "town" else _road)
		var i := list.add_item(str(s.get("title", s.get("id", ""))))
		list.set_item_metadata(i, s)
	if catalog.is_empty():
		_status.text = "No catalog: start the menu with `doraware`."


func _world_row(w: Dictionary) -> Control:
	var p := Hud._panel(10)
	var row := HBoxContainer.new()
	row.add_theme_constant_override("separation", 12)
	p.add_child(row)
	var info := VBoxContainer.new()
	info.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	var t := Hud._style_label(Label.new(), 17, Hud.TEXT)
	t.text = str(w.get("title", w.get("name", "")))
	info.add_child(t)
	var d := Hud._style_label(Label.new(), 12, Hud.MUTED)
	d.autowrap_mode = TextServer.AUTOWRAP_WORD_SMART
	var name := str(w.get("name", ""))
	if bool(w.get("prepared", false)):
		d.text = "\n".join(PackedStringArray(w.get("attribution", [])))
	elif bool(w.get("generated", false)):
		d.text = "Not prepared. Prepare generates it on this computer (a few seconds; no download)."
	else:
		d.text = ("Not prepared. Prepare downloads the needed part of %s and converts it on this computer "
			+ "(about a minute or two). Terms: %s") % [str(w.get("dataset", "")), str(w.get("terms", ""))]
	info.add_child(d)
	row.add_child(info)
	if bool(w.get("prepared", false)):
		var spawn := OptionButton.new()
		spawn.focus_mode = Control.FOCUS_NONE
		spawn.size_flags_vertical = Control.SIZE_SHRINK_CENTER
		spawn.tooltip_text = "spawn point"
		for s in w.get("spawns", []):
			spawn.add_item(str(s))
		row.add_child(spawn)
		row.add_child(_button("Drive", func():
			var s := spawn.get_item_text(spawn.selected) if spawn.item_count > 0 else ""
			_choose({"action": "drive", "world": name, "spawn": s}), true))
	elif not over_run:
		var b := _button("Preparing ..." if _preparing == name else "Prepare", func(): _prepare(name))
		b.disabled = _preparing != ""
		row.add_child(b)
	else:
		var l := Hud._style_label(Label.new(), 12, Hud.MUTED)
		l.text = "prepare it in the main menu"
		row.add_child(l)
	return p


func _watch(list: ItemList, i: int) -> void:
	var s: Dictionary = list.get_item_metadata(i)
	_choose({"action": "watch", "scenario": str(s.get("id", "")), "config": str(s.get("config", ""))})


func _prepare(world: String) -> void:
	_request += 1
	if _preparing != "" or not _write_choice({"action": "prepare", "world": world, "request": _request}):
		return
	_preparing = world
	_status.text = "Preparing %s ..." % world
	reload()


func _choose(choice: Dictionary) -> void:
	if _write_choice(choice):
		closed.emit()


func _write_choice(choice: Dictionary) -> bool:
	if not write_choice(choice_path, choice):
		_status.text = "Cannot write the choice (%s): start the menu with `doraware`." % choice_path
		return false
	return true


## Write a choice for the app atomically (a complete file renamed into place).
static func write_choice(path: String, choice: Dictionary) -> bool:
	if path == "":
		return false
	var f := FileAccess.open(path + ".part", FileAccess.WRITE)
	if f == null:
		return false
	f.store_string(JSON.stringify(choice))
	f.close()
	return DirAccess.rename_absolute(path + ".part", path) == OK


## Menu mode: follow the preparation the app runs (status file).
func _process(delta: float) -> void:
	if _preparing == "" or status_path == "":
		return
	_poll += delta
	if _poll < STATUS_POLL:
		return
	_poll = 0.0
	var st = JSON.parse_string(FileAccess.get_file_as_string(status_path)) if FileAccess.file_exists(status_path) else null
	if not (st is Dictionary) or str(st.get("world", "")) != _preparing or int(st.get("request", -1)) != _request:
		return
	var log: Array = st.get("log", [])
	_status.text = "\n".join(PackedStringArray(log.slice(maxi(log.size() - 4, 0))))
	if str(st.get("state", "")) != "running":
		if str(st.get("state", "")) == "failed":
			_status.add_theme_color_override("font_color", Hud.ERR)
		_preparing = ""
		reload()
