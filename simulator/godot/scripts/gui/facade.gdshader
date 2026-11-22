// Procedural facade for buildings without a photo texture (GUI only). Windows are recessed:
// the glass sits behind the wall (parallax), the reveals show at an angle.
// Floors and window bays are generated in world space on vertical faces:
// storey height ~3.2 m, bays ~3 m. Per window: a recessed opening (shadow under the
// lintel, a lit sill below), a light frame, a mullion in wide windows and a transom,
// glass with reflections and, behind some, blinds or curtains. Per wall plane: a
// window type and wall joints (tiles or panels). The ground floor of urban buildings
// is a shop front: tall glass in frames under a fascia (sign band) in a colour of the
// wall plane, with a room behind the glass (interior mapping: back wall, side walls, floor and
// ceiling where the view ray meets them). Horizontal faces keep the plain wall colour. Generated towns' facades (`grid`)
// lay their bays out per wall in UV.x (whole bays centred on it, meshkit.facade_u) with a
// window type per building (`windows`), where the GUI sets trims and sills (street_view.gd).
shader_type spatial;
render_mode cull_disabled;   // PLATEAU wall orientation is not reliable (the glTF material is double sided)

uniform vec3 wall_color : source_color = vec3(0.8);
uniform float storey = 3.2;      // [m]
uniform float bay = 3.0;         // [m]
uniform float glazing = 0.0;     // 0: punched windows, 1: a glass curtain wall with mullions
uniform vec3 glass_tint = vec3(1.0);
uniform float siding = 0.0;      // 1: a house's siding (サイディング): boards with shadowed laps, per wall a panel width   // the glass' tint (curtain walls: bronze, green, silver)
uniform float lit = 0.0;         // night: share of the windows lit from inside
uniform float shopfront = 1.0;   // 1: the ground floor is a shop front (houses: 0)
uniform float grid = 0.0;        // 1: bays from UV.x: FACADE_ROW * n + bay + (position - margin)
uniform float windows = -1.0;    // the window type (0 narrow, 1 wide, 2 ribbon, 3 classic); < 0: per plane
const float FACADE_ROW = 1000.0; // meshkit.FACADE_ROW
uniform float use_tex = 0.0;               // photo texture (world_view.gd textures): tinted to base_color
uniform sampler2D tex_albedo : source_color, filter_linear_mipmap_anisotropic, repeat_enable;
uniform sampler2D tex_rough : filter_linear_mipmap_anisotropic, repeat_enable;
uniform float tex_scale = 2.0;             // [m] per tile
uniform vec3 tex_mean = vec3(0.5);         // its mean colour (linear)
uniform sampler2D tex_normal : hint_normal, filter_linear_mipmap_anisotropic, repeat_enable;   // OpenGL (+Y up)
uniform float use_normal = 0.0;            // 1: the photo's normal map lights its relief
uniform float normal_strength = 1.0;

const float ROOM_DEPTH = 4.5;   // [m] a shop's room behind its glass

varying vec3 wpos;
varying vec3 wnrm;
varying vec2 wuv;

float hash(vec2 p) {
	return fract(sin(dot(p, vec2(127.1, 311.7))) * 43758.5453);
}

// 1 inside [a, b] with soft edges of width w
float band(float x, float a, float b, float w) {
	return smoothstep(a, a + w, x) * (1.0 - smoothstep(b - w, b, x));
}

void vertex() {
	wpos = (MODEL_MATRIX * vec4(VERTEX, 1.0)).xyz;
	wnrm = normalize((MODEL_MATRIX * vec4(NORMAL, 0.0)).xyz);
	wuv = UV;
}

float vnoise(vec2 p) {                     // smooth value noise in [0, 1]
	vec2 i = floor(p);
	vec2 q = fract(p);
	q = q * q * (3.0 - 2.0 * q);
	return mix(mix(hash(i), hash(i + vec2(1.0, 0.0)), q.x), mix(hash(i + vec2(0.0, 1.0)), hash(i + vec2(1.0)), q.x), q.y);
}

void fragment() {
	vec3 n = normalize(wnrm);
	float vertical = 1.0 - smoothstep(0.35, 0.65, abs(n.y));
	vec3 t = normalize(cross(vec3(0.0, 1.0, 0.0), n + vec3(1e-4, 0.0, 1e-4)));
	float u = dot(wpos, t);         // along the wall in world space (wall texture, joints)
	float h = wpos.y;
	float plane = hash(vec2(floor(dot(wpos, n) * 0.5 + 0.25), floor(dot(t, vec3(3.1, 0.0, 7.3)) * 4.0)));
	float ub = u;                   // the bays' coordinate
	float bays_here = 1.0;          // 0 outside the wall's whole bays
	if (grid > 0.5) {
		float nb = floor(wuv.x / FACADE_ROW + 1e-4);
		ub = wuv.x - FACADE_ROW * nb - bay;
		bays_here = step(-1e-3, ub) * step(ub, nb * bay + 1e-3);
	}
	vec2 cell = vec2(floor(ub / bay), floor(h / storey));
	vec2 f = vec2(fract(ub / bay), fract(h / storey));
	bool ground = cell.y < 0.5;
	bool shop = ground && shopfront > 0.5 && glazing < 0.5;

	// the opening: window types per wall plane (narrow, wide, ribbon); shop fronts and curtain walls
	float wtype = windows >= 0.0 ? windows : floor(plane * 3.0);
	bool classic = wtype > 2.5;     // type 3: a classic stone facade (tall windows, an arcade below)
	float side = mix(mix(0.22, 0.12, step(1.0, wtype)), 0.03, step(2.0, wtype));
	side = mix(side, 0.03, glazing);
	float bottom = mix(0.30, 0.12, glazing);
	float top = mix(0.80, 0.95, glazing);
	if (classic) { side = 0.27; bottom = 0.22; top = 0.76; }
	if (shop && classic) { side = 0.14; bottom = 0.04; top = 0.80; }
	else if (shop) { side = 0.04; bottom = 0.04; top = 0.78; }
	else if (ground) { bottom = 0.18; top = 0.82; }
	float open = band(f.x, side, 1.0 - side, 0.015) * band(f.y, bottom, top, 0.015);
	open *= vertical * step(0.6, h) * bays_here;

	// depth: the glass sits `depth` behind the wall; where the view through the opening meets
	// its reveal (the sides, the sill, the lintel) instead of the glass, the reveal shows
	vec3 V = normalize(CAMERA_POSITION_WORLD - wpos);
	float vn = max(abs(dot(V, n)), 0.15);
	float depth = mix(0.2, 0.05, glazing);
	vec2 gq = vec2(ub, h) - vec2(dot(V, t), V.y) / vn * depth;
	vec2 gcell = floor(gq / vec2(bay, storey));
	vec2 fg = fract(gq / vec2(bay, storey));
	float seen = step(0.5, 1.0 - length(gcell - cell)) * band(fg.x, side, 1.0 - side, 0.004) * band(fg.y, bottom, top, 0.004);
	float reveal = open * (1.0 - seen);

	// frame (a light border inside the opening, at the glass), mullion, transom
	float fw = 0.035;
	float inner = band(fg.x, side + fw, 1.0 - side - fw, 0.008) * band(fg.y, bottom + fw, top - fw * 1.5, 0.008);
	f = vec2(f.x, f.y) * (1.0 - seen) + fg * seen;      // the glass' own coordinates where it shows
	float frame = open * (1.0 - inner);
	float wide = step(0.5, 1.0 - 2.0 * side);       // wide windows get a central mullion
	float mullion = wide * (1.0 - band(abs(f.x - 0.5), 0.012, 1.0, 0.004));
	float transom = (shop ? 1.0 : step(0.5, glazing)) * (1.0 - band(abs(f.y - (top - 0.16)), 0.01, 1.0, 0.004));
	float bars = open * max(mullion, transom) * inner;
	float glass_mask = inner * (1.0 - max(mullion, transom));

	// glass: one tone per pane (panes are not all set alike), a smooth reflection of the sky
	// brighter towards the bottom of the pane (darker under the lintel), blinds behind some windows
	float r = hash(cell + plane * 13.0);
	float fy = clamp((f.y - bottom) / max(top - bottom, 0.01), 0.0, 1.0);
	vec3 glass = mix(vec3(0.05, 0.065, 0.085), vec3(0.17, 0.21, 0.26), 0.25 + 0.5 * r) * (1.15 - 0.35 * fy) * glass_tint;
	float blinds = step(0.62, hash(cell * 2.3 + plane)) * (1.0 - step(0.5, glazing));
	float drop = mix(0.35, 0.9, hash(cell * 5.7 + 1.0));
	float cover = blinds * step(1.0 - drop, (f.y - bottom) / max(top - bottom, 0.01));
	vec3 blind_col = mix(vec3(0.75, 0.72, 0.64), vec3(0.55, 0.60, 0.62), hash(cell * 3.1));
	glass = mix(glass, blind_col * (0.8 + 0.2 * sin(f.y * 160.0)), cover * 0.85);
	vec3 shop_room = vec3(0.0);             // (its inside, lit at night)
	vec3 room_floor = vec3(0.0);
	float face = 0.0;                       // the room's surface the view meets: 0 back, 1 side, 2 floor, 3 ceiling
	vec3 rh = vec3(0.0);                    // where (along the wall, height, depth behind the glass)
	float shade_in = 1.0;
	if (shop) {                             // the shop inside: a room per bay (interior mapping): the view ray
		// from the glass meets its back wall (ROOM_DEPTH behind), a side wall, the floor or the ceiling
		vec3 dir = vec3(-dot(V, t), -V.y, vn);
		vec3 p0 = vec3(gq, 0.0);
		vec2 lo = vec2(cell.x * bay + 0.02, 0.10);
		vec2 hi = vec2((cell.x + 1.0) * bay - 0.02, top * storey + 0.35);
		float tx = dir.x > 0.0 ? (hi.x - p0.x) / dir.x : (lo.x - p0.x) / min(dir.x, -1e-4);
		float ty = dir.y > 0.0 ? (hi.y - p0.y) / dir.y : (lo.y - p0.y) / min(dir.y, -1e-4);
		float tz = ROOM_DEPTH / dir.z;
		float th = min(tz, min(max(tx, 0.0), max(ty, 0.0)));
		rh = p0 + dir * th;
		face = th == tz ? 0.0 : (th == max(tx, 0.0) ? 1.0 : (dir.y > 0.0 ? 3.0 : 2.0));
		// less light deeper in and into the corners (the light is at the front, under the ceiling)
		vec2 e = min(rh.xy - lo, hi - rh.xy);
		float corner = smoothstep(0.0, 0.5, min(min(e.x, e.y), ROOM_DEPTH - rh.z));
		shade_in = (1.0 - 0.35 * rh.z / ROOM_DEPTH) * (0.7 + 0.3 * corner);
		vec2 iq = rh.xy;                                                   // the back wall's own coordinates
		vec3 room = mix(vec3(0.10, 0.11, 0.12), vec3(0.35, 0.33, 0.28), hash(cell * 1.9 + plane));
		room_floor = room;
		float row = fract(iq.y / 0.42);
		vec2 item = floor(vec2(iq.x / 0.22, iq.y / 0.42));
		vec3 goods = vec3(hash(item + 1.3), hash(item + 7.1), hash(item + 3.7));
		goods = mix(room, mix(vec3(0.45), goods, 0.35), 0.75) * step(0.15, row) * step(0.3, hash(item + 0.7));
		goods *= 0.8 + 0.2 * step(0.5, fract(iq.x / 0.11));                  // (packages, not flat blocks)
		float kind = floor(hash(vec2(cell.x, plane * 7.3 + 2.1)) * 4.0);   // the shop: goods, café, clothes, a konbini
		float shelves = step(0.3, iq.y) * step(iq.y, 2.2);
		if (kind < 0.5) {                                                    // shelves of goods
			room = mix(room, goods, shelves * 0.85);
			room = mix(room, vec3(0.2), shelves * (1.0 - step(0.08, row)));      // the shelf boards
		} else if (kind < 1.5) {                                             // a café: wood, tables, pendant lamps
			room = mix(vec3(0.30, 0.20, 0.12), vec3(0.42, 0.30, 0.18), hash(vec2(floor(iq.x / 0.18), plane)));
			float table = band(iq.y, 0.70, 0.76, 0.01) * step(0.35, fract(iq.x / 1.4)) * step(fract(iq.x / 1.4), 0.85);
			float legs = band(fract(iq.x / 1.4), 0.58, 0.62, 0.01) * step(iq.y, 0.72);
			float chair = band(iq.y, 0.42, 0.46, 0.01) * band(fract(iq.x / 1.4 + 0.35), 0.0, 0.2, 0.01)
				+ band(iq.y, 0.46, 0.9, 0.01) * band(fract(iq.x / 1.4 + 0.35), 0.0, 0.03, 0.005);
			room = mix(room, vec3(0.12, 0.08, 0.05), clamp(table + legs + chair, 0.0, 1.0));
			float lamp = band(iq.y, 2.0, 2.15, 0.02) * band(fract(iq.x / 1.4), 0.5, 0.7, 0.02);
			room += vec3(1.0, 0.7, 0.35) * lamp * 1.5;
			room += vec3(0.9, 0.6, 0.3) * 0.08;                                // warm light
		} else if (kind < 2.5) {                                             // clothes on rails, a white room
			room = vec3(0.62, 0.61, 0.58);
			float x = iq.x / 0.13;
			vec3 cloth = vec3(hash(vec2(floor(x), 3.0)), hash(vec2(floor(x), 5.0)), hash(vec2(floor(x), 9.0)));
			cloth = mix(vec3(0.25), cloth, 0.6) * (0.75 + 0.25 * sin(fract(x) * 3.14));
			float hang = step(0.75, iq.y) * step(iq.y, 1.6 - 0.25 * hash(vec2(floor(x), 1.0)))
				* step(0.25, fract(iq.x / 2.0));
			room = mix(room, cloth, hang * 0.9);
			room = mix(room, vec3(0.3), band(iq.y, 1.6, 1.64, 0.005));              // the rail
		} else {                                                             // a konbini: bright, tall shelves
			room = vec3(0.78, 0.8, 0.8);
			room = mix(room, goods * 1.4 + 0.1, shelves * 0.9);
			room = mix(room, vec3(0.85), shelves * (1.0 - step(0.08, row)));
			room *= 1.25;
		}
		// the other faces: side walls (the goods go on along them), floor tiles, a ceiling with lights
		vec3 base = kind < 0.5 ? room_floor : (kind < 1.5 ? vec3(0.36, 0.25, 0.15) : (kind < 2.5 ? vec3(0.62, 0.61, 0.58) : vec3(0.8, 0.82, 0.82)));
		if (face > 0.5 && face < 1.5) {                                      // a side wall: along it, shelves
			vec2 sq = vec2(rh.z, rh.y);
			float srow = fract(sq.y / 0.42);
			vec2 sitem = floor(vec2(sq.x / 0.22, sq.y / 0.42));
			vec3 sgoods = vec3(hash(sitem + 2.3), hash(sitem + 5.1), hash(sitem + 8.7));
			float on = (kind < 0.5 || kind > 2.5) ? step(0.3, sq.y) * step(sq.y, 2.0) * step(0.6, sq.x) : 0.0;
			room = mix(base * 0.9, mix(vec3(0.45), sgoods, 0.35) * step(0.12, srow), on * 0.85);
			if (kind > 1.5 && kind < 2.5) {                                  // clothes on a rail along the wall
				float xs = sq.x / 0.13;
				vec3 cloth = vec3(hash(vec2(floor(xs), 13.0)), hash(vec2(floor(xs), 15.0)), hash(vec2(floor(xs), 19.0)));
				cloth = mix(vec3(0.25), cloth, 0.6) * (0.75 + 0.25 * sin(fract(xs) * 3.14));
				float hang = step(0.8, sq.y) * step(sq.y, 1.7 - 0.3 * hash(vec2(floor(xs), 2.0))) * step(0.5, sq.x);
				room = mix(room, cloth, hang * 0.9);
				room = mix(room, vec3(0.3), band(sq.y, 1.7, 1.74, 0.005) * step(0.5, sq.x));
			} else if (kind > 0.5 && kind < 1.5) {                           // a café: wainscot, pictures
				room = mix(vec3(0.55, 0.47, 0.38), vec3(0.28, 0.18, 0.10), step(sq.y, 0.95));
				float pic = band(fract(sq.x / 1.5), 0.3, 0.7, 0.01) * band(sq.y, 1.4, 1.9, 0.01);
				room = mix(room, vec3(hash(vec2(floor(sq.x / 1.5), 31.0)), 0.4, 0.35) * 0.6, pic);
			}
		} else if (face > 1.5 && face < 2.5) {                               // the floor
			vec2 fq = vec2(rh.x, rh.z) / (kind > 0.5 && kind < 1.5 ? vec2(0.15, 1.2) : vec2(0.6, 0.6));
			float fj = 1.0 - band(fract(fq.x), 0.03, 0.97, 0.01) * band(fract(fq.y), 0.03, 0.97, 0.01);
			vec3 fl = kind > 0.5 && kind < 1.5 ? vec3(0.32, 0.21, 0.12) * (0.85 + 0.3 * hash(floor(fq))) : vec3(0.62, 0.62, 0.6);
			room = fl * (1.0 - 0.25 * fj) * (0.9 + 0.1 * hash(floor(fq) + 4.0));
		} else if (face > 2.5) {                                             // the ceiling: light panels
			vec2 cq = vec2(rh.x / 1.2, rh.z / 1.8);
			float panel = band(fract(cq.x), 0.3, 0.7, 0.02) * band(fract(cq.y), 0.2, 0.8, 0.02);
			room = mix(vec3(0.75, 0.75, 0.72), vec3(1.6, 1.55, 1.4), panel);
		} else {
			room += vec3(0.9, 0.88, 0.8) * band(iq.y, 2.75, 2.9, 0.02);       // a light strip under the ceiling
		}
		room *= shade_in;
		// posters and notices stuck on the glass (by shop and pane): a sheet low on some panes
		float pane_id = hash(vec2(cell.x * 3.7 + plane, 9.1));
		if (pane_id < 0.45) {
			vec2 c0 = vec2(0.3 + 0.4 * hash(vec2(pane_id, 2.0)), 0.42);
			vec2 sz = vec2(0.09 + 0.06 * hash(vec2(pane_id, 3.0)), 0.13 + 0.05 * hash(vec2(pane_id, 4.0)));
			float sheet = band(f.x, c0.x - sz.x, c0.x + sz.x, 0.004) * band(f.y, c0.y - sz.y, c0.y + sz.y, 0.004);
			vec3 paper = mix(vec3(0.95, 0.94, 0.9), vec3(hash(vec2(pane_id, 5.0)), hash(vec2(pane_id, 6.0)), 0.3 + 0.5 * hash(vec2(pane_id, 7.0))), step(0.5, hash(vec2(pane_id, 8.0))));
			float print_ = step(0.5, fract(f.y * 60.0)) * band(f.x, c0.x - sz.x * 0.7, c0.x + sz.x * 0.7, 0.004) * 0.5;
			room = mix(room, mix(paper, paper * 0.3, print_), sheet * 0.95);
		}
		shop_room = room;
		glass = mix(room * 0.8, glass, 0.45);   // (dimmer than the street in daylight, the glass reflecting it)
	}
	float recess = 1.0 - 0.45 * band(f.y, top - 0.06, top, 0.01);       // the lintel's shadow on the glass

	// wall: storey slab lines, joints (tiles or panels by plane), a lit sill under each window
	float slab = 1.0 - band(f.y, 0.0, 0.035, 0.01) * 0.12;
	float tiles = step(0.5, plane);
	vec2 jg = tiles > 0.5 ? vec2(0.30, 0.10) : vec2(1.5, storey * 0.5);
	vec2 jf = fract(vec2(u, h) / jg);
	float joint = (1.0 - band(jf.x, 0.0, 1.0 - 0.012 / jg.x, 0.004) * band(jf.y, 0.0, 1.0 - 0.012 / jg.y, 0.004));
	float sill = band(f.y, bottom - 0.035, bottom, 0.006) * band(f.x, side - 0.02, 1.0 - side + 0.02, 0.006)
		* (1.0 - step(0.5, glazing)) * vertical * step(0.6, h) * (shop ? 0.0 : 1.0) * bays_here;
	vec3 wall_tint = wall_color;
	float wall_rough = 0.86;
	if (use_tex > 0.5) {                    // the photo's wall (plaster, brick, concrete, tiles), tinted
		vec2 q = vec2(u, h) / tex_scale;
		wall_tint = wall_color * texture(tex_albedo, q).rgb / max(tex_mean, vec3(0.02));
		wall_rough = texture(tex_rough, q).r;
		joint = 0.0;                        // its own joints
	}
	if (siding > 0.5) {                     // lap boards 0.2 m high (a shadow under each lap), panel joints
		float lap = fract(h / 0.2);
		float shade = mix(0.82, 1.0, smoothstep(0.0, 0.18, lap)) * (1.0 - 0.06 * smoothstep(0.85, 1.0, lap));
		float pj = 1.0 - band(fract(u / 3.03), 0.0, 0.996, 0.002) * 0.12;
		wall_tint *= mix(1.0, shade * pj, vertical);
		joint = 0.0;
	}
	vec3 wall = wall_tint * slab * (0.96 + 0.06 * hash(cell * 0.37)) * (1.0 - 0.10 * joint * vertical);
	wall = mix(wall, wall_color * 1.18 + 0.05, sill);
	// houses (no shop front, no bay grid): a small hood (霧除け庇) over each window, a light band
	// standing out a little above the opening and its shadow on the wall just under it
	if (grid < 0.5 && shopfront < 0.5 && glazing < 0.5) {
		float span = band(f.x, side - 0.04, 1.0 - side + 0.04, 0.006) * vertical * step(0.6, h) * bays_here;
		float hood = band(f.y, top + 0.015, top + 0.05, 0.004) * span;
		float shade = band(f.y, top - 0.0, top + 0.015, 0.004) * span;
		wall = mix(wall, vec3(0.86, 0.86, 0.84), hood);
		wall *= 1.0 - 0.35 * shade;
	}
	// weathering (not on curtain walls): rain streaks running down from under the windows' sills,
	// grime near the ground and large soft blotches, all seeded by place
	if (glazing < 0.5) {
		float under = band(f.x, side, 1.0 - side, 0.03) * smoothstep(bottom - 0.5, bottom - 0.04, f.y)
			* step(f.y, bottom) * (1.0 - step(0.5, float(shop))) * bays_here;
		float lines = 0.5 + 0.5 * sin(u * 19.0 + hash(cell) * 6.28) * sin(u * 7.0 + 1.7);
		float streak = under * smoothstep(0.1, 0.8, lines) * (0.5 + 0.5 * hash(cell + 4.2));
		float grime = 1.0 - smoothstep(0.0, 0.9, h);
		float blot = vnoise(vec2(u / 5.0, h / 4.0) + plane * 13.0);
		wall *= (1.0 - 0.3 * streak * vertical) * (1.0 - 0.22 * grime * vertical) * (0.9 + 0.16 * blot);
	}
	// the shop fascia (sign band) over the shop front, coloured per wall plane
	float fascia = (shop && !classic) ? band(f.y, 0.82, 0.97, 0.01) * vertical : 0.0;
	vec3 sign_col = vec3(hash(vec2(plane, 1.0)), hash(vec2(plane, 2.0)), hash(vec2(plane, 3.0)));
	sign_col = mix(vec3(0.85), sign_col, 0.75);
	wall = mix(wall, sign_col, fascia);
	// its lettering: a shop's name of 3-6 glyph-like characters centred in the bay (strokes on a
	// 3 x 3 grid per character, seeded by the shop), white or dark against the band
	if (fascia > 0.01) {
		float shop_id = hash(vec2(cell.x, plane * 7.3 + 2.1));
		float nch = 3.0 + floor(hash(vec2(shop_id, 4.4)) * 4.0);
		float cw = 0.34;
		float x = (f.x - 0.5) * bay / cw + nch * 0.5;          // characters across the bay's middle
		float y = (f.y - 0.835) / 0.12;                         // 0..1 up the band's letter height
		float ci = floor(x);
		vec2 g = vec2(fract(x), y) * 3.0;
		vec2 gc = floor(g);
		vec2 gf = fract(g);
		float on_h = step(0.5, hash(vec2(ci * 3.1 + gc.y, shop_id * 17.0 + 1.0)));   // a stroke along this row
		float on_v = step(0.55, hash(vec2(ci * 5.7 + gc.x, shop_id * 23.0 + 2.0)));  // down this column
		float stroke = max(on_h * band(gf.y, 0.38, 0.62, 0.05), on_v * band(gf.x, 0.38, 0.62, 0.05));
		float inside = step(0.0, x) * step(x, nch) * step(0.0, y) * step(y, 1.0)
			* band(fract(x), 0.12, 0.88, 0.02);
		float letter = stroke * inside * fascia;
		vec3 ink = dot(sign_col, vec3(0.3, 0.6, 0.1)) > 0.55 ? vec3(0.08) : vec3(0.95);
		wall = mix(wall, ink, letter);
	}

	vec3 frame_col = mix(vec3(0.82, 0.82, 0.80), vec3(0.16, 0.17, 0.18), step(0.55, hash(vec2(plane, 9.0))));
	vec3 col = wall;
	col = mix(col, frame_col, (frame + bars) * seen);
	col = mix(col, glass * recess, glass_mask * open * seen);
	col = mix(col, wall_tint * 0.55, reveal);             // the reveal, in the wall's shade
	ALBEDO = col;
	if (use_tex > 0.5 && use_normal > 0.5) {    // the photo's relief on the wall (not in the openings)
		vec3 nm = texture(tex_normal, vec2(u, h) / tex_scale).xyz * 2.0 - 1.0;
		vec3 wn = normalize(t * nm.x * normal_strength - vec3(0.0, 1.0, 0.0) * nm.y * normal_strength
			+ n * max(nm.z, 0.1));
		vec3 nv = normalize((VIEW_MATRIX * vec4(normalize(mix(n, wn, vertical * (1.0 - open))), 0.0)).xyz);
		NORMAL = FRONT_FACING ? nv : -nv;
	}
	float on = step(1.0 - lit * 0.45, hash(cell * 1.7 + floor(t.xz * 3.0 + 0.5) + 3.1));
	if (shop) { on = step(0.2, lit); }
	// each lit window its own light: warm (homes) or cool white (offices, fluorescent), dimmer or
	// brighter, brighter towards the ceiling (a lamp in the room), some behind a drawn curtain
	vec2 wid = cell * 1.7 + floor(t.xz * 3.0 + 0.5);
	vec3 tint = mix(vec3(1.0, 0.74, 0.46), vec3(0.86, 0.93, 1.0), step(0.55, hash(wid + 11.3)));
	float level = 0.12 + 0.22 * hash(wid + 17.9);
	level *= mix(1.0, 0.45, step(0.75, hash(wid + 23.1)));             // a curtain
	level *= 0.75 + 0.5 * fract(h / storey);                           // the ceiling light
	if (shop) { tint = shop_room * 1.0 + vec3(0.03); level = 0.55; }    // its inside, lit (not a white pane)
	EMISSION = glass_mask * open * on * tint * level * lit + fascia * sign_col * 0.25 * lit;
	float g = glass_mask * open * (1.0 - cover);
	ROUGHNESS = mix(mix(wall_rough, 0.5, frame + bars), 0.06, g);
	METALLIC = mix(mix(0.0, 0.3, frame + bars), 0.5, g);
	SPECULAR = mix(0.35, 0.75, g);
}
