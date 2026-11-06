// Procedural facade for buildings without a photo texture (GUI only).
// Floors and window bays are generated in world space on vertical faces:
// storey height ~3.2 m, bays ~3 m, a recessed glass band per storey with a
// little variation per window. Horizontal faces keep the plain wall colour.
shader_type spatial;
render_mode cull_disabled;   // PLATEAU wall orientation is not reliable (the glTF material is double sided)

uniform vec3 wall_color : source_color = vec3(0.8);
uniform float storey = 3.2;      // [m]
uniform float bay = 3.0;         // [m]
uniform float glazing = 0.0;     // 0: punched windows, 1: a glass curtain wall with mullions
uniform float lit = 0.0;         // night: share of the windows lit from inside

varying vec3 wpos;
varying vec3 wnrm;

float hash(vec2 p) {
	return fract(sin(dot(p, vec2(127.1, 311.7))) * 43758.5453);
}

void vertex() {
	wpos = (MODEL_MATRIX * vec4(VERTEX, 1.0)).xyz;
	wnrm = normalize((MODEL_MATRIX * vec4(NORMAL, 0.0)).xyz);
}

void fragment() {
	vec3 n = normalize(wnrm);
	float vertical = 1.0 - smoothstep(0.35, 0.65, abs(n.y));
	vec3 t = normalize(cross(vec3(0.0, 1.0, 0.0), n + vec3(1e-4, 0.0, 1e-4)));
	float u = dot(wpos, t);
	float h = wpos.y;
	vec2 cell = vec2(floor(u / bay), floor(h / storey));
	vec2 f = vec2(fract(u / bay), fract(h / storey));
	// window opening with a soft frame; the ground floor gets taller shop windows
	float top = cell.y < 0.5 ? 0.85 : mix(0.78, 0.95, glazing);
	float bottom = cell.y < 0.5 ? 0.12 : mix(0.32, 0.12, glazing);
	float side = mix(0.16, 0.03, glazing);
	float win = smoothstep(side, side + 0.03, f.x) * (1.0 - smoothstep(1.0 - side - 0.03, 1.0 - side, f.x))
		* smoothstep(bottom, bottom + 0.03, f.y) * (1.0 - smoothstep(top, top + 0.03, f.y));
	win *= vertical * step(0.6, h);
	float r = hash(cell + floor(t.xz * 7.0));
	vec3 glass = mix(vec3(0.045, 0.06, 0.08), vec3(0.20, 0.25, 0.30), r * r);
	float band = smoothstep(0.0, 0.04, f.y) * (1.0 - smoothstep(0.96, 1.0, f.y));   // floor slab lines
	vec3 wall = wall_color * mix(0.88, 1.0, band) * (0.96 + 0.06 * hash(cell * 0.37));
	ALBEDO = mix(wall, glass, win);
	float on = step(1.0 - lit * 0.45, hash(cell * 1.7 + floor(t.xz * 3.0) + 3.1));
	EMISSION = win * on * vec3(1.0, 0.82, 0.55) * 0.45 * lit;
	ROUGHNESS = mix(0.86, 0.08, win);
	METALLIC = mix(0.0, 0.5, win);
	SPECULAR = mix(0.35, 0.7, win);
}
