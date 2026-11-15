// Shop signs and stop signs (GUI only, world_view.gd _sign): the board's colour, lit a little,
// with lettering on its upright faces: glyph-like strokes (a few bars per character on a 3 x 3
// grid, seeded by position) in columns, light on a dark board and dark on a light one.
shader_type spatial;

uniform vec3 board : source_color = vec3(0.8);
uniform float glyph = 0.36;          // [m] character size

varying vec3 wpos;
varying vec3 wnrm;

float hash(vec2 p) { return fract(sin(dot(p, vec2(127.1, 311.7))) * 43758.5453); }
float bar(float x, float a, float b) { return step(a, x) * step(x, b); }

void vertex() {
	wpos = (MODEL_MATRIX * vec4(VERTEX, 1.0)).xyz;
	wnrm = normalize((MODEL_MATRIX * vec4(NORMAL, 0.0)).xyz);
}

void fragment() {
	float upright = 1.0 - step(0.5, abs(wnrm.y));
	vec2 p = vec2(abs(wnrm.x) > abs(wnrm.z) ? wpos.z : wpos.x, wpos.y) / glyph;
	vec2 c = floor(p);
	vec2 q = fract(p);
	float ink = 0.0;
	if (q.x > 0.16 && q.x < 0.84 && q.y > 0.12 && q.y < 0.88 && hash(c + 0.5) > 0.12) {
		vec2 g = (q - vec2(0.16, 0.12)) / vec2(0.68, 0.76);   // the character's box
		for (int k = 0; k < 3; k++) {
			float fk = (float(k) + 0.5) / 3.0;
			float hk = hash(c * 3.1 + float(k));
			float vk = hash(c * 5.7 + float(k) + 9.0);
			float h0 = hash(c * 1.3 + float(k) * 4.0) * 0.5;
			ink = max(ink, step(0.45, hk) * bar(g.y, fk - 0.06, fk + 0.06) * bar(g.x, h0, h0 + 0.5 + 0.5 * hk));
			ink = max(ink, step(0.5, vk) * bar(g.x, fk - 0.06, fk + 0.06) * bar(g.y, h0 * 0.6, 1.0 - h0 * 0.4));
		}
	}
	float lum = dot(board, vec3(0.3, 0.59, 0.11));
	vec3 letters = lum > 0.55 ? vec3(0.08, 0.08, 0.10) : vec3(0.96, 0.96, 0.94);
	vec3 col = mix(board, letters, ink * upright);
	ALBEDO = col;
	EMISSION = col * 0.35;
	ROUGHNESS = 0.4;
}
