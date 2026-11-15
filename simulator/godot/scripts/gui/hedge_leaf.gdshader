// Leaves on a clipped hedge (GUI only, world_view.gd _hedge_clumps): small cards over its box,
// each cut into pointed leaves (one per cell, at a random angle and tilt), lit through.
shader_type spatial;
render_mode cull_disabled;

uniform vec3 base_color : source_color = vec3(0.06, 0.16, 0.04);
uniform float leaves = 6.0;            // leaves across a card (a 0.35 m card: about 6 cm leaves)

float hash(vec2 p) { return fract(sin(dot(p, vec2(127.1, 311.7))) * 43758.5453); }

void fragment() {
	vec2 q = UV * leaves;
	vec2 c = floor(q);
	float best = 1e3;
	float shade = 1.0;
	vec2 tilt = vec2(0.0);
	for (int dx = -1; dx <= 1; dx++) {
		for (int dy = -1; dy <= 1; dy++) {
			vec2 cc = c + vec2(float(dx), float(dy));
			vec2 o = vec2(hash(cc), hash(cc + 7.3)) * 0.8 + 0.1;
			float a = hash(cc + 3.1) * 6.2832;
			vec2 d = q - cc - o;
			d = vec2(cos(a) * d.x + sin(a) * d.y, -sin(a) * d.x + cos(a) * d.y);
			float e = length(d / vec2(0.5, 0.26 * clamp(1.0 - 0.9 * d.x / 0.5, 0.15, 1.3)));
			if (e < best) {
				best = e;
				shade = 0.7 + 0.55 * hash(cc + 11.0);
				tilt = vec2(hash(cc + 5.7), hash(cc + 9.1)) - 0.5;
			}
		}
	}
	float edge = length(UV - 0.5) * 2.0;
	if (best > 1.0 - 0.4 * edge * edge) { discard; }
	if (!FRONT_FACING) { NORMAL = -NORMAL; }
	NORMAL = normalize(NORMAL + (TANGENT * tilt.x + BINORMAL * tilt.y) * 1.2);
	ALBEDO = base_color * 1.5 * shade * vec3(1.0 + 0.15 * tilt.x, 1.0, 1.0 - 0.1 * tilt.x);
	ROUGHNESS = 0.5;
	SPECULAR = 0.3;
	BACKLIGHT = base_color * 0.5;
}
