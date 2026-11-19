// Leaves on a clipped hedge (GUI only, world_view.gd _hedge_clumps): small cards over its box,
// each cut into pointed leaves (one per cell, at a random angle and tilt), lit through.
shader_type spatial;
render_mode cull_disabled;

uniform vec3 base_color : source_color = vec3(0.06, 0.16, 0.04);
uniform float azalea = 0.35;           // share of the hedge runs in bloom (hedge.gdshader: the same runs)
uniform float leaves = 6.0;            // leaves across a card (a 0.35 m card: about 6 cm leaves)

// an integer hash of a cell and a salt: the same in the depth prepass and the colour pass (a sin()
// hash differed between them, and leaves cut in one but not the other came out black)
float hash(vec2 c, uint salt) {
	uvec2 q = uvec2(ivec2(c) + ivec2(32768));
	uint h = q.x * 1597334677u ^ q.y * 3812015801u ^ salt * 2654435761u;
	h ^= h >> 15u; h *= 2246822519u; h ^= h >> 13u; h *= 3266489917u; h ^= h >> 16u;
	return float(h >> 8u) / 16777216.0;
}

varying vec3 wpos;

void vertex() {
	wpos = (MODEL_MATRIX * vec4(VERTEX, 1.0)).xyz;
}

float whash(vec3 p) { return fract(sin(dot(p, vec3(12.9898, 78.233, 37.719))) * 43758.5453); }

void fragment() {
	vec2 q = UV * leaves;
	vec2 c = floor(q);
	float best = 1e3;
	float shade = 1.0;
	vec2 tilt = vec2(0.0);
	for (int dx = -1; dx <= 1; dx++) {
		for (int dy = -1; dy <= 1; dy++) {
			vec2 cc = c + vec2(float(dx), float(dy));
			vec2 o = vec2(hash(cc, 1u), hash(cc, 2u)) * 0.8 + 0.1;
			float a = hash(cc, 3u) * 6.2832;
			vec2 d = q - cc - o;
			d = vec2(cos(a) * d.x + sin(a) * d.y, -sin(a) * d.x + cos(a) * d.y);
			float e = length(d / vec2(0.5, 0.26 * clamp(1.0 - 0.9 * d.x / 0.5, 0.15, 1.3)));
			if (e < best) {
				best = e;
				shade = 0.7 + 0.55 * hash(cc, 4u);
				tilt = vec2(hash(cc, 5u), hash(cc, 6u)) - 0.5;
			}
		}
	}
	float edge = length(UV - 0.5) * 2.0;
	if (best > 1.0 - 0.4 * edge * edge) { discard; }
	if (!FRONT_FACING) { NORMAL = -NORMAL; }
	NORMAL = normalize(NORMAL + (TANGENT * tilt.x + BINORMAL * tilt.y) * 1.2);
	ALBEDO = base_color * 1.5 * shade * vec3(1.0 + 0.15 * tilt.x, 1.0, 1.0 - 0.1 * tilt.x);
	float run = whash(floor(wpos * vec3(0.125, 0.0, 0.125)) + vec3(3.0, 0.0, 7.0));   // (as hedge.gdshader)
	if (run < azalea && shade > 1.02) {                // azaleas in bloom: some "leaves" are flowers
		vec3 tone = run < azalea * 0.4 ? vec3(0.92, 0.35, 0.6) : (run < azalea * 0.75 ? vec3(0.78, 0.12, 0.42) : vec3(0.95, 0.94, 0.92));
		ALBEDO = tone * (0.8 + 0.3 * (shade - 1.0) * 4.0);
	}
	ROUGHNESS = 0.5;
	SPECULAR = 0.3;
	BACKLIGHT = base_color * 0.5;
}
