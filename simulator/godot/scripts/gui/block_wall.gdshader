// Concrete block walls (ブロック塀) in front of the houses (GUI only, world_view.gd): 0.4 x 0.2 m
// blocks in a running bond on the upright faces, recessed mortar joints, a little tone per block
// and grime towards the ground; the tops plain (the coping).
shader_type spatial;

uniform vec3 base_color : source_color = vec3(0.5, 0.49, 0.46);

varying vec3 wpos;
varying vec3 wnrm;

float hash(vec2 p) { return fract(sin(dot(p, vec2(127.1, 311.7))) * 43758.5453); }

void vertex() {
	wpos = (MODEL_MATRIX * vec4(VERTEX, 1.0)).xyz;
	wnrm = normalize((MODEL_MATRIX * vec4(NORMAL, 0.0)).xyz);
}

void fragment() {
	float upright = 1.0 - step(0.5, abs(wnrm.y));
	float u = abs(wnrm.x) > abs(wnrm.z) ? wpos.z : wpos.x;
	vec2 p = vec2(u / 0.4, (wpos.y - 0.15) / 0.2);
	p.x += 0.5 * mod(floor(p.y), 2.0);
	vec2 c = floor(p);
	vec2 f = fract(p);
	float joint = 1.0 - step(0.025, f.x) * step(f.x, 0.975) * step(0.05, f.y) * step(f.y, 0.95);
	float tone = 0.9 + 0.16 * hash(c);
	float grime = 1.0 - smoothstep(0.15, 0.6, wpos.y);
	vec3 col = base_color * tone * (1.0 - 0.18 * grime);
	col = mix(col, base_color * 0.62, joint * upright);
	ALBEDO = mix(base_color * 1.05, col, upright);
	ROUGHNESS = 0.9;
}
