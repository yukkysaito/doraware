// A vending machine's display (GUI only, world_view.gd): three rows of drink samples (cans and
// bottles in many colours, seeded by position) on a white back, a price button under each, behind
// glass; lit a little by day, brightly at night (`lit`), as Japanese vending machines are.
shader_type spatial;

uniform float lit = 0.0;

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
	float v = fract((wpos.y + 0.05) / 0.217);            // three rows over the 0.65 m display
	float row = floor((wpos.y + 0.05) / 0.217);
	float col_i = floor(u / 0.085);
	float x = fract(u / 0.085);
	vec3 back = vec3(0.92, 0.93, 0.95);
	float can = step(0.18, x) * step(x, 0.82) * step(0.28, v) * step(v, 0.9);
	float tall = step(0.5, hash(vec2(col_i, row + 7.0)));                     // a bottle: taller, a cap
	can *= tall > 0.5 ? 1.0 : step(v, 0.78);
	vec3 drink = vec3(hash(vec2(col_i, row)), hash(vec2(col_i, row + 3.1)), hash(vec2(col_i, row + 5.7)));
	drink = mix(vec3(0.5), drink, 0.85);
	float label = step(0.45, v) * step(v, 0.62) * can;                       // a light label band
	vec3 c = mix(back, drink, can);
	c = mix(c, vec3(0.95), label * 0.7);
	float button = step(0.3, x) * step(x, 0.7) * step(0.08, v) * step(v, 0.18);   // its price button
	c = mix(c, vec3(0.15, 0.45, 0.9), button);
	ALBEDO = mix(vec3(0.5), c, upright);
	EMISSION = c * upright * mix(0.35, 1.6, lit);
	ROUGHNESS = 0.15;                                     // (behind glass)
	SPECULAR = 0.6;
}
