// Flat roofs (GUI only, world_view.gd): weathered concrete in world space, the same in every
// run. Pavers on a 1.5 m grid with dark joints, large-scale grime and water stains (the low
// spots where rain stood), a fine grain. `wet` (rain): darker, glossy.
shader_type spatial;
render_mode cull_disabled;

uniform vec3 base_color : source_color = vec3(0.42);
uniform float wet = 0.0;

varying vec3 wpos;

float hash(vec2 p) {
	return fract(sin(dot(p, vec2(127.1, 311.7))) * 43758.5453);
}

float vnoise(vec2 p) {
	vec2 i = floor(p);
	vec2 f = fract(p);
	vec2 u = f * f * (3.0 - 2.0 * f);
	return mix(mix(hash(i), hash(i + vec2(1.0, 0.0)), u.x), mix(hash(i + vec2(0.0, 1.0)), hash(i + vec2(1.0)), u.x), u.y);
}

float fbm(vec2 p) {
	float v = 0.0;
	float a = 0.5;
	for (int k = 0; k < 4; k++) {
		v += a * vnoise(p);
		p *= 2.07;
		a *= 0.5;
	}
	return v;
}

void vertex() {
	wpos = (MODEL_MATRIX * vec4(VERTEX, 1.0)).xyz;
}

void fragment() {
	vec2 p = wpos.xz;
	vec2 cell = p / 1.5;
	vec2 g = abs(fract(cell) - 0.5);
	float joint = 1.0 - smoothstep(0.47, 0.49, max(g.x, g.y));     // 0 on the joints
	float tone = 0.9 + 0.2 * hash(floor(cell));                      // paver to paver
	float grime = fbm(p * 0.08);                                     // large-scale dirt
	float stain = smoothstep(0.55, 0.75, fbm(p * 0.25 + 31.0));       // water stains
	float grain = 0.92 + 0.08 * hash(floor(p * 25.0));
	vec3 c = base_color * tone * grain * mix(1.0, 0.62, grime * 0.8) * mix(1.0, 0.75, stain);
	c *= mix(0.55, 1.0, joint);
	ALBEDO = c * mix(1.0, 0.65, wet);
	ROUGHNESS = mix(0.92, 0.25, wet);
}
