// Paving of sidewalks and plazas (GUI only, world_view.gd): interlocking blocks in a
// running bond, laid in world space, with grout lines and a little colour variation
// per block. Static: the same pattern in every run.
shader_type spatial;
render_mode cull_disabled;   // PLATEAU kerbs share the sidewalk material and are double sided

uniform vec3 base_color : source_color = vec3(0.6);
uniform vec2 block = vec2(0.30, 0.15);      // [m]
uniform float grout = 0.010;               // [m]
uniform float wet = 0.0;                   // rain: darker and glossy

varying vec3 wpos;

float hash(vec2 p) {
	return fract(sin(dot(p, vec2(127.1, 311.7))) * 43758.5453);
}

void vertex() {
	wpos = (MODEL_MATRIX * vec4(VERTEX, 1.0)).xyz;
}

void fragment() {
	vec2 p = wpos.xz / block;
	p.x += 0.5 * step(1.0, mod(floor(p.y), 2.0));
	vec2 c = floor(p);
	vec2 f = fract(p);
	vec2 g = grout / block;
	float line = 1.0 - step(g.x, f.x) * step(g.y, f.y);
	float r = hash(c);
	vec3 col = base_color * (0.86 + 0.24 * r);
	ALBEDO = mix(col, base_color * 0.5, line) * mix(1.0, 0.6, wet);
	ROUGHNESS = mix(mix(0.88, 0.95, line), 0.22, wet);
}
