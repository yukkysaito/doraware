// Road markings (GUI only, world_view.gd): paint worn in world space, the same in every run.
// Patches where the traffic wore it thin show the asphalt through (large-scale wear), a fine
// speckle of chipped paint all over, and slight tone variation. `wet` (rain): darker, glossy.
shader_type spatial;
render_mode cull_disabled;

uniform vec3 base_color : source_color = vec3(0.85);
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
		p *= 2.03;
		a *= 0.5;
	}
	return v;
}

void vertex() {
	wpos = (MODEL_MATRIX * vec4(VERTEX, 1.0)).xyz;
}

void fragment() {
	vec2 p = wpos.xz;
	float wear = smoothstep(0.52, 0.72, fbm(p * 0.9 + 17.0));          // worn thin in patches
	float chip = step(0.86, hash(floor(p * 60.0)));                     // fine chipped specks
	float worn = clamp(wear * 0.75 + chip * 0.6, 0.0, 0.85);
	vec3 asphalt = vec3(0.07, 0.07, 0.072);
	vec3 paint = base_color * (0.92 + 0.08 * vnoise(p * 3.0));
	vec3 c = mix(paint, asphalt, worn);
	ALBEDO = c * mix(1.0, 0.7, wet);
	ROUGHNESS = mix(mix(0.62, 0.9, worn), 0.2, wet);
	SPECULAR = mix(0.5, 0.7, wet);
}
