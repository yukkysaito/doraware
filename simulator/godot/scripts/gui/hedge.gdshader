// Clipped hedges (GUI only, world_view.gd, material ground_hedge): leaf clumps and single
// leaves in world space, the surface normal disturbed by them, lighter on the top.
shader_type spatial;

uniform vec3 base_color : source_color = vec3(0.06, 0.16, 0.04);

varying vec3 wpos;
varying vec3 wnrm;

float hash(vec3 p) { return fract(sin(dot(p, vec3(12.9898, 78.233, 37.719))) * 43758.5453); }
float vnoise(vec3 p) {
	vec3 i = floor(p);
	vec3 f = fract(p);
	f = f * f * (3.0 - 2.0 * f);
	return mix(mix(mix(hash(i), hash(i + vec3(1, 0, 0)), f.x), mix(hash(i + vec3(0, 1, 0)), hash(i + vec3(1, 1, 0)), f.x), f.y),
		mix(mix(hash(i + vec3(0, 0, 1)), hash(i + vec3(1, 0, 1)), f.x), mix(hash(i + vec3(0, 1, 1)), hash(i + vec3(1, 1, 1)), f.x), f.y), f.z);
}

void vertex() {
	wpos = (MODEL_MATRIX * vec4(VERTEX, 1.0)).xyz;
	wnrm = normalize((MODEL_MATRIX * vec4(NORMAL, 0.0)).xyz);
}

void fragment() {
	float clump = vnoise(wpos * 3.0) * 0.6 + vnoise(wpos * 9.0) * 0.4;
	float leaf = vnoise(wpos * 45.0);
	float gap = smoothstep(0.35, 0.15, vnoise(wpos * 14.0));       // dark gaps between the clumps
	float top = smoothstep(0.5, 0.9, wnrm.y);
	ALBEDO = base_color * (0.35 + 0.65 * clump) * (0.75 + 0.4 * leaf) * (1.0 + 0.12 * top) * (1.0 - 0.6 * gap);
	NORMAL = normalize(NORMAL + (vec3(vnoise(wpos * 7.0), vnoise(wpos * 7.0 + 7.1), vnoise(wpos * 7.0 + 3.3)) - 0.5) * 1.1);
	ROUGHNESS = 0.85;
	SPECULAR = 0.25;
	BACKLIGHT = base_color * 0.3;
}
