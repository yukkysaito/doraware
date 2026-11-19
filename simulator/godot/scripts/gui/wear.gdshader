// Wheel paths on the road lanes (GUI only, world_view.gd): darker, smoother asphalt where the
// tyres run, faded at the strip's edges (UV v across 0..1) and varying along it (UV u: metres).
shader_type spatial;
render_mode blend_mix, depth_draw_never, cull_back;

uniform vec3 base_color : source_color = vec3(0.05, 0.05, 0.055);
uniform float strength = 0.32;
uniform float wet = 0.0;                   // rain: the wheel paths shine

float hash(float x) {
	return fract(sin(x * 127.1) * 43758.5453);
}

float noise1(float x) {
	float i = floor(x);
	float f = fract(x);
	f = f * f * (3.0 - 2.0 * f);
	return mix(hash(i), hash(i + 1.0), f);
}

void fragment() {
	float across = smoothstep(0.0, 0.45, UV.y) * smoothstep(1.0, 0.55, UV.y);
	float along = 0.55 + 0.45 * noise1(UV.x / 7.0) * (0.7 + 0.3 * noise1(UV.x / 1.3 + 31.0));
	ALBEDO = base_color;
	ALPHA = strength * across * along;
	ROUGHNESS = mix(0.62, 0.15, wet);      // (polished by the tyres; wet: a sheen)
	SPECULAR = 0.4;
}
