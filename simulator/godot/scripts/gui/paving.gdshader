// Paving of sidewalks and plazas (GUI only, world_view.gd): interlocking blocks in a
// running bond, laid in world space, with grout lines and a little colour variation
// per block. Static: the same pattern in every run.
shader_type spatial;
render_mode cull_disabled;   // PLATEAU kerbs share the sidewalk material and are double sided

uniform vec3 base_color : source_color = vec3(0.6);
uniform vec2 block = vec2(0.30, 0.15);      // [m]
uniform float grout = 0.010;               // [m]
uniform float wet = 0.0;                   // rain: darker and glossy
uniform float use_tex = 0.0;               // photo texture (world_view.gd textures): tinted to base_color
uniform sampler2D tex_albedo : source_color, filter_linear_mipmap_anisotropic, repeat_enable;
uniform sampler2D tex_rough : filter_linear_mipmap_anisotropic, repeat_enable;
uniform float tex_scale = 2.0;             // [m] per tile
uniform vec3 tex_mean = vec3(0.5);         // its mean colour (linear)
uniform sampler2D tex_normal : hint_normal, filter_linear_mipmap_anisotropic, repeat_enable;   // OpenGL (+Y up)
uniform float use_normal = 0.0;            // 1: the photo's normal map lights its relief
uniform float normal_strength = 1.0;

varying vec3 wpos;

float hash(vec2 p) {
	return fract(sin(dot(p, vec2(127.1, 311.7))) * 43758.5453);
}

float vnoise(vec2 p) {                     // smooth value noise in [0, 1]
	vec2 i = floor(p);
	vec2 f = fract(p);
	f = f * f * (3.0 - 2.0 * f);
	return mix(mix(hash(i), hash(i + vec2(1.0, 0.0)), f.x), mix(hash(i + vec2(0.0, 1.0)), hash(i + vec2(1.0)), f.x), f.y);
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
	float rough = mix(0.88, 0.95, line);
	vec3 a = mix(col, base_color * 0.5, line);
	if (use_tex > 0.5) {                    // the photo's pavers, at the generated colour
		vec2 q = wpos.xz / tex_scale;
		a = base_color * texture(tex_albedo, q).rgb / max(tex_mean, vec3(0.02));
		rough = texture(tex_rough, q).r;
		if (use_normal > 0.5) {
			vec3 nm = texture(tex_normal, q).xyz * 2.0 - 1.0;
			vec3 wn = normalize(vec3(nm.x * normal_strength, nm.z, -nm.y * normal_strength));
			NORMAL = normalize((VIEW_MATRIX * vec4(wn, 0.0)).xyz);
		}
	}
	if (use_tex > 0.5) {                    // bands of darker, warmer blocks along the photo tile's joints:
		vec2 tq = fract(wpos.xz / tex_scale);   // a grid of 2 m squares, as Japanese sidewalks often have
		float bandx = step(tq.x, 0.125);
		float bandz = step(tq.y, 0.125);
		a *= mix(vec3(1.0), vec3(0.74, 0.66, 0.6), max(bandx, bandz));
	}
	// weathering that reads from afar (the blocks' own pattern blurs away with distance): soft
	// stains of a few metres and patches of under a metre, a little warmer where darker
	float w = 0.62 * vnoise(wpos.xz / 3.1) + 0.38 * vnoise(wpos.xz / 0.83 + 17.0);
	a *= mix(vec3(1.07), vec3(0.84, 0.81, 0.78), smoothstep(0.25, 0.85, w));
	ALBEDO = a * mix(1.0, 0.6, wet);
	ROUGHNESS = mix(rough, 0.22, wet);
}
