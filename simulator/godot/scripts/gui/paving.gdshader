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
	float rough = mix(0.88, 0.95, line);
	vec3 a = mix(col, base_color * 0.5, line);
	if (use_tex > 0.5) {                    // the photo's pavers, at the generated colour
		vec2 q = wpos.xz / tex_scale;
		a = base_color * texture(tex_albedo, q).rgb / max(tex_mean, vec3(0.02));
		rough = texture(tex_rough, q).r;
	}
	ALBEDO = a * mix(1.0, 0.6, wet);
	ROUGHNESS = mix(rough, 0.22, wet);
}
