// Asphalt of carriageways and parking lots (GUI only, world_view.gd): laid in world
// space, the same in every run. Fine aggregate, large-scale tone variation (newer and
// older stretches), rectangular repair patches with darker sealed seams, thin cracks,
// oil stains and round manhole covers on a coarse grid. `wet` (rain): darker, glossy.
// The markings are their own meshes above it.
shader_type spatial;
render_mode cull_disabled;   // PLATEAU road surfaces may be double sided like their glTF material

uniform vec3 base_color : source_color = vec3(0.06);
uniform float wet = 0.0;
uniform float use_tex = 0.0;               // photo texture (world_view.gd textures): tinted to base_color
uniform sampler2D tex_albedo : source_color, filter_linear_mipmap_anisotropic, repeat_enable;
uniform sampler2D tex_rough : filter_linear_mipmap_anisotropic, repeat_enable;
uniform float tex_scale = 2.0;             // [m] per tile
uniform vec3 tex_mean = vec3(0.5);         // its mean colour (linear)
uniform sampler2D tex_normal : hint_normal, filter_linear_mipmap_anisotropic, repeat_enable;   // OpenGL (+Y up)
uniform float use_normal = 0.0;            // 1: the photo's normal map lights its relief
uniform float normal_strength = 0.8;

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
	float s = 0.0;
	float a = 0.5;
	for (int k = 0; k < 4; k++) {
		s += a * vnoise(p);
		p *= 2.03;
		a *= 0.5;
	}
	return s;
}


// The photo's normal map on a horizontal surface (u along world +X, the image's up along -Z).
vec3 ground_normal(vec2 q, float strength) {
	vec3 nm = texture(tex_normal, q).xyz * 2.0 - 1.0;
	return normalize(vec3(nm.x * strength, nm.z, -nm.y * strength));
}

void vertex() {
	wpos = (MODEL_MATRIX * vec4(VERTEX, 1.0)).xyz;
}

void fragment() {
	vec2 p = wpos.xz;
	vec3 col = base_color;
	float grain = hash(floor(p * 40.0));
	float photo_rough = 0.86;
	if (use_tex > 0.5) {                    // the photo's aggregate, at the generated colour
		vec3 t = texture(tex_albedo, p / tex_scale).rgb;
		col = base_color * t / max(tex_mean, vec3(0.02));
		photo_rough = texture(tex_rough, p / tex_scale).r;
		if (use_normal > 0.5) {
			NORMAL = normalize((VIEW_MATRIX * vec4(ground_normal(p / tex_scale, normal_strength * (1.0 - 0.6 * wet)), 0.0)).xyz);
		}
	} else {                                // aggregate: fine speckle and grain
		col *= 0.72 + 0.62 * grain * grain;
	}
	// stretches of newer (darker) and older (greyer) surface
	float age = fbm(p * 0.035);
	col = mix(col * 0.75, col * 1.6 + vec3(0.02), smoothstep(0.3, 0.8, age));
	// repair patches: some cells of a 6 m grid, a rectangle inside, darker with a sealed seam
	vec2 cell = floor(p / 6.0);
	vec2 f = fract(p / 6.0);
	float pick = hash(cell + 7.0);
	vec2 lo = vec2(hash(cell + 1.0), hash(cell + 2.0)) * 0.35 + 0.05;
	vec2 hi = lo + vec2(hash(cell + 3.0), hash(cell + 4.0)) * 0.45 + 0.15;
	float inside = step(lo.x, f.x) * step(f.x, hi.x) * step(lo.y, f.y) * step(f.y, hi.y);
	float edge = inside * (1.0 - step(lo.x + 0.006, f.x) * step(f.x, hi.x - 0.006)
		* step(lo.y + 0.006, f.y) * step(f.y, hi.y - 0.006));
	float patch = step(0.86, pick) * inside;
	// (the same aggregate, newer and darker or older and greyer: not a flat colour)
	col = mix(col, col * mix(0.62, 1.3, step(0.93, pick)) * (0.92 + 0.16 * hash(cell + 8.0)), patch);
	col = mix(col, vec3(0.02), step(0.86, pick) * edge * 0.8);
	// thin cracks: where a warped noise crosses its middle, only in older stretches
	float c = fbm(p * 0.6 + vec2(fbm(p * 0.2) * 4.0));
	float crack = (1.0 - smoothstep(0.0, 0.012, abs(c - 0.5))) * smoothstep(0.55, 0.8, age) * step(0.4, fbm(p * 0.1));
	col *= 1.0 - 0.7 * crack;
	// oil stains
	float oil = smoothstep(0.62, 0.8, fbm(p * 0.25 + 31.0)) * step(0.7, hash(floor(p / 9.0) + 11.0));
	col *= 1.0 - 0.35 * oil;
	// manhole covers: one in some 18 m cells, 0.32 m radius, a rim and a grid pattern
	vec2 mc = floor(p / 18.0);
	vec2 centre = (mc + vec2(0.3 + 0.4 * hash(mc + 5.0), 0.3 + 0.4 * hash(mc + 6.0))) * 18.0;
	float r = length(p - centre);
	float has = step(0.55, hash(mc + 9.0));
	float cover = has * (1.0 - smoothstep(0.31, 0.32, r));
	float rim = has * smoothstep(0.27, 0.28, r) * (1.0 - smoothstep(0.31, 0.32, r));
	vec2 q = (p - centre) * 14.0;
	float pattern = step(0.5, fract(q.x)) * step(0.5, fract(q.y));
	vec3 iron = mix(vec3(0.10, 0.10, 0.11), vec3(0.17, 0.16, 0.15), pattern);
	col = mix(col, mix(iron, vec3(0.22, 0.21, 0.20), rim), cover);
	ALBEDO = col * mix(1.0, 0.62, wet);
	ROUGHNESS = mix(mix(photo_rough, 0.6, cover), 0.16, wet * (1.0 - 0.5 * grain));
	METALLIC = cover * 0.4;
	SPECULAR = mix(0.4, 0.75, wet);
}
