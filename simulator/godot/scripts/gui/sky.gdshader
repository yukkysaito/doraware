// City sky (GUI only, world_view.gd _city_look): a clear-day gradient with the sun's
// disc and glow, and a layer of fair-weather clouds (fixed fractal noise on a plane
// high above, lit from the sun's side). Static: the same picture in every run.
shader_type sky;

uniform vec3 zenith_color : source_color = vec3(0.20, 0.38, 0.70);
uniform vec3 horizon_color : source_color = vec3(0.70, 0.77, 0.86);
uniform vec3 ground_color : source_color = vec3(0.30, 0.31, 0.33);
uniform float sun_size = 0.9995;          // cos of the disc's angular radius
uniform float sun_glow = 6.0;
uniform float cloud_cover : hint_range(0.0, 1.0) = 0.55;
uniform float cloud_scale = 1.6;
uniform vec2 cloud_offset = vec2(3.7, 1.3);
uniform float energy = 1.35;
uniform float cloud_light = 1.0;          // how lit the clouds are (night: faintly, by the city's glow)
uniform vec3 cloud_tint : source_color = vec3(1.0);

// Seamless fractal noise (NoiseTexture2D, FastNoiseLite simplex FBM, fixed seed: world_view.gd).
uniform sampler2D cloud_noise : repeat_enable, filter_linear_mipmap;

float fbm(vec2 p) {
	return 0.65 * texture(cloud_noise, p * 0.25).r + 0.35 * texture(cloud_noise, p * 0.9 + vec2(0.37, 0.71)).r;
}

void sky() {
	vec3 d = normalize(EYEDIR);
	float up = d.y;
	vec3 sun = normalize(LIGHT0_DIRECTION);
	float h = pow(clamp(1.0 - max(up, 0.0), 0.0, 1.0), 4.0);
	vec3 col = mix(zenith_color, horizon_color, h);
	if (up < 0.0) {
		col = mix(horizon_color, ground_color, clamp(-up * 6.0, 0.0, 1.0));
	}
	float s = max(dot(d, sun), 0.0);
	col += vec3(1.0, 0.92, 0.78) * (pow(s, 64.0) * 0.35 + pow(s, 8.0) * 0.08) * LIGHT0_ENERGY;
	if (up > 0.0) {
		vec2 uv = d.xz / (up + 0.08) * cloud_scale + cloud_offset;
		float n = fbm(uv);
		float c = smoothstep(0.58 - 0.25 * cloud_cover, 0.86 - 0.25 * cloud_cover, n);   // noise: mean about 0.5
		c *= smoothstep(0.01, 0.07, up);                      // thin out towards the horizon (haze)
		float lit = 0.75 + 0.25 * clamp(fbm(uv + sun.xz * 0.08) - n + 0.5, 0.0, 1.0);
		vec3 cloud = mix(vec3(0.70, 0.73, 0.78), vec3(1.0, 0.99, 0.97), lit);
		cloud += vec3(1.0, 0.9, 0.75) * pow(s, 12.0) * 0.4;   // silver lining towards the sun
		cloud *= cloud_tint * cloud_light;
		col = mix(col, cloud, c * 0.92);
	}
	if (AT_CUBEMAP_PASS == false && s > sun_size && up > 0.0) {
		col = vec3(1.0, 0.97, 0.9) * sun_glow;
	}
	COLOR = col * energy;
}
