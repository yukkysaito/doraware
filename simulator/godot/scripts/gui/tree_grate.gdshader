// A cast-iron tree grate over the soil of a street tree's pit (display only): a square frame,
// concentric slotted rings with radial ribs and the opening round the trunk, in the box's own
// frame (the pit box is 1.3 m square).
shader_type spatial;

varying vec3 local;

void vertex() {
	local = VERTEX;
}

void fragment() {
	vec2 p = local.xz / 0.65;                      // -1..1 across the pit
	float r = length(p);
	float a = atan(p.y, p.x);
	float edge = max(abs(p.x), abs(p.y));
	float frame = step(0.9, edge);                 // the square rim
	float ring = step(0.5, fract(r * 7.0));        // slots between rings
	float rib = step(0.82, abs(cos(a * 12.0)));    // radial ribs
	float iron = max(frame, max(1.0 - ring, rib));
	iron *= step(0.28, r);                         // the opening round the trunk
	float soil_n = fract(sin(dot(floor(local.xz * 40.0), vec2(12.9898, 78.233))) * 43758.5453);
	vec3 soil = vec3(0.13, 0.10, 0.08) * (0.8 + 0.4 * soil_n);
	vec3 metal = vec3(0.06, 0.06, 0.065);
	ALBEDO = mix(soil, metal, iron);
	METALLIC = iron * 0.4;
	ROUGHNESS = mix(1.0, 0.55, iron);
}
