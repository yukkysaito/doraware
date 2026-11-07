// Car paint (GUI only, traffic_view.gd / vehicle_view.gd): a metallic base under a glossy clear
// coat, with the panel gaps of the doors, bonnet and boot cut as thin dark lines and a
// character line along the side, from the body's local position (x forward, y up, z across).
shader_type spatial;

uniform vec3 paint : source_color = vec3(0.5);
uniform vec4 doors = vec4(-1.0, 0.0, 1.0, 0.0);   // x of the door seams: rear of the rear door, B pillar, front of the front door, (unused)
uniform vec2 heights = vec2(0.3, 0.95);           // the doors' bottom and the waistline (y)
uniform vec2 ends = vec2(-1.8, 1.8);              // x of the boot and bonnet seams

varying vec3 lpos;
varying vec3 lnrm;

float seam(float d) { return 1.0 - smoothstep(0.004, 0.012, abs(d)); }

void vertex() {
	lpos = VERTEX;
	lnrm = NORMAL;
}

void fragment() {
	float side = smoothstep(0.6, 0.85, abs(lnrm.z));
	float top = smoothstep(0.5, 0.8, lnrm.y);
	float in_doors = step(heights.x, lpos.y) * step(lpos.y, heights.y);
	float gaps = side * in_doors * max(max(seam(lpos.x - doors.x), seam(lpos.x - doors.y)), seam(lpos.x - doors.z));
	gaps = max(gaps, top * max(seam(lpos.x - ends.x), seam(lpos.x - ends.y)));           // bonnet, boot
	gaps = max(gaps, side * seam(lpos.y - heights.x) * step(doors.x, lpos.x) * step(lpos.x, doors.z));   // door bottoms
	float crease = side * (1.0 - smoothstep(0.0, 0.02, abs(lpos.y - (heights.y - 0.18))));    // the character line
	ALBEDO = paint * (1.0 - 0.75 * gaps) * (1.0 + 0.12 * crease);
	METALLIC = 0.45;
	ROUGHNESS = mix(0.28, 0.6, gaps);
	CLEARCOAT = 0.8 * (1.0 - gaps);
	CLEARCOAT_ROUGHNESS = 0.1;
}
