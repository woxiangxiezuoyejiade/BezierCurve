#version 330 core
in vec2 v_tex;
out vec4 FragColor;

// Simple linear gradient background (using vertices to fill screen, v_tex as normalized coordinates)
uniform vec3 topColor;
uniform vec3 bottomColor;

void main() {
    float t = clamp(v_tex.y, 0.0, 1.0);
    vec3 col = mix(bottomColor, topColor, t);
    FragColor = vec4(col, 1.0);
}

