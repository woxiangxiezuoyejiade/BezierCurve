#version 330 core
in vec2 v_tex;
out vec4 FragColor;

uniform sampler2D ourTexture;
uniform vec3 color;
uniform bool useTexture;

void main() {
    if (useTexture) {
        vec4 texColor = texture(ourTexture, v_tex);
        FragColor = vec4(texColor.rgb, texColor.a);
    } else {
        FragColor = vec4(color, 1.0);
    }
}
