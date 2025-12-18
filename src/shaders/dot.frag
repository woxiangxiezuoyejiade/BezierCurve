#version 330 core
in vec2 v_tex;
out vec4 FragColor;

uniform vec3 dotColor;
uniform float softness; // Edge softness, larger value means sharper edge
uniform sampler2D dotTexture;
uniform bool useTexture; // Whether to use texture or draw a circle
uniform float whiteThreshold; // Threshold for removing white edges (0.0-1.0, higher = more aggressive)

// v_tex expected as [0,1]x[0,1] texture coordinates, center at (0.5,0.5)
void main() {
    if (useTexture) {
        // Use texture for the dot
        // Flip Y coordinate because OpenGL texture coordinates are bottom-up, but images are top-down
        vec2 flipped_tex = vec2(v_tex.x, 1.0 - v_tex.y);
        vec4 texColor = texture(dotTexture, flipped_tex);
        
        // Remove white edges: if pixel is close to white, make it transparent
        if (whiteThreshold > 0.0) {
            // Calculate brightness (luminance)
            float brightness = dot(texColor.rgb, vec3(0.299, 0.587, 0.114));
            // Check if pixel is white/light enough
            if (brightness >= whiteThreshold && texColor.a > 0.5) {
                // Make white pixels transparent
                texColor.a = 0.0;
            }
        }
        
        // Use original texture color without tinting
        FragColor = texColor;
    } else {
        vec2 uv = v_tex * 2.0 - 1.0;  
        float r = length(uv);  
        float alpha = smoothstep(1.0, 1.0 - softness, r);
        alpha = 1.0 - alpha;
        FragColor = vec4(dotColor, alpha);
    }
}

