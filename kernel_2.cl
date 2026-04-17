// Sobel Filter - Optimized Math
// Uses native_sqrt and fast math relaxation for performance.

__kernel void sobel(__global uchar *input, __global uchar *output, const int w, const int h) {
    int x = get_global_id(0);
    int y = get_global_id(1);

    if (x < 1 || x >= w - 1 || y < 1 || y >= h - 1) return;

    int Gx[3][3] = {{-1, 0, 1}, {-2, 0, 2}, {-1, 0, 1}};
    int Gy[3][3] = {{-1, -2, -1}, {0, 0, 0}, {1, 2, 1}};

    float vXr = 0.0f, vYr = 0.0f;
    float vXg = 0.0f, vYg = 0.0f;
    float vXb = 0.0f, vYb = 0.0f;

    for (int ky = -1; ky <= 1; ky++) {
        for (int kx = -1; kx <= 1; kx++) {
            int idx = ((y + ky) * w + (x + kx)) * 3;
            
            float r = (float)input[idx];
            float g = (float)input[idx+1];
            float b = (float)input[idx+2];

            vXr += r * Gx[ky+1][kx+1]; vYr += r * Gy[ky+1][kx+1];
            vXg += g * Gx[ky+1][kx+1]; vYg += g * Gy[ky+1][kx+1];
            vXb += b * Gx[ky+1][kx+1]; vYb += b * Gy[ky+1][kx+1];
        }
    }

    // Fast math magnitude with epsilon rounding fix
    int mR = (int)(native_sqrt(vXr*vXr + vYr*vYr) + 1e-3f);
    int mG = (int)(native_sqrt(vXg*vXg + vYg*vYg) + 1e-3f);
    int mB = (int)(native_sqrt(vXb*vXb + vYb*vYb) + 1e-3f);

    if (mR > 255) mR = 255;
    if (mG > 255) mG = 255;
    if (mB > 255) mB = 255;

    int outIdx = (y * w + x) * 3;
    output[outIdx]     = (uchar)mR; 
    output[outIdx + 1] = (uchar)mG; 
    output[outIdx + 2] = (uchar)mB;
}