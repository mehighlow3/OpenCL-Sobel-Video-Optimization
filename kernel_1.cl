// Sobel Filter - Baseline Implementation
// Uses global memory for all accesses and standard math precision.

__kernel void sobel(__global uchar *input, __global uchar *output, const int w, const int h) {
    int x = get_global_id(0);
    int y = get_global_id(1);

    // Boundary check
    if (x < 1 || x >= w - 1 || y < 1 || y >= h - 1) return;

    // Sobel Kernels
    int Gx[3][3] = {{-1, 0, 1}, {-2, 0, 2}, {-1, 0, 1}};
    int Gy[3][3] = {{-1, -2, -1}, {0, 0, 0}, {1, 2, 1}};

    float vXr = 0.0f, vYr = 0.0f;
    float vXg = 0.0f, vYg = 0.0f;
    float vXb = 0.0f, vYb = 0.0f;

    // Convolution loop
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

    // Magnitude calculation (Standard precision)
    int mR = (int)(sqrt(vXr*vXr + vYr*vYr));
    int mG = (int)(sqrt(vXg*vXg + vYg*vYg));
    int mB = (int)(sqrt(vXb*vXb + vYb*vYb));

    // Clamping
    if (mR > 255) mR = 255;
    if (mG > 255) mG = 255;
    if (mB > 255) mB = 255;

    int outIdx = (y * w + x) * 3;
    output[outIdx]     = (uchar)mR; 
    output[outIdx + 1] = (uchar)mG; 
    output[outIdx + 2] = (uchar)mB;
}