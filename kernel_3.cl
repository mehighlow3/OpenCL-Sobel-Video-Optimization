// Sobel Filter - Universal Tiling Implementation
// Uses dynamic work-group sizing and strided memory loading to minimize divergence.

__kernel void sobel(__global uchar *input, __global uchar *output, const int w, const int h) {
    
    // Static allocation for maximum supported work-group size (32x32 + apron)
    // Padding [4] prevents bank conflicts
    __local uchar tile[34][34][4];

    int gx = get_global_id(0);
    int gy = get_global_id(1);
    
    int lx = get_local_id(0);
    int ly = get_local_id(1);

    // Dynamic tile dimensions based on runtime work-group size
    int LW = get_local_size(0);
    int LH = get_local_size(1);
    
    int TW = LW + 2; 
    int TH = LH + 2; 
    
    int num_pixels_to_load = TW * TH;
    int num_threads = LW * LH;
    int tid = ly * LW + lx;

    // Strided Loop
    
    int group_start_x = get_group_id(0) * LW - 1;
    int group_start_y = get_group_id(1) * LH - 1;

    // All threads participate in loading
    for (int i = tid; i < num_pixels_to_load; i += num_threads) {
        
        // Map linear index back to 2D tile/global coordinates
        int ty = i / TW;
        int tx = i % TW;
        
        int global_input_x = group_start_x + tx;
        int global_input_y = group_start_y + ty;
        
        // Clamp to image boundaries
        int safe_x = (global_input_x < 0) ? 0 : (global_input_x >= w ? w - 1 : global_input_x);
        int safe_y = (global_input_y < 0) ? 0 : (global_input_y >= h ? h - 1 : global_input_y);
        
        int idx = (safe_y * w + safe_x) * 3;

        tile[ty][tx][0] = input[idx];
        tile[ty][tx][1] = input[idx + 1];
        tile[ty][tx][2] = input[idx + 2];
    }

    barrier(CLK_LOCAL_MEM_FENCE);

    // Convolution 
    
    if (gx < 1 || gx >= w - 1 || gy < 1 || gy >= h - 1) return;

    float vXr = 0.0f, vYr = 0.0f;
    float vXg = 0.0f, vYg = 0.0f;
    float vXb = 0.0f, vYb = 0.0f;

    // Unrolled 3x3 convolution reading from Local Memory
    // Row -1
    uchar3 p00 = (uchar3)(tile[ly][lx][0], tile[ly][lx][1], tile[ly][lx][2]);
    uchar3 p01 = (uchar3)(tile[ly][lx+1][0], tile[ly][lx+1][1], tile[ly][lx+1][2]);
    uchar3 p02 = (uchar3)(tile[ly][lx+2][0], tile[ly][lx+2][1], tile[ly][lx+2][2]);
    
    // Row 0
    uchar3 p10 = (uchar3)(tile[ly+1][lx][0], tile[ly+1][lx][1], tile[ly+1][lx][2]);
    uchar3 p12 = (uchar3)(tile[ly+1][lx+2][0], tile[ly+1][lx+2][1], tile[ly+1][lx+2][2]);

    // Row 1
    uchar3 p20 = (uchar3)(tile[ly+2][lx][0], tile[ly+2][lx][1], tile[ly+2][lx][2]);
    uchar3 p21 = (uchar3)(tile[ly+2][lx+1][0], tile[ly+2][lx+1][1], tile[ly+2][lx+1][2]);
    uchar3 p22 = (uchar3)(tile[ly+2][lx+2][0], tile[ly+2][lx+2][1], tile[ly+2][lx+2][2]);

    // Gx Accumulation
    vXr = -1*p00.x + p02.x - 2*p10.x + 2*p12.x - 1*p20.x + p22.x;
    vXg = -1*p00.y + p02.y - 2*p10.y + 2*p12.y - 1*p20.y + p22.y;
    vXb = -1*p00.z + p02.z - 2*p10.z + 2*p12.z - 1*p20.z + p22.z;

    // Gy Accumulation
    vYr = -1*p00.x - 2*p01.x - p02.x + p20.x + 2*p21.x + p22.x;
    vYg = -1*p00.y - 2*p01.y - p02.y + p20.y + 2*p21.y + p22.y;
    vYb = -1*p00.z - 2*p01.z - p02.z + p20.z + 2*p21.z + p22.z;

    // Magnitude calculation
    int mR = (int)(native_sqrt(vXr*vXr + vYr*vYr) + 1e-3f);
    int mG = (int)(native_sqrt(vXg*vXg + vYg*vYg) + 1e-3f);
    int mB = (int)(native_sqrt(vXb*vXb + vYb*vYb) + 1e-3f);

    if (mR > 255) mR = 255;
    if (mG > 255) mG = 255;
    if (mB > 255) mB = 255;

    int outIdx = (gy * w + gx) * 3;
    output[outIdx]     = (uchar)mR;
    output[outIdx + 1] = (uchar)mG;
    output[outIdx + 2] = (uchar)mB;
}