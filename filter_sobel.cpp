#include <iostream>
#include <vector>
#include <cmath>
#include <string>
#include <fstream>
#include <algorithm>
#include <chrono>
#include <iomanip>
#include <cstdio>
#include <cstdint>
#include <sys/stat.h>

//basic configuration
const int START_FRAME = 1;
const int END_FRAME = 200; 
const std::string INPUT_DIR = "/tmp/A2/frames//";
const std::string OUTPUT_DIR = "output/";
const std::string FILE_PREFIX = "frame_";


struct Pixel {
    uint8_t r, g, b;
};

//ppm read from disk
bool read_ppm(const std::string& filename, std::vector<Pixel>& image, int& width, int& height) {
    std::ifstream file(filename, std::ios::binary);
    if (!file) return false;
    std::string line;
    std::getline(file, line);
    if (line != "P6") return false;
    while (file.peek() == '#') std::getline(file, line); 
    file >> width >> height;
    int max_val;
    file >> max_val;
    file.ignore(256, '\n'); 
    if (max_val != 255) return false;
    image.resize(width * height);
    file.read(reinterpret_cast<char*>(image.data()), image.size() * 3);
    return true;
}

//ppm write to disk. 
void write_ppm(const std::string& filename, const std::vector<Pixel>& image, int width, int height) {
    std::ofstream file(filename, std::ios::binary);
    if (!file) return;
    file << "P6\n" << width << " " << height << "\n255\n";
    file.write(reinterpret_cast<const char*>(image.data()), image.size() * 3);
}

// SOBEL FILTER (aka the "Kernel")
void cpu_sobel(const std::vector<Pixel>& input, std::vector<Pixel>& output, int w, int h) {
    int Gx[3][3] = {{-1, 0, 1}, {-2, 0, 2}, {-1, 0, 1}};
    int Gy[3][3] = {{-1, -2, -1}, {0, 0, 0}, {1, 2, 1}};

    // Iterate over pixels (skipping borders to match GPU logic simpler)
    for (int y = 1; y < h - 1; y++) {
        for (int x = 1; x < w - 1; x++) {
            
            float vXr = 0, vYr = 0, vXg = 0, vYg = 0, vXb = 0, vYb = 0;

            // Convolution Loop
            for (int ky = -1; ky <= 1; ky++) {
                for (int kx = -1; kx <= 1; kx++) {
                    int idx = (y + ky) * w + (x + kx);
                    const Pixel& p = input[idx];
                    
                    vXr += p.r * Gx[ky+1][kx+1]; vYr += p.r * Gy[ky+1][kx+1];
                    vXg += p.g * Gx[ky+1][kx+1]; vYg += p.g * Gy[ky+1][kx+1];
                    vXb += p.b * Gx[ky+1][kx+1]; vYb += p.b * Gy[ky+1][kx+1];
                }
            }

            // Magnitude
            int mR = std::min(255, (int)std::sqrt(vXr*vXr + vYr*vYr));
            int mG = std::min(255, (int)std::sqrt(vXg*vXg + vYg*vYg));
            int mB = std::min(255, (int)std::sqrt(vXb*vXb + vYb*vYb));

            output[y * w + x] = {(uint8_t)mR, (uint8_t)mG, (uint8_t)mB};
        }
    }
}

int main() {
    std::vector<Pixel> input, output;
    int w, h;
    char in_name[256], out_name[256];

    // Create output directory if it doesn't exist
    #ifdef __linux__
    mkdir(OUTPUT_DIR.c_str(), 0777);
    #endif

    std::cout << "Processing frames " << START_FRAME << " to " << END_FRAME << "..." << std::endl;
    
    double total_kernel_time_ms = 0.0;
    int processed_count = 0;

    // Main Loop
    for (int i = START_FRAME; i <= END_FRAME; i++) {
        sprintf(in_name, "%s%s%03d.ppm", INPUT_DIR.c_str(), FILE_PREFIX.c_str(), i);
        sprintf(out_name, "%s%s%03d.ppm", OUTPUT_DIR.c_str(), FILE_PREFIX.c_str(), i);

        // 1. Read (I/O - DO NOT MEASURE TIMING FOR THIS)
        if (!read_ppm(in_name, input, w, h)) {
            std::cerr << "Skipping " << in_name << " (File not found or invalid)" << std::endl;
            continue;
        }
        if (output.size() != input.size()) output.resize(w * h);

        // 2. Execute Kernel (MEASURE TIMING FOR THIS)
        auto start_kernel = std::chrono::high_resolution_clock::now();
        
        cpu_sobel(input, output, w, h);
        
        auto end_kernel = std::chrono::high_resolution_clock::now();
        
        // Accumulate duration in milliseconds
        total_kernel_time_ms += std::chrono::duration<double, std::milli>(end_kernel - start_kernel).count();

        // 3. Write (I/O - DO NOT MEASURE TIMING FOR THIS)
        // COMMENT THIS OUT WHEN DOING PERFORMANCE MESAUREMENTS
        // ONLY WRITE TO DISK WHEN YOU NEED TO VERIFY OUTPUT
        write_ppm(out_name, output, w, h);
        
        std::cout << "." << std::flush;
        processed_count++;
    }
    std::cout << std::endl;

    if (processed_count > 0) {
        double avg_time = total_kernel_time_ms / processed_count;
        std::cout << "Avg Kernel Time: " << std::fixed << std::setprecision(3) << avg_time << " ms" << std::endl;
        std::cout << "Total Frames:    " << processed_count << std::endl;
    } else {
        std::cout << "No frames processed." << std::endl;
    }
    
    return 0;
}