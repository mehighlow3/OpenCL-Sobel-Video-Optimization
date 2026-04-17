#define __CL_ENABLE_EXCEPTIONS
#include <CL/cl.hpp>
#include <iostream>
#include <vector>
#include <fstream>
#include <cmath>
#include <sstream>
#include <iomanip>
#include <cstring>
#include <chrono> 

// basic configuration (Script Edits These)
const int WORK_GROUP_X = 32;
const int WORK_GROUP_Y = 8;

const int START_FRAME = 1;
const int END_FRAME = 200; 
const std::string INPUT_DIR = "/tmp/A2/frames/"; 
const std::string OUTPUT_DIR = "output/"; 
const std::string FILE_PREFIX = "frame_";

struct Pixel { 
    uint8_t r, g, b; 
};

// ppm read from disk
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

// ppm write to disk
void write_ppm(const std::string& filename, const std::vector<Pixel>& image, int width, int height) {
    std::ofstream file(filename, std::ios::binary);
    if (!file) return;
    file << "P6\n" << width << " " << height << "\n255\n";
    file.write(reinterpret_cast<const char*>(image.data()), image.size() * 3);
}

// helper to read kernel source
std::string readKernelFile(const std::string &fileName) {
    std::ifstream file(fileName);
    if (!file.is_open()) throw std::runtime_error("Failed to open kernel file");
    std::ostringstream oss;
    oss << file.rdbuf();
    return oss.str();
}

int main() {
    try {
        // 1. Setup OpenCL Context
        std::vector<cl::Platform> platforms;
        cl::Platform::get(&platforms);
        if(platforms.empty()) return 1;
        cl::Platform platform = platforms[0]; 
        std::vector<cl::Device> devices;
        platform.getDevices(CL_DEVICE_TYPE_GPU, &devices);
        cl::Device device = devices[0];
        cl::Context context(device);
        
        cl_int q_err;
        cl_command_queue c_queue = clCreateCommandQueue(context(), device(), CL_QUEUE_PROFILING_ENABLE, &q_err);
        cl::CommandQueue queue(c_queue);

        // 2. Build Program
        std::string kernelSource = readKernelFile("kernel_3.cl");
        cl::Program::Sources sources(1, std::make_pair(kernelSource.c_str(), kernelSource.length()));
        cl::Program program(context, sources);
        try {
            // BASELINE
            program.build("-cl-std=CL1.2 -cl-fast-relaxed-math -cl-mad-enable"); 
        } catch (cl::Error& e) {
            std::cerr << "Build Log:\n" << program.getBuildInfo<CL_PROGRAM_BUILD_LOG>(device) << std::endl;
            return 1;
        }
        cl::Kernel kernel(program, "sobel");

        std::cout << "Running GPU Baseline (Task 1.2) [" << WORK_GROUP_X << "x" << WORK_GROUP_Y << "]..." << std::endl;
        
        double total_gpu_time_ms = 0.0;
        double total_host_time_ms = 0.0;
        int processed_count = 0;

        // Main Loop
        for (int i = START_FRAME; i <= END_FRAME; i++) {
            char in_name[256], out_name[256];
            sprintf(in_name, "%s%s%03d.ppm", INPUT_DIR.c_str(), FILE_PREFIX.c_str(), i);
            sprintf(out_name, "%s%s%03d.ppm", OUTPUT_DIR.c_str(), FILE_PREFIX.c_str(), i);

            int w, h;
            std::vector<Pixel> input_structs; 
            
            // 1. Read (I/O - DO NOT MEASURE TIMING FOR THIS)
            if (!read_ppm(in_name, input_structs, w, h)) continue;
            
            std::vector<unsigned char> input_raw(w * h * 3);
            std::memcpy(input_raw.data(), input_structs.data(), input_raw.size());
            std::vector<unsigned char> output_raw(w * h * 3, 0);

            cl::Buffer inBuf(context, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, input_raw.size(), input_raw.data());
            cl::Buffer outBuf(context, CL_MEM_READ_WRITE, output_raw.size(), NULL);

            kernel.setArg(0, inBuf);
            kernel.setArg(1, outBuf);
            kernel.setArg(2, w);
            kernel.setArg(3, h);

            int local_x = WORK_GROUP_X; 
            int local_y = WORK_GROUP_Y;
            
            cl::NDRange global((w + local_x - 1) / local_x * local_x, (h + local_y - 1) / local_y * local_y);
            cl::NDRange local(local_x, local_y);

            // 2. Execute Kernel (MEASURE TIMING FOR THIS)
            
            // === 2a. HOST MEASUREMENT (Total Time) ===
            auto host_start = std::chrono::high_resolution_clock::now(); 

            cl::Event event;
            queue.enqueueNDRangeKernel(kernel, cl::NullRange, global, local, NULL, &event);
            event.wait(); // Must wait for GPU

            auto host_end = std::chrono::high_resolution_clock::now(); 
            total_host_time_ms += std::chrono::duration<double, std::milli>(host_end - host_start).count();
            // =========================================

            // === 2b. DEVICE PROFILING (Kernel Only) ===
            cl_ulong start, end;
            event.getProfilingInfo(CL_PROFILING_COMMAND_START, &start);
            event.getProfilingInfo(CL_PROFILING_COMMAND_END, &end);
            total_gpu_time_ms += (end - start) * 1.0e-6;

            // Read back 
            queue.enqueueReadBuffer(outBuf, CL_TRUE, 0, output_raw.size(), output_raw.data());
            
            // 3. Write (I/O - DO NOT MEASURE TIMING FOR THIS)
            /*
            std::vector<Pixel> final_img(w * h);
            std::memcpy(final_img.data(), output_raw.data(), output_raw.size());
            write_ppm(out_name, final_img, w, h);
            */
            
            processed_count++;
        }
        
        std::cout << "Avg Host Time:   " << (total_host_time_ms/processed_count) << " ms" << std::endl;
        std::cout << "Avg Kernel Time: " << (total_gpu_time_ms/processed_count) << " ms" << std::endl;

    } catch (cl::Error &err) {
        std::cerr << "CL Error: " << err.what() << "(" << err.err() << ")" << std::endl;
    }
    return 0;
}