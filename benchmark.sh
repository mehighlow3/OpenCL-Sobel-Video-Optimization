#!/bin/bash

# ==========================================
# CONFIGURATION
# ==========================================
# Change this to host_1.cpp, host_2.cpp, or host_3.cpp
HOST_FILE="host_3.cpp"

# Output executable name
EXE_NAME="sobel_bench"

# Where to save the data for report1.dat
OUTPUT_FILE="results_${HOST_FILE}.txt"

# Your CPU Baseline Time (from your previous run)
CPU_TIME=76.631

# The required sizes from Slide 21
SIZES=("8 1" "8 8" "16 2" "16 8" "16 16" "32 8" "32 16" "32 32")

# ==========================================
# BENCHMARK LOOP
# ==========================================
echo "Running Benchmark Sweep for $HOST_FILE..."
echo "Running Benchmark Sweep for $HOST_FILE..." > $OUTPUT_FILE
echo "WG_Size | Time (ms) | Speedup" >> $OUTPUT_FILE
echo "------------------------------" >> $OUTPUT_FILE

for size in "${SIZES[@]}"; do
    # Split the string "32 8" into X=32 and Y=8
    set -- $size
    X=$1
    Y=$2
    
    echo -n "Testing Work Group: ${X}x${Y} ... "
    
    # 1. MODIFY CODE: Use sed to replace the constants in the C++ file
    # Look for "const int WORK_GROUP_X = ...;" and replace the number
    sed -i "s/const int WORK_GROUP_X = .*/const int WORK_GROUP_X = $X;/" $HOST_FILE
    sed -i "s/const int WORK_GROUP_Y = .*/const int WORK_GROUP_Y = $Y;/" $HOST_FILE
    
    # 2. COMPILE
    # Note: We include both Baseline flags and Opt flags to be safe for all tasks.
    # The -cl-fast-relaxed-math flag is harmless for the baseline.
    if g++ -O3 -I/usr/local/cuda/include -I./include -L/usr/local/cuda/lib64 $HOST_FILE -o $EXE_NAME -lOpenCL; then
        
        # 3. RUN ON CLUSTER (srun)
        # Capture the output
        OUTPUT=$(srun --nodes=1 ./$EXE_NAME)
        
        # 4. PARSE OUTPUT
        # Extract the number after "Avg Kernel Time: " or "Avg GPU Kernel Time: "
        # Adjust 'awk' column $4 or $5 depending on your exact print statement in host.cpp
        # This assumes format: "Avg Kernel Time: 0.85 ms"
        GPU_TIME=$(echo "$OUTPUT" | grep "Avg Kernel Time" | awk -F: '{print $2}' | awk '{print $1}')
        
        if [ -z "$GPU_TIME" ]; then
             # Try alternate string if "Avg GPU Kernel Time" was used
             GPU_TIME=$(echo "$OUTPUT" | grep "Avg GPU Kernel Time" | awk -F: '{print $2}' | awk '{print $1}')
        fi

        # 5. CALCULATE SPEEDUP
        # Use 'bc' for floating point math
        SPEEDUP=$(echo "$CPU_TIME / $GPU_TIME" | bc -l)
        
        # 6. PRINT & SAVE
        printf "%.3f ms -> %.2fx\n" $GPU_TIME $SPEEDUP
        printf "%dx%d\t%.3f\t%.2fx\n" $X $Y $GPU_TIME $SPEEDUP >> $OUTPUT_FILE
        
    else
        echo "Compilation Failed!"
    fi
done

echo ""
echo "Done! Results saved to $OUTPUT_FILE"
echo "Here is your data for report1.dat:"
cat $OUTPUT_FILE