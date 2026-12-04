NVCC := nvcc
TARGET := omni_ai

all: $(TARGET)

$(TARGET): omni_ai.cu
	$(NVCC) -O3 -arch=sm_61 -std=c++17 -Xcompiler "-Wall -Wextra" omni_ai.cu -lm -o $@

clean:
	rm -f $(TARGET) omni_weights.bin
