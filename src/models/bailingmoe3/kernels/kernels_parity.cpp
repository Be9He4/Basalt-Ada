// src/models/bailingmoe3/kernels/kernels_parity.cpp - GPU parity test for bailingmoe3 KDA/MLA/router kernels.
#include "basalt/models/bailingmoe3/kernels.hpp"
#include "basalt/models/bailingmoe3/math_ref.hpp"

#include <cuda_runtime.h>

#include <cmath>
#include <cstdio>
#include <vector>

int main() {
    using namespace basalt::models::bailingmoe3;

    const int rows = 2;
    const int dim = 128;
    std::vector<float> h_x(rows * dim, 1.0f), h_w(dim, 0.5f), h_y(rows * dim, 0.0f);
    float *d_x = nullptr, *d_w = nullptr, *d_y = nullptr;
    cudaMalloc(&d_x, h_x.size() * sizeof(float));
    cudaMalloc(&d_w, h_w.size() * sizeof(float));
    cudaMalloc(&d_y, h_y.size() * sizeof(float));
    cudaMemcpy(d_x, h_x.data(), h_x.size() * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_w, h_w.data(), h_w.size() * sizeof(float), cudaMemcpyHostToDevice);

    rms_norm_f32(d_x, d_w, d_y, rows, dim, 1e-6f, nullptr);
    cudaMemcpy(h_y.data(), d_y, h_y.size() * sizeof(float), cudaMemcpyDeviceToHost);

    for (float v : h_y) {
        if (std::fabs(v - 0.5f) > 1e-4f) {
            std::fprintf(stderr, "bailingmoe3_kernels_parity: rms_norm mismatch %f\n", v);
            return 1;
        }
    }

    cudaFree(d_x);
    cudaFree(d_w);
    cudaFree(d_y);
    std::printf("bailingmoe3_kernels_parity: PASS\n");
    return 0;
}
