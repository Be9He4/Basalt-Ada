// src/models/bailingmoe3/math_test.cpp - CPU unit tests for bailingmoe3 reference math (KDA, router, SwiGLU).
#include "basalt/models/bailingmoe3/math_ref.hpp"

#include <cmath>
#include <cstdio>

int main() {
    using namespace basalt::models::bailingmoe3::ref;

    // 1. Clamped SwiGLU check
    {
        float gate[2] = {10.0f, -2.0f};
        float up[2] = {10.0f, -10.0f};
        float out[2] = {clamped_swiglu(gate[0], up[0], 4.0f), clamped_swiglu(gate[1], up[1], 4.0f)};
        if (std::fabs(out[0] - 16.0f) > 1e-4f) {
            std::fprintf(stderr, "clamped_swiglu[0] = %f\n", out[0]);
            return 1;
        }
        const float expected1 = (-2.0f / (1.0f + std::exp(2.0f))) * (-4.0f);
        if (std::fabs(out[1] - expected1) > 1e-5f) {
            std::fprintf(stderr, "clamped_swiglu[1] = %f\n", out[1]);
            return 1;
        }
    }

    // 2. KDA gate check: lower_bound * sigmoid((f + dt_bias) * ssm_a)
    {
        float f_raw[2] = {0.0f, 100.0f};
        float dt_bias[2] = {0.0f, 0.0f};
        float ssm_a[1] = {2.0f};
        float gate[2] = {};
        kda_gate_step(f_raw, dt_bias, ssm_a, 1, 2, -5.0f, gate);
        const float beta = sigmoid_f32(0.0f);
        if (std::fabs(gate[0] - (-2.5f)) > 1e-5f || std::fabs(gate[1] - (-5.0f)) > 1e-5f ||
            std::fabs(beta - 0.5f) > 1e-5f) {
            std::fprintf(stderr, "kda_gate_step mismatch: %f %f %f\n", gate[0], gate[1], beta);
            return 1;
        }
    }

    // 3. Group-limited sigmoid router check
    {
        float logits[4] = {-10.0f, 5.0f, 1.0f, 1.0f};
        float bias[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        int32_t ids[2] = {};
        float w[2] = {};
        group_router_row(logits, bias, 4, 2, 2, 1, 2.5f, ids, w);
        if (!((ids[0] == 2 && ids[1] == 3) || (ids[0] == 3 && ids[1] == 2))) {
            std::fprintf(stderr, "router picked wrong group: %d %d\n", ids[0], ids[1]);
            return 1;
        }
        if (std::fabs((w[0] + w[1]) - 2.5f) > 1e-5f) {
            std::fprintf(stderr, "router weight sum = %f\n", w[0] + w[1]);
            return 1;
        }
    }

    std::printf("bailingmoe3_math_test: PASS\n");
    return 0;
}
