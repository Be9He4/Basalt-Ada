// include/basalt/models/bailingmoe3/math_ref.hpp - pure C++ reference math for bailingmoe3 (KDA, group router, clamped SwiGLU).
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

namespace basalt::models::bailingmoe3::ref {

inline float sigmoid_f32(float x) { return 1.0f / (1.0f + std::exp(-x)); }
inline float silu_f32(float x) { return x / (1.0f + std::exp(-x)); }

inline float clamped_swiglu(float g, float u, float limit) {
    float sg = silu_f32(g);
    if (limit > 0.0f) {
        if (sg > limit) sg = limit;
        if (u > limit) u = limit;
        if (u < -limit) u = -limit;
    }
    return sg * u;
}

inline void kda_gate_step(const float* f_raw, const float* dt_bias, const float* ssm_a, int n_heads, int head_dim,
                          float lower_bound, float* gate_out) {
    for (int h = 0; h < n_heads; ++h) {
        const float a = ssm_a[h];
        for (int d = 0; d < head_dim; ++d) {
            const int idx = h * head_dim + d;
            gate_out[idx] = lower_bound * sigmoid_f32((f_raw[idx] + dt_bias[idx]) * a);
        }
    }
}

inline void kda_recurrent_step(const float* q_in, const float* k_in, const float* v_in, const float* gate_in,
                               float beta, float* state, float* out, int head_dim, float eps) {
    double qn2 = 0.0, kn2 = 0.0;
    for (int i = 0; i < head_dim; ++i) {
        qn2 += (double) q_in[i] * q_in[i];
        kn2 += (double) k_in[i] * k_in[i];
    }
    const float q_scale = 1.0f / (std::sqrt((float) qn2 + eps) * std::sqrt((float) head_dim));
    const float k_scale = 1.0f / std::sqrt((float) kn2 + eps);
    std::vector<float> q(head_dim), k(head_dim);
    for (int i = 0; i < head_dim; ++i) {
        q[i] = q_in[i] * q_scale;
        k[i] = k_in[i] * k_scale;
    }
    for (int i = 0; i < head_dim; ++i) {
        const float decay = std::exp(gate_in[i]);
        for (int j = 0; j < head_dim; ++j) state[i * head_dim + j] *= decay;
    }
    std::vector<float> v_pred(head_dim, 0.0f);
    for (int i = 0; i < head_dim; ++i)
        for (int j = 0; j < head_dim; ++j) v_pred[j] += state[i * head_dim + j] * k[i];
    for (int j = 0; j < head_dim; ++j) {
        const float delta = beta * (v_in[j] - v_pred[j]);
        for (int i = 0; i < head_dim; ++i) state[i * head_dim + j] += k[i] * delta;
    }
    for (int j = 0; j < head_dim; ++j) {
        float acc = 0.0f;
        for (int i = 0; i < head_dim; ++i) acc += state[i * head_dim + j] * q[i];
        out[j] = acc;
    }
}

inline void group_router_row(const float* logits, const float* bias, int n_expert, int top_k, int n_group, int topk_group,
                             float scale, int32_t* ids_out, float* w_out) {
    const int per_group = n_expert / n_group;
    std::vector<float> scores(n_expert), s_route(n_expert);
    for (int e = 0; e < n_expert; ++e) {
        scores[e] = sigmoid_f32(logits[e]);
        s_route[e] = scores[e] + (bias ? bias[e] : 0.0f);
    }
    std::vector<std::pair<float, int>> grp(n_group);
    for (int g = 0; g < n_group; ++g) {
        float m1 = -1e30f, m2 = -1e30f;
        for (int i = 0; i < per_group; ++i) {
            const float v = s_route[g * per_group + i];
            if (v > m1) { m2 = m1; m1 = v; }
            else if (v > m2) { m2 = v; }
        }
        grp[g] = {m1 + m2, g};
    }
    std::partial_sort(grp.begin(), grp.begin() + topk_group, grp.end(),
                      [](const auto& a, const auto& b) { return a.first != b.first ? a.first > b.first : a.second < b.second; });
    std::vector<bool> keep_grp(n_group, false);
    for (int i = 0; i < topk_group; ++i) keep_grp[grp[i].second] = true;
    std::vector<std::pair<float, int>> cand;
    for (int g = 0; g < n_group; ++g) {
        if (!keep_grp[g]) continue;
        for (int i = 0; i < per_group; ++i) {
            const int e = g * per_group + i;
            cand.push_back({s_route[e], e});
        }
    }
    std::partial_sort(cand.begin(), cand.begin() + top_k, cand.end(),
                      [](const auto& a, const auto& b) { return a.first != b.first ? a.first > b.first : a.second < b.second; });
    float sum = 0.0f;
    for (int k = 0; k < top_k; ++k) {
        ids_out[k] = cand[k].second;
        w_out[k] = scores[cand[k].second];
        sum += w_out[k];
    }
    const float inv = scale / (sum + 1e-20f);
    for (int k = 0; k < top_k; ++k) w_out[k] *= inv;
}

}  // namespace basalt::models::bailingmoe3::ref
