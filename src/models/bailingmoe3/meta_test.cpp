// src/models/bailingmoe3/meta_test.cpp - CPU tests for bailingmoe3 experts.layout parsing and pack validation.
#include "models/bailingmoe3/pack.hpp"

#include <cstdio>
#include <string>
#include <vector>

int main(int argc, char** argv) {
    using namespace basalt::models::bailingmoe3;

    // 1. Valid 4-layer layout (2 dense + 2 MoE, including mixed gu/up/d types)
    const std::string layout =
        "# layer gu_type d_type offset blob_bytes [up_type]\n"
        "2 29 17 0 568832 17\n"
        "3 29 29 568832000 500000 29\n";
    std::vector<ExpertLayer> experts;
    std::string err;
    if (!parse_experts_layout(layout, /*n_layers=*/4, /*n_dense=*/2, /*n_expert=*/512,
                              /*experts_bytes=*/1000000000ull, experts, err)) {
        std::fprintf(stderr, "unexpected parse_experts_layout error: %s\n", err.c_str());
        return 1;
    }
    if (experts[0].present || experts[1].present || !experts[2].present || !experts[3].present) {
        std::fprintf(stderr, "present mismatch\n");
        return 1;
    }
    if (experts[2].gu_type != 29 || experts[2].up_type != 17 || experts[2].d_type != 17 ||
        experts[2].blob_bytes != 568832) {
        std::fprintf(stderr, "layer 2 expert types mismatch\n");
        return 1;
    }

    // 2. Missing MoE layer must fail
    const std::string missing = "2 29 17 0 568832 17\n";
    if (parse_experts_layout(missing, 4, 2, 512, 1000000000ull, experts, err)) {
        std::fprintf(stderr, "expected error for missing MoE layer\n");
        return 1;
    }

    // 3. Optional real .basalt pack validation (CPU-only)
    if (argc > 1) {
        Pack pack;
        if (!open_pack(argv[1], pack, err)) {
            std::fprintf(stderr, "open_pack(%s) failed: %s\n", argv[1], err.c_str());
            return 1;
        }
        const Geometry& g = pack.geo;
        if (g.n_layers != 42 || g.n_dense != 2 || g.n_embd != 2560 || g.n_expert != 512 || g.n_used != 8 ||
            g.num_kda_layers() != 35 || g.num_mla_layers() != 7) {
            std::fprintf(stderr, "pack geometry mismatch: layers=%d dense=%d embd=%d exp=%d used=%d kda=%d mla=%d\n",
                         g.n_layers, g.n_dense, g.n_embd, g.n_expert, g.n_used, g.num_kda_layers(),
                         g.num_mla_layers());
            return 1;
        }
        if (pack.tensors.size() <= 700) {
            std::fprintf(stderr, "pack tensors too few: %zu\n", pack.tensors.size());
            return 1;
        }
        for (const char* req : {"token_embd.weight", "output.weight", "output_norm.weight", "blk.0.ssm_a",
                                "blk.5.attn_k_b.weight", "blk.41.ffn_gate_inp.weight"}) {
            if (!pack.find(req)) {
                std::fprintf(stderr, "pack missing required tensor: %s\n", req);
                return 1;
            }
        }
        for (int l = g.n_dense; l < g.n_layers; ++l) {
            if (!pack.experts[(size_t) l].present) {
                std::fprintf(stderr, "pack missing MoE layer %d\n", l);
                return 1;
            }
        }
        std::printf("bailingmoe3_meta_test(%s): PASS (%zu tensors, 40 MoE layers)\n",
                    argv[1], pack.tensors.size());
    }

    std::printf("bailingmoe3_meta_test: PASS\n");
    return 0;
}
