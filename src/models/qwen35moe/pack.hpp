// src/models/qwen35moe/pack.hpp - .basalt v2 pack reader for qwen35moe.
#pragma once

#include "basalt/core/model_file.hpp"
#include "models/qwen35moe/meta.hpp"

#include <cstdint>
#include <map>
#include <string>
#include <vector>

namespace basalt::models::qwen35moe {

struct ExpertLayerLayout {
    int layer = 0;
    int gu_type = 0;
    int d_type = 0;
    uint64_t offset = 0;
    uint64_t blob_bytes = 0;
};

struct TensorEntry {
    int type = 0;
    std::vector<int64_t> shape;
    uint64_t bytes = 0;
    uint64_t offset = 0;   // absolute file offset
};

struct Pack {
    core::ModelFile file;
    Geometry g;
    core::FileRange experts_range{};
    core::FileRange mtp_experts_range{};
    core::FileRange vision{};
    std::vector<ExpertLayerLayout> experts;
    std::vector<ExpertLayerLayout> mtp_experts;
    std::map<std::string, TensorEntry> tensors;

    bool open(const std::string& path, std::string& err);
    const TensorEntry* find(const std::string& name) const {
        const auto it = tensors.find(name);
        return it == tensors.end() ? nullptr : &it->second;
    }
};

}  // namespace basalt::models::qwen35moe
