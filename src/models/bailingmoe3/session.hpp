// src/models/bailingmoe3/session.hpp - per-conversation session factory for bailingmoe3 (Ling-3.2-Air).
#pragma once

#include "models/bailingmoe3/model.hpp"

#include <memory>
#include <string>

namespace basalt::models::bailingmoe3 {

struct SessionReserve {
    uint64_t prompt_bytes = 0;  ///< demand-allocated prompt VRAM (freed before decode)
    uint64_t growth_bytes = 0;  ///< permanent long-context ZHA summary growth headroom
};

std::unique_ptr<model::ModelSession> make_session(BailingMoe3Model& model, SessionReserve& reserve, std::string& err);

}  // namespace basalt::models::bailingmoe3
