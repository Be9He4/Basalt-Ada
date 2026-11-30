// src/models/bailingmoe3/session.hpp - per-conversation session factory for bailingmoe3 (Ling-3.2-Air).
#pragma once

#include "models/bailingmoe3/model.hpp"

#include <memory>
#include <string>

namespace basalt::models::bailingmoe3 {

std::unique_ptr<model::ModelSession> make_session(BailingMoe3Model& model, std::string& err);

}  // namespace basalt::models::bailingmoe3
