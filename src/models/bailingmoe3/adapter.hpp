// src/models/bailingmoe3/adapter.hpp - ModelAdapter factory for bailingmoe3 (Ling-3.2-Air).
#pragma once

#include "basalt/model/adapter.hpp"

#include <memory>

namespace basalt::models::bailingmoe3 {

std::unique_ptr<model::ModelAdapter> make_adapter();

}  // namespace basalt::models::bailingmoe3
