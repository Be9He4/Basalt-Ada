// src/models/qwen35moe/adapter.hpp - factory for the qwen35moe model adapter.
#pragma once

#include "basalt/model/adapter.hpp"

#include <memory>

namespace basalt::models::qwen35moe {

std::unique_ptr<model::ModelAdapter> make_adapter();

}  // namespace basalt::models::qwen35moe
