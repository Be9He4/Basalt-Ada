// src/models/qwen35moe/adapter.cpp - Qwen3.6 MoE (qwen35moe) ModelAdapter registration and flag handling.
#include "models/qwen35moe/adapter.hpp"

#include "basalt/core/model_file.hpp"
#include "basalt/log.hpp"
#include "basalt/model/flags.hpp"
#include "basalt/model/route_flags.hpp"
#include "basalt/program/options.hpp"
#include "basalt/program/qwen_forms.hpp"
#include "models/qwen35moe/meta.hpp"
#include "models/qwen35moe/model.hpp"
#include "models/qwen35moe/session.hpp"

#include <algorithm>
#include <cstdlib>
#include <optional>
#include <string>

namespace basalt::models::qwen35moe {
namespace {

class Adapter final : public model::ModelAdapter {
public:
    const char* arch() const override { return "qwen35moe"; }
    std::string validate(const GgufFile& g) const override { return validate_meta(g); }
    model::ModelDesc describe(const GgufFile& g) const override { return describe_meta(g); }

    std::unique_ptr<model::LoadedModel> make_model() const override {
        return std::make_unique<Qwen35MoeModel>();
    }

    model::TokenizerSpec tokenizer_spec() const override { return {"tokenizer.ggml.tokens", "qwen"}; }
    PreTokenizer pretokenizer() const override { return {"qwen35", program::tokenizer::pretok_qwen35}; }
    model::TokenNames token_names() const override { return program::qwen_token_names(); }
    program::grammar::ToolForm tool_form() const override { return program::qwen_tool_form(); }
    int max_slots() const override { return 1; }
    program::GpuModes gpu_modes() const override { return {1, 0, 0}; }

    bool parse_flag(const std::string& a, model::FlagArgs& args, program::CommonOptions& o, int& code) const override {
        if (model::parse_route_flag(a, args, o.route, code)) {}
        else if (a == "--spec") { o.spec = std::atoi(args.next("--spec")); o.spec_given = true; }
        else if (a == "--kv") o.kv = args.next("--kv");
        else if (a == "--kv-resident") o.kv_resident = std::atoll(args.next("--kv-resident"));
        else if (a == "--zha") o.zha = true;
        else if (a == "--resident-budget-gib") o.resident_budget = (uint64_t) (std::atof(args.next("--resident-budget-gib")) * (double) (1ull << 30));
        else return false;
        return true;
    }

    int planned_spec(const program::CommonOptions& o) const override {
        if (o.spec_given) return o.spec >= 2 ? o.spec : 0;
        return has_mtp(o.model) ? kDefaultSpec : 0;
    }

    std::optional<int> finish_flags(program::CommonOptions& o) const override {
        if (auto c = model::finish_route_flags(o, 8, 0.08f, "basalt qwen35moe")) return c;
        if (!o.kv.empty() && o.kv != "fp16" && o.kv != "int8" && o.kv != "k8v4") {
            basalt::log::error("basalt qwen35moe", "--kv %s: fp16 (the default), int8, or k8v4", o.kv.c_str());
            return 2;
        }
        if (o.kv == "k8v4") {
            basalt::log::warn("basalt qwen35moe", "--kv k8v4 enables lossy rotated Q4_0 V quantization");
        }
        if (o.kv_resident < 0) {
            basalt::log::error("basalt qwen35moe", "--kv-resident %lld: must be >= 0", (long long) o.kv_resident);
            return 2;
        }
        if (o.zha) {
            if (o.kv != "int8" && o.kv != "k8v4") {
                basalt::log::error("basalt qwen35moe", "--zha requires --kv int8 or --kv k8v4");
                return 2;
            }
            if (o.kv_resident <= 0) {
                basalt::log::error("basalt qwen35moe", "--zha requires --kv-resident > 0");
                return 2;
            }
            basalt::log::warn("basalt qwen35moe", "--zha enables approximate top-K far-KV trunk decode");
        }
        if (o.spec_given && (o.spec < 0 || o.spec > Qwen35MoeSession::kMaxSpec)) {
            basalt::log::error("basalt qwen35moe", "--spec %d: 0 (off) to %d", o.spec, Qwen35MoeSession::kMaxSpec);
            return 2;
        }
        if (!o.spec_given) o.spec = has_mtp(o.model) ? kDefaultSpec : 0;
        if (o.spec >= 2 && !has_mtp(o.model)) {
            basalt::log::warn("basalt qwen35moe", "--spec %d off: the pack has no MTP drafter", o.spec);
            o.spec = 0;
        }
        return std::nullopt;
    }

private:
    static constexpr int kDefaultSpec = 4;
    static bool has_mtp(const std::string& path) {
        core::ModelFile file;
        std::string err;
        if (path.empty() || !file.open(path, err)) return false;
        return file.find("mtp_experts") != nullptr;
    }
    const char* model_name(const core::Json&) const override { return "Qwen3.6-35B-A3B"; }
};

}  // namespace

std::unique_ptr<model::ModelAdapter> make_adapter() { return std::make_unique<Adapter>(); }

}  // namespace basalt::models::qwen35moe
