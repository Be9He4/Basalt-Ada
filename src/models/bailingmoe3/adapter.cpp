// src/models/bailingmoe3/adapter.cpp - bailingmoe3 (Ling-3.2-Air) ModelAdapter registration, flags, tool form, and token names.
#include "models/bailingmoe3/adapter.hpp"

#include "basalt/artifact/gguf_reader.hpp"
#include "basalt/core/model_file.hpp"
#include "basalt/log.hpp"
#include "basalt/model/flags.hpp"
#include "basalt/model/route_flags.hpp"
#include "basalt/program/options.hpp"
#include "basalt/program/qwen_forms.hpp"
#include "models/bailingmoe3/meta.hpp"
#include "models/bailingmoe3/model.hpp"

#include <algorithm>
#include <cstdlib>

namespace basalt::models::bailingmoe3 {
namespace {

constexpr float kRoutePriorBare = 0.05f;

class Adapter final : public model::ModelAdapter {
public:
    const char* arch() const override { return "bailingmoe3"; }
    std::string validate(const GgufFile& g) const override { return validate_meta(g); }
    model::ModelDesc describe(const GgufFile& g) const override { return describe_meta(g); }
    std::unique_ptr<model::LoadedModel> make_model() const override { return std::make_unique<BailingMoe3Model>(); }

    model::TokenizerSpec tokenizer_spec() const override { return {"tokenizer.ggml.tokens", "bailingmoe3"}; }

    program::grammar::ToolForm tool_form() const override {
        program::grammar::ToolForm f;
        f.call_open = "<tool_call>";
        f.call_close = "</tool_call>";
        f.fn_open = "";
        f.fn_mid = "\n";
        f.fn_close = "";
        f.param_open = "<arg_key>";
        f.param_mid_text = "</arg_key>\n<arg_value>";
        f.param_mid_value = "</arg_key>\n<arg_value>";
        f.param_close = "</arg_value>\n";
        f.text_end = "</arg_value>";
        f.calls_share_block = false;
        f.trigger = "<tool_call>";
        return f;
    }

    PreTokenizer pretokenizer() const override { return {"qwen35", program::tokenizer::pretok_qwen35}; }
    program::GpuModes gpu_modes() const override { return {1, 0, 0}; }
    int max_slots() const override { return 1; }
    int planned_spec(const program::CommonOptions& o) const override {
        return (o.spec >= 2) ? std::min(o.spec, 8) : 1;
    }
    const char* model_name(const core::Json&) const override { return "Ling-3.2-Air"; }
    const char* community_kv() const override { return "fp8"; }

    bool parse_flag(const std::string& a, model::FlagArgs& args, program::CommonOptions& o, int& code) const override {
        if (model::parse_route_flag(a, args, o.route, code)) return true;
        if (a == "--kv") {
            o.kv = args.next("--kv");
            return true;
        }
        if (a == "--spec") {
            o.spec = std::atoi(args.next("--spec"));
            o.spec_given = true;
            return true;
        }
        if (a == "--spec-oracle") {
            o.spec_oracle = args.next("--spec-oracle");
            return true;
        }
        if (a == "--draft-experts") {
            o.draft_experts = std::atoi(args.next("--draft-experts"));
            return true;
        }
        return false;
    }

    std::optional<int> finish_flags(program::CommonOptions& o) const override {
        if (o.kv.empty()) o.kv = "fp8";
        if (o.kv != "fp8" && o.kv != "fp16") {
            basalt::log::error("basalt bailingmoe3", "--kv %s: bailingmoe3 supports fp8 (default) or fp16", o.kv.c_str());
            return 2;
        }
        if (o.spec >= 2) {
            if (o.spec > 8) {
                basalt::log::warn("basalt bailingmoe3", "--spec %d clamped to 8", o.spec);
                o.spec = 8;
            }
            if (o.spec_oracle.empty()) {
                core::ModelFile mf;
                std::string err;
                const bool ok = !o.model.empty() && mf.open(o.model, err) &&
                                mf.find("mtp/gguf") != nullptr && mf.find("mtp/experts") != nullptr;
                if (!ok) {
                    basalt::log::warn("basalt bailingmoe3", "--spec %d off: pack has no mtp/gguf + mtp/experts sections", o.spec);
                    o.spec = 0;
                }
            }
        }
        return model::finish_route_flags(o, 8, kRoutePriorBare, "basalt bailingmoe3");
    }

    model::TokenNames token_names() const override {
        return {{"<|role_end|>", "<|endoftext|>"}, "<role>", "<|image_pad|>", "", "ASSISTANT"};
    }
};

}  // namespace

std::unique_ptr<model::ModelAdapter> make_adapter() { return std::make_unique<Adapter>(); }

}  // namespace basalt::models::bailingmoe3
