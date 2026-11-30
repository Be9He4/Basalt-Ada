// tests/models/qwen35moe/meta_test.cpp - CPU unit test for qwen35moe metadata parsing and validation.
#include "models/qwen35moe/meta.hpp"

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

namespace {

int failures = 0;
void check(bool ok, const char* msg) {
    std::printf("%s %s\n", ok ? "ok  " : "FAIL", msg);
    if (!ok) ++failures;
}

struct GgufWriter {
    std::vector<uint8_t> buf;
    uint64_t kv_count = 0;

    void u32(uint32_t v) {
        const size_t p = buf.size();
        buf.resize(p + 4);
        std::memcpy(buf.data() + p, &v, 4);
    }
    void u64(uint64_t v) {
        const size_t p = buf.size();
        buf.resize(p + 8);
        std::memcpy(buf.data() + p, &v, 8);
    }
    void str(const std::string& s) {
        u64(s.size());
        buf.insert(buf.end(), s.begin(), s.end());
    }
    void kv_str(const std::string& k, const std::string& v) {
        ++kv_count;
        str(k);
        u32(8);   // GGUF_TYPE_STRING
        str(v);
    }
    void kv_u64(const std::string& k, uint64_t v) {
        ++kv_count;
        str(k);
        u32(10);  // GGUF_TYPE_UINT64
        u64(v);
    }
    void kv_u64_arr(const std::string& k, const std::vector<uint64_t>& v) {
        ++kv_count;
        str(k);
        u32(9);   // GGUF_TYPE_ARRAY
        u32(10);  // GGUF_TYPE_UINT64
        u64(v.size());
        for (uint64_t x : v) u64(x);
    }
    void kv_str_arr(const std::string& k, const std::vector<std::string>& v) {
        ++kv_count;
        str(k);
        u32(9);   // GGUF_TYPE_ARRAY
        u32(8);   // GGUF_TYPE_STRING
        u64(v.size());
        for (const auto& s : v) str(s);
    }
    bool write_file(const std::filesystem::path& path) const {
        std::vector<uint8_t> out;
        out.reserve(24 + buf.size() + 32);
        auto append_u32 = [&](uint32_t v) {
            const size_t p = out.size();
            out.resize(p + 4);
            std::memcpy(out.data() + p, &v, 4);
        };
        auto append_u64 = [&](uint64_t v) {
            const size_t p = out.size();
            out.resize(p + 8);
            std::memcpy(out.data() + p, &v, 8);
        };
        append_u32(0x46554747u);  // "GGUF"
        append_u32(3u);           // version 3
        append_u64(0u);           // tensor_count
        append_u64(kv_count);     // kv_count
        out.insert(out.end(), buf.begin(), buf.end());
        while (out.size() % 32 != 0) out.push_back(0);
        std::ofstream f(path, std::ios::binary);
        if (!f) return false;
        f.write(reinterpret_cast<const char*>(out.data()), (std::streamsize) out.size());
        return f.good();
    }
};

void populate_valid(GgufWriter& w, uint64_t v_heads = 32, const char* arch = "qwen35moe") {
    w.kv_str("general.architecture", arch);
    w.kv_u64("qwen35moe.block_count", 40);
    w.kv_u64("qwen35moe.embedding_length", 2048);
    w.kv_u64("qwen35moe.attention.head_count", 16);
    w.kv_u64("qwen35moe.attention.head_count_kv", 2);
    w.kv_u64("qwen35moe.attention.key_length", 256);
    w.kv_u64("qwen35moe.rope.dimension_count", 64);
    w.kv_u64("qwen35moe.expert_count", 256);
    w.kv_u64("qwen35moe.expert_used_count", 8);
    w.kv_u64("qwen35moe.expert_feed_forward_length", 512);
    w.kv_u64("qwen35moe.expert_shared_feed_forward_length", 512);
    w.kv_u64("qwen35moe.ssm.state_size", 128);
    w.kv_u64("qwen35moe.ssm.group_count", 16);
    w.kv_u64("qwen35moe.ssm.time_step_rank", v_heads);
    w.kv_u64("qwen35moe.ssm.conv_kernel", 4);
    w.kv_u64("qwen35moe.full_attention_interval", 4);
    w.kv_u64("qwen35moe.nextn_predict_layers", 1);
    w.kv_u64("qwen35moe.context_length", 262144);
    w.kv_u64_arr("qwen35moe.rope.dimension_sections", {11, 11, 10, 0});
    w.kv_str_arr("tokenizer.ggml.tokens", {"a", "b"});
}

}  // namespace

int main() {
    const auto tmp = std::filesystem::temp_directory_path() / "basalt_qwen35moe_meta_test.gguf";

    {
        GgufWriter w;
        populate_valid(w);
        check(w.write_file(tmp), "write valid temp GGUF");
        basalt::GgufFile g(tmp.string());
        check(basalt::models::qwen35moe::validate_meta(g).empty(), "validate_meta accepts valid qwen35moe metadata");
        std::string err;
        const auto geo = basalt::models::qwen35moe::parse_geometry(g, err);
        check(err.empty(), "parse_geometry succeeds");
        check(geo.n_layers == 40 && geo.n_embd == 2048 && geo.n_expert == 256 && geo.n_used == 8, "geometry dims match");
        check(geo.gdn_value_dim() == 4096 && geo.gdn_conv_channels() == 8192, "GDN dims match");
        check(geo.recurrent[0] && geo.recurrent[2] && !geo.recurrent[3] && !geo.recurrent[39], "full_attention_interval=4");
        check(geo.has_mtp(), "MTP enabled when nextn_predict_layers=1");
        const auto desc = basalt::models::qwen35moe::describe_meta(g);
        check(desc.arch == "qwen35moe" && desc.n_layers == 40 && desc.n_vocab == 2, "describe_meta fields match");
    }

    {
        GgufWriter w;
        populate_valid(w, 32, "qwen3moe");
        w.write_file(tmp);
        basalt::GgufFile g(tmp.string());
        check(!basalt::models::qwen35moe::validate_meta(g).empty(), "validate_meta rejects wrong architecture");
    }

    {
        GgufWriter w;
        populate_valid(w, 24, "qwen35moe");
        w.write_file(tmp);
        basalt::GgufFile g(tmp.string());
        std::string err;
        (void) basalt::models::qwen35moe::parse_geometry(g, err);
        check(!err.empty(), "parse_geometry rejects unsupported GDN v_heads=24");
    }

    std::error_code ec;
    std::filesystem::remove(tmp, ec);
    return failures == 0 ? 0 : 1;
}
