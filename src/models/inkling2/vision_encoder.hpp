// src/models/inkling2/vision_encoder.hpp - the image encoder on the model's card, as the session drives it.
#pragma once

#include "basalt/core/model_file.hpp"
#include "basalt/model/adapter.hpp"
#include "basalt/vision/encoder_cpu.hpp"
#include "basalt/vision/encoder_cuda.hpp"
#include "basalt/vision/mmproj.hpp"
#include "basalt/vision/encoder_region.hpp"
#include "models/inkling2/vision.hpp"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace basalt::models::inkling2 {

/// --vision (dynamic): the projector of the pack's `vision/mmproj` section staged once in page-locked RAM. It holds no VRAM
/// at rest: a request's pictures get a device region (the weights and the work buffers), its room lent by the model (the
/// lender, vision::RegionLender), and `release` gives the region back and the lender its room.
class ImageEncoder {
public:
    ImageEncoder();
    ~ImageEncoder();
    ImageEncoder(const ImageEncoder&) = delete;
    ImageEncoder& operator=(const ImageEncoder&) = delete;

    /// Stages the projector, makes the stream and product handle, and encodes one picture of the largest size in a temporary
    /// region (the product library loads its kernels on first use): call before the caches are sized. When `on_cpu` is true,
    /// validates the projector header lazily and keeps 0 MiB retained until an image request runs `CpuEncoder`.
    bool stage(const core::FileRange& section, int n_embd, std::string& err, bool on_cpu = false);
    bool staged() const { return enc_ != nullptr || cpu_mode_; }
    /// The model's lender, set once after `stage` (the warm-up's region takes free memory, before the caches are sized).
    void set_lender(vision::RegionLender lender) { region_.set_lender(std::move(lender)); }
    size_t weights_bytes() const;
    /// The device bytes of the region for the largest picture (kMaxCells).
    size_t region_bytes() const;

    /// A picture file's rows [cells][n_embd] and its grid (cells across and down); opens the region when the open one is too
    /// small.
    bool encode(const uint8_t* data, size_t bytes, std::vector<float>& rows, int& n_rows, model::ImageGrid& grid,
                std::string& err);
    /// The region goes back to the driver and its room to the lender.
    void release();

private:
    bool run(const vision::Image& src, const std::vector<uint8_t>& alpha, const ImagePlan& plan, std::vector<float>& rows,
             std::string& err);

    std::unique_ptr<vision::CudaEncoder> enc_;
    std::unique_ptr<vision::Mmproj> mp_;
    std::unique_ptr<vision::CpuEncoder> cpu_enc_;
    core::FileRange cpu_section_;
    bool cpu_mode_ = false;
    int cpu_n_embd_ = 0;
    size_t cpu_bytes_ = 0;
    vision::EncoderRegion region_;   ///< after enc_: dropped before it
};

}  // namespace basalt::models::inkling2
