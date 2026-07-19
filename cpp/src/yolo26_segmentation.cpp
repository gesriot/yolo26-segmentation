#include "yolo_seg/yolo26_segmentation.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>

#include <opencv2/imgproc.hpp>

namespace yolo_seg {
namespace {

using Clock = std::chrono::steady_clock;

constexpr float pixel_scale = 1.0F / 255.0F;
constexpr float pad_value = 114.0F * pixel_scale;

struct LetterboxResult {
    double scale = 1.0;
    int left = 0;
    int top = 0;
};

[[nodiscard]] double elapsed_ms(Clock::time_point start, Clock::time_point end) noexcept
{
    return std::chrono::duration<double, std::milli>(end - start).count();
}

[[nodiscard]] cv::Rect map_box_to_source(const float* row, const LetterboxResult& transform,
                                         const cv::Size& source_size) noexcept
{
    const double x1 = (row[0] - transform.left) / transform.scale;
    const double y1 = (row[1] - transform.top) / transform.scale;
    const double x2 = (row[2] - transform.left) / transform.scale;
    const double y2 = (row[3] - transform.top) / transform.scale;

    const int left = std::clamp(static_cast<int>(std::floor(x1)), 0, source_size.width);
    const int top = std::clamp(static_cast<int>(std::floor(y1)), 0, source_size.height);
    const int right = std::clamp(static_cast<int>(std::ceil(x2)), 0, source_size.width);
    const int bottom = std::clamp(static_cast<int>(std::ceil(y2)), 0, source_size.height);
    if (right <= left || bottom <= top) {
        return {};
    }
    return {left, top, right - left, bottom - top};
}

void validate_outputs(std::span<const cv::Mat> outputs)
{
    if (outputs.size() != 2) {
        throw std::runtime_error("YOLO26 requires exactly two output tensors");
    }
    if (outputs[0].dims != 3 || outputs[0].size[0] != 1 || outputs[0].size[2] < 7) {
        throw std::runtime_error("Unexpected YOLO26 detection tensor shape");
    }
    if (outputs[1].dims != 4 || outputs[1].size[0] != 1) {
        throw std::runtime_error("Unexpected YOLO26 prototype tensor shape");
    }
    if (outputs[0].size[2] != outputs[1].size[1] + 6) {
        throw std::runtime_error("Detection mask coefficients do not match prototype channels");
    }
}

// Maps the source-space box into the prototype grid, mixes the coefficients
// with only that prototype region and upsamples it straight to the box size.
// Reconstructing the full-frame mask per detection (prototype grid -> network
// input -> source frame) is much slower when only the box region is kept.
[[nodiscard]] cv::Mat reconstruct_box_mask(std::span<const float> coefficients,
                                           const cv::Mat& prototypes,
                                           const LetterboxResult& transform,
                                           const cv::Rect& box, const Yolo26Config& config)
{
    const int channels = prototypes.size[1];
    const int proto_height = prototypes.size[2];
    const int proto_width = prototypes.size[3];

    const double fx = static_cast<double>(proto_width) / config.input_width;
    const double fy = static_cast<double>(proto_height) / config.input_height;
    const auto to_proto_x = [&](int source_x) {
        return (transform.left + source_x * transform.scale) * fx;
    };
    const auto to_proto_y = [&](int source_y) {
        return (transform.top + source_y * transform.scale) * fy;
    };

    const int x0 = std::clamp(
        static_cast<int>(std::floor(to_proto_x(box.x))), 0, proto_width - 1);
    const int y0 = std::clamp(
        static_cast<int>(std::floor(to_proto_y(box.y))), 0, proto_height - 1);
    const int x1 = std::clamp(
        static_cast<int>(std::ceil(to_proto_x(box.x + box.width))), x0 + 1, proto_width);
    const int y1 = std::clamp(
        static_cast<int>(std::ceil(to_proto_y(box.y + box.height))), y0 + 1, proto_height);
    const int region_height = y1 - y0;
    const int region_width = x1 - x0;

    const std::array<cv::Range, 4> region{
        cv::Range(0, 1), cv::Range::all(), cv::Range(y0, y1), cv::Range(x0, x1)};
    cv::Mat region_prototypes =
        prototypes(region.data()).clone().reshape(1, channels);

    const cv::Mat coefficient_matrix(
        1, channels, CV_32F, const_cast<float*>(coefficients.data()));
    cv::Mat logits = coefficient_matrix * region_prototypes;
    logits = logits.reshape(1, region_height);

    cv::Mat negative_exp;
    cv::exp(-logits, negative_exp);
    const cv::Mat probabilities = 1.0 / (1.0 + negative_exp);

    cv::Mat box_probabilities;
    cv::resize(probabilities, box_probabilities, box.size(), 0.0, 0.0, cv::INTER_LINEAR);
    return box_probabilities > config.mask_threshold;
}

} // namespace

Yolo26Segmenter::Yolo26Segmenter(const std::filesystem::path& model_path,
                                 Yolo26Config config)
    : config_(config),
      engine_(make_engine(config.engine, model_path))
{
    if (config_.input_width <= 0 || config_.input_height <= 0) {
        throw std::invalid_argument("YOLO26 input dimensions must be positive");
    }
}

Prediction Yolo26Segmenter::predict(const cv::Mat& image)
{
    if (image.empty() || image.type() != CV_8UC3) {
        throw std::invalid_argument("YOLO26 input must be a non-empty CV_8UC3 image");
    }

    Prediction prediction;
    const auto total_start = Clock::now();

    // Letterbox-resize the image and write the normalized RGB planes of the
    // NCHW blob directly, fusing the border padding, BGR->RGB swap, float
    // conversion and HWC->CHW transposition into one pass.
    const auto preprocess_start = Clock::now();
    LetterboxResult transformed;
    transformed.scale = std::min(
        static_cast<double>(config_.input_width) / image.cols,
        static_cast<double>(config_.input_height) / image.rows);
    const int resized_width =
        static_cast<int>(std::round(image.cols * transformed.scale));
    const int resized_height =
        static_cast<int>(std::round(image.rows * transformed.scale));

    cv::Mat resized;
    if (image.cols != resized_width || image.rows != resized_height) {
        cv::resize(image, resized, cv::Size(resized_width, resized_height));
    }
    else {
        resized = image;
    }
    transformed.left = static_cast<int>(
        std::round((config_.input_width - resized_width) / 2.0 - 0.1));
    transformed.top = static_cast<int>(
        std::round((config_.input_height - resized_height) / 2.0 - 0.1));

    const int plane_size = config_.input_width * config_.input_height;
    blob_.assign(static_cast<std::size_t>(3) * plane_size, pad_value);
    for (int channel = 0; channel < 3; ++channel) {
        const int source_channel = 2 - channel;  // BGR rows -> RGB planes
        float* plane = blob_.data() + static_cast<std::ptrdiff_t>(channel) * plane_size;
        for (int row = 0; row < resized_height; ++row) {
            const uchar* source_row = resized.ptr<uchar>(row);
            float* target = plane
                + static_cast<std::ptrdiff_t>(transformed.top + row) * config_.input_width
                + transformed.left;
            for (int column = 0; column < resized_width; ++column) {
                target[column] = source_row[3 * column + source_channel] * pixel_scale;
            }
        }
    }
    const std::array<int, 4> blob_shape{1, 3, config_.input_height, config_.input_width};
    const cv::Mat blob(4, blob_shape.data(), CV_32F, blob_.data());
    const auto preprocess_end = Clock::now();

    const auto inference_start = preprocess_end;
    const std::span<const cv::Mat> outputs = engine_->forward(blob);
    const auto inference_end = Clock::now();

    const auto postprocess_start = inference_end;
    validate_outputs(outputs);
    const cv::Mat& detection_tensor = outputs[0];
    const cv::Mat& prototypes = outputs[1];
    const int row_count = detection_tensor.size[1];
    const int row_width = detection_tensor.size[2];

    prediction.detections.reserve(static_cast<std::size_t>(row_count));
    for (int row_index = 0; row_index < row_count; ++row_index) {
        const float* row = detection_tensor.ptr<float>(0, row_index);
        if (!std::isfinite(row[4]) || row[4] < config_.confidence_threshold) {
            continue;
        }

        Detection detection;
        detection.class_id = static_cast<int>(std::lround(row[5]));
        detection.confidence = row[4];
        detection.box = map_box_to_source(row, transformed, image.size());
        if (detection.box.empty()) {
            continue;
        }
        detection.box_mask = reconstruct_box_mask(
            std::span<const float>{row + 6, static_cast<std::size_t>(row_width - 6)},
            prototypes, transformed, detection.box, config_);
        prediction.detections.push_back(std::move(detection));
    }
    const auto postprocess_end = Clock::now();

    prediction.timing.preprocess_ms = elapsed_ms(preprocess_start, preprocess_end);
    prediction.timing.inference_ms = elapsed_ms(inference_start, inference_end);
    prediction.timing.postprocess_ms = elapsed_ms(postprocess_start, postprocess_end);
    prediction.timing.total_ms = elapsed_ms(total_start, postprocess_end);
    return prediction;
}

} // namespace yolo_seg
