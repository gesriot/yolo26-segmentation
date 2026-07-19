#pragma once

#include <filesystem>
#include <memory>
#include <vector>

#include <opencv2/core.hpp>

#include "yolo_seg/inference.hpp"

namespace yolo_seg {

struct Yolo26Config {
    int input_width = 640;
    int input_height = 640;
    float confidence_threshold = 0.25F;
    float mask_threshold = 0.5F;
    Engine engine = Engine::onnxruntime;
};

struct Detection {
    int class_id = -1;
    float confidence = 0.0F;
    cv::Rect box;
    cv::Mat box_mask;
};

struct StageTiming {
    double preprocess_ms = 0.0;
    double inference_ms = 0.0;
    double postprocess_ms = 0.0;
    double total_ms = 0.0;
};

struct Prediction {
    std::vector<Detection> detections;
    StageTiming timing;
};

class Yolo26Segmenter {
public:
    explicit Yolo26Segmenter(const std::filesystem::path& model_path,
                             Yolo26Config config = {});

    [[nodiscard]] Prediction predict(const cv::Mat& image);

    [[nodiscard]] const Yolo26Config& config() const noexcept { return config_; }

private:
    Yolo26Config config_;
    std::unique_ptr<InferenceEngine> engine_;
    std::vector<float> blob_;
};

} // namespace yolo_seg
