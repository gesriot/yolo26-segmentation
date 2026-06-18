#include <algorithm>
#include <cmath>
#include <iostream>
#include <numeric>
#include <string>
#include <vector>

#include <opencv2/core.hpp>
#include <opencv2/dnn.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

namespace {

std::string shape_to_string(const cv::MatShape& shape)
{
    std::string result = "[";
    for (std::size_t index = 0; index < shape.size(); ++index) {
        if (index != 0) {
            result += ',';
        }
        result += std::to_string(shape[index]);
    }
    result += ']';
    return result;
}

std::string shape_to_string(const cv::Mat& matrix)
{
    cv::MatShape shape;
    shape.reserve(static_cast<std::size_t>(matrix.dims));
    for (int index = 0; index < matrix.dims; ++index) {
        shape.push_back(matrix.size[index]);
    }
    return shape_to_string(shape);
}

} // namespace

int main(int argc, char** argv)
{
    if (argc != 2 && argc != 3) {
        std::cerr << "Usage: " << argv[0] << " MODEL.onnx [IMAGE]\n";
        return 2;
    }

    try {
        const std::string model_path = argv[1];
        const cv::dnn::Net network = cv::dnn::readNet(model_path);
        const auto output_names = network.getUnconnectedOutLayersNames();
        const cv::MatShape input_shape{1, 3, 640, 640};

        std::cout << "OpenCV: " << CV_VERSION << '\n'
                  << "Model: " << model_path << '\n'
                  << "Assumed input: " << shape_to_string(input_shape) << '\n';

        for (const auto& name : output_names) {
            std::vector<cv::MatShape> input_shapes;
            std::vector<cv::MatShape> output_shapes;
            const int layer_id = network.getLayerId(name);
            std::cout << "Output " << name << ':';
            if (layer_id <= 0) {
                std::cout << " <shape available after forward>\n";
                continue;
            }
            network.getLayerShapes(input_shape, CV_32F, layer_id,
                                   input_shapes, output_shapes);
            for (const auto& shape : output_shapes) {
                std::cout << ' ' << shape_to_string(shape);
            }
            std::cout << '\n';
        }

        if (argc == 3) {
            const cv::Mat image = cv::imread(argv[2], cv::IMREAD_COLOR);
            if (image.empty()) {
                std::cerr << "Cannot decode image: " << argv[2] << '\n';
                return 1;
            }

            const double scale = std::min(640.0 / image.cols, 640.0 / image.rows);
            const int resized_width = static_cast<int>(std::round(image.cols * scale));
            const int resized_height = static_cast<int>(std::round(image.rows * scale));
            const int pad_width = 640 - resized_width;
            const int pad_height = 640 - resized_height;
            const int left = static_cast<int>(std::round(pad_width / 2.0 - 0.1));
            const int right = static_cast<int>(std::round(pad_width / 2.0 + 0.1));
            const int top = static_cast<int>(std::round(pad_height / 2.0 - 0.1));
            const int bottom = static_cast<int>(std::round(pad_height / 2.0 + 0.1));

            cv::Mat resized;
            cv::resize(image, resized, cv::Size(resized_width, resized_height));
            cv::Mat letterboxed;
            cv::copyMakeBorder(resized, letterboxed, top, bottom, left, right,
                               cv::BORDER_CONSTANT, cv::Scalar(114, 114, 114));
            cv::Mat blob = cv::dnn::blobFromImage(
                letterboxed, 1.0 / 255.0, cv::Size(640, 640), {}, true, false);

            cv::dnn::Net forward_network = network;
            forward_network.setInput(blob);
            std::vector<cv::Mat> outputs;
            forward_network.forward(outputs, output_names);

            for (std::size_t index = 0; index < outputs.size(); ++index) {
                std::cout << "Forward output " << output_names[index] << ": "
                          << shape_to_string(outputs[index]) << '\n';
            }

            if (!outputs.empty() && outputs[0].dims == 3) {
                const cv::Mat& detections = outputs[0];
                const int row_count = detections.size[1];
                const int column_count = detections.size[2];
                std::cout << "First detection row (" << row_count << 'x'
                          << column_count << "):\n  ";
                const float* row = detections.ptr<float>(0, 0);
                for (int column = 0; column < column_count; ++column) {
                    if (column != 0) {
                        std::cout << ' ';
                    }
                    std::cout << column << '=' << row[column];
                }
                std::cout << '\n';

                std::vector<int> order(static_cast<std::size_t>(row_count));
                std::iota(order.begin(), order.end(), 0);
                std::partial_sort(
                    order.begin(), order.begin() + std::min(10, row_count), order.end(),
                    [&detections](int left_row, int right_row) {
                        return detections.ptr<float>(0, left_row)[4]
                            > detections.ptr<float>(0, right_row)[4];
                    });
                std::cout << "Top detections (row: x y w h score class):\n";
                for (int rank = 0; rank < std::min(10, row_count); ++rank) {
                    const int row_index = order[static_cast<std::size_t>(rank)];
                    const float* values = detections.ptr<float>(0, row_index);
                    std::cout << "  " << row_index << ':';
                    for (int column = 0; column < std::min(6, column_count); ++column) {
                        std::cout << ' ' << values[column];
                    }
                    std::cout << '\n';
                }
            }
        }
        return 0;
    }
    catch (const cv::Exception& error) {
        std::cerr << "OpenCV error: " << error.what() << '\n';
        return 1;
    }
}
