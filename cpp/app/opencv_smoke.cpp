#include <iostream>
#include <vector>

#include <opencv2/core.hpp>
#include <opencv2/dnn.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

int main()
{
    const cv::Mat source(8, 8, CV_8UC3, cv::Scalar(16, 32, 64));
    cv::Mat resized;
    cv::resize(source, resized, cv::Size(4, 4));

    std::vector<unsigned char> encoded;
    if (!cv::imencode(".png", resized, encoded) || encoded.empty()) {
        std::cerr << "OpenCV PNG encode smoke test failed\n";
        return 1;
    }

    const auto cpu_targets = cv::dnn::getAvailableTargets(cv::dnn::DNN_BACKEND_OPENCV);
    if (cpu_targets.empty()) {
        std::cerr << "OpenCV DNN CPU target is unavailable\n";
        return 1;
    }

    std::cout << "OpenCV " << CV_VERSION << " smoke test passed"
              << " (PNG bytes: " << encoded.size()
              << ", DNN targets: " << cpu_targets.size() << ")\n";
    return 0;
}
