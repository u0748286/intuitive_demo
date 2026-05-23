#pragma once
#include <opencv2/opencv.hpp>
#include <opencv2/dnn.hpp>
#include <vector>
#include <string>

struct BBox {
    int x, y, w, h;
    float conf;
};

class Detector {
public:
    Detector(const std::string &cfg,
             const std::string &weights,
             int input_w, int input_h,
             float conf_thresh, float nms_thresh,
             int target_class);

    std::vector<BBox> detect(const cv::Mat &frame);

private:
    cv::dnn::Net net_;
    std::vector<cv::String> outNames_;
    int input_w_, input_h_;
    int orig_w_, orig_h_;
    float conf_thresh_, nms_thresh_;
    int target_class_;
};