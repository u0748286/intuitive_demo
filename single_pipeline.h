#pragma once
#include "detector.h"
#include "tracker.h"
#include <string>

class SinglePipeline {
public:
    SinglePipeline(const std::string &cfg,
                   const std::string &weights,
                   const std::string &video_path,
                   int input_w, int input_h,
                   float conf_thresh, float nms_thresh,
                   int target_class);

    // 处理一帧，返回带框的帧，在外部 imshow
    cv::Mat nextFrame();
    bool    isOpened() const;

private:
    Detector         detector_;
    cv::VideoCapture cap_;
    double           fps_ = 0.0;
    int              cnt_ = 0;

    using Clock = std::chrono::steady_clock;
    Clock::time_point lastTime_;
};