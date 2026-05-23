#include "single_pipeline.h"
#include <chrono>

SinglePipeline::SinglePipeline(const std::string &cfg,
                               const std::string &weights,
                               const std::string &video_path,
                               int input_w, int input_h,
                               float conf_thresh, float nms_thresh,
                               int target_class)
    : detector_(cfg, weights, input_w, input_h,
                conf_thresh, nms_thresh, target_class)
{
    cap_.open(video_path);
    lastTime_ = Clock::now();
}

bool SinglePipeline::isOpened() const { return cap_.isOpened(); }

cv::Mat SinglePipeline::nextFrame()
{
    cv::Mat frame;
    if (!cap_.read(frame)) {
        cap_.set(cv::CAP_PROP_POS_FRAMES, 0);
        return {};
    }

    auto dets = detector_.detect(frame);

    // 画框
    for (auto &d : dets) {
        cv::rectangle(frame, {d.x,d.y,d.w,d.h}, {0,255,0}, 2);
        cv::putText(frame, cv::format("%.2f", d.conf),
                    {d.x, d.y-6},
                    cv::FONT_HERSHEY_SIMPLEX, 0.5, {0,255,0}, 1);
    }

    // FPS
    cnt_++;
    auto now = Clock::now();
    double el = std::chrono::duration<double>(now-lastTime_).count();
    if (el >= 1.0) { fps_=cnt_/el; cnt_=0; lastTime_=now; }

    cv::putText(frame,
                cv::format("SINGLE FPS:%.1f persons:%d",
                           fps_, (int)dets.size()),
                {8,28}, cv::FONT_HERSHEY_SIMPLEX, 0.7, {0,200,255}, 2);

    return frame;
}