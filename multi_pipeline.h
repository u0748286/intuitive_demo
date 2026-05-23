#pragma once
#include "detector.h"
#include "tracker.h"
#include <thread>
#include <mutex>
#include <atomic>
#include <string>
#include <chrono>

class MultiPipeline {
public:
    MultiPipeline(const std::string &cfg,
                  const std::string &weights,
                  const std::string &video_path,
                  int input_w, int input_h,
                  float conf_thresh, float nms_thresh,
                  float iou_thresh, int max_lost,
                  int target_class);
    ~MultiPipeline();

    cv::Mat nextFrame();

private:
    using Clock = std::chrono::steady_clock;

    std::string video_path_;
    std::string cfg_, weights_;
    int   input_w_, input_h_;
    float conf_thresh_, nms_thresh_;
    float iou_thresh_;
    int   max_lost_;
    int   target_class_;

    // 共享单帧
    std::mutex frameMtx_;
    cv::Mat    latestFrame_;

    // 共享 tracks
    std::mutex         trackMtx_;
    std::vector<Track> latestTracks_;

    std::atomic<bool> running_{false};
    std::thread       decodeThread_;
    std::thread       inferThread_;

    double            fps_ = 0.0;
    int               cnt_ = 0;
    Clock::time_point lastTime_;

    void decodeWorker();
    void inferWorker();
};