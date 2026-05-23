#include "multi_pipeline.h"
#include <chrono>
#include <iostream>

MultiPipeline::MultiPipeline(const std::string &cfg,
                             const std::string &weights,
                             const std::string &video_path,
                             int input_w, int input_h,
                             float conf_thresh, float nms_thresh,
                             float iou_thresh, int max_lost,
                             int target_class)
    : cfg_(cfg), weights_(weights), video_path_(video_path)
    , input_w_(input_w), input_h_(input_h)
    , conf_thresh_(conf_thresh), nms_thresh_(nms_thresh)
    , iou_thresh_(iou_thresh), max_lost_(max_lost)
    , target_class_(target_class)
{
    lastTime_ = Clock::now();
    running_  = true;
    decodeThread_ = std::thread(&MultiPipeline::decodeWorker, this);
    inferThread_  = std::thread(&MultiPipeline::inferWorker,  this);
}

MultiPipeline::~MultiPipeline()
{
    running_ = false;
    if (decodeThread_.joinable()) decodeThread_.join();
    if (inferThread_.joinable())  inferThread_.join();
}

void MultiPipeline::decodeWorker()
{
    cv::VideoCapture cap;
    cap.open(video_path_);
    while (running_) {
        cv::Mat frame;
        if (!cap.read(frame)) {
            cap.set(cv::CAP_PROP_POS_FRAMES, 0);
            continue;
        }
        // 只保留最新一帧
        std::lock_guard<std::mutex> lk(frameMtx_);
        latestFrame_ = frame.clone();
    }
}

void MultiPipeline::inferWorker()
{
    Detector detector(cfg_, weights_, input_w_, input_h_,
                      conf_thresh_, nms_thresh_, target_class_);
    Tracker  tracker(iou_thresh_, max_lost_);

    while (running_) {
        // 取最新帧
        cv::Mat frame;
        {
            std::lock_guard<std::mutex> lk(frameMtx_);
            if (latestFrame_.empty()) continue;
            frame = latestFrame_.clone();
        }

        auto dets   = detector.detect(frame);
        auto tracks = tracker.update(dets);

        std::lock_guard<std::mutex> lk(trackMtx_);
        latestTracks_ = tracks;
    }
}

cv::Mat MultiPipeline::nextFrame()
{
    // 取最新原始帧
    cv::Mat frame;
    {
        std::lock_guard<std::mutex> lk(frameMtx_);
        if (latestFrame_.empty()) return {};
        frame = latestFrame_.clone();
    }

    std::this_thread::sleep_for(std::chrono::milliseconds(0));

    // 取最新 tracks
    std::vector<Track> displayTracks;
    {
        std::lock_guard<std::mutex> lk(trackMtx_);
        displayTracks = latestTracks_;
    }

    // 画框
    for (auto &t : displayTracks) {
        cv::rectangle(frame, t.bbox, {0,255,0}, 2);
        cv::putText(frame,
                    cv::format("ID:%d %.2f", t.id, t.conf),
                    {t.bbox.x, t.bbox.y-6},
                    cv::FONT_HERSHEY_SIMPLEX, 0.5, {0,255,0}, 1);
    }

    cnt_++;
    auto now = Clock::now();
    double el = std::chrono::duration<double>(now - lastTime_).count();
    if (el >= 1.0) { fps_ = cnt_/el; cnt_ = 0; lastTime_ = now; }

    cv::putText(frame,
                cv::format("MULTI FPS:%.1f persons:%d",
                           fps_, (int)displayTracks.size()),
                {8,28}, cv::FONT_HERSHEY_SIMPLEX,
                0.7, {0,200,255}, 2);

    return frame;
}