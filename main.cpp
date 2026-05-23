#include "single_pipeline.h"
#include "multi_pipeline.h"
#include <opencv2/opencv.hpp>
#include <thread>
#include <atomic>

// ── 统一参数 ──────────────────────────────────────
static const std::string CFG_PATH    = "E:/QTProjs/intuitive_demo/yolov4-tiny.cfg";
static const std::string WEIGHT_PATH = "E:/QTProjs/intuitive_demo/yolov4-tiny.weights";
static const std::string VIDEO_PATH  = "E:/QTProjs/intuitive_demo/parkinglots.mp4";

static const int   TARGET_CLASS = 2;     // 0=person, 2=car
static const float CONF_THRESH  = 0.4f;
static const float NMS_THRESH   = 0.45f;
static const float IOU_THRESH   = 0.2f;
static const int   MAX_LOST     = 0;
static const int   INPUT_W      = 416;
static const int   INPUT_H      = 416;

std::atomic<bool> quit{false};

void singleThread(SinglePipeline *single)
{
    while (!quit) {
        cv::Mat frame = single->nextFrame();
        if (!frame.empty())
            cv::imshow("Single-Thread", frame);
        if (cv::waitKey(1) == 'q') { quit = true; break; }
    }
}

void multiThread(MultiPipeline *multi)
{
    while (!quit) {
        cv::Mat frame = multi->nextFrame();
        if (!frame.empty())
            cv::imshow("Multi-Thread", frame);
        if (cv::waitKey(1) == 'q') { quit = true; break; }
    }
}

int main()
{
    SinglePipeline single(CFG_PATH, WEIGHT_PATH, VIDEO_PATH,
                          INPUT_W, INPUT_H,
                          CONF_THRESH, NMS_THRESH, TARGET_CLASS);

    MultiPipeline  multi(CFG_PATH, WEIGHT_PATH, VIDEO_PATH,
                        INPUT_W, INPUT_H,
                        CONF_THRESH, NMS_THRESH,
                        IOU_THRESH, MAX_LOST, TARGET_CLASS);

    std::thread t1(singleThread, &single);
    std::thread t2(multiThread,  &multi);

    t1.join();
    t2.join();

    cv::destroyAllWindows();
    return 0;
}