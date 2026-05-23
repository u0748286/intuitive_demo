#pragma once
#include "detector.h"
#include <vector>

struct Track {
    int         id;
    cv::Rect    bbox;
    cv::Point2f velocity;
    int         lost_frames;
    float       conf;
};

class Tracker {
public:
    Tracker(float iou_thresh, int max_lost);
    std::vector<Track> update(const std::vector<BBox> &dets);

private:
    float iou_thresh_;
    int   max_lost_;
    int   next_id_ = 0;
    std::vector<Track> tracks_;

    static float iou(const cv::Rect &a, const cv::Rect &b);
};