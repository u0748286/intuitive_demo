#include "tracker.h"
#include <algorithm>

Tracker::Tracker(float iou_thresh, int max_lost)
    : iou_thresh_(iou_thresh), max_lost_(max_lost) {}

float Tracker::iou(const cv::Rect &a, const cv::Rect &b)
{
    cv::Rect inter = a & b;
    if (inter.area() <= 0) return 0.f;
    return (float)inter.area() /
           (float)(a.area() + b.area() - inter.area());
}

std::vector<Track> Tracker::update(const std::vector<BBox> &dets)
{
    std::vector<bool> matched(dets.size(), false);

    for (auto &t : tracks_) {
        int best_i = -1; float best_iou = iou_thresh_;
        for (int i = 0; i < (int)dets.size(); ++i) {
            if (matched[i]) continue;
            cv::Rect dr{dets[i].x, dets[i].y, dets[i].w, dets[i].h};
            float v = iou(t.bbox, dr);
            if (v > best_iou) { best_iou = v; best_i = i; }
        }
        if (best_i >= 0) {
            cv::Rect nr{dets[best_i].x, dets[best_i].y,
                        dets[best_i].w, dets[best_i].h};
            t.velocity    = {(float)(nr.x - t.bbox.x),
                          (float)(nr.y - t.bbox.y)};
            t.bbox        = nr;
            t.conf        = dets[best_i].conf;
            t.lost_frames = 0;
            matched[best_i] = true;
        } else {
            t.bbox.x += (int)t.velocity.x;
            t.bbox.y += (int)t.velocity.y;
            t.lost_frames++;
            std::cerr << "  lost id=" << t.id
                      << " lost_frames=" << t.lost_frames
                      << " max_lost=" << max_lost_ << std::endl;
        }
    }

    // erase 之前打印
    int before = tracks_.size();
    tracks_.erase(
        std::remove_if(tracks_.begin(), tracks_.end(),
                       [max_lost = this->max_lost_](const Track &t){
                           return t.lost_frames > max_lost;
                       }),
        tracks_.end());
    int after = tracks_.size();
    std::cerr << "erased: " << (before-after) << std::endl;

    for (int i = 0; i < (int)dets.size(); ++i) {
        if (matched[i]) continue;
        Track nt;
        nt.id          = next_id_++;
        nt.bbox        = {dets[i].x, dets[i].y, dets[i].w, dets[i].h};
        nt.velocity    = {0, 0};
        nt.lost_frames = 0;
        nt.conf        = dets[i].conf;
        tracks_.push_back(nt);
    }

    std::cerr << "tracks size: " << tracks_.size()
              << " dets size: " << dets.size() << std::endl;

    return tracks_;
}