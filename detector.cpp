#include "detector.h"

Detector::Detector(const std::string &cfg,
                   const std::string &weights,
                   int input_w, int input_h,
                   float conf_thresh, float nms_thresh,
                   int target_class)
    : input_w_(input_w), input_h_(input_h)
    , conf_thresh_(conf_thresh), nms_thresh_(nms_thresh)
    , target_class_(target_class)
    , orig_w_(0), orig_h_(0)
{
    net_ = cv::dnn::readNetFromDarknet(cfg, weights);
    net_.setPreferableBackend(cv::dnn::DNN_BACKEND_OPENCV);
    net_.setPreferableTarget(cv::dnn::DNN_TARGET_CPU);
    outNames_ = net_.getUnconnectedOutLayersNames();
}

std::vector<BBox> Detector::detect(const cv::Mat &frame)
{
    orig_w_ = frame.cols;
    orig_h_ = frame.rows;

    cv::Mat blob = cv::dnn::blobFromImage(
        frame, 1.0/255.0, {input_w_, input_h_}, {}, true, false);
    net_.setInput(blob);

    std::vector<cv::Mat> outs;
    net_.forward(outs, outNames_);

    std::vector<cv::Rect> rects;
    std::vector<float>    confs;

    for (auto &out : outs) {
        for (int i = 0; i < out.rows; ++i) {
            const float *row = out.ptr<float>(i);
            float obj_conf = row[4];
            if (obj_conf < conf_thresh_) continue;

            float cls_conf = row[5 + target_class_] * obj_conf;
            if (cls_conf < conf_thresh_) continue;

            float cx = row[0]*orig_w_, cy = row[1]*orig_h_;
            float bw = row[2]*orig_w_, bh = row[3]*orig_h_;
            rects.push_back({(int)(cx-bw/2),(int)(cy-bh/2),
                             (int)bw,(int)bh});
            confs.push_back(cls_conf);
        }
    }

    std::vector<int> idx;
    cv::dnn::NMSBoxes(rects, confs, conf_thresh_, nms_thresh_, idx);

    std::vector<BBox> result;
    for (int i : idx)
        result.push_back({rects[i].x, rects[i].y,
                          rects[i].width, rects[i].height, confs[i]});
    return result;
}