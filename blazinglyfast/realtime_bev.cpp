#include <librealsense2/rs.hpp>
#include <opencv2/opencv.hpp>
#include <iostream>
#include <vector>
#include <cmath>

using namespace std;
using namespace cv;

struct Params {
    float res = 0.002f;       // meters per BEV cell
    float bin_height = 0.05f; // vertical bin height in meters
    float xmin = -0.6f, xmax = 0.6f;
    float ymin = -0.6f, ymax = 0.6f;
    float zmin = 0.1f,  zmax = 2.5f;
};

struct CamIntr {
    float fx, fy, cx, cy, depth_scale;
};

struct BevBuffers {
    int H=0, W=0;
    Mat density;    // CV_32S counts per cell
    Mat height_max; // CV_32F top Z per cell
    Mat top_rgb;    // CV_8UC3
};

inline void backproject(int u, int v, uint16_t d_raw, const CamIntr& K,
                        float& X, float& Y, float& Z) {
    Z = d_raw * K.depth_scale;
    X = (u - K.cx) * Z / K.fx;
    Y = (v - K.cy) * Z / K.fy;
}

void reset_buffers(BevBuffers& buf, int H, int W) {
    buf.H = H; buf.W = W;
    buf.density   = Mat::zeros(H, W, CV_32S);
    buf.height_max = Mat::zeros(H, W, CV_32F);
    buf.top_rgb    = Mat::zeros(H, W, CV_8UC3);
}

void process_frame_to_bev(const Mat& color_bgr, const Mat& depth_u16,
                          const CamIntr& K, const Params& P, BevBuffers& buf)
{
    const int imgH = depth_u16.rows;
    const int imgW = depth_u16.cols;

    const int bevW = (int)ceil((P.xmax - P.xmin) / P.res);
    const int bevH = (int)ceil((P.ymax - P.ymin) / P.res);

    if (buf.H != bevH || buf.W != bevW) {
        reset_buffers(buf, bevH, bevW);
    } else {
        buf.density.setTo(0);
        buf.height_max.setTo(0);
        buf.top_rgb.setTo(Scalar(0,0,0));
    }

    for (int v = 0; v < imgH; v++) {
        const uint16_t* drow = depth_u16.ptr<uint16_t>(v);
        const Vec3b* crow = color_bgr.ptr<Vec3b>(v);
        for (int u = 0; u < imgW; u++) {
            uint16_t d = drow[u];
            if (!d) continue;

            float X,Y,Z;
            backproject(u,v,d,K,X,Y,Z);
            if (Z < P.zmin || Z > P.zmax) continue;

            int ix = (int)((X - P.xmin) / P.res);
            int iy = (int)((Y - P.ymin) / P.res);
            if (ix<0 || ix>=bevW || iy<0 || iy>=bevH) continue;

            buf.density.at<int>(iy,ix)++;
            if (Z > buf.height_max.at<float>(iy,ix)) {
                buf.height_max.at<float>(iy,ix) = Z;
                buf.top_rgb.at<Vec3b>(iy,ix) = crow[u]; // BGR
            }
        }
    }
}

static inline Mat visNormalizeU8(const Mat& srcF32) {
    double minv,maxv;
    minMaxLoc(srcF32, &minv, &maxv);
    Mat out;
    if (maxv > minv) {
        srcF32.convertTo(out, CV_8U, 255.0/(maxv-minv), -minv*255.0/(maxv-minv));
    } else {
        out = Mat::zeros(srcF32.size(), CV_8U);
    }
    return out;
}

int main() {
    Params P;

    // Start RealSense pipeline
    rs2::pipeline pipe;
    rs2::config cfg;
    cfg.enable_stream(RS2_STREAM_COLOR, 640, 480, RS2_FORMAT_BGR8, 30);
    cfg.enable_stream(RS2_STREAM_DEPTH, 640, 480, RS2_FORMAT_Z16, 30);
    auto profile = pipe.start(cfg);
    rs2::align align_to_color(RS2_STREAM_COLOR);

    // Camera intrinsics
    auto color_prof = profile.get_stream(RS2_STREAM_COLOR).as<rs2::video_stream_profile>();
    auto depth_sensor = profile.get_device().first<rs2::depth_sensor>();
    float depth_scale = depth_sensor.get_depth_scale();

    auto intr = color_prof.get_intrinsics();
    CamIntr K{intr.fx, intr.fy, intr.ppx, intr.ppy, depth_scale};

    BevBuffers bev;

    while (true) {
        rs2::frameset frames = pipe.wait_for_frames();
        frames = align_to_color.process(frames);

        rs2::video_frame color = frames.get_color_frame();
        rs2::depth_frame depth = frames.get_depth_frame();
        if (!color || !depth) continue;

        Mat color_bgr(Size(color.get_width(), color.get_height()), CV_8UC3,
                      (void*)color.get_data(), Mat::AUTO_STEP);
        Mat depth_u16(Size(depth.get_width(), depth.get_height()), CV_16U,
                      (void*)depth.get_data(), Mat::AUTO_STEP);

        // Process into BEV maps
        process_frame_to_bev(color_bgr, depth_u16, K, P, bev);

        // Visualizations
        Mat density_vis;
        normalize(bev.density, density_vis, 0, 255, NORM_MINMAX, CV_8U);
        Mat height_vis = visNormalizeU8(bev.height_max);

        // Depth visualization (apply colormap)
        Mat depth_vis;
        depth_u16.convertTo(depth_vis, CV_8U, 255.0 / 4000.0); // scale up to ~4m
        applyColorMap(depth_vis, depth_vis, COLORMAP_JET);

        // Show windows
        imshow("Live RGB", color_bgr);
        imshow("Live Depth", depth_vis);
        imshow("BEV Top RGB", bev.top_rgb);
        imshow("BEV Density", density_vis);
        imshow("BEV Height Max", height_vis);

        int key = waitKey(1);
        if (key == 27 || key == 'q') break;
    }

    pipe.stop();
    return 0;
}
