// Plays exported photos at real speed through ORB-SLAM3. One line per photo: seconds, state, position, milliseconds.
#include <algorithm>
#include <chrono>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <thread>
#include <opencv2/core/core.hpp>
#include <opencv2/imgcodecs.hpp>
#include <System.h>

using Clock = std::chrono::steady_clock;

int main(int count, char **arg) {
    if (count != 5) {
        std::cerr << "mono_flight VOCABULARY SETTINGS FOLDER OUTPUT\n";
        return 1;
    }
    const std::string folder = arg[3], output = arg[4];
    std::ifstream list(folder + "/rgb.txt");
    std::vector<double> times, took;
    std::vector<cv::Mat> images;
    for (std::string line; std::getline(list, line);) {
        if (line.empty() || line[0] == '#') continue;
        std::stringstream words(line);
        double seconds;
        std::string name;
        words >> seconds >> name;
        times.push_back(seconds);
        images.push_back(cv::imread(folder + "/" + name, cv::IMREAD_GRAYSCALE));
    }
    ORB_SLAM3::System slam(arg[1], arg[2], ORB_SLAM3::System::MONOCULAR, false);
    std::ofstream file(output + ".txt");
    file << std::fixed << std::setprecision(6);
    const auto start = Clock::now();
    for (size_t i = 0; i < images.size(); i++) {
        std::this_thread::sleep_until(start + std::chrono::duration_cast<Clock::duration>(std::chrono::duration<double>(times[i] - times[0])));
        const auto began = Clock::now();
        const Sophus::SE3f pose = slam.TrackMonocular(images[i], times[i]);
        took.push_back(std::chrono::duration<double, std::milli>(Clock::now() - began).count());
        const Eigen::Vector3f at = pose.inverse().translation();
        file << times[i] << " " << slam.GetTrackingState() << " " << at[0] << " " << at[1] << " " << at[2] << " " << took.back() << "\n";
    }
    slam.Shutdown();
    std::sort(took.begin(), took.end());
    std::cout << "typical " << took[took.size() / 2] << " ms, slowest 5% " << took[took.size() * 95 / 100] << " ms" << std::endl;
}
