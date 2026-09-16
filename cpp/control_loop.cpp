#include <onnxruntime_cxx_api.h>
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <string>
#include <thread>
#include <vector>
#ifdef _WIN32
#define NOMINMAX
#include <windows.h>
#endif

using Clock = std::chrono::steady_clock;
using Row = std::array<float, 80>;

static double milliseconds(Clock::duration duration) {
    return std::chrono::duration<double, std::milli>(duration).count();
}

#ifdef _WIN32
struct HighResolutionTimer {
    HANDLE handle = CreateWaitableTimerExW(nullptr, nullptr, CREATE_WAITABLE_TIMER_HIGH_RESOLUTION,
                                           TIMER_MODIFY_STATE | SYNCHRONIZE);
    ~HighResolutionTimer() { if (handle) CloseHandle(handle); }
};
#endif

static void wait_until(Clock::time_point target) {
    const auto margin = std::chrono::microseconds(200);
    const auto remaining = target - Clock::now() - margin;
    if (remaining > Clock::duration::zero()) {
#ifdef _WIN32
        static HighResolutionTimer timer;
        LARGE_INTEGER due;
        due.QuadPart = -std::max<int64_t>(1, std::chrono::duration_cast<std::chrono::nanoseconds>(remaining).count() / 100);
        if (timer.handle && SetWaitableTimerEx(timer.handle, &due, 0, nullptr, nullptr, nullptr, 0))
            WaitForSingleObject(timer.handle, INFINITE);
        else std::this_thread::sleep_until(target - margin);
#else
        std::this_thread::sleep_until(target - margin);
#endif
    }
    while (Clock::now() < target) std::this_thread::yield();
}

static void write_array(std::ostream& stream, const std::vector<double>& values) {
    stream << '[';
    for (size_t i = 0; i < values.size(); ++i) {
        if (i) stream << ',';
        stream << values[i];
    }
    stream << ']';
}

int main(int argc, char** argv) {
    try {
        if (argc < 4) throw std::runtime_error("Expected model, input matrix and output paths.");
        const int calls = argc > 4 ? std::stoi(argv[4]) : 1000;
        const double period_ms = argc > 5 ? std::stod(argv[5]) : 20.0;
        if (calls < 1 || period_ms < 0) throw std::runtime_error("Invalid timing settings.");
        std::ifstream input(argv[2]);
        std::vector<Row> rows;
        Row row{};
        while (input >> row[0]) {
            for (size_t i = 1; i < row.size(); ++i)
                if (!(input >> row[i])) throw std::runtime_error("Incomplete input row.");
            rows.push_back(row);
        }
        if (rows.empty()) throw std::runtime_error("Input matrix is empty.");
        Ort::Env environment(ORT_LOGGING_LEVEL_ERROR, "control");
        Ort::SessionOptions options;
        options.SetIntraOpNumThreads(1);
        options.SetInterOpNumThreads(1);
        options.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);
#ifdef _WIN32
        const std::string model_name(argv[1]);
        const std::wstring model_path(model_name.begin(), model_name.end());
        Ort::Session session(environment, model_path.c_str(), options);
#else
        Ort::Session session(environment, argv[1], options);
#endif
        const auto memory = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
        std::array<int64_t, 2> observation_shape{1, 56};
        std::array<int64_t, 3> noise_shape{1, 8, 3};
        std::array<float, 56> observation{};
        std::array<float, 24> noise{};
        std::vector<Ort::Value> tensors;
        tensors.push_back(Ort::Value::CreateTensor<float>(memory, observation.data(), observation.size(),
                                                        observation_shape.data(), observation_shape.size()));
        tensors.push_back(Ort::Value::CreateTensor<float>(memory, noise.data(), noise.size(),
                                                        noise_shape.data(), noise_shape.size()));
        const std::array<const char*, 2> names{"observation", "noise"};
        const std::array<const char*, 1> outputs{"actions"};
        const size_t input_count = session.GetInputCount();
        if (input_count < 1 || input_count > 2) throw std::runtime_error("Unsupported model inputs.");
        auto infer = [&](int index) {
            const auto& selected = rows[static_cast<size_t>(index) % rows.size()];
            std::copy_n(selected.begin(), 56, observation.begin());
            std::copy_n(selected.begin() + 56, 24, noise.begin());
            return session.Run(Ort::RunOptions{nullptr}, names.data(), tensors.data(), input_count,
                               outputs.data(), outputs.size());
        };
        for (int i = 0; i < 100; ++i) infer(i);
        std::vector<double> inference, lateness, intervals, values;
        inference.reserve(calls); lateness.reserve(calls); intervals.reserve(calls - 1);
        double checksum = 0;
        const auto origin = Clock::now();
        auto previous = origin;
        for (int i = 0; i < calls; ++i) {
            const auto scheduled = origin + std::chrono::duration_cast<Clock::duration>(
                std::chrono::duration<double, std::milli>(i * period_ms));
            if (period_ms > 0) wait_until(scheduled);
            const auto started = Clock::now();
            auto result = infer(i);
            const auto finished = Clock::now();
            const auto* action = result[0].GetTensorData<float>();
            const size_t length = result[0].GetTensorTypeAndShapeInfo().GetElementCount();
            for (size_t j = 0; j < length; ++j) checksum += action[j];
            if (i == 0) values.assign(action, action + length);
            inference.push_back(milliseconds(finished - started));
            lateness.push_back(std::max(0.0, milliseconds(started - scheduled)));
            if (i) intervals.push_back(milliseconds(started - previous));
            previous = started;
        }
        std::ofstream output(argv[3]);
        if (!output) throw std::runtime_error("Could not open timing output.");
        output << std::setprecision(10) << "{\"calls\":" << calls << ",\"warmup\":100,\"period_ms\":"
               << period_ms << ",\"runtime_version\":\"" << OrtGetApiBase()->GetVersionString()
               << "\",\"checksum\":" << checksum << ",\"first_output\":";
        write_array(output, values);
        output << ",\"inference_ms\":"; write_array(output, inference);
        output << ",\"start_lateness_ms\":"; write_array(output, lateness);
        output << ",\"start_interval_ms\":"; write_array(output, intervals);
        output << "}\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
