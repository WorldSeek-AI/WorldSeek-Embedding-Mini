// Standalone Android arm64 ONNX Runtime + QNN HTP embedding example.
#include <onnxruntime_cxx_api.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

template <typename T>
void read_exact(std::istream& in, T* dst, size_t count) {
    if (!in.read(reinterpret_cast<char*>(dst), sizeof(T) * count))
        throw std::runtime_error("Truncated preprocessed input");
}

template <typename T, size_t Rank>
Ort::Value tensor(const Ort::MemoryInfo& memory, std::vector<T>& data,
                  const std::array<int64_t, Rank>& shape) {
    return Ort::Value::CreateTensor<T>(memory, data.data(), data.size(), shape.data(), shape.size());
}

void encode(std::istream& in, std::ostream& out, Ort::Session& text, Ort::Session* vision,
            const Ort::MemoryInfo& memory) {
    constexpr int width = 512, length = 128, slots = 70, dimensions = 768;
    std::array<char, 8> magic{};
    uint32_t start = 0;
    read_exact(in, magic.data(), magic.size());
    read_exact(in, &start, 1);
    if (std::string(magic.data(), magic.size()) != "WSMINI70" || start > length - slots)
        throw std::runtime_error("Incompatible input file");
    std::vector<int64_t> mask(length);
    std::vector<float> embeddings(width * length);
    read_exact(in, mask.data(), mask.size());
    read_exact(in, embeddings.data(), embeddings.size());
    std::vector<float> patches(start ? 630 * 768 : 0);
    if (start) read_exact(in, patches.data(), patches.size());

    if (start) {
        if (!vision) throw std::runtime_error("Vision session is missing");
        auto pixels = tensor(memory, patches, std::array<int64_t, 3>{1, 630, 768});
        const char* input_names[] = {"pixel_values"};
        const char* output_names[] = {"visual_slots"};
        auto outputs = vision->Run(Ort::RunOptions{nullptr}, input_names, &pixels, 1, output_names, 1);
        if (outputs.front().GetTensorTypeAndShapeInfo().GetElementCount() != slots * width)
            throw std::runtime_error("Unexpected visual output size");
        std::copy_n(outputs.front().GetTensorData<float>(), slots * width,
                    embeddings.begin() + start * width);
    }
    std::array<Ort::Value, 2> inputs{
        tensor(memory, embeddings, std::array<int64_t, 3>{1, length, width}),
        tensor(memory, mask, std::array<int64_t, 2>{1, length})
    };
    const char* input_names[] = {"inputs_embeds", "attention_mask"};
    const char* output_names[] = {"embedding"};
    auto outputs = text.Run(Ort::RunOptions{nullptr}, input_names, inputs.data(), inputs.size(),
                            output_names, 1);
    if (outputs.front().GetTensorTypeAndShapeInfo().GetElementCount() != dimensions)
        throw std::runtime_error("Unexpected embedding size");
    const float* vector = outputs.front().GetTensorData<float>();
    double norm2 = 0;
    for (int i = 0; i < dimensions; ++i) norm2 += double(vector[i]) * vector[i];
    if (!std::isfinite(norm2) || norm2 <= 0) throw std::runtime_error("Invalid embedding");
    const double norm = std::sqrt(norm2);
    out << '[' << std::setprecision(9);
    for (int i = 0; i < dimensions; ++i) out << (i ? "," : "") << vector[i] / norm;
    out << "]\n";
}

void run(const std::string& model_dir, const std::string& plugin, const std::string& backend,
         const std::string& input_file) {
    Ort::Env env(ORT_LOGGING_LEVEL_WARNING, "worldseek-mini");
    env.RegisterExecutionProviderLibrary("QNN", plugin);
    std::vector<Ort::ConstEpDevice> selected;
    for (auto device : env.GetEpDevices()) {
        const std::string name(device.EpName());
        if (name != "QNN" && name != "QNNExecutionProvider") continue;
        if (device.Device().Type() == OrtHardwareDeviceType_NPU) {
            selected = {device};
            break;
        }
        if (selected.empty()) selected.push_back(device);
    }
    if (selected.empty()) throw std::runtime_error("QNN EP not enumerated");
    const std::unordered_map<std::string, std::string> qnn_options{
        {"backend_path", backend}, {"htp_performance_mode", "burst"}, {"profiling_level", "off"}
    };
    Ort::SessionOptions options;
    options.AddConfigEntry("session.disable_cpu_ep_fallback", "1");
    options.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_EXTENDED);
    options.AppendExecutionProvider_V2(env, selected, qnn_options);
    auto memory = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);

    Ort::Session text(env, (model_dir + "/text-body-native34.onnx").c_str(), options);
    if (input_file == "--serve") {
        Ort::Session vision(env, (model_dir + "/vision70-native34.onnx").c_str(), options);
        std::cout << "WSMINI_READY" << std::endl;
        while (std::cin.peek() != std::char_traits<char>::eof()) {
            std::ostringstream reply;
            encode(std::cin, reply, text, &vision, memory);
            std::cout << "WSMINI_RESULT " << reply.str() << std::flush;
        }
        return;
    }
    std::ifstream in(input_file, std::ios::binary);
    if (!in) throw std::runtime_error("Cannot open input file");
    // A text-only request does not need a vision session.
    in.seekg(8);
    uint32_t start = 0;
    read_exact(in, &start, 1);
    in.seekg(0);
    Ort::Session vision{nullptr};
    if (start) vision = Ort::Session(env, (model_dir + "/vision70-native34.onnx").c_str(), options);
    encode(in, std::cout, text, start ? &vision : nullptr, memory);
    if (in.peek() != std::char_traits<char>::eof())
        throw std::runtime_error("Unexpected input length");
}

int main(int argc, char** argv) {
    if (argc != 5) {
        std::cerr << "Usage: qnn_embed MODEL_DIR QNN_EP_LIBRARY QNN_HTP_LIBRARY INPUT.bin|--serve\n";
        return 2;
    }
    try {
        run(argv[1], argv[2], argv[3], argv[4]);
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
