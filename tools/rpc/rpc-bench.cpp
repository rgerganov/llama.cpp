// ggml-rpc-bench: measure latency and throughput of the RPC backend

#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-rpc.h"
#include "ggml-rpc/transport.h"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <unordered_map>
#include <vector>

static_assert(RPC_PROTO_MAJOR_VERSION == 12, "RPC protocol has changed - update ggml-rpc-bench");

// protocol definitions copied from ggml-rpc.cpp, only the ones used here
enum rpc_cmd : uint8_t {
    RPC_CMD_ALLOC_BUFFER      = 0,
    RPC_CMD_GET_ALIGNMENT     = 1,
    RPC_CMD_GET_MAX_SIZE      = 2,
    RPC_CMD_BUFFER_GET_BASE   = 3,
    RPC_CMD_FREE_BUFFER       = 4,
    RPC_CMD_SET_TENSOR        = 6,
    RPC_CMD_GET_TENSOR        = 8,
    RPC_CMD_GET_DEVICE_MEMORY = 11,
    RPC_CMD_HELLO             = 14,
    RPC_CMD_DEVICE_COUNT      = 15,
};

#pragma pack(push, 1)
struct rpc_tensor {
    uint64_t id;
    uint32_t type;
    uint64_t buffer;
    uint32_t ne[GGML_MAX_DIMS];
    uint32_t nb[GGML_MAX_DIMS];
    uint32_t op;
    int32_t  op_params[GGML_MAX_OP_PARAMS / sizeof(int32_t)];
    int32_t  flags;
    uint64_t src[GGML_MAX_SRC];
    uint64_t view_src;
    uint64_t view_offs;
    uint64_t data;
    char name[GGML_MAX_NAME];

    int32_t use_count;
};

struct rpc_msg_hello_req {
    uint8_t conn_caps[RPC_CONN_CAPS_SIZE];
};

struct rpc_msg_hello_rsp {
    uint8_t major;
    uint8_t minor;
    uint8_t patch;
    uint8_t flags;
    uint8_t conn_caps[RPC_CONN_CAPS_SIZE];
};

struct rpc_msg_device_count_rsp {
    uint32_t device_count;
};

struct rpc_msg_device_req {
    uint32_t device;
};

struct rpc_msg_alloc_buffer_req {
    uint32_t device;
    uint64_t size;
};

struct rpc_msg_alloc_buffer_rsp {
    uint64_t remote_ptr;
    uint64_t remote_size;
};

struct rpc_msg_u64 {
    uint64_t value;
};

struct rpc_msg_get_device_memory_rsp {
    uint64_t free_mem;
    uint64_t total_mem;
};

struct rpc_msg_set_tensor_req {
    rpc_tensor tensor;
    uint8_t    cache_flag;
    uint64_t   offset;
};

struct rpc_msg_get_tensor_req {
    rpc_tensor tensor;
    uint64_t offset;
    uint64_t size;
};
#pragma pack(pop)

//
// server
//

static constexpr uint64_t SERVER_ALIGNMENT = 64;
// fake device address, the client never reads it
static constexpr uint64_t SERVER_BASE_PTR  = 0x10000;

struct bench_server {
    socket_ptr sock;
    std::unordered_map<uint64_t, uint64_t> buffers; // remote_ptr -> size
    uint64_t next_ptr = 1;
    std::vector<uint8_t> scratch;

    template <typename T>
    bool recv_req(T & req) {
        uint64_t size;
        return sock->recv_data(&size, sizeof(size)) && size == sizeof(T) && sock->recv_data(&req, sizeof(T));
    }

    bool send_rsp(const void * data, uint64_t size) {
        return sock->send_data(&size, sizeof(size)) && sock->send_data(data, size) && sock->flush();
    }

    template <typename T>
    bool send_rsp(const T & rsp) {
        return send_rsp(&rsp, sizeof(rsp));
    }

    bool check_region(const rpc_tensor & t, uint64_t offset, uint64_t size) {
        auto it = buffers.find(t.buffer);
        if (it == buffers.end() || t.data < SERVER_BASE_PTR) {
            fprintf(stderr, "error: invalid tensor buffer\n");
            return false;
        }
        const uint64_t start = t.data - SERVER_BASE_PTR;
        if (start > it->second || offset > it->second - start || size > it->second - start - offset) {
            fprintf(stderr, "error: tensor region out of bounds\n");
            return false;
        }
        return true;
    }

    bool hello() {
        uint8_t cmd;
        uint64_t size;
        rpc_msg_hello_req req;
        if (!sock->recv_data(&cmd, 1) || cmd != RPC_CMD_HELLO) {
            fprintf(stderr, "error: expected HELLO\n");
            return false;
        }
        if (!sock->recv_data(&size, sizeof(size)) || size != sizeof(req) || !sock->recv_data(&req, sizeof(req))) {
            fprintf(stderr, "error: bad HELLO request\n");
            return false;
        }
        rpc_msg_hello_rsp rsp = {};
        rsp.major = RPC_PROTO_MAJOR_VERSION;
        rsp.minor = RPC_PROTO_MINOR_VERSION;
        rsp.patch = RPC_PROTO_PATCH_VERSION;
        sock->get_caps(rsp.conn_caps);
        if (!send_rsp(rsp)) {
            return false;
        }
        sock->update_caps(req.conn_caps);
        return true;
    }

    bool set_tensor() {
        uint64_t input_size;
        rpc_msg_set_tensor_req req;
        if (!sock->recv_data(&input_size, sizeof(input_size)) || input_size < sizeof(req) || !sock->recv_data(&req, sizeof(req))) {
            return false;
        }
        const uint64_t size = input_size - sizeof(req);
        if (!check_region(req.tensor, req.offset, size)) {
            return false;
        }
        // same chunk size as rpc-server
        const size_t chunk_size = 16*1024*1024;
        if (scratch.size() < std::min<uint64_t>(size, chunk_size)) {
            scratch.resize(std::min<uint64_t>(size, chunk_size));
        }
        for (uint64_t done = 0; done < size; ) {
            const size_t n = std::min<uint64_t>(size - done, chunk_size);
            if (!sock->recv_data(scratch.data(), n)) {
                return false;
            }
            done += n;
        }
        return true;
    }

    bool get_tensor() {
        rpc_msg_get_tensor_req req;
        if (!recv_req(req) || !check_region(req.tensor, req.offset, req.size)) {
            return false;
        }
        if (scratch.size() < req.size) {
            scratch.resize(req.size);
        }
        return send_rsp(scratch.data(), req.size);
    }

    bool serve_cmd(uint8_t cmd) {
        switch (cmd) {
            case RPC_CMD_DEVICE_COUNT: {
                uint64_t size;
                return sock->recv_data(&size, sizeof(size)) && size == 0 && send_rsp(rpc_msg_device_count_rsp{ 1 });
            }
            case RPC_CMD_GET_ALIGNMENT: {
                rpc_msg_device_req req;
                return recv_req(req) && send_rsp(rpc_msg_u64{ SERVER_ALIGNMENT });
            }
            case RPC_CMD_GET_MAX_SIZE: {
                rpc_msg_device_req req;
                return recv_req(req) && send_rsp(rpc_msg_u64{ SIZE_MAX });
            }
            case RPC_CMD_GET_DEVICE_MEMORY: {
                rpc_msg_device_req req;
                return recv_req(req) && send_rsp(rpc_msg_get_device_memory_rsp{ 1ull << 40, 1ull << 40 });
            }
            case RPC_CMD_ALLOC_BUFFER: {
                rpc_msg_alloc_buffer_req req;
                if (!recv_req(req)) {
                    return false;
                }
                const uint64_t ptr = next_ptr++;
                buffers[ptr] = req.size;
                return send_rsp(rpc_msg_alloc_buffer_rsp{ ptr, req.size });
            }
            case RPC_CMD_BUFFER_GET_BASE: {
                rpc_msg_u64 req;
                if (!recv_req(req) || buffers.find(req.value) == buffers.end()) {
                    return false;
                }
                return send_rsp(rpc_msg_u64{ SERVER_BASE_PTR });
            }
            case RPC_CMD_FREE_BUFFER: {
                rpc_msg_u64 req;
                return recv_req(req) && buffers.erase(req.value) == 1;
            }
            case RPC_CMD_SET_TENSOR:
                return set_tensor();
            case RPC_CMD_GET_TENSOR:
                return get_tensor();
            default:
                fprintf(stderr, "error: unsupported command %d\n", cmd);
                return false;
        }
    }

    void serve() {
        if (!hello()) {
            return;
        }
        printf("client connected, transport: %s\n", sock->transport_name());
        uint8_t cmd;
        while (sock->recv_data(&cmd, 1)) {
            if (!serve_cmd(cmd)) {
                break;
            }
        }
    }
};

static int run_server(const std::string & host, int port) {
    if (!rpc_transport_init()) {
        fprintf(stderr, "error: failed to initialize RPC transport\n");
        return 1;
    }
    auto server_sock = socket_t::create_server(host.c_str(), port);
    if (server_sock == nullptr) {
        fprintf(stderr, "error: failed to listen on %s:%d\n", host.c_str(), port);
        return 1;
    }
    printf("listening on %s:%d\n", host.c_str(), port);
    while (true) {
        auto client_sock = server_sock->accept();
        if (client_sock == nullptr) {
            fprintf(stderr, "error: accept failed\n");
            break;
        }
        bench_server server;
        server.sock = client_sock;
        server.serve();
        printf("client disconnected\n");
    }
    rpc_transport_shutdown();
    return 1;
}

//
// client
//

// sizes of real transfers: activations between pipeline stages (F32, n_embd x n_tokens),
// logits read back by the client (F32, n_vocab) and weights sent at load time
static const std::vector<size_t> default_sizes = {
    2048*4,             // tg activation, n_embd 2048 (Qwen3-30B-A3B)
    4096*4,             // tg activation, n_embd 4096 (Llama-3-8B)
    8192*4,             // tg activation, n_embd 8192 (Llama-3-70B)
    128256*4,           // logits, n_vocab 128256 (Llama-3)
    2048*512*4,         // pp activation, n_embd 2048, ubatch 512
    4096*512*4,         // pp activation, n_embd 4096, ubatch 512
    8192*512*4,         // pp activation, n_embd 8192, ubatch 512
    4096*14336/256*144, // weight, ffn 4096x14336 Q4_K (Llama-3-8B)
};

static std::string format_size(size_t size) {
    char buf[32];
    if (size >= 1024*1024) {
        snprintf(buf, sizeof(buf), "%.2f MiB", size / (1024.0*1024.0));
    } else if (size >= 1024) {
        snprintf(buf, sizeof(buf), "%.2f KiB", size / 1024.0);
    } else {
        snprintf(buf, sizeof(buf), "%zu B", size);
    }
    return buf;
}

static bool parse_size(const std::string & str, size_t & size) {
    char * end = nullptr;
    const unsigned long long value = strtoull(str.c_str(), &end, 10);
    if (end == str.c_str()) {
        return false;
    }
    size_t mult = 1;
    std::string suffix = end;
    if (suffix == "K" || suffix == "k") {
        mult = 1024;
    } else if (suffix == "M" || suffix == "m") {
        mult = 1024*1024;
    } else if (suffix == "G" || suffix == "g") {
        mult = 1024*1024*1024;
    } else if (!suffix.empty()) {
        return false;
    }
    size = value * mult;
    return size > 0;
}

using bench_clock = std::chrono::steady_clock;

static double elapsed_s(bench_clock::time_point t0) {
    return std::chrono::duration<double>(bench_clock::now() - t0).count();
}

// SET_TENSOR returns once the data is in the local socket buffer and has no response.
// The server runs commands in order, so the response to any later command shows that it has received all data before it
static void remote_fence(const std::string & endpoint) {
    size_t free_mem, total_mem;
    ggml_backend_rpc_get_device_memory(endpoint.c_str(), 0, &free_mem, &total_mem);
}

// runs fn until min_time has passed, returns the number of runs and the time taken
template <typename F>
static void bench_loop(double min_time, F fn, uint64_t & n_runs, double & time_s, const std::string & endpoint) {
    fn();
    remote_fence(endpoint);
    n_runs = 0;
    const auto t0 = bench_clock::now();
    do {
        fn();
        n_runs++;
    } while (elapsed_s(t0) < min_time);
    remote_fence(endpoint);
    time_s = elapsed_s(t0);
}

// runs fn until min_time has passed and returns the time of each run in us, empty if fn fails
template <typename F>
static std::vector<double> latency_loop(double min_time, F fn) {
    std::vector<double> samples;
    for (int i = 0; i < 100; i++) {
        if (!fn()) {
            return samples;
        }
    }
    const auto t0 = bench_clock::now();
    auto t = t0;
    do {
        if (!fn()) {
            samples.clear();
            return samples;
        }
        const auto t1 = bench_clock::now();
        samples.push_back(std::chrono::duration<double, std::micro>(t1 - t).count());
        t = t1;
    } while (std::chrono::duration<double>(t - t0).count() < min_time);
    return samples;
}

static void print_latency(const char * path, const char * transport, std::vector<double> samples) {
    std::sort(samples.begin(), samples.end());
    const size_t n = samples.size();
    double total = 0;
    for (double v : samples) {
        total += v;
    }
    printf("| %11s | %9s | %10.0f | %8.2f | %8.2f | %8.2f | %8.2f |\n", path, transport, 1e6 * n / total,
           samples[0], samples[n/2], samples[std::min(n - 1, n*99/100)], samples[n - 1]);
}

// sends a command over the socket without the RPC backend and waits for the response
template <typename req_t, typename rsp_t>
static bool raw_call(const socket_ptr & sock, uint8_t cmd, const req_t & req, rsp_t & rsp) {
    const uint64_t req_size = sizeof(req);
    uint64_t rsp_size;
    return sock->send_data(&cmd, 1) && sock->send_data(&req_size, sizeof(req_size)) &&
           sock->send_data(&req, sizeof(req)) && sock->flush() &&
           sock->recv_data(&rsp_size, sizeof(rsp_size)) && rsp_size == sizeof(rsp) && sock->recv_data(&rsp, sizeof(rsp));
}

// GET_DEVICE_MEMORY round trips on a socket of its own, so the time of the RPC backend dispatcher is not included
static bool bench_raw_latency(const std::string & endpoint, double min_time) {
    const size_t pos = endpoint.find(':');
    if (pos == std::string::npos) {
        fprintf(stderr, "error: invalid endpoint: %s\n", endpoint.c_str());
        return false;
    }
    const std::string host = endpoint.substr(0, pos);
    const int port = atoi(endpoint.c_str() + pos + 1);
    if (!rpc_transport_init()) {
        fprintf(stderr, "error: failed to initialize RPC transport\n");
        return false;
    }
    socket_ptr sock = socket_t::connect(host.c_str(), port);
    if (sock == nullptr) {
        fprintf(stderr, "error: failed to connect to %s\n", endpoint.c_str());
        return false;
    }
    rpc_msg_hello_req hello_req = {};
    rpc_msg_hello_rsp hello_rsp = {};
    sock->get_caps(hello_req.conn_caps);
    if (!raw_call(sock, RPC_CMD_HELLO, hello_req, hello_rsp) || hello_rsp.major != RPC_PROTO_MAJOR_VERSION) {
        fprintf(stderr, "error: HELLO failed\n");
        return false;
    }
    sock->update_caps(hello_rsp.conn_caps);

    const rpc_msg_device_req req = { 0 };
    rpc_msg_get_device_memory_rsp rsp;
    auto samples = latency_loop(min_time, [&]() { return raw_call(sock, RPC_CMD_GET_DEVICE_MEMORY, req, rsp); });
    if (samples.empty()) {
        fprintf(stderr, "error: GET_DEVICE_MEMORY failed\n");
        return false;
    }
    print_latency("raw socket", sock->transport_name(), samples);
    return true;
}

static int run_client(const std::string & endpoint, const std::vector<size_t> & sizes, double min_time) {
    printf("## latency\n\n");
    printf("| %11s | %9s | %10s | %8s | %8s | %8s | %8s |\n", "path", "transport", "cmds/s", "min us", "p50 us", "p99 us", "max us");
    printf("| %11s | %9s | %10s | %8s | %8s | %8s | %8s |\n", "----------", "--------:", "---------:", "-------:", "-------:", "-------:", "-------:");
    // rpc-server serves one connection at a time, so the raw socket is closed before the RPC backend connects
    if (!bench_raw_latency(endpoint, min_time)) {
        return 1;
    }

    ggml_backend_buffer_type_t buft = ggml_backend_rpc_buffer_type(endpoint.c_str(), 0);
    if (buft == nullptr) {
        fprintf(stderr, "error: failed to connect to %s\n", endpoint.c_str());
        return 1;
    }

    size_t max_size = 0;
    for (size_t size : sizes) {
        max_size = std::max(max_size, size);
    }

    ggml_init_params params = {
        /* .mem_size   = */ ggml_tensor_overhead(),
        /* .mem_buffer = */ nullptr,
        /* .no_alloc   = */ true,
    };
    ggml_context * ctx = ggml_init(params);
    ggml_tensor * tensor = ggml_new_tensor_1d(ctx, GGML_TYPE_I8, max_size);
    ggml_backend_buffer_t buffer = ggml_backend_alloc_ctx_tensors_from_buft(ctx, buft);
    if (buffer == nullptr) {
        fprintf(stderr, "error: failed to allocate remote buffer of %s\n", format_size(max_size).c_str());
        ggml_free(ctx);
        return 1;
    }

    std::vector<uint8_t> data(max_size);
    for (size_t i = 0; i < max_size; i++) {
        data[i] = (uint8_t) i;
    }

    const char * transport = ggml_backend_rpc_get_transport(endpoint.c_str());

    print_latency("RPC backend", transport, latency_loop(min_time, [&]() {
        size_t free_mem, total_mem;
        ggml_backend_rpc_get_device_memory(endpoint.c_str(), 0, &free_mem, &total_mem);
        return true;
    }));
    printf("\n## throughput\n\n");

    printf("| %10s | %10s | %10s | %10s | %10s | %9s |\n", "size", "SET Mbps", "SET us", "GET Mbps", "GET us", "transport");
    printf("| %10s | %10s | %10s | %10s | %10s | %9s |\n", "---------:", "---------:", "---------:", "---------:", "---------:", "--------:");
    for (size_t size : sizes) {
        uint64_t n_set, n_get;
        double t_set, t_get;
        bench_loop(min_time, [&]() { ggml_backend_tensor_set(tensor, data.data(), 0, size); }, n_set, t_set, endpoint);
        bench_loop(min_time, [&]() { ggml_backend_tensor_get(tensor, data.data(), 0, size); }, n_get, t_get, endpoint);
        printf("| %10s | %10.1f | %10.1f | %10.1f | %10.1f | %9s |\n", format_size(size).c_str(),
               8e-6 * size * n_set / t_set, 1e6 * t_set / n_set,
               8e-6 * size * n_get / t_get, 1e6 * t_get / n_get,
               transport);
        fflush(stdout);
    }

    ggml_backend_buffer_free(buffer);
    ggml_free(ctx);
    return 0;
}

//
// main
//

static void print_usage(const char * prog) {
    fprintf(stderr, "usage: %s server [options]\n", prog);
    fprintf(stderr, "       %s client [options]\n\n", prog);
    fprintf(stderr, "server options:\n");
    fprintf(stderr, "  -H, --host HOST          host to bind to (default: 127.0.0.1)\n");
    fprintf(stderr, "  -p, --port PORT          port to bind to (default: 50052)\n");
    fprintf(stderr, "client options:\n");
    fprintf(stderr, "  -e, --endpoint HOST:PORT server endpoint (default: 127.0.0.1:50052)\n");
    fprintf(stderr, "  -s, --sizes S1,S2,...    tensor sizes in bytes, K/M/G suffix allowed (default: sizes from real models)\n");
    fprintf(stderr, "  -t, --time SECONDS       minimum time for each test (default: 1)\n");
    fprintf(stderr, "common options:\n");
    fprintf(stderr, "  --no-rdma                disable RDMA, use TCP only\n");
    fprintf(stderr, "  -h, --help               show this help and exit\n");
}

int main(int argc, char ** argv) {
    setvbuf(stdout, nullptr, _IOLBF, 0);
    if (argc < 2) {
        print_usage(argv[0]);
        return 1;
    }
    const std::string mode = argv[1];
    if (mode == "-h" || mode == "--help") {
        print_usage(argv[0]);
        return 0;
    }
    if (mode != "server" && mode != "client") {
        print_usage(argv[0]);
        return 1;
    }

    std::string host     = "127.0.0.1";
    int         port     = 50052;
    std::string endpoint = "127.0.0.1:50052";
    double      min_time = 1.0;
    std::vector<size_t> sizes = default_sizes;

    for (int i = 2; i < argc; i++) {
        const std::string arg = argv[i];
        const bool has_value = i + 1 < argc;
        if ((arg == "-H" || arg == "--host") && has_value) {
            host = argv[++i];
        } else if ((arg == "-p" || arg == "--port") && has_value) {
            port = atoi(argv[++i]);
            if (port <= 0 || port > 65535) {
                fprintf(stderr, "error: invalid port\n");
                return 1;
            }
        } else if ((arg == "-e" || arg == "--endpoint") && has_value) {
            endpoint = argv[++i];
        } else if ((arg == "-t" || arg == "--time") && has_value) {
            min_time = atof(argv[++i]);
            if (min_time <= 0) {
                fprintf(stderr, "error: invalid time\n");
                return 1;
            }
        } else if ((arg == "-s" || arg == "--sizes") && has_value) {
            sizes.clear();
            std::string list = argv[++i];
            size_t pos = 0;
            while (pos <= list.size()) {
                size_t next = list.find(',', pos);
                if (next == std::string::npos) {
                    next = list.size();
                }
                size_t size;
                if (!parse_size(list.substr(pos, next - pos), size)) {
                    fprintf(stderr, "error: invalid size list: %s\n", list.c_str());
                    return 1;
                }
                sizes.push_back(size);
                pos = next + 1;
            }
        } else if (arg == "--no-rdma") {
            setenv("GGML_RPC_NO_RDMA", "1", 1);
        } else if (arg == "-h" || arg == "--help") {
            print_usage(argv[0]);
            return 0;
        } else {
            fprintf(stderr, "error: invalid argument: %s\n", arg.c_str());
            print_usage(argv[0]);
            return 1;
        }
    }

    if (mode == "server") {
        return run_server(host, port);
    }
    return run_client(endpoint, sizes, min_time);
}
