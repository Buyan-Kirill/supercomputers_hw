#include "cg_impl.h"
#include "timing.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstring>
#include <iostream>
#include <stdexcept>
#include <string>

namespace
{
void check_cuda(cudaError_t status, const char *operation)
{
    if (status != cudaSuccess) {
        throw std::runtime_error(std::string(operation) + ": " + cudaGetErrorString(status));
    }
}

void wait_for_timed_transfer()
{
    if (timing::enabled()) {
        check_cuda(cudaStreamSynchronize(0), "synchronize CUDA transfer");
    }
}

template<class T>
class DeviceBuffer
{
public:
    explicit DeviceBuffer(std::size_t count)
    {
        timing::Timer timer(timing::gpu_setup);
        check_cuda(cudaMalloc(&data, count * sizeof(T)), "cudaMalloc");
    }

    DeviceBuffer(const DeviceBuffer &) = delete;
    DeviceBuffer &operator=(const DeviceBuffer &) = delete;

    DeviceBuffer(DeviceBuffer &&other) : data(other.data) { other.data = nullptr; }

    ~DeviceBuffer()
    {
        if (data) {
            timing::Timer timer(timing::cleanup);
            cudaFree(data);
        }
    }

    T *get() const { return data; }
    void swap(DeviceBuffer &other) { std::swap(data, other.data); }

private:
    T *data = nullptr;
};

class CudaTimer
{
public:
    CudaTimer()
    {
        if (timing::enabled()) {
            timing::Timer timer(timing::gpu_setup);
            check_cuda(cudaEventCreate(&start), "cudaEventCreate");
            auto status = cudaEventCreate(&stop);
            if (status != cudaSuccess) {
                cudaEventDestroy(start);
                check_cuda(status, "cudaEventCreate");
            }
        }
    }

    ~CudaTimer()
    {
        if (start) {
            cudaEventDestroy(start);
            cudaEventDestroy(stop);
        }
    }

    template<class Launch>
    void run(timing::Phase phase, Launch launch) const
    {
        if (start) {
            check_cuda(cudaEventRecord(start), "cudaEventRecord");
        }
        launch();
        check_cuda(cudaGetLastError(), "CUDA kernel launch");
        if (start) {
            check_cuda(cudaEventRecord(stop), "cudaEventRecord");
            check_cuda(cudaEventSynchronize(stop), "cudaEventSynchronize");
            float milliseconds = 0.f;
            check_cuda(cudaEventElapsedTime(&milliseconds, start, stop), "cudaEventElapsedTime");
            timing::times()[phase] += milliseconds * 1.e-3;
        }
    }

private:
    cudaEvent_t start = nullptr;
    cudaEvent_t stop = nullptr;
};

constexpr int warp_size = 32;
constexpr int threads = 256;
constexpr int max_blocks = 256;

int blocks_for(std::size_t count)
{
    return static_cast<int>(std::min<std::size_t>(max_blocks, (count + threads - 1) / threads));
}

struct InteriorGrid
{
    std::size_t nx, count, stride;

    __device__ std::size_t index(std::size_t k) const
    {
        return (k / nx + 1) * stride + k % nx + 1;
    }
};

struct ApplyStencil
{
    const double *diagonal, *x;
    double *out;
    std::size_t stride;
    double wx, wy;

    __device__ void operator()(std::size_t i) const
    {
        out[i] = diagonal[i] * x[i] - wx * (x[i - 1] + x[i + 1])
                                   - wy * (x[i - stride] + x[i + stride]);
    }
};

struct Residual
{
    const double *rhs, *Ax;
    double *r;
    __device__ void operator()(std::size_t i) const { r[i] = rhs[i] - Ax[i]; }
};

struct Jacobi
{
    const double *diagonal, *r;
    double *z;
    __device__ void operator()(std::size_t i) const { z[i] = r[i] / diagonal[i]; }
};

struct Direction
{
    const double *z;
    double beta, *p;
    __device__ void operator()(std::size_t i) const { p[i] = z[i] + beta * p[i]; }
};

struct DotProduct
{
    const double *a, *b;
    __device__ double operator()(std::size_t i) const { return a[i] * b[i]; }
};

struct Functional
{
    const double *rhs, *x, *r;
    __device__ double operator()(std::size_t i) const { return (rhs[i] + r[i]) * x[i]; }
};

struct TrialStep
{
    const double *x, *p, *Ap;
    double alpha, *trial, *r;

    __device__ StepSums operator()(std::size_t i) const
    {
        trial[i] = x[i] + alpha * p[i];
        r[i] -= alpha * Ap[i];
        double step = trial[i] - x[i];
        return {step * step, r[i] * r[i]};
    }
};

template<class Op>
__global__ void for_nodes(InteriorGrid grid, Op op)
{
    for (std::size_t k = blockIdx.x * blockDim.x + threadIdx.x;
         k < grid.count; k += blockDim.x * gridDim.x) {
        op(grid.index(k));
    }
}

__device__ double add(double a, double b) { return a + b; }

__device__ StepSums add(StepSums a, StepSums b)
{
    return {a.step + b.step, a.residual + b.residual};
}

__device__ double shuffle_down(double value, int offset)
{
    return __shfl_down_sync(0xffffffffu, value, offset);
}

__device__ StepSums shuffle_down(StepSums sums, int offset)
{
    return {shuffle_down(sums.step, offset), shuffle_down(sums.residual, offset)};
}

template<class T>
__device__ T warp_sum(T value)
{
    for (int offset = warp_size / 2; offset > 0; offset /= 2) {
        value = add(value, shuffle_down(value, offset));
    }
    return value;
}

template<class T, class Op>
__global__ void partial_sums(InteriorGrid grid, Op op, T *partials)
{
    std::size_t thread = blockIdx.x * blockDim.x + threadIdx.x;
    T sum{};
    for (std::size_t k = thread; k < grid.count; k += blockDim.x * gridDim.x) {
        sum = add(sum, op(grid.index(k)));
    }
    sum = warp_sum(sum);
    if (threadIdx.x % warp_size == 0) {
        partials[thread / warp_size] = sum;
    }
}

template<class T>
__global__ void sum_partials(const T *partials, int count, T *result)
{
    T sum{};
    for (int i = threadIdx.x; i < count; i += warp_size) {
        sum = add(sum, partials[i]);
    }
    sum = warp_sum(sum);
    if (threadIdx.x == 0) {
        *result = sum;
    }
}

class HaloExchange
{
public:
    HaloExchange(const Block &block, MPI_Comm cart) : block(block), cart(cart)
    {
        if (cart != MPI_COMM_NULL) {
            MPI_Cart_shift(cart, 0, 1, &left, &right);
            MPI_Cart_shift(cart, 1, 1, &bottom, &top);
        }
        if (left != MPI_PROC_NULL || right != MPI_PROC_NULL
            || bottom != MPI_PROC_NULL || top != MPI_PROC_NULL) {
            send.resize(std::max(block.nx, block.ny));
            receive.resize(send.size());
        }
    }

    void exchange(double *x)
    {
        exchange_face(x + block.index(1, 1), bottom, x + block.index(1, block.ny + 1),
                      top, block.nx, 1, 0);
        exchange_face(x + block.index(1, block.ny), top, x + block.index(1, 0),
                      bottom, block.nx, 1, 1);
        exchange_face(x + block.index(1, 1), left, x + block.index(block.nx + 1, 1),
                      right, 1, block.ny, 2);
        exchange_face(x + block.index(block.nx, 1), right, x + block.index(0, 1),
                      left, 1, block.ny, 3);
    }

private:
    void exchange_face(const double *edge, int destination, double *ghost,
                       int source, int width, int height, int tag)
    {
        if (destination == MPI_PROC_NULL && source == MPI_PROC_NULL) {
            return;
        }
        std::size_t bytes = width * sizeof(double);
        std::size_t pitch = block.stride() * sizeof(double);
        if (destination != MPI_PROC_NULL) {
            timing::Timer timer(timing::halo_d2h);
            check_cuda(cudaMemcpy2D(send.data(), bytes, edge, pitch, bytes, height,
                                    cudaMemcpyDeviceToHost), "download halo");
        }
        {
            timing::Timer timer(timing::halo);
            MPI_Sendrecv(send.data(), width * height, MPI_DOUBLE, destination, tag,
                         receive.data(), width * height, MPI_DOUBLE, source, tag,
                         cart, MPI_STATUS_IGNORE);
        }
        if (source != MPI_PROC_NULL) {
            timing::Timer timer(timing::halo_h2d);
            check_cuda(cudaMemcpy2D(ghost, pitch, receive.data(), bytes, bytes, height,
                                    cudaMemcpyHostToDevice), "upload halo");
            wait_for_timed_transfer();
        }
    }

    Block block;
    MPI_Comm cart;
    int left = MPI_PROC_NULL, right = MPI_PROC_NULL;
    int bottom = MPI_PROC_NULL, top = MPI_PROC_NULL;
    std::vector<double> send, receive;
};

using Vector = DeviceBuffer<double>;

class CudaOps
{
public:
    explicit CudaOps(const DiscreteProblem &problem)
        : block(problem.local_block()),
          grid{static_cast<std::size_t>(block.nx),
               static_cast<std::size_t>(block.nx) * block.ny, block.stride()},
          cart(problem.communicator()), wx(problem.horizontal_weight()),
          wy(problem.vertical_weight()),
          area(problem.get_grid().x_step() * problem.get_grid().y_step()),
          blocks(blocks_for(grid.count)), halo(block, cart),
          diagonal(block.storage_size()), rhs(block.storage_size()),
          scalar_partials(blocks * threads / warp_size), scalar_result(1),
          pair_partials(blocks * threads / warp_size), pair_result(1)
    {
        upload(diagonal, problem.diagonal());
        upload(rhs, problem.right_hand_side());
    }

    Vector buffer() const
    {
        Vector values(block.storage_size());
        timing::Timer timer(timing::gpu_setup);
        check_cuda(cudaMemset(values.get(), 0, bytes()), "initialize CG buffer");
        wait_for_timed_transfer();
        return values;
    }

    void upload_solution(const std::vector<double> &source, Vector &x) const
    {
        timing::Timer timer(timing::h2d);
        std::size_t first = block.index(1, 1);
        std::size_t pitch = block.stride() * sizeof(double);
        check_cuda(cudaMemcpy2D(x.get() + first, pitch, source.data() + first, pitch,
                                block.nx * sizeof(double), block.ny, cudaMemcpyHostToDevice),
                   "upload solution");
        wait_for_timed_transfer();
    }

    void download_solution(const Vector &x, std::vector<double> &destination) const
    {
        timing::Timer timer(timing::d2h);
        check_cuda(cudaMemcpy(destination.data(), x.get(), bytes(), cudaMemcpyDeviceToHost),
                   "download solution");
    }

    void apply_operator(Vector &x, Vector &out)
    {
        halo.exchange(x.get());
        launch(timing::stencil, ApplyStencil{diagonal.get(), x.get(), out.get(), grid.stride, wx, wy});
    }

    void residual(const Vector &Ax, Vector &r) const
    {
        launch(timing::residual, Residual{rhs.get(), Ax.get(), r.get()});
    }

    void precondition(const Vector &r, Vector &z) const
    {
        launch(timing::jacobi, Jacobi{diagonal.get(), r.get(), z.get()});
    }

    void copy_direction(const Vector &z, Vector &p) const
    {
        check_cuda(cudaMemcpyAsync(p.get(), z.get(), bytes(), cudaMemcpyDeviceToDevice),
                   "copy CG direction");
    }

    void update_direction(const Vector &z, double beta, Vector &p) const
    {
        launch(timing::direction, Direction{z.get(), beta, p.get()});
    }

    double dot(const Vector &a, const Vector &b) const
    {
        double sum = reduce(timing::dot, DotProduct{a.get(), b.get()}, scalar_partials, scalar_result);
        global_sum(&sum, 1);
        return area * sum;
    }

    double functional(const Vector &x, const Vector &r) const
    {
        double sum = reduce(timing::functional, Functional{rhs.get(), x.get(), r.get()},
                            scalar_partials, scalar_result);
        global_sum(&sum, 1);
        return -0.5 * area * sum;
    }

    StepSums trial_step(const Vector &x, const Vector &p, const Vector &Ap, double alpha,
                        Vector &trial, Vector &r) const
    {
        StepSums local = reduce(timing::trial, TrialStep{x.get(), p.get(), Ap.get(), alpha,
                                                    trial.get(), r.get()}, pair_partials, pair_result);
        double sums[2] = {local.step, local.residual};
        global_sum(sums, 2);
        return {sums[0], sums[1]};
    }

private:
    std::size_t bytes() const { return block.storage_size() * sizeof(double); }

    void upload(Vector &destination, const std::vector<double> &source) const
    {
        timing::Timer timer(timing::h2d);
        check_cuda(cudaMemcpy(destination.get(), source.data(), bytes(), cudaMemcpyHostToDevice),
                   "upload CG vector");
        wait_for_timed_transfer();
    }

    void global_sum(double *sums, int count) const
    {
        if (cart != MPI_COMM_NULL) {
            timing::Timer timer(timing::collective);
            MPI_Allreduce(MPI_IN_PLACE, sums, count, MPI_DOUBLE, MPI_SUM, cart);
        }
    }

    template<class Op>
    void launch(timing::Phase phase, Op op) const
    {
        kernel_timer.run(phase, [&]() { for_nodes<<<blocks, threads>>>(grid, op); });
    }

    template<class T, class Op>
    T reduce(timing::Phase phase, Op op, const DeviceBuffer<T> &partials,
             const DeviceBuffer<T> &result) const
    {
        kernel_timer.run(phase, [&]() {
            partial_sums<<<blocks, threads>>>(grid, op, partials.get());
        });
        kernel_timer.run(timing::reduction, [&]() {
            sum_partials<<<1, warp_size>>>(partials.get(), blocks * threads / warp_size, result.get());
        });
        timing::Timer timer(timing::d2h);
        T sum;
        check_cuda(cudaMemcpy(&sum, result.get(), sizeof(T), cudaMemcpyDeviceToHost),
                   "download CUDA sum");
        return sum;
    }

    Block block;
    InteriorGrid grid;
    MPI_Comm cart;
    double wx, wy, area;
    int blocks;
    HaloExchange halo;
    Vector diagonal, rhs, scalar_partials, scalar_result;
    DeviceBuffer<StepSums> pair_partials, pair_result;
    CudaTimer kernel_timer;
};

void select_cuda_device(MPI_Comm cart)
{
    MPI_Comm local;
    {
        timing::Timer timer(timing::collective);
        MPI_Comm_split_type(cart, MPI_COMM_TYPE_SHARED, 0, MPI_INFO_NULL, &local);
    }
    int rank, size;
    MPI_Comm_rank(local, &rank);
    MPI_Comm_size(local, &size);
    int device;
    char bus_id[32] = {};
    {
        timing::Timer timer(timing::gpu_setup);
        int count = 0;
        check_cuda(cudaGetDeviceCount(&count), "cudaGetDeviceCount");
        device = count == 1 ? 0 : rank;
        if (device >= count) {
            throw std::runtime_error("No visible CUDA device for local MPI rank");
        }
        check_cuda(cudaDeviceGetPCIBusId(bus_id, sizeof(bus_id), device), "cudaDeviceGetPCIBusId");
    }
    std::vector<char> devices(size * sizeof(bus_id));
    {
        timing::Timer timer(timing::collective);
        MPI_Allgather(bus_id, sizeof(bus_id), MPI_CHAR,
                      devices.data(), sizeof(bus_id), MPI_CHAR, local);
        MPI_Comm_free(&local);
    }
    for (int i = 0; i < size; i++) {
        if (i != rank && std::strcmp(bus_id, devices.data() + i * sizeof(bus_id)) == 0) {
            throw std::runtime_error("Multiple local MPI ranks selected the same GPU");
        }
    }
    {
        timing::Timer timer(timing::gpu_setup);
        check_cuda(cudaSetDevice(device), "cudaSetDevice");
        check_cuda(cudaFree(nullptr), "initialize CUDA device");
    }
    if (timing::enabled()) {
        MPI_Comm_rank(cart, &rank);
        std::cerr << "timing rank=" + std::to_string(rank) + " gpu_pci=" + bus_id + '\n';
    }
}

}

SolverResult solve_cg_cuda(const DiscreteProblem &problem, std::vector<double> &solution,
                           const SolverOptions &options)
{
    check_cg_input(problem, solution.size(), options);
    select_cuda_device(problem.communicator());
    CudaOps ops(problem);
    auto x = ops.buffer();
    ops.upload_solution(solution, x);
    SolverResult result = solve_cg_impl(problem.get_grid(), ops, x, options);
    ops.download_solution(x, solution);
    return result;
}
