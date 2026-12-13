#ifndef MESH_DECOMPOSER_POINTS_MANAGER_HPP
#define MESH_DECOMPOSER_POINTS_MANAGER_HPP


#include <algorithm>
#include <chrono>
#include <functional>
#include <iostream>
#include <memory>
#include <numeric>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#include <mpi.h>
#include <mpi_utils/exchange.hpp>
#include <mpi_utils/mpi_reduce.hpp>
#include <mpi_utils/serialize/Serializable.hpp>
#include <mpi_utils/serialize/Serializer.hpp>

#include "../environment/EnvironmentAgent.hpp"
#include "../error.hpp"
#include "../load_balancing/LoadBalancer.hpp"
#include "../runtime_log.hpp"
#include "ExchangeFieldIO.hpp"

#define IMBALANCE_FACTOR 1.15

struct EmptyPayload
{
};

/*! \brief How an exchange interprets `indicesToWorkWith`.
    OnlyIndices: the input is a global array shared by all ranks and
    `indicesToWorkWith` is this rank's slice; only that slice is exchanged
    (MadCart).
    AllPointsFlagIndices: the input is this rank's own points; all of them are
    exchanged, and `indicesToWorkWith` marks the participating ones. MadVoro
    partial builds need this, since non-participating points still act as
    neighbours and their cell data must migrate with them.
    For a full index list the two scopes are equivalent. */
enum class ExchangeScope
{
    OnlyIndices,
    AllPointsFlagIndices
};

template<typename PointT, typename PayloadT = EmptyPayload>
struct ExchangePoint : public Serializable
{
    static_assert(
        points_manager_detail::is_exchange_field_v<PointT>,
        "PointT must be Serializable or trivially copyable");
    static_assert(
        points_manager_detail::is_exchange_field_v<PayloadT>,
        "PayloadT must be Serializable or trivially copyable");

    size_t originalIndex = 0;
    PointT point{};
    double weight = 0.0;
    PayloadT payload{};
    bool participating = false;

    ExchangePoint() = default;

    size_t dump(Serializer *serializer) const override
    {
        size_t bytes = 0;
        bytes += serializer->insert(this->originalIndex);
        bytes += points_manager_detail::ExchangeFieldIO<PointT>::dump(this->point, serializer);
        bytes += serializer->insert(this->weight);
        bytes += points_manager_detail::ExchangeFieldIO<PayloadT>::dump(this->payload, serializer);
        bytes += serializer->insert(this->participating);
        return bytes;
    }

    size_t load(const Serializer *serializer, size_t byteOffset) override
    {
        size_t bytes = 0;
        bytes += serializer->extract(this->originalIndex, byteOffset);
        bytes += points_manager_detail::ExchangeFieldIO<PointT>::load(this->point, serializer, byteOffset + bytes);
        bytes += serializer->extract(this->weight, byteOffset + bytes);
        bytes += points_manager_detail::ExchangeFieldIO<PayloadT>::load(this->payload, serializer, byteOffset + bytes);
        bytes += serializer->extract(this->participating, byteOffset + bytes);
        return bytes;
    }
};

template<typename PointT, typename PayloadT = EmptyPayload>
struct PointsExchangeResult
{
    std::vector<PointT> newPoints;
    std::vector<double> newWeights;
    std::vector<PayloadT> newPayloads;
    std::vector<size_t> newIndices;
    std::vector<bool> participatingIndices;
    std::vector<int> sentProcessors;
    std::vector<std::vector<size_t>> sentIndicesToProcessors;
    std::vector<size_t> indicesToSelf;
};

template<typename PointT, typename PayloadT = EmptyPayload>
class PointsManager
{
public:
    inline PointsManager(const PointT &ll, const PointT &ur, const MPI_Comm &comm = MPI_COMM_WORLD)
        : ll(ll), ur(ur), comm(comm), totalWeight(0), hadRebalance(false)
    {
        MPI_Comm_size(this->comm, &this->size);
        MPI_Comm_rank(this->comm, &this->rank);
    }

    virtual ~PointsManager() = default;

    virtual std::shared_ptr<PointsManager<PointT, PayloadT>> clone(void) const = 0;

    virtual std::string getTypeName() const = 0;

    PointsManager &operator=(const PointsManager &other) = delete;

    virtual PointsExchangeResult<PointT, PayloadT> exchange(
        const std::vector<PointT> &allPoints,
        const std::vector<double> &allWeights,
        const std::vector<PayloadT> &payloads,
        const std::vector<size_t> &indicesToWorkWith,
        bool noExchange,
        ExchangeScope scope = ExchangeScope::OnlyIndices) = 0;

    virtual void rebalance(const std::vector<PointT> &points, const std::vector<double> &weights = std::vector<double>()) = 0;

    virtual const std::shared_ptr<EnvironmentAgent<PointT>> getEnvironmentAgent() const = 0;

    virtual void setLoadBalancer(std::shared_ptr<LoadBalancer<PointT>> loadBalancer) = 0;

    virtual std::shared_ptr<LoadBalancer<PointT>> getLoadBalancer(void) = 0;

    virtual const std::shared_ptr<LoadBalancer<PointT>> getLoadBalancer(void) const = 0;

    //! \brief A loop over n tasks the exchanges run their per-point work on (the points' owners); unset, it is serial
    using ParallelFor = std::function<void(size_t n, const std::function<void(size_t)> &task)>;
    inline void setParallelFor(ParallelFor loop) { this->parallelFor = std::move(loop); }

    inline bool didRebalance(void) const { return this->hadRebalance; }

    void setImbalanceTolerance(double tolerance);

    void reportImbalance(size_t localPointCount) const;

    bool checkForRebalance(double myWeight) const;

    bool shouldRebalance(const std::vector<double> &weights) const;

    inline bool shouldRebalance(void) const { return this->checkForRebalance(this->totalWeight); }

    PointsExchangeResult<PointT, PayloadT> update(
        const std::vector<PointT> &allPoints,
        const std::vector<double> &allWeights,
        const std::vector<PayloadT> &payloads,
        const std::vector<size_t> &indicesToWorkWith,
        bool doRebalance = true,
        bool doExchange = true,
        ExchangeScope scope = ExchangeScope::OnlyIndices);

protected:
    PointT ll, ur;
    MPI_Comm comm;
    int rank, size;
    double totalWeight;
    double imbalanceTolerance = IMBALANCE_FACTOR;
    bool hadRebalance;
    ParallelFor parallelFor;

    // Identity exchange (single rank or suppressed exchange), where every point stays:
    // builds what pointsExchange returns without packing or MPI collectives.
    PointsExchangeResult<PointT, PayloadT> keepAllPoints(
        const std::vector<PointT> &allPoints,
        const std::vector<double> &allWeights,
        const std::vector<PayloadT> &payloads,
        const std::vector<size_t> &indicesToWorkWith,
        bool sendAll) const
    {
        PointsExchangeResult<PointT, PayloadT> result;
        if(sendAll)
        {
            const size_t n = allPoints.size();
            if(allWeights.size() < n || payloads.size() < n)
            {
                throw DomainDecompError("Identity exchange needs a weight and a payload for every point");
            }
            result.newPoints = allPoints;
            result.newWeights.assign(allWeights.begin(), allWeights.begin() + static_cast<std::ptrdiff_t>(n));
            result.newPayloads.assign(payloads.begin(), payloads.begin() + static_cast<std::ptrdiff_t>(n));
            result.newIndices.resize(n);
            std::iota(result.newIndices.begin(), result.newIndices.end(), size_t(0));
            result.participatingIndices.assign(n, false);
            for(const size_t &pointIdx : indicesToWorkWith)
            {
                result.participatingIndices.at(pointIdx) = true;
            }
        }
        else
        {
            result.newPoints.reserve(indicesToWorkWith.size());
            result.newWeights.reserve(indicesToWorkWith.size());
            result.newPayloads.reserve(indicesToWorkWith.size());
            result.newIndices.reserve(indicesToWorkWith.size());
            for(const size_t &pointIdx : indicesToWorkWith)
            {
                result.newPoints.push_back(allPoints.at(pointIdx));
                result.newWeights.push_back(allWeights.at(pointIdx));
                result.newPayloads.push_back(payloads.at(pointIdx));
                result.newIndices.push_back(pointIdx);
            }
            result.participatingIndices.assign(indicesToWorkWith.size(), true);
        }
        result.indicesToSelf = result.newIndices;
        return result;
    }

    template<typename DetermineFunc>
    PointsExchangeResult<PointT, PayloadT> pointsExchange(
        const DetermineFunc &func,
        const std::vector<PointT> &allPoints,
        const std::vector<double> &allWeights,
        const std::vector<PayloadT> &payloads,
        const std::vector<size_t> &indicesToWorkWith,
        ExchangeScope scope) const;
};

template<typename PointT, typename PayloadT>
void PointsManager<PointT, PayloadT>::setImbalanceTolerance(double tolerance)
{
    this->imbalanceTolerance = tolerance;
}

template<typename PointT, typename PayloadT>
void PointsManager<PointT, PayloadT>::reportImbalance(size_t localPointCount) const
{
    struct
    {
        double weight;
        int rank;
    } myWeightedRank, maxWeighted, minWeighted;
    myWeightedRank.weight = this->totalWeight;
    myWeightedRank.rank = this->rank;
    MPI_Allreduce(&myWeightedRank, &maxWeighted, 1, MPI_DOUBLE_INT, MPI_MAXLOC, this->comm);
    MPI_Allreduce(&myWeightedRank, &minWeighted, 1, MPI_DOUBLE_INT, MPI_MINLOC, this->comm);
    double avgWeight;
    MPI_Allreduce(&this->totalWeight, &avgWeight, 1, MPI_DOUBLE, MPI_SUM, this->comm);
    avgWeight /= static_cast<double>(this->size);

    size_t maxRankPointCount = localPointCount;
    MPI_Bcast(&maxRankPointCount, 1, MPI_UNSIGNED_LONG_LONG, maxWeighted.rank, this->comm);

    auto [maxPointsRank, maxPointsVal] = MPI_Max_loc(static_cast<int>(localPointCount), this->comm);
    auto [minPointsRank, minPointsVal] = MPI_Min_loc(static_cast<int>(localPointCount), this->comm);

    if(this->rank == 0 && mesh_decomposer_runtime_log_detail::Detailed())
    {
        std::cout << "Imbalance report: max weight is " << maxWeighted.weight << " in rank " << maxWeighted.rank
                  << " (" << maxRankPointCount << " points)"
                  << ", min weight is " << minWeighted.weight << " in rank " << minWeighted.rank
                  << ", average weight is " << avgWeight
                  << ", points: max=" << maxPointsVal << " (rank " << maxPointsRank << "), min=" << minPointsVal << " (rank " << minPointsRank << ")"
                  << std::endl;
    }
}

template<typename PointT, typename PayloadT>
bool PointsManager<PointT, PayloadT>::checkForRebalance(double myWeight) const
{
    struct
    {
        double weight;
        int rank;
    } myWeightRanked, maxWeight;

    double totalWeight;
    MPI_Allreduce(&myWeight, &totalWeight, 1, MPI_DOUBLE, MPI_SUM, this->comm);
    double idealWeight = totalWeight / this->size;
    myWeightRanked.weight = myWeight;
    myWeightRanked.rank = this->rank;
    MPI_Allreduce(&myWeightRanked, &maxWeight, 1, MPI_DOUBLE_INT, MPI_MAXLOC, this->comm);
    if(this->rank == 0 && mesh_decomposer_runtime_log_detail::Detailed())
    {
        std::cout << "Max weight in rank " << maxWeight.rank << ", its weight is " << maxWeight.weight
                  << ", ideal is " << idealWeight << std::endl;
    }
    if(maxWeight.weight >= (this->imbalanceTolerance * idealWeight))
    {
        if(this->rank == 0 && mesh_decomposer_runtime_log_detail::Detailed())
        {
            std::cout << "Doing rebalance!" << std::endl;
        }
        return true;
    }
    return false;
}

template<typename PointT, typename PayloadT>
bool PointsManager<PointT, PayloadT>::shouldRebalance(const std::vector<double> &weights) const
{
    double totalWeight = std::accumulate(weights.cbegin(), weights.cend(), 0.0);
    return this->checkForRebalance(totalWeight);
}

template<typename PointT, typename PayloadT>
PointsExchangeResult<PointT, PayloadT> PointsManager<PointT, PayloadT>::update(
    const std::vector<PointT> &allPoints,
    const std::vector<double> &allWeights,
    const std::vector<PayloadT> &payloads,
    const std::vector<size_t> &indicesToWorkWith,
    bool doRebalance,
    bool doExchange,
    ExchangeScope scope)
{
    std::chrono::high_resolution_clock::time_point start, end;

    start = std::chrono::high_resolution_clock::now();
    PointsExchangeResult<PointT, PayloadT> result =
        this->exchange(allPoints, allWeights, payloads, indicesToWorkWith, not doExchange, scope);

    this->totalWeight = std::accumulate(result.newWeights.cbegin(), result.newWeights.cend(), 0.0);
    end = std::chrono::high_resolution_clock::now();
    if(this->rank == 0 && mesh_decomposer_runtime_log_detail::Detailed())
    {
        std::cout << "Time for exchange: " << std::chrono::duration<double>(end - start).count() << " seconds" << std::endl;
    }

    this->hadRebalance = false;

    if(doRebalance and this->checkForRebalance(this->totalWeight))
    {
        this->hadRebalance = true;
        start = std::chrono::high_resolution_clock::now();
        if(this->getEnvironmentAgent() == nullptr)
        {
            throw DomainDecompError("PointsManager::update: environment agent is null during rebalance");
        }
        // Rebalance must see each point once globally.  Callers that pass local
        // arrays (MadVoro) already satisfy that, but callers that pass the global
        // array plus an ownership slice (MadCart::BuildParallel) would otherwise
        // contribute every point from every rank: the border gather then moves
        // ranks x N pairs, which is both wasteful and overflows the int byte count
        // in weightedBalance3RootGather at high rank counts.  Restricting to the
        // owned slice yields the same borders, since uniform duplication does not
        // move a cumulative-weight split.  With AllPointsFlagIndices every local
        // point is owned, participating or not.
        bool useAllPointsDirectly = (scope == ExchangeScope::AllPointsFlagIndices);
        if(!useAllPointsDirectly && indicesToWorkWith.size() == allPoints.size())
        {
            useAllPointsDirectly = true;
            for(size_t i = 0; i < indicesToWorkWith.size(); ++i)
            {
                if(indicesToWorkWith[i] != i)
                {
                    useAllPointsDirectly = false;
                    break;
                }
            }
        }
        if(useAllPointsDirectly)
        {
            if(allWeights.size() == allPoints.size())
            {
                this->rebalance(allPoints, allWeights);
            }
            else if(allWeights.size() > allPoints.size())
            {
                std::vector<double> ownedPointWeights(
                    allWeights.begin(), allWeights.begin() + static_cast<std::ptrdiff_t>(allPoints.size()));
                this->rebalance(allPoints, ownedPointWeights);
            }
            else
            {
                this->rebalance(allPoints, std::vector<double>());
            }
        }
        else
        {
            std::vector<PointT> ownedPoints;
            std::vector<double> ownedPointWeights;
            ownedPoints.reserve(indicesToWorkWith.size());
            ownedPointWeights.reserve(indicesToWorkWith.size());
            for(const size_t &pointIdx : indicesToWorkWith)
            {
                ownedPoints.push_back(allPoints[pointIdx]);
                if(pointIdx < allWeights.size())
                {
                    ownedPointWeights.push_back(allWeights[pointIdx]);
                }
            }
            this->rebalance(ownedPoints,
                            ownedPointWeights.size() == ownedPoints.size() ? ownedPointWeights
                                                                           : std::vector<double>());
        }
        result = this->exchange(allPoints, allWeights, payloads, indicesToWorkWith, not doExchange, scope);
        this->totalWeight = std::accumulate(result.newWeights.cbegin(), result.newWeights.cend(), 0.0);
        end = std::chrono::high_resolution_clock::now();
        if(this->rank == 0 && mesh_decomposer_runtime_log_detail::Detailed())
        {
            std::cout << "Time for load balancing: " << std::chrono::duration<double>(end - start).count() << " seconds" << std::endl;
        }
        this->reportImbalance(result.newPoints.size());
    }
    return result;
}

template<typename PointT, typename PayloadT>
template<typename DetermineFunc>
PointsExchangeResult<PointT, PayloadT> PointsManager<PointT, PayloadT>::pointsExchange(
    const DetermineFunc &func,
    const std::vector<PointT> &allPoints,
    const std::vector<double> &allWeights,
    const std::vector<PayloadT> &payloads,
    const std::vector<size_t> &indicesToWorkWith,
    ExchangeScope scope) const
{
    const bool sendAll = (scope == ExchangeScope::AllPointsFlagIndices);
    if(this->size == 1)
    {
        return this->keepAllPoints(allPoints, allWeights, payloads, indicesToWorkWith, sendAll);
    }
    std::vector<size_t> sentIndices;
    if(sendAll)
    {
        sentIndices.resize(allPoints.size());
        std::iota(sentIndices.begin(), sentIndices.end(), 0);
    }
    else
    {
        sentIndices = indicesToWorkWith;
    }

    std::vector<ExchangePoint<PointT, PayloadT>> data;
    data.reserve(sentIndices.size());
    for(const size_t &pointIdx : sentIndices)
    {
        ExchangePoint<PointT, PayloadT> &entry = data.emplace_back();
        entry.originalIndex = pointIdx;
        entry.point = allPoints[pointIdx];
        entry.weight = allWeights[pointIdx];
        entry.payload = payloads[pointIdx];
        entry.participating = not sendAll;
    }
    if(sendAll)
    {
        for(const size_t &pointIdx : indicesToWorkWith)
        {
            data[pointIdx].participating = true;
        }
    }

    const auto forEachPoint = [this](size_t n, const std::function<void(size_t)> &task)
    {
        if(this->parallelFor)
            this->parallelFor(n, task);
        else
            MPI_serial_for()(n, task);
    };
    ExchangeAnswer<ExchangePoint<PointT, PayloadT>> answer = dataExchange(data, func, this->comm, forEachPoint);

    PointsExchangeResult<PointT, PayloadT> toReturn;

    toReturn.indicesToSelf.reserve(answer.indicesToMe.size());
    for(size_t localIdx : answer.indicesToMe)
    {
        toReturn.indicesToSelf.push_back(sentIndices[localIdx]);
    }

    toReturn.sentProcessors = std::move(answer.processesSend);
    toReturn.sentIndicesToProcessors.resize(answer.indicesToProcesses.size());
    for(size_t i = 0; i < answer.indicesToProcesses.size(); ++i)
    {
        toReturn.sentIndicesToProcessors[i].reserve(answer.indicesToProcesses[i].size());
        for(size_t localIdx : answer.indicesToProcesses[i])
        {
            toReturn.sentIndicesToProcessors[i].push_back(sentIndices[localIdx]);
        }
    }

    const std::vector<ExchangePoint<PointT, PayloadT>> &ans = answer.output;
    toReturn.newPoints.reserve(ans.size());
    toReturn.newWeights.reserve(ans.size());
    toReturn.newPayloads.reserve(ans.size());
    toReturn.newIndices.reserve(ans.size());
    toReturn.participatingIndices.reserve(ans.size());

    for(const ExchangePoint<PointT, PayloadT> &exchangedPoint : ans)
    {
        toReturn.newPoints.push_back(exchangedPoint.point);
        toReturn.newWeights.push_back(exchangedPoint.weight);
        toReturn.newPayloads.push_back(exchangedPoint.payload);
        toReturn.newIndices.push_back(exchangedPoint.originalIndex);
        toReturn.participatingIndices.push_back(exchangedPoint.participating);
    }

    return toReturn;
}


#endif // MESH_DECOMPOSER_POINTS_MANAGER_HPP
