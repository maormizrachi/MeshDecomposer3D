#ifndef MESH_DECOMPOSER_INTERLEAVED_HILBERT_LOAD_BALANCER_HPP
#define MESH_DECOMPOSER_INTERLEAVED_HILBERT_LOAD_BALANCER_HPP

#ifdef RICH_MPI

#include <algorithm>
#include <cmath>
#include <iostream>
#include <limits>
#include <numeric>
#include <utility>
#include <vector>

#include "HilbertLoadBalancer.hpp"

/**
 * A Hilbert load balancer in which a rank may own several disjoint ranges of the curve.
 *
 * rebalance() cuts the curve into piecesPerRank * size pieces of equal weight and deals them out in turn (piece i to
 * rank i mod size), so a cluster of work that covers several consecutive pieces lands on several ranks.
 * rebalanceByClasses() instead gives every rank a fair share of every class of points (e.g. the time bins of
 * individual time steps).  With piecesPerRank <= 1, rebalance() is the positional HilbertLoadBalancer one.
 */
template<typename PointT>
class InterleavedHilbertLoadBalancer : public HilbertLoadBalancer<PointT>
{
public:
    static constexpr const char *type_name = "interleaved_hilbert";

    //! \brief What a rebalanceByClasses() cut planned
    struct ClassCutStats
    {
        int pieces = 0;
        int ranges = 0;
        int constrainedClasses = 0;
        double plannedClassSkew = 0;
        double plannedOwnedSkew = 0;
    };

    //! \brief Ranges given by boundaries and their owners (empty owners: positional, one range per rank)
    InterleavedHilbertLoadBalancer(std::shared_ptr<HilbertConvertor3D<PointT>> convertor,
                                   std::shared_ptr<const Kernelization3D::IndexingKernel3D<PointT>> indexing,
                                   int piecesPerRank,
                                   const std::vector<curve_index_t> &boundaries = std::vector<curve_index_t>(),
                                   const std::vector<int> &owners = std::vector<int>())
        : HilbertLoadBalancer<PointT>(std::move(convertor), std::move(indexing), std::vector<curve_index_t>()), piecesPerRank(piecesPerRank)
    {
        this->setRanges(boundaries, owners);
    }

    ~InterleavedHilbertLoadBalancer() override = default;

    std::string getTypeName() const override { return type_name; }

    const std::vector<int> &getRangeOwners(void) const override { return this->owners; }

    int getOwnerOfIndex(curve_index_t d) const override;

    inline int getPiecesPerRank(void) const { return this->piecesPerRank; }

    //! \brief Collective. Cuts piecesPerRank * size pieces of equal weight and deals them out in turn
    void rebalance(const std::vector<PointT> &points, const std::vector<double> &weights) override;

    /**
     * Collective. Every point has a class (classes[i] < classTotals.size()), and classTotals holds the global count
     * of each class. A class is "constrained" when an even split of it over the ranks is within threshold
     * (size * ceil(count / size) / count <= threshold). Every rank gets a fair share of the points and of every
     * constrained class:
     * 1. Cut the curve into piecesPerRank * size pieces of equal weight, where a point weighs 1 plus, for a
     *    constrained class c, points / count_c, so pieces are fine where a class is dense.
     * 2. Count the points and the constrained-class points of every piece.
     * 3. Give the pieces out greedily (largest first, a point of class c counting 2^(highest constrained class - c))
     *    to the rank whose worst normalized load over points and constrained classes grows least.
     * 4. Merge consecutive pieces of the same owner.
     */
    ClassCutStats rebalanceByClasses(const std::vector<PointT> &points, const std::vector<size_t> &classes,
                                     const std::vector<unsigned long long> &classTotals, double threshold);

    std::shared_ptr<LoadBalancer<PointT>> clone(void) const override;

    void printInfo(void) override;

protected:
    //! \brief Keeps every range's owner with its closing boundary, so a rank keeps its ranges across a box change
    void sortBoundaries(void) override;

private:
    void setRanges(const std::vector<curve_index_t> &newBoundaries, const std::vector<int> &newOwners);

    std::vector<curve_index_t> curveIndices(const std::vector<PointT> &points) const;

    int piecesPerRank;
    // Owner of every range; empty for positional ownership (range i belongs to rank i)
    std::vector<int> owners;
};

template<typename PointT>
void InterleavedHilbertLoadBalancer<PointT>::setRanges(const std::vector<curve_index_t> &newBoundaries, const std::vector<int> &newOwners)
{
    // the inputs are the same on every rank (plans computed alike, restart data read by all), so all ranks throw together
    if(!newOwners.empty() && newOwners.size() != newBoundaries.size())
    {
        DomainDecompError eo("InterleavedHilbertLoadBalancer: range owners do not match the boundaries");
        eo.addEntry("range owners", newOwners.size());
        eo.addEntry("boundaries", newBoundaries.size());
        throw eo;
    }
    for(size_t i = 0; i < newOwners.size(); ++i)
    {
        if(newOwners[i] < 0 || newOwners[i] >= this->size)
        {
            DomainDecompError eo("InterleavedHilbertLoadBalancer: range owner is not a rank of the communicator");
            eo.addEntry("range", i);
            eo.addEntry("owner", newOwners[i]);
            eo.addEntry("ranks", this->size);
            throw eo;
        }
    }
    this->boundaries = newBoundaries;
    this->owners = newOwners;
    this->sortBoundaries();
}

template<typename PointT>
void InterleavedHilbertLoadBalancer<PointT>::sortBoundaries(void)
{
    if(this->owners.empty())
    {
        this->HilbertLoadBalancer<PointT>::sortBoundaries();
        return;
    }
    std::vector<std::pair<curve_index_t, int>> pairs(this->boundaries.size());
    for(size_t i = 0; i < this->boundaries.size(); ++i)
    {
        pairs[i] = {this->boundaries[i], this->owners[i]};
    }
    std::stable_sort(pairs.begin(), pairs.end(), [](const std::pair<curve_index_t, int> &a, const std::pair<curve_index_t, int> &b) { return a.first < b.first; });
    for(size_t i = 0; i < pairs.size(); ++i)
    {
        this->boundaries[i] = pairs[i].first;
        this->owners[i] = pairs[i].second;
    }
}

template<typename PointT>
int InterleavedHilbertLoadBalancer<PointT>::getOwnerOfIndex(curve_index_t d) const
{
    if(this->owners.empty())
    {
        return this->HilbertLoadBalancer<PointT>::getOwnerOfIndex(d);
    }
    size_t index = std::distance(this->boundaries.cbegin(), std::upper_bound(this->boundaries.cbegin(), this->boundaries.cend(), d));
    return this->owners[std::min<size_t>(index, this->owners.size() - 1)];
}

template<typename PointT>
std::vector<curve_index_t> InterleavedHilbertLoadBalancer<PointT>::curveIndices(const std::vector<PointT> &points) const
{
    if(this->getConvertor() == nullptr)
    {
        throw DomainDecompError("InterleavedHilbertLoadBalancer: convertor was not initialized yet");
    }
    std::vector<curve_index_t> indices;
    indices.reserve(points.size());
    for(const PointT &point : points)
    {
        indices.push_back(this->getCurveIndex(point));
    }
    return indices;
}

template<typename PointT>
void InterleavedHilbertLoadBalancer<PointT>::rebalance(const std::vector<PointT> &points, const std::vector<double> &weights)
{
    if(this->piecesPerRank <= 1)
    {
        this->owners.clear();
        this->HilbertLoadBalancer<PointT>::rebalance(points, weights);
        return;
    }
    const int pieces = this->piecesPerRank * this->size;
    std::vector<curve_index_t> newBoundaries = getWeightedBorders3(this->curveIndices(points), weights, std::less<curve_index_t>{}, this->comm, pieces);
    if(newBoundaries.size() != static_cast<size_t>(pieces))
    {
        DomainDecompError eo("InterleavedHilbertLoadBalancer::rebalance: unexpected piece count");
        eo.addEntry("pieces", pieces);
        eo.addEntry("boundaries", newBoundaries.size());
        throw eo;
    }
    std::vector<int> newOwners(newBoundaries.size());
    for(size_t piece = 0; piece < newOwners.size(); ++piece)
    {
        newOwners[piece] = static_cast<int>(piece % static_cast<size_t>(this->size));
    }
    this->setRanges(newBoundaries, newOwners);
}

template<typename PointT>
typename InterleavedHilbertLoadBalancer<PointT>::ClassCutStats InterleavedHilbertLoadBalancer<PointT>::rebalanceByClasses(
    const std::vector<PointT> &points, const std::vector<size_t> &classes, const std::vector<unsigned long long> &classTotals, double threshold)
{
    if(points.size() != classes.size())
    {
        throw DomainDecompError("InterleavedHilbertLoadBalancer::rebalanceByClasses: points and classes differ in size");
    }
    const int ranks = this->size;
    auto constrained = [&](size_t c)
    {
        const unsigned long long count = classTotals[c];
        if(count == 0)
        {
            return false;
        }
        const unsigned long long perRank = (count + static_cast<unsigned long long>(ranks) - 1) / static_cast<unsigned long long>(ranks);
        return static_cast<double>(ranks) * static_cast<double>(perRank) / static_cast<double>(count) <= threshold;
    };
    std::vector<int> constrainedIndex(classTotals.size(), -1);
    std::vector<size_t> constrainedClasses;
    for(size_t c = 0; c < classTotals.size(); ++c)
    {
        if(constrained(c))
        {
            constrainedIndex[c] = static_cast<int>(constrainedClasses.size());
            constrainedClasses.push_back(c);
        }
    }
    const size_t constrainedCount = constrainedClasses.size();
    const unsigned long long globalPoints = std::accumulate(classTotals.cbegin(), classTotals.cend(), 0ULL);

    // 1. the weighted cut
    std::vector<curve_index_t> indices = this->curveIndices(points);
    std::vector<double> weights(points.size(), 1.0);
    for(size_t i = 0; i < points.size(); ++i)
    {
        if(classes[i] >= classTotals.size())
        {
            throw DomainDecompError("InterleavedHilbertLoadBalancer::rebalanceByClasses: a point's class has no total");
        }
        const int k = constrainedIndex[classes[i]];
        if(k >= 0)
        {
            weights[i] += static_cast<double>(globalPoints) / static_cast<double>(classTotals[constrainedClasses[static_cast<size_t>(k)]]);
        }
    }
    const int pieces = std::max(1, this->piecesPerRank) * ranks;
    std::vector<curve_index_t> borders = getWeightedBorders3(indices, weights, std::less<curve_index_t>{}, this->comm, pieces);
    if(borders.size() != static_cast<size_t>(pieces))
    {
        DomainDecompError eo("InterleavedHilbertLoadBalancer::rebalanceByClasses: unexpected piece count");
        eo.addEntry("pieces", pieces);
        eo.addEntry("boundaries", borders.size());
        throw eo;
    }

    // 2. points and constrained-class points per piece
    const size_t width = constrainedCount + 1;
    std::vector<unsigned long long> histogram(static_cast<size_t>(pieces) * width, 0);
    for(size_t i = 0; i < points.size(); ++i)
    {
        const size_t piece = std::min<size_t>(static_cast<size_t>(std::distance(borders.cbegin(), std::upper_bound(borders.cbegin(), borders.cend(), indices[i]))),
                                              static_cast<size_t>(pieces - 1));
        ++histogram[piece * width];
        const int k = constrainedIndex[classes[i]];
        if(k >= 0)
        {
            ++histogram[piece * width + 1 + static_cast<size_t>(k)];
        }
    }
    MPI_Allreduce(MPI_IN_PLACE, histogram.data(), static_cast<int>(histogram.size()), MPI_UNSIGNED_LONG_LONG, MPI_SUM, this->comm);

    // 3. greedy assignment, the same on every rank
    const int highest = constrainedClasses.empty() ? 0 : static_cast<int>(constrainedClasses.back());
    std::vector<double> priority(static_cast<size_t>(pieces), 0);
    for(size_t piece = 0; piece < static_cast<size_t>(pieces); ++piece)
    {
        priority[piece] = static_cast<double>(histogram[piece * width]);
        for(size_t k = 0; k < constrainedCount; ++k)
        {
            priority[piece] += std::ldexp(static_cast<double>(histogram[piece * width + 1 + k]), highest - static_cast<int>(constrainedClasses[k]));
        }
    }
    std::vector<size_t> order(static_cast<size_t>(pieces));
    std::iota(order.begin(), order.end(), size_t(0));
    std::stable_sort(order.begin(), order.end(), [&priority](size_t a, size_t b) { return priority[a] > priority[b]; });

    std::vector<double> mean(width, 0);
    mean[0] = static_cast<double>(globalPoints) / ranks;
    for(size_t k = 0; k < constrainedCount; ++k)
    {
        mean[1 + k] = static_cast<double>(classTotals[constrainedClasses[k]]) / ranks;
    }
    std::vector<double> load(static_cast<size_t>(ranks) * width, 0);
    std::vector<double> worst(static_cast<size_t>(ranks), 0);
    std::vector<int> pieceOwners(static_cast<size_t>(pieces), 0);
    for(const size_t piece : order)
    {
        int bestRank = 0;
        double bestCost = std::numeric_limits<double>::infinity();
        double bestTie = std::numeric_limits<double>::infinity();
        for(int rank = 0; rank < ranks; ++rank)
        {
            double cost = 0;
            for(size_t c = 0; c < width; ++c)
            {
                if(mean[c] > 0)
                {
                    cost = std::max(cost, (load[static_cast<size_t>(rank) * width + c] + static_cast<double>(histogram[piece * width + c])) / mean[c]);
                }
            }
            // ties: the rank with the smaller current worst load
            if(cost < bestCost || (cost == bestCost && worst[static_cast<size_t>(rank)] < bestTie))
            {
                bestCost = cost;
                bestTie = worst[static_cast<size_t>(rank)];
                bestRank = rank;
            }
        }
        pieceOwners[piece] = bestRank;
        for(size_t c = 0; c < width; ++c)
        {
            load[static_cast<size_t>(bestRank) * width + c] += static_cast<double>(histogram[piece * width + c]);
        }
        worst[static_cast<size_t>(bestRank)] = bestCost;
    }

    ClassCutStats stats;
    stats.pieces = pieces;
    stats.constrainedClasses = static_cast<int>(constrainedCount);
    stats.plannedOwnedSkew = 0;
    stats.plannedClassSkew = 1;
    for(int rank = 0; rank < ranks; ++rank)
    {
        stats.plannedOwnedSkew = std::max(stats.plannedOwnedSkew, load[static_cast<size_t>(rank) * width] / mean[0]);
        for(size_t k = 0; k < constrainedCount; ++k)
        {
            if(mean[1 + k] > 0)
            {
                stats.plannedClassSkew = std::max(stats.plannedClassSkew, load[static_cast<size_t>(rank) * width + 1 + k] / mean[1 + k]);
            }
        }
    }

    // 4. merge consecutive pieces of the same owner
    std::vector<curve_index_t> mergedBorders;
    std::vector<int> mergedOwners;
    for(size_t piece = 0; piece < static_cast<size_t>(pieces); ++piece)
    {
        if(!mergedOwners.empty() && mergedOwners.back() == pieceOwners[piece])
        {
            mergedBorders.back() = borders[piece];
        }
        else
        {
            mergedBorders.push_back(borders[piece]);
            mergedOwners.push_back(pieceOwners[piece]);
        }
    }
    stats.ranges = static_cast<int>(mergedBorders.size());
    this->setRanges(mergedBorders, mergedOwners);
    return stats;
}

template<typename PointT>
std::shared_ptr<LoadBalancer<PointT>> InterleavedHilbertLoadBalancer<PointT>::clone(void) const
{
    return std::make_shared<InterleavedHilbertLoadBalancer<PointT>>(this->cloneConvertor(), this->getIndexing(), this->piecesPerRank, this->boundaries, this->owners);
}

template<typename PointT>
void InterleavedHilbertLoadBalancer<PointT>::printInfo(void)
{
    this->HilbertLoadBalancer<PointT>::printInfo();
    std::cout << "InterleavedHilbertLoadBalancer: pieces per rank=" << this->piecesPerRank << ", owners=[";
    for(size_t i = 0; i < this->owners.size(); ++i)
    {
        std::cout << (i > 0 ? ", " : "") << this->owners[i];
    }
    std::cout << "]" << std::endl;
}

#endif // RICH_MPI

#endif // MESH_DECOMPOSER_INTERLEAVED_HILBERT_LOAD_BALANCER_HPP
