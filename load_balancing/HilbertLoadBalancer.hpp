#ifndef MESH_DECOMPOSER_HILBERT_LOAD_BALANCER_HPP
#define MESH_DECOMPOSER_HILBERT_LOAD_BALANCER_HPP

#ifdef RICH_MPI

#include <algorithm>
#include <cmath>
#include <iostream>
#include <limits>
#include <memory>
#include <utility>
#include <vector>

#include <mpi.h>
#include <spatial_ds/OctTree/OctTree.hpp>

#include "../balance/weightedBalance3.hpp"
#include "../error.hpp"
#include "../hilbert/HilbertConvertor3D.hpp"
#include "../hilbert/rectangular/HilbertRectangularConvertor3D.hpp"
#include "../kernels/Identity.hpp"
#include "../kernels/IndexingKernel3D.hpp"
#include "CurveLoadBalancer.hpp"

#define SPACE_FACTOR 1e-5

namespace
{
    // CurveLoadBalancer::getOwner uses std::upper_bound on boundaries, so the
    // boundaries vector must be sorted.  rescale()/changeBox() map every old cut
    // point through d -> xyz -> d after changing the Hilbert convertor box.
    // Hilbert order is not coordinate-wise monotone under that mapping, so two
    // adjacent cuts can swap.  Keeping the swapped order corrupts owner lookup
    // and can route particles/ghosts to the wrong rank.
    inline void SortHilbertBoundaries(std::vector<curve_index_t> &boundaries)
    {
        std::sort(boundaries.begin(), boundaries.end());
    }

    // Segmented ownership keeps each segment's owner with its closing
    // boundary through the sort, so a rank keeps its physical ranges across a
    // box change.  Positional ownership (no owners) is the plain sort above,
    // where a crossing redefines which rank owns which range by position.
    inline void SortHilbertBoundaries(std::vector<curve_index_t> &boundaries, std::vector<int> &owners)
    {
        if(owners.empty())
        {
            SortHilbertBoundaries(boundaries);
            return;
        }
        if(owners.size() != boundaries.size())
        {
            throw DomainDecompError("SortHilbertBoundaries: segment owners do not match the boundaries");
        }
        std::vector<std::pair<curve_index_t, int>> pairs(boundaries.size());
        for(size_t i = 0; i < boundaries.size(); ++i)
        {
            pairs[i] = {boundaries[i], owners[i]};
        }
        std::stable_sort(pairs.begin(), pairs.end(),
                         [](const std::pair<curve_index_t, int> &a, const std::pair<curve_index_t, int> &b) { return a.first < b.first; });
        for(size_t i = 0; i < pairs.size(); ++i)
        {
            boundaries[i] = pairs[i].first;
            owners[i] = pairs[i].second;
        }
    }
}

template<typename PointT>
class HilbertLoadBalancer : public CurveLoadBalancer<PointT>
{
public:
    static constexpr const char *type_name = "hilbert";

    HilbertLoadBalancer(const PointT &ll, const PointT &ur, const std::vector<PointT> &points,
                        const std::shared_ptr<const Kernelization3D::IndexingKernel3D<PointT>> indexing = std::make_shared<const Kernelization3D::Identity<PointT>>(),
                        const std::vector<curve_index_t> &boundaries = std::vector<curve_index_t>())
        : CurveLoadBalancer<PointT>(boundaries), indexing(indexing)
    {
        SortHilbertBoundaries(this->boundaries);
        this->initializeConvertor(ll, ur, points);
    }

    HilbertLoadBalancer(std::shared_ptr<HilbertConvertor3D<PointT>> convertor,
                        std::shared_ptr<const Kernelization3D::IndexingKernel3D<PointT>> indexing,
                        const std::vector<curve_index_t> &boundaries,
                        const std::vector<int> &segmentOwner = std::vector<int>())
        : CurveLoadBalancer<PointT>(boundaries), convertor(std::move(convertor)), indexing(std::move(indexing))
    {
        this->validateSegmentOwners(boundaries, segmentOwner);
        this->segmentOwner = segmentOwner;
        SortHilbertBoundaries(this->boundaries, this->segmentOwner);
    }

    // Installs a segmented (or, with empty owners, positional) partition.
    void setSegments(const std::vector<curve_index_t> &newBoundaries, const std::vector<int> &newOwners)
    {
        this->validateSegmentOwners(newBoundaries, newOwners);
        this->boundaries = newBoundaries;
        this->segmentOwner = newOwners;
        SortHilbertBoundaries(this->boundaries, this->segmentOwner);
    }

    inline const std::vector<int> &getSegmentOwner(void) const { return this->segmentOwner; }

    // Same partition: equal boundaries and equal owners.
    inline bool sameAssignment(const HilbertLoadBalancer<PointT> &other) const
    {
        return this->boundaries == other.boundaries && this->segmentOwner == other.segmentOwner;
    }

    // Duplicates are allowed and are meaningful for empty/zero-width rank regions.

    ~HilbertLoadBalancer() override = default;

    std::string getTypeName() const override { return type_name; }

    void rebalance(const std::vector<PointT> &points, const std::vector<double> &weights) override;

    // Collective.  Cuts the curve into piecesPerRank * size pieces of equal
    // weight and deals them out in turn (piece i to rank i mod size), so a
    // rank owns piecesPerRank disjoint ranges spread along the curve and a
    // cluster of work covering several consecutive pieces lands on several
    // ranks.  piecesPerRank <= 1 is rebalance().
    void rebalanceInterleaved(const std::vector<PointT> &points, const std::vector<double> &weights, int piecesPerRank);

    std::shared_ptr<LoadBalancer<PointT>> clone(void) const override;

    curve_index_t getCurveIndex(const PointT &point) const override;

    curve_index_t getCurveIndexForOwner(const PointT &point) const override
    {
        return this->convertor->xyz2dRepresentative((*this->indexing)(point), this->boundaries);
    }

    void setIndexing(const std::shared_ptr<const Kernelization3D::IndexingKernel3D<PointT>> &newIndexing);

    inline std::shared_ptr<const Kernelization3D::IndexingKernel3D<PointT>> getIndexing() const { return this->indexing; }

    void rescale(const PointT &ll, const PointT &ur, const std::vector<PointT> &points);

    void changeBox(const std::pair<PointT, PointT> &newBox) override;

    void printInfo(void) override;

    inline const std::shared_ptr<HilbertConvertor3D<PointT>> &getConvertor(void) const { return this->convertor; }

    inline const std::vector<curve_index_t> &getBoundaries(void) const { return this->boundaries; }

    inline size_t getOrder(void) const { return this->convertor->getOrder(); }

private:
    // Owners must match the boundaries one to one and name ranks of this
    // communicator.  Inputs are replicated (plans computed identically on
    // every rank, restart data read by every rank), so every rank throws
    // together.
    void validateSegmentOwners(const std::vector<curve_index_t> &newBoundaries, const std::vector<int> &newOwners) const
    {
        if(newOwners.empty())
        {
            return;
        }
        if(newOwners.size() != newBoundaries.size())
        {
            DomainDecompError eo("HilbertLoadBalancer: segment owners do not match the boundaries");
            eo.addEntry("segment owners", newOwners.size());
            eo.addEntry("boundaries", newBoundaries.size());
            throw eo;
        }
        for(size_t i = 0; i < newOwners.size(); ++i)
        {
            if(newOwners[i] < 0 || newOwners[i] >= this->size)
            {
                DomainDecompError eo("HilbertLoadBalancer: segment owner is not a rank of the communicator");
                eo.addEntry("segment", i);
                eo.addEntry("owner", newOwners[i]);
                eo.addEntry("ranks", this->size);
                throw eo;
            }
        }
    }

    std::shared_ptr<HilbertConvertor3D<PointT>> convertor;
    std::shared_ptr<const Kernelization3D::IndexingKernel3D<PointT>> indexing;

    void initializeConvertor(const PointT &ll, const PointT &ur, const std::vector<PointT> &points);
};

template<typename PointT>
void HilbertLoadBalancer<PointT>::initializeConvertor(const PointT &ll, const PointT &ur, const std::vector<PointT> &points)
{
    using coord_type = typename PointT::coord_type;

    std::vector<PointT> kerneledVectors;
    PointT kerneledLL(std::numeric_limits<coord_type>::max(), std::numeric_limits<coord_type>::max(), std::numeric_limits<coord_type>::max());
    PointT kerneledUR(std::numeric_limits<coord_type>::lowest(), std::numeric_limits<coord_type>::lowest(), std::numeric_limits<coord_type>::lowest());

    for(const PointT &point : points)
    {
        PointT kerneledPoint = (*this->indexing)(point);
        kerneledVectors.push_back(kerneledPoint);
        kerneledLL.x = std::min<coord_type>(kerneledLL.x, kerneledPoint.x);
        kerneledLL.y = std::min<coord_type>(kerneledLL.y, kerneledPoint.y);
        kerneledLL.z = std::min<coord_type>(kerneledLL.z, kerneledPoint.z);
        kerneledUR.x = std::max<coord_type>(kerneledUR.x, kerneledPoint.x);
        kerneledUR.y = std::max<coord_type>(kerneledUR.y, kerneledPoint.y);
        kerneledUR.z = std::max<coord_type>(kerneledUR.z, kerneledPoint.z);
    }

    for(const PointT &point : std::vector<PointT>({ll, ur}))
    {
        PointT kerneledPoint = (*this->indexing)(point);
        kerneledVectors.push_back(kerneledPoint);
        kerneledLL.x = std::min<coord_type>(kerneledLL.x, kerneledPoint.x);
        kerneledLL.y = std::min<coord_type>(kerneledLL.y, kerneledPoint.y);
        kerneledLL.z = std::min<coord_type>(kerneledLL.z, kerneledPoint.z);
        kerneledUR.x = std::max<coord_type>(kerneledUR.x, kerneledPoint.x);
        kerneledUR.y = std::max<coord_type>(kerneledUR.y, kerneledPoint.y);
        kerneledUR.z = std::max<coord_type>(kerneledUR.z, kerneledPoint.z);
    }

    OctTree<PointT> tree(kerneledLL, kerneledUR, kerneledVectors);

    MPI_Allreduce(MPI_IN_PLACE, &kerneledLL.x, 1, MPI_DOUBLE, MPI_MIN, this->comm);
    MPI_Allreduce(MPI_IN_PLACE, &kerneledLL.y, 1, MPI_DOUBLE, MPI_MIN, this->comm);
    MPI_Allreduce(MPI_IN_PLACE, &kerneledLL.z, 1, MPI_DOUBLE, MPI_MIN, this->comm);
    MPI_Allreduce(MPI_IN_PLACE, &kerneledUR.x, 1, MPI_DOUBLE, MPI_MAX, this->comm);
    MPI_Allreduce(MPI_IN_PLACE, &kerneledUR.y, 1, MPI_DOUBLE, MPI_MAX, this->comm);
    MPI_Allreduce(MPI_IN_PLACE, &kerneledUR.z, 1, MPI_DOUBLE, MPI_MAX, this->comm);

    coord_type x_length = kerneledUR.x - kerneledLL.x;
    coord_type y_length = kerneledUR.y - kerneledLL.y;
    coord_type z_length = kerneledUR.z - kerneledLL.z;
    kerneledLL.x -= std::abs(SPACE_FACTOR * x_length);
    kerneledLL.y -= std::abs(SPACE_FACTOR * y_length);
    kerneledLL.z -= std::abs(SPACE_FACTOR * z_length);
    kerneledUR.x += std::abs(SPACE_FACTOR * x_length);
    kerneledUR.y += std::abs(SPACE_FACTOR * y_length);
    kerneledUR.z += std::abs(SPACE_FACTOR * z_length);

    size_t hilbertOrder = tree.getDepth();
    MPI_Allreduce(MPI_IN_PLACE, &hilbertOrder, 1, MPI_UNSIGNED_LONG_LONG, MPI_MAX, this->comm);
    hilbertOrder = std::min<size_t>(MAX_HILBERT_ORDER, hilbertOrder);
    this->convertor = std::make_shared<HilbertRectangularConvertor3D<PointT>>(kerneledLL, kerneledUR, hilbertOrder);
}

template<typename PointT>
void HilbertLoadBalancer<PointT>::rebalance(const std::vector<PointT> &points, const std::vector<double> &weights)
{
    if(this->convertor == nullptr)
    {
        throw DomainDecompError("HilbertLoadBalancer::rebalance: convertor was not initialized yet");
    }

    std::vector<curve_index_t> indices;
    for(const PointT &point : points)
    {
        indices.push_back(this->convertor->xyz2d((*this->indexing)(point)));
    }

    if(this->rank == 0 &&
       mesh_decomposer_runtime_log_detail::Detailed())
    {
        std::cout << "Running rebalancing" << std::endl;
    }
    this->boundaries = getWeightedBorders3(indices, weights, std::less<curve_index_t>{}, this->comm);
    // A weighted rebalance cuts one contiguous range per rank.
    this->segmentOwner.clear();
    SortHilbertBoundaries(this->boundaries);
    if(this->boundaries.empty())
    {
        auto rectangularConvertor = std::dynamic_pointer_cast<HilbertRectangularConvertor3D<PointT>>(this->convertor);
        if(rectangularConvertor == nullptr)
        {
            throw DomainDecompError("HilbertLoadBalancer::rebalance: failed to create fallback boundaries for a non-rectangular Hilbert convertor");
        }

        hilbert_index_t hilbertSize = rectangularConvertor->getHilbertSize();
        this->boundaries.resize(static_cast<size_t>(this->size));
        for(rank_t boundaryRank = 0; boundaryRank < this->size; boundaryRank++)
        {
            long double fraction = static_cast<long double>(boundaryRank + 1) /
                                   static_cast<long double>(this->size);
            this->boundaries[static_cast<size_t>(boundaryRank)] =
                static_cast<curve_index_t>(std::ceil(static_cast<long double>(hilbertSize) * fraction));
        }
        SortHilbertBoundaries(this->boundaries);
    }
}

template<typename PointT>
void HilbertLoadBalancer<PointT>::rebalanceInterleaved(const std::vector<PointT> &points, const std::vector<double> &weights, int piecesPerRank)
{
    if(piecesPerRank <= 1)
    {
        this->rebalance(points, weights);
        return;
    }
    if(this->convertor == nullptr)
    {
        throw DomainDecompError("HilbertLoadBalancer::rebalanceInterleaved: convertor was not initialized yet");
    }
    std::vector<curve_index_t> indices;
    indices.reserve(points.size());
    for(const PointT &point : points)
    {
        indices.push_back(this->convertor->xyz2d((*this->indexing)(point)));
    }
    const int pieces = piecesPerRank * this->size;
    std::vector<curve_index_t> newBoundaries = getWeightedBorders3(indices, weights, std::less<curve_index_t>{}, this->comm, pieces);
    if(newBoundaries.size() != static_cast<size_t>(pieces))
    {
        DomainDecompError eo("HilbertLoadBalancer::rebalanceInterleaved: unexpected piece count");
        eo.addEntry("pieces", pieces);
        eo.addEntry("boundaries", newBoundaries.size());
        throw eo;
    }
    std::vector<int> owners(newBoundaries.size());
    for(size_t piece = 0; piece < owners.size(); ++piece)
    {
        owners[piece] = static_cast<int>(piece % static_cast<size_t>(this->size));
    }
    this->setSegments(newBoundaries, owners);
}

template<typename PointT>
curve_index_t HilbertLoadBalancer<PointT>::getCurveIndex(const PointT &point) const
{
    return this->convertor->xyz2d((*this->indexing)(point));
}

template<typename PointT>
void HilbertLoadBalancer<PointT>::rescale(const PointT &ll, const PointT &ur, const std::vector<PointT> &points)
{
    if(this->boundaries.empty())
    {
        this->initializeConvertor(ll, ur, points);
        return;
    }

    const PointT ll_old = this->convertor->getLL();
    const PointT ur_old = this->convertor->getUR();
    const PointT size_old = ur_old - ll_old;
    const PointT size_new = ur - ll;

    std::vector<PointT> rescaled(this->boundaries.size());
    for(size_t i = 0; i < this->boundaries.size(); ++i)
    {
        PointT p = this->convertor->d2xyz(this->boundaries[i]);
        rescaled[i].x = ll.x + (p.x - ll_old.x) / size_old.x * size_new.x;
        rescaled[i].y = ll.y + (p.y - ll_old.y) / size_old.y * size_new.y;
        rescaled[i].z = ll.z + (p.z - ll_old.z) / size_old.z * size_new.z;
    }

    this->initializeConvertor(ll, ur, points);

    for(size_t i = 0; i < this->boundaries.size(); ++i)
    {
        this->boundaries[i] = this->convertor->xyz2d(rescaled[i]);
    }
    SortHilbertBoundaries(this->boundaries, this->segmentOwner);
}

template<typename PointT>
void HilbertLoadBalancer<PointT>::changeBox(const std::pair<PointT, PointT> &newBox)
{
    if(this->convertor == nullptr)
    {
        return;
    }

    const PointT &ll_new = newBox.first;
    const PointT &ur_new = newBox.second;

    const PointT ll_old = this->convertor->getLL();
    const PointT ur_old = this->convertor->getUR();
    const PointT size_old = ur_old - ll_old;

    PointT padded_ll = ll_new;
    PointT padded_ur = ur_new;
    typename PointT::coord_type x_len = ur_new.x - ll_new.x;
    typename PointT::coord_type y_len = ur_new.y - ll_new.y;
    typename PointT::coord_type z_len = ur_new.z - ll_new.z;
    padded_ll.x -= std::abs(SPACE_FACTOR * x_len);
    padded_ll.y -= std::abs(SPACE_FACTOR * y_len);
    padded_ll.z -= std::abs(SPACE_FACTOR * z_len);
    padded_ur.x += std::abs(SPACE_FACTOR * x_len);
    padded_ur.y += std::abs(SPACE_FACTOR * y_len);
    padded_ur.z += std::abs(SPACE_FACTOR * z_len);

    const PointT size_new = padded_ur - padded_ll;

    if(this->boundaries.empty())
    {
        this->convertor = std::make_shared<HilbertRectangularConvertor3D<PointT>>(padded_ll, padded_ur, this->convertor->getOrder());
        return;
    }

    std::vector<PointT> rescaled(this->boundaries.size());
    for(size_t i = 0; i < this->boundaries.size(); ++i)
    {
        PointT p = this->convertor->d2xyz(this->boundaries[i]);
        rescaled[i].x = padded_ll.x + (p.x - ll_old.x) / size_old.x * size_new.x;
        rescaled[i].y = padded_ll.y + (p.y - ll_old.y) / size_old.y * size_new.y;
        rescaled[i].z = padded_ll.z + (p.z - ll_old.z) / size_old.z * size_new.z;
    }

    this->convertor = std::make_shared<HilbertRectangularConvertor3D<PointT>>(padded_ll, padded_ur, this->convertor->getOrder());

    for(size_t i = 0; i < this->boundaries.size(); ++i)
    {
        this->boundaries[i] = this->convertor->xyz2d(rescaled[i]);
    }
    SortHilbertBoundaries(this->boundaries, this->segmentOwner);
}

template<typename PointT>
void HilbertLoadBalancer<PointT>::setIndexing(const std::shared_ptr<const Kernelization3D::IndexingKernel3D<PointT>> &newIndexing)
{
    this->indexing = newIndexing;
    this->convertor = nullptr;
}

template<typename PointT>
std::shared_ptr<LoadBalancer<PointT>> HilbertLoadBalancer<PointT>::clone(void) const
{
    std::shared_ptr<HilbertConvertor3D<PointT>> clonedConvertor = this->convertor
        ? std::dynamic_pointer_cast<HilbertConvertor3D<PointT>>(this->convertor->clone())
        : nullptr;
    return std::make_shared<HilbertLoadBalancer<PointT>>(clonedConvertor, this->indexing, this->boundaries, this->segmentOwner);
}

template<typename PointT>
void HilbertLoadBalancer<PointT>::printInfo(void)
{
    std::cout << "HilbertLoadBalancer: boundaries=[";
    for(size_t i = 0; i < this->boundaries.size(); ++i)
    {
        if(i > 0)
        {
            std::cout << ", ";
        }
        std::cout << this->boundaries[i];
    }
    std::cout << "]" << std::endl;
}

#endif // RICH_MPI

#endif // MESH_DECOMPOSER_HILBERT_LOAD_BALANCER_HPP
