#ifndef MESH_DECOMPOSER_CURVE_LOAD_BALANCER_HPP
#define MESH_DECOMPOSER_CURVE_LOAD_BALANCER_HPP

#include <algorithm>
#include <vector>

#include "../error.hpp"
#include "../hilbert/hilbertTypes.h"
#include "LoadBalancer.hpp"

template<typename PointT>
class CurveLoadBalancer : public LoadBalancer<PointT>
{
public:
    explicit CurveLoadBalancer(const std::vector<curve_index_t> &boundaries = std::vector<curve_index_t>())
        : LoadBalancer<PointT>(), boundaries(boundaries)
    {}

    virtual ~CurveLoadBalancer() override = default;

    // boundaries[i] closes range i of the curve: range i holds the indices in [boundaries[i-1], boundaries[i])
    // (range 0 starts at 0; indices at or past the last boundary fall into the last range).
    std::vector<curve_index_t> boundaries;

    virtual curve_index_t getCurveIndex(const PointT &point) const = 0;

    //! \brief A curve index between the same boundaries as the point's
    virtual curve_index_t getCurveIndexForOwner(const PointT &point) const
    {
        return this->getCurveIndex(point);
    }

    //! \brief Owner rank of every range, or empty when range i belongs to rank i (one contiguous range per rank)
    virtual const std::vector<int> &getRangeOwners(void) const
    {
        static const std::vector<int> positional;
        return positional;
    }

    inline bool positionalOwnership(void) const { return this->getRangeOwners().empty(); }

    //! \brief Owner of curve index d
    virtual int getOwnerOfIndex(curve_index_t d) const
    {
        size_t index = std::distance(this->boundaries.cbegin(), std::upper_bound(this->boundaries.cbegin(), this->boundaries.cend(), d));
        return static_cast<int>(std::min<size_t>(index, static_cast<size_t>(this->size - 1)));
    }

    //! \brief Same ranges with the same owners
    inline bool sameAssignment(const CurveLoadBalancer<PointT> &other) const
    {
        return this->boundaries == other.boundaries && this->getRangeOwners() == other.getRangeOwners();
    }

    int getOwner(const PointT &point) const override
    {
        // Ranges with owners are kept sorted by whoever sets them (with their owners), so the O(boundaries) check
        // runs for positional ownership only
        if(this->positionalOwnership() && !std::is_sorted(this->boundaries.cbegin(), this->boundaries.cend()))
        {
            DomainDecompError eo("CurveLoadBalancer::getOwner: Hilbert boundaries are not sorted");
            eo.addEntry("point", point);
            eo.addEntry("curve index", this->getCurveIndex(point));
            eo.addEntry("boundaries", this->boundaries.size());
            throw eo;
        }

        return this->getOwnerOfIndex(this->getCurveIndexForOwner(point));
    }
};

#endif // MESH_DECOMPOSER_CURVE_LOAD_BALANCER_HPP
