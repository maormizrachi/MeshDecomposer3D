#ifndef DIST_OCT_ENVIRONMENT_AGENT_HPP
#define DIST_OCT_ENVIRONMENT_AGENT_HPP


#include <algorithm>
#include <cstdint>
#include <memory>
#include <spatial_ds/DistributedOctTree/DistributedOctTree.hpp>
#include <vector>
#include "HilbertCurveEnvAgent.hpp"

#define RANKS_IN_LEAF 4

template<typename PointT>
class DistributedOctEnvironmentAgent : public HilbertCurveEnvironmentAgent<PointT>
{
public:
    using DistributedOctTree_Type = DistributedOctTree<PointT, RANKS_IN_LEAF>;

    // Collective: every rank in `comm` must construct the agent together,
    // because the distributed oct tree is assembled with MPI_Allgather.
    inline DistributedOctEnvironmentAgent(const PointT &ll, const PointT &ur,
                                          const std::vector<PointT> &points,
                                          const std::shared_ptr<HilbertLoadBalancer<PointT>> &loadBalancer,
                                          const MPI_Comm &comm = MPI_COMM_WORLD)
        : HilbertCurveEnvironmentAgent<PointT>(ll, ur, loadBalancer, comm),
          points(points)
    {
        this->rebuildTree();
    }

    // Non-collective: shares an already built tree. Used by clone(), which may
    // run inside copy constructors that not every rank executes at once.
    inline DistributedOctEnvironmentAgent(const PointT &ll, const PointT &ur,
                                          const std::vector<PointT> &points,
                                          const std::shared_ptr<DistributedOctTree_Type> &tree,
                                          const std::shared_ptr<HilbertLoadBalancer<PointT>> &loadBalancer,
                                          const MPI_Comm &comm = MPI_COMM_WORLD)
        : HilbertCurveEnvironmentAgent<PointT>(ll, ur, loadBalancer, comm),
          distributedOctTree(tree),
          points(points)
    {}

    ~DistributedOctEnvironmentAgent() = default;

    inline std::shared_ptr<HilbertCurveEnvironmentAgent<PointT>> clone(
        const std::shared_ptr<HilbertLoadBalancer<PointT>> newLoadBalancer) const override
    {
        auto cloned = std::make_shared<DistributedOctEnvironmentAgent<PointT>>(
            this->ll, this->ur, this->points, this->distributedOctTree, newLoadBalancer, this->comm);
        cloned->lastLeafNodeIdx_ = this->lastLeafNodeIdx_;
        cloned->incrementalPatchCount_ = this->incrementalPatchCount_;
        cloned->forceRebuildNextExchange_ = this->forceRebuildNextExchange_;
        return cloned;
    }

    inline typename EnvironmentAgent<PointT>::RanksSet getIntersectingRanks(const PointT &center, double radius) const override
    {
        return this->distributedOctTree->getIntersectingRanks(center, radius);
    }

    // Collective. Keeps the routing tree covering every rank's actual points,
    // so sphere-rank queries stay correct even when points were not exchanged
    // to their nominal Hilbert owner.  When all points stay inside existing
    // `myRegions`, no tree work is needed.  When points drift across leaf
    // boundaries into existing leaves (and no migration/patch-limit rebuild is
    // pending), only the tiny (rank, leafNodeIdx) delta is allgathered and
    // patched in place; full `rebuildTree()` runs only if any point hits a null
    // octant / outside root box, after migration/rebalance, or every 32 patches.
    inline void onExchange(const std::vector<PointT> &newPoints) override
    {
        this->HilbertCurveEnvironmentAgent<PointT>::onExchange(newPoints);
        this->points = newPoints;
        this->updateRoutingTree(newPoints);
    }

    inline void markMigrated()
    {
        this->forceRebuildNextExchange_ = true;
    }

    inline int getOwner(const PointT &point) const override
    {
        return this->loadBalancer->getOwner(point);
    }

    inline void onRebalance(void) override
    {
        this->HilbertCurveEnvironmentAgent<PointT>::onRebalance();
        this->forceRebuildNextExchange_ = true;
    }

    const std::shared_ptr<DistributedOctTree_Type> &getOctTree() const { return this->distributedOctTree; }

    template<typename U>
    inline typename HilbertCurveEnvironmentAgent<PointT>::DistancesVector getClosestFurthestPointsByRanks(const U &point) const
    {
        return this->distributedOctTree->getClosestFurthestPointsByRanks(point);
    }

private:
    static constexpr size_t kMaxIncrementalPatches = 32;
    static constexpr size_t kMaxLocalPatchesPerStep = 16384;

    inline void rebuildTree()
    {
        this->distributedOctTree = std::make_shared<DistributedOctTree_Type>(
            this->ll, this->ur, this->points, false /* no detailed nodes info */, this->comm);
        this->lastLeafNodeIdx_.clear();
        this->incrementalPatchCount_ = 0;
        this->forceRebuildNextExchange_ = false;
    }

    // O(1)-cached coverage test & incremental leaf-patch collector: each point checks its cached
    // flatNodes_ leaf AABB + owner bit first (1 AABB test, <0.15 ms for ~32k points). Points that
    // crossed a leaf boundary descend flatNodes_ in O(depth) direct octant hops (materialized empty
    // leaves guarantee no null octants inside the root box) and collect only the newly touched leaf
    // node IDs for a compact collective MPI_Allgatherv patch.
    inline void updateRoutingTree(const std::vector<PointT> &newPoints)
    {
        // vote[0]: 2 = covered, 1 = patchable escape, 0 = full rebuild required
        // vote[1]: 1 = safe to mutate tree in place (unshared & under patch limit), 0 = rebuild if escaped
        int status = 2;
        const bool canMutateInPlace =
            (this->distributedOctTree != nullptr) &&
            !this->forceRebuildNextExchange_ &&
            (this->distributedOctTree.use_count() == 1) &&
            (this->incrementalPatchCount_ < kMaxIncrementalPatches);

        std::vector<std::int32_t> localPatchNodes;

        if(this->distributedOctTree == nullptr || this->forceRebuildNextExchange_)
        {
            status = 0;
        }
        else
        {
            const DistributedOctTree_Type &tree = *this->distributedOctTree;
            const int myRank = this->rank;
            const size_t nPts = newPoints.size();
            if(this->lastLeafNodeIdx_.size() != nPts)
            {
                this->lastLeafNodeIdx_.assign(nPts, -1);
            }
            for(size_t i = 0; i < nPts; ++i)
            {
                const PointT &point = newPoints[i];
                const std::int32_t cached = this->lastLeafNodeIdx_[i];
                if(tree.leafContainsAndOwnedBy(cached, point, myRank))
                {
                    continue;
                }

                const std::int32_t nodeIdx = tree.findContainingLeafNode(point);
                if(nodeIdx < 0)
                {
                    status = 0;
                    break;
                }
                this->lastLeafNodeIdx_[i] = nodeIdx;
                if(tree.leafOwnedBy(nodeIdx, myRank))
                {
                    continue;
                }

                if(!canMutateInPlace)
                {
                    status = 0;
                    break;
                }
                status = 1;
                localPatchNodes.push_back(nodeIdx);
            }

            if(status == 1)
            {
                std::sort(localPatchNodes.begin(), localPatchNodes.end());
                localPatchNodes.erase(std::unique(localPatchNodes.begin(), localPatchNodes.end()),
                                      localPatchNodes.end());
                if(localPatchNodes.size() > kMaxLocalPatchesPerStep)
                {
                    status = 0;
                }
            }
        }

        int vote[2] = {status, canMutateInPlace ? 1 : 0};
        MPI_Allreduce(MPI_IN_PLACE, vote, 2, MPI_INT, MPI_MIN, this->comm);
        if(vote[0] == 2)
        {
            return;
        }
        if(vote[0] == 1 && vote[1] == 1)
        {
            this->distributedOctTree->patchLeafOwners(localPatchNodes);
            ++this->incrementalPatchCount_;
            return;
        }
        this->rebuildTree();
    }

    std::shared_ptr<DistributedOctTree_Type> distributedOctTree = nullptr;
    std::vector<PointT> points;
    // Per-point cached flatNodes_ leaf index for O(1) routing coverage checks.
    std::vector<std::int32_t> lastLeafNodeIdx_;
    size_t incrementalPatchCount_ = 0;
    bool forceRebuildNextExchange_ = false;
};


#endif // DIST_OCT_ENVIRONMENT_AGENT_HPP
