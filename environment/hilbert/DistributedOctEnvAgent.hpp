#ifndef DIST_OCT_ENVIRONMENT_AGENT_HPP
#define DIST_OCT_ENVIRONMENT_AGENT_HPP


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
    {
        if(this->distributedOctTree != nullptr)
        {
            this->myRegions = this->distributedOctTree->getMyBoundingBoxes();
        }
    }

    ~DistributedOctEnvironmentAgent() = default;

    inline std::shared_ptr<HilbertCurveEnvironmentAgent<PointT>> clone(
        const std::shared_ptr<HilbertLoadBalancer<PointT>> newLoadBalancer) const override
    {
        auto cloned = std::make_shared<DistributedOctEnvironmentAgent<PointT>>(
            this->ll, this->ur, this->points, this->distributedOctTree, newLoadBalancer, this->comm);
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
    static constexpr size_t kMaxLocalPatchesPerStep = 512;

    inline void rebuildTree()
    {
        this->distributedOctTree = std::make_shared<DistributedOctTree_Type>(
            this->ll, this->ur, this->points, false /* no detailed nodes info */, this->comm);
        this->myRegions = this->distributedOctTree->getMyBoundingBoxes();
        this->incrementalPatchCount_ = 0;
        this->forceRebuildNextExchange_ = false;
    }

    // Checks whether `myRegions` still covers all `newPoints`; if some points
    // escaped into existing octree leaves, collects their leaf node IDs so all
    // ranks can incrementally patch the tree via one small MPI_Allgatherv
    // instead of discarding and rebuilding the full DistributedOctTree.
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
        std::vector<BoundingBox<PointT>> localPatchBoxes;

        if(this->distributedOctTree == nullptr || this->forceRebuildNextExchange_)
        {
            status = 0;
        }
        else
        {
            size_t lastBox = 0;
            size_t lastPatchBox = 0;
            const size_t boxCount = this->myRegions.size();
            for(const PointT &point : newPoints)
            {
                bool inside = false;
                for(size_t offset = 0; offset < boxCount; ++offset)
                {
                    const size_t index = (lastBox + offset) % boxCount;
                    if(DistributedOctEnvironmentAgent::boxContains(this->myRegions[index], point))
                    {
                        lastBox = index;
                        inside = true;
                        break;
                    }
                }
                if(inside)
                {
                    continue;
                }

                const size_t patchBoxCount = localPatchBoxes.size();
                for(size_t offset = 0; offset < patchBoxCount; ++offset)
                {
                    const size_t index = (lastPatchBox + offset) % patchBoxCount;
                    if(DistributedOctEnvironmentAgent::boxContains(localPatchBoxes[index], point))
                    {
                        lastPatchBox = index;
                        inside = true;
                        break;
                    }
                }
                if(inside)
                {
                    continue;
                }

                if(!canMutateInPlace || localPatchNodes.size() >= kMaxLocalPatchesPerStep)
                {
                    status = 0;
                    break;
                }

                const std::int32_t nodeIdx = this->distributedOctTree->findContainingLeafNode(point);
                if(nodeIdx < 0)
                {
                    status = 0;
                    break;
                }
                status = 1;
                localPatchNodes.push_back(nodeIdx);
                localPatchBoxes.push_back(this->distributedOctTree->getNodeBoundingBox(nodeIdx));
                lastPatchBox = localPatchBoxes.size() - 1;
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
            this->myRegions.insert(this->myRegions.end(), localPatchBoxes.begin(), localPatchBoxes.end());
            ++this->incrementalPatchCount_;
            return;
        }
        this->rebuildTree();
    }

    inline static bool boxContains(const BoundingBox<PointT> &box, const PointT &point)
    {
        const PointT &ll = box.getLL();
        const PointT &ur = box.getUR();
        return point[0] >= ll[0] && point[0] <= ur[0] &&
               point[1] >= ll[1] && point[1] <= ur[1] &&
               point[2] >= ll[2] && point[2] <= ur[2];
    }

    std::shared_ptr<DistributedOctTree_Type> distributedOctTree = nullptr;
    std::vector<PointT> points;
    // Regions the current tree attributes to this rank; the reuse test.
    std::vector<BoundingBox<PointT>> myRegions;
    size_t incrementalPatchCount_ = 0;
    bool forceRebuildNextExchange_ = false;
};


#endif // DIST_OCT_ENVIRONMENT_AGENT_HPP
