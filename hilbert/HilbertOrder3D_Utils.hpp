/*! \file HilbertOrder3D_Utils.hpp
\brief Hilbert 3D Order - Utility functions
\author Itai Linial
*/

#ifndef HILBERTORDER3D_UTILS_HPP
#define HILBERTORDER3D_UTILS_HPP 1

#include <vector>
#include <algorithm>
#include <cmath>
#include <limits>
#include "hilbertTypes.h"
#include "../point_utils.hpp"

using std::vector;

namespace hilbert_detail {

inline bool close2zero(double x)
{
    return std::abs(x) < std::numeric_limits<double>::min();
}

// Runs task(0), ..., task(n - 1) one after another: the parallel-for of the serial
// HilbertOrder3D
struct SerialFor
{
    template<typename F>
    void operator()(std::size_t n, const F &task) const
    {
        for(std::size_t i = 0; i < n; ++i)
        {
            task(i);
        }
    }
};

// The chunks [ChunkBegin(c), ChunkBegin(c + 1)) of [0, n) that parallel loops split work into
inline std::size_t ChunkCount(std::size_t n)
{
    return std::min<std::size_t>(256, std::max<std::size_t>(1, n / 4096));
}

inline std::size_t ChunkBegin(std::size_t c, std::size_t n, std::size_t chunks)
{
    return c * n / chunks;
}

} // namespace hilbert_detail

/*!
\brief Estimate the number of iterations required in the Hilbert Curve, according to the number of points
\param cor The points
\return The estimated number of required iterations
*/
template<typename PointT>
int EstimateHilbertIterationNum(vector<PointT> const &cor)
{
    return static_cast<int>(std::ceil(std::log(std::pow(static_cast<double>(cor.size()), (1.0 / 3.0))) / std::log(2.0)));
}

/*!
\brief Scale a vector of 3D points to the unit-cube
\param vPointsIn The input points
\param vPointsOut (out) The output points
*/
template<typename PointT>
void AdjustPoints(vector<PointT> const &vPointsIn, vector<PointT> &vPointsOut)
{
    vPointsOut.resize(vPointsIn.size());
    vector<typename PointT::coord_type> vPointsX, vPointsY, vPointsZ;

    Split(vPointsIn, vPointsX, vPointsY, vPointsZ);

    double dbMinX = *std::min_element(vPointsX.begin(), vPointsX.end());
    double dbMinY = *std::min_element(vPointsY.begin(), vPointsY.end());
    double dbMinZ = *std::min_element(vPointsZ.begin(), vPointsZ.end());

    double dbMaxX = *std::max_element(vPointsX.begin(), vPointsX.end());
    double dbMaxY = *std::max_element(vPointsY.begin(), vPointsY.end());
    double dbMaxZ = *std::max_element(vPointsZ.begin(), vPointsZ.end());

    double dbScaleX = dbMaxX - dbMinX;
    double dbScaleY = dbMaxY - dbMinY;
    double dbScaleZ = dbMaxZ - dbMinZ;

    bool bFlagX = hilbert_detail::close2zero(dbScaleX);
    bool bFlagY = hilbert_detail::close2zero(dbScaleY);
    bool bFlagZ = hilbert_detail::close2zero(dbScaleZ);

    if(!bFlagX)
    {
        for(std::size_t ii = 0; ii < vPointsIn.size(); ++ii)
        {
            vPointsX[ii] -= dbMinX;
            vPointsX[ii] /= dbScaleX;
        }
    }
    else
    {
        std::fill(vPointsX.begin(), vPointsX.end(), 0);
    }

    if(!bFlagY)
    {
        for(std::size_t ii = 0; ii < vPointsIn.size(); ++ii)
        {
            vPointsY[ii] -= dbMinY;
            vPointsY[ii] /= dbScaleY;
        }
    }
    else
    {
        std::fill(vPointsY.begin(), vPointsY.end(), 0);
    }

    if(!bFlagZ)
    {
        for(std::size_t ii = 0; ii < vPointsIn.size(); ++ii)
        {
            vPointsZ[ii] -= dbMinZ;
            vPointsZ[ii] /= dbScaleZ;
        }
    }
    else
    {
        std::fill(vPointsZ.begin(), vPointsZ.end(), 0);
    }

    for(std::size_t ii = 0; ii < vPointsIn.size(); ++ii)
    {
        vPointsOut[ii].x = vPointsX[ii];
        vPointsOut[ii].y = vPointsY[ii];
        vPointsOut[ii].z = vPointsZ[ii];
    }
}

/*!
\brief AdjustPoints on parallelFor(n, task)'s threads, with the same arithmetic per point
*/
template<typename PointT, typename ParallelFor>
void AdjustPoints(vector<PointT> const &vPointsIn, vector<PointT> &vPointsOut, const ParallelFor &parallelFor)
{
    const std::size_t n = vPointsIn.size();
    vPointsOut.resize(n);
    if(n == 0)
    {
        return;
    }
    const std::size_t chunks = hilbert_detail::ChunkCount(n);
    vector<PointT> lower(chunks, vPointsIn.front()), upper(chunks, vPointsIn.front());
    parallelFor(chunks, [&](std::size_t c)
    {
        for(std::size_t i = hilbert_detail::ChunkBegin(c, n, chunks); i < hilbert_detail::ChunkBegin(c + 1, n, chunks); ++i)
        {
            const PointT &point = vPointsIn[i];
            lower[c].x = std::min(lower[c].x, point.x);
            lower[c].y = std::min(lower[c].y, point.y);
            lower[c].z = std::min(lower[c].z, point.z);
            upper[c].x = std::max(upper[c].x, point.x);
            upper[c].y = std::max(upper[c].y, point.y);
            upper[c].z = std::max(upper[c].z, point.z);
        }
    });
    PointT minimum = lower.front(), maximum = upper.front();
    for(std::size_t c = 1; c < chunks; ++c)
    {
        minimum.x = std::min(minimum.x, lower[c].x);
        minimum.y = std::min(minimum.y, lower[c].y);
        minimum.z = std::min(minimum.z, lower[c].z);
        maximum.x = std::max(maximum.x, upper[c].x);
        maximum.y = std::max(maximum.y, upper[c].y);
        maximum.z = std::max(maximum.z, upper[c].z);
    }
    const double scaleX = maximum.x - minimum.x;
    const double scaleY = maximum.y - minimum.y;
    const double scaleZ = maximum.z - minimum.z;
    const bool flatX = hilbert_detail::close2zero(scaleX);
    const bool flatY = hilbert_detail::close2zero(scaleY);
    const bool flatZ = hilbert_detail::close2zero(scaleZ);
    parallelFor(chunks, [&](std::size_t c)
    {
        for(std::size_t i = hilbert_detail::ChunkBegin(c, n, chunks); i < hilbert_detail::ChunkBegin(c + 1, n, chunks); ++i)
        {
            typename PointT::coord_type x = vPointsIn[i].x, y = vPointsIn[i].y, z = vPointsIn[i].z;
            if(flatX)
            {
                x = 0;
            }
            else
            {
                x -= minimum.x;
                x /= scaleX;
            }
            if(flatY)
            {
                y = 0;
            }
            else
            {
                y -= minimum.y;
                y /= scaleY;
            }
            if(flatZ)
            {
                z = 0;
            }
            else
            {
                z -= minimum.z;
                z /= scaleZ;
            }
            vPointsOut[i].x = x;
            vPointsOut[i].y = y;
            vPointsOut[i].z = z;
        }
    });
}

/*!
\brief Find points with same indeces
\param vD_sorted The input points, sorted
\param vOut (out) The list of points with same indeces
*/
void FindEqualIndices(vector<unsigned long long int> const &vD_sorted, vector<vector<std::size_t>> &vOut);

inline void FindEqualIndices(vector<unsigned long long int> const &vD_sorted, vector<vector<std::size_t>> &vOut)
{
    vector<unsigned long long int> vD_sorted_cpy = vD_sorted;
    vector<unsigned long long int> vD_sorted_unq = vD_sorted;

    vector<unsigned long long int>::iterator it1, itPrev, itCur;
    it1 = std::unique(vD_sorted_unq.begin(), vD_sorted_unq.end());

    vD_sorted_unq.resize(static_cast<size_t>(std::distance(vD_sorted_unq.begin(), it1)));

    if(vD_sorted.size() == vD_sorted_unq.size())
    {
        return;
    }

    vOut.reserve(vD_sorted.size() - vD_sorted_unq.size());

    int iCurPrevDist = 0;

    itPrev = vD_sorted_cpy.begin();
    for(it1 = vD_sorted_unq.begin() + 1; it1 != vD_sorted_unq.end(); ++it1)
    {
        if(std::distance(it1, vD_sorted_unq.end()) == 0)
        {
            itCur = vD_sorted_cpy.end();
        }
        else
        {
            itCur = std::find(itPrev, vD_sorted_cpy.end(), *it1);
        }

        iCurPrevDist = static_cast<int>(std::distance(itPrev, itCur));
        if(1 < iCurPrevDist)
        {
            int iBase = static_cast<int>(std::distance(vD_sorted_cpy.begin(), itPrev));
            vector<std::size_t> vInd(static_cast<size_t>(iCurPrevDist));
            for(int ii = 0; ii < iCurPrevDist; ++ii)
            {
                vInd[static_cast<size_t>(ii)] = static_cast<size_t>(iBase + ii);
            }
            vOut.push_back(vInd);
        }

        itPrev = itCur;
    }

    iCurPrevDist = static_cast<int>(std::distance(itPrev, vD_sorted_cpy.end()));
    if(1 < iCurPrevDist)
    {
        int iBase = static_cast<int>(std::distance(vD_sorted_cpy.begin(), itPrev));

        vector<std::size_t> vInd(static_cast<size_t>(iCurPrevDist));
        for(int ii = 0; ii < iCurPrevDist; ++ii)
        {
            vInd[static_cast<size_t>(ii)] = static_cast<size_t>(iBase + ii);
        }
        vOut.push_back(vInd);
    }
}

#endif // HILBERTORDER3D_UTILS_HPP
