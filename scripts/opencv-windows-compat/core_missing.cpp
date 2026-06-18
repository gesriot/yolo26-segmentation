#include <opencv2/core/mat.hpp>

namespace cv {

void _OutputArray::fit(Size size, int type, int index, bool allowTransposed,
                       _OutputArray::DepthMask fixedDepthMask) const
{
    const int sizes[] = {size.height, size.width};
    fit(2, sizes, type, index, allowTransposed, fixedDepthMask);
}

void _OutputArray::fit(int rows, int cols, int type, int index, bool allowTransposed,
                       _OutputArray::DepthMask fixedDepthMask) const
{
    const int sizes[] = {rows, cols};
    fit(2, sizes, type, index, allowTransposed, fixedDepthMask);
}

void _OutputArray::fit(const MatShape& shape, int type, int index, bool allowTransposed,
                       _OutputArray::DepthMask fixedDepthMask) const
{
    if (shape.dims < 0) {
        release();
    }
    else {
        fit(shape.dims, shape.p, type, index, allowTransposed, fixedDepthMask);
    }
}

void _OutputArray::fitSameSize(const _InputArray& array, int type) const
{
    int sizes[CV_MAX_DIM];
    const int dims = array.sizend(sizes);
    fit(dims, sizes, type);
}

} // namespace cv
