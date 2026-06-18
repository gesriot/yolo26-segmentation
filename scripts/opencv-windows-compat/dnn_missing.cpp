#include <opencv2/dnn/dnn.hpp>

namespace cv::dnn {
CV__DNN_INLINE_NS_BEGIN

int Net::argType(Arg arg) const
{
    return argData(arg).type;
}

CV__DNN_INLINE_NS_END
} // namespace cv::dnn
