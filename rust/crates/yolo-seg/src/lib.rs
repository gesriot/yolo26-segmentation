//! YOLO26 segmentation library: OpenCV DNN backend, decoder and mask
//! reconstruction. Mirrors the C++ `yolo_seg` library and its data contract.

mod error;
mod segmenter;

pub use error::Error;
pub use segmenter::{Detection, Prediction, StageTiming, Yolo26Config, Yolo26Segmenter};

pub type Result<T> = std::result::Result<T, Error>;
