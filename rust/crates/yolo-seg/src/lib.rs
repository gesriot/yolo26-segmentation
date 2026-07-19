//! YOLO26 segmentation library: ONNX Runtime and OpenCV DNN backends, decoder
//! and mask reconstruction. Mirrors the C++ `yolo_seg` library and its data
//! contract.

mod engine;
mod error;
mod segmenter;

pub use engine::Engine;
pub use error::Error;
pub use segmenter::{Detection, Prediction, StageTiming, Yolo26Config, Yolo26Segmenter};

pub type Result<T> = std::result::Result<T, Error>;
