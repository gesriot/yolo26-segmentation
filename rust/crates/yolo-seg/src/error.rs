use thiserror::Error;

#[derive(Debug, Error)]
#[non_exhaustive]
pub enum Error {
    #[error("OpenCV error: {0}")]
    OpenCv(#[from] opencv::Error),

    #[error("ONNX Runtime error: {0}")]
    Ort(String),

    #[error("invalid configuration: {0}")]
    Config(String),

    #[error("invalid input image: {0}")]
    Input(String),

    #[error("unexpected model output: {0}")]
    ModelOutput(String),
}
