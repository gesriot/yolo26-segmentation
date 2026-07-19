//! Inference backends: ONNX Runtime (default) and OpenCV DNN.

use std::path::Path;

use opencv::core::{Mat, MatTraitConst, Scalar, Vector};
use opencv::dnn::{self, NetTrait, NetTraitConst};
use opencv::prelude::*;

use crate::error::Error;
use crate::Result;

/// Which library executes the network.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Engine {
    OnnxRuntime,
    OpencvDnn,
}

impl Engine {
    pub fn as_str(self) -> &'static str {
        match self {
            Engine::OnnxRuntime => "onnxruntime",
            Engine::OpencvDnn => "opencv-dnn",
        }
    }
}

/// A borrowed float tensor with its shape.
pub(crate) struct TensorView<'a> {
    pub shape: Vec<i32>,
    pub data: &'a [f32],
}

pub(crate) struct Outputs<'a> {
    pub detections: TensorView<'a>,
    pub prototypes: TensorView<'a>,
}

/// Runs a loaded network on an NCHW `CV_32F` blob. The returned tensors stay
/// valid until the next `forward` call.
pub(crate) trait InferenceBackend {
    fn forward<'a>(&'a mut self, blob: &[f32], shape: [i32; 4]) -> Result<Outputs<'a>>;
}

pub(crate) fn make_backend(
    engine: Engine,
    model_path: &Path,
) -> Result<Box<dyn InferenceBackend>> {
    match engine {
        Engine::OnnxRuntime => Ok(Box::new(OrtBackend::new(model_path)?)),
        Engine::OpencvDnn => Ok(Box::new(OpencvBackend::new(model_path)?)),
    }
}

fn mat_view(mat: &Mat) -> Result<TensorView<'_>> {
    let size = mat.mat_size();
    let shape = (0..mat.dims() as usize).map(|axis| size[axis]).collect();
    Ok(TensorView {
        shape,
        data: mat.data_typed::<f32>()?,
    })
}

fn ort_error<E: std::fmt::Display>(error: E) -> Error {
    Error::Ort(error.to_string())
}

struct OpencvBackend {
    net: dnn::Net,
    output_names: Vector<String>,
    detections: Mat,
    prototypes: Mat,
}

impl OpencvBackend {
    fn new(model_path: &Path) -> Result<Self> {
        let model = model_path.to_string_lossy();
        // The new OpenCV 5 graph engine cannot load these YOLO26 ONNX exports,
        // so the classic engine is used explicitly.
        let mut net = dnn::read_net(&model, "", "", dnn::ENGINE_CLASSIC)?;
        net.set_preferable_backend(dnn::DNN_BACKEND_OPENCV)?;
        net.set_preferable_target(dnn::DNN_TARGET_CPU)?;

        let output_names = net.get_unconnected_out_layers_names()?;
        if output_names.len() != 2 {
            return Err(Error::ModelOutput(
                "YOLO26 ONNX model must expose two outputs".to_owned(),
            ));
        }

        Ok(Self {
            net,
            output_names,
            detections: Mat::default(),
            prototypes: Mat::default(),
        })
    }
}

impl InferenceBackend for OpencvBackend {
    fn forward<'a>(&'a mut self, blob: &[f32], shape: [i32; 4]) -> Result<Outputs<'a>> {
        let flat = Mat::from_slice(blob)?;
        let blob_mat = flat.reshape_nd(1, &shape)?;
        self.net
            .set_input(&blob_mat, "", 1.0, Scalar::default())?;

        let mut outputs = Vector::<Mat>::new();
        self.net.forward(&mut outputs, &self.output_names)?;
        if outputs.len() != 2 {
            return Err(Error::ModelOutput(
                "YOLO26 requires exactly two output tensors".to_owned(),
            ));
        }
        self.detections = outputs.get(0)?;
        self.prototypes = outputs.get(1)?;

        Ok(Outputs {
            detections: mat_view(&self.detections)?,
            prototypes: mat_view(&self.prototypes)?,
        })
    }
}

struct OrtBackend {
    session: ort::session::Session,
    input_name: String,
    output_names: Vec<String>,
    detections: Vec<f32>,
    detection_shape: Vec<i32>,
    prototypes: Vec<f32>,
    prototype_shape: Vec<i32>,
}

impl OrtBackend {
    fn new(model_path: &Path) -> Result<Self> {
        let session = ort::session::Session::builder()
            .map_err(ort_error)?
            .with_optimization_level(ort::session::builder::GraphOptimizationLevel::Level3)
            .map_err(ort_error)?
            .commit_from_file(model_path)
            .map_err(ort_error)?;

        if session.inputs().len() != 1 {
            return Err(Error::ModelOutput(
                "YOLO26 ONNX model must expose one input".to_owned(),
            ));
        }
        if session.outputs().len() != 2 {
            return Err(Error::ModelOutput(
                "YOLO26 ONNX model must expose two outputs".to_owned(),
            ));
        }
        let input_name = session.inputs()[0].name().to_owned();
        let output_names = session
            .outputs()
            .iter()
            .map(|output| output.name().to_owned())
            .collect();

        Ok(Self {
            session,
            input_name,
            output_names,
            detections: Vec::new(),
            detection_shape: Vec::new(),
            prototypes: Vec::new(),
            prototype_shape: Vec::new(),
        })
    }
}

impl InferenceBackend for OrtBackend {
    fn forward<'a>(&'a mut self, blob: &[f32], shape: [i32; 4]) -> Result<Outputs<'a>> {
        let ort_shape: Vec<i64> = shape.iter().map(|&extent| i64::from(extent)).collect();
        let input =
            ort::value::TensorRef::from_array_view((ort_shape, blob)).map_err(ort_error)?;
        let outputs = self
            .session
            .run(ort::inputs![
                self.input_name.as_str() => input
            ])
            .map_err(ort_error)?;

        // The session outputs borrow the session, so the tensors are copied
        // into reusable buffers that outlive this scope.
        let (detection_shape, detection_data) = outputs[self.output_names[0].as_str()]
            .try_extract_tensor::<f32>()
            .map_err(ort_error)?;
        self.detection_shape.clear();
        self.detection_shape
            .extend(detection_shape.iter().map(|&extent| extent as i32));
        self.detections.clear();
        self.detections.extend_from_slice(detection_data);

        let (prototype_shape, prototype_data) = outputs[self.output_names[1].as_str()]
            .try_extract_tensor::<f32>()
            .map_err(ort_error)?;
        self.prototype_shape.clear();
        self.prototype_shape
            .extend(prototype_shape.iter().map(|&extent| extent as i32));
        self.prototypes.clear();
        self.prototypes.extend_from_slice(prototype_data);

        Ok(Outputs {
            detections: TensorView {
                shape: self.detection_shape.clone(),
                data: &self.detections,
            },
            prototypes: TensorView {
                shape: self.prototype_shape.clone(),
                data: &self.prototypes,
            },
        })
    }
}
