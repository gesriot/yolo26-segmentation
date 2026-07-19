use std::path::Path;
use std::time::Instant;

use opencv::core::{self, Mat, MatTraitConst, Rect, Scalar, Size};
use opencv::prelude::*;

use crate::engine::{make_backend, Engine, InferenceBackend, TensorView};
use crate::error::Error;
use crate::Result;

/// Decoding/preprocessing parameters. Mirrors C++ `Yolo26Config`.
#[derive(Debug, Clone, Copy)]
pub struct Yolo26Config {
    pub input_width: i32,
    pub input_height: i32,
    pub confidence_threshold: f32,
    pub mask_threshold: f32,
    pub engine: Engine,
}

impl Default for Yolo26Config {
    fn default() -> Self {
        Self {
            input_width: 640,
            input_height: 640,
            confidence_threshold: 0.25,
            mask_threshold: 0.5,
            engine: Engine::OnnxRuntime,
        }
    }
}

/// One detected instance. `mask` is a `CV_8U` matrix the size of `bbox`, with
/// 255 where the instance is present.
#[derive(Debug)]
pub struct Detection {
    pub class_id: i32,
    pub confidence: f32,
    pub bbox: Rect,
    pub mask: Mat,
}

#[derive(Debug, Default, Clone, Copy)]
pub struct StageTiming {
    pub preprocess_ms: f64,
    pub inference_ms: f64,
    pub postprocess_ms: f64,
    pub total_ms: f64,
}

#[derive(Debug, Default)]
pub struct Prediction {
    pub detections: Vec<Detection>,
    pub timing: StageTiming,
}

struct Letterbox {
    scale: f64,
    left: i32,
    top: i32,
}

const PIXEL_SCALE: f32 = 1.0 / 255.0;
const PAD_VALUE: f32 = 114.0 * PIXEL_SCALE;

fn elapsed_ms(start: Instant) -> f64 {
    start.elapsed().as_secs_f64() * 1000.0
}

fn map_box_to_source(row: &[f32], transform: &Letterbox, source: Size) -> Rect {
    let x1 = (f64::from(row[0]) - f64::from(transform.left)) / transform.scale;
    let y1 = (f64::from(row[1]) - f64::from(transform.top)) / transform.scale;
    let x2 = (f64::from(row[2]) - f64::from(transform.left)) / transform.scale;
    let y2 = (f64::from(row[3]) - f64::from(transform.top)) / transform.scale;

    let left = (x1.floor() as i32).clamp(0, source.width);
    let top = (y1.floor() as i32).clamp(0, source.height);
    let right = (x2.ceil() as i32).clamp(0, source.width);
    let bottom = (y2.ceil() as i32).clamp(0, source.height);
    if right <= left || bottom <= top {
        return Rect::default();
    }
    Rect::new(left, top, right - left, bottom - top)
}

fn reconstruct_box_mask(
    coefficients: &[f32],
    prototypes: &TensorView<'_>,
    transform: &Letterbox,
    bbox: Rect,
    config: &Yolo26Config,
) -> Result<Mat> {
    let channels = prototypes.shape[1] as usize;
    let proto_height = prototypes.shape[2];
    let proto_width = prototypes.shape[3];

    // Map the source-space bbox into the prototype grid and reconstruct only
    // that sub-region. Mixing and applying the sigmoid over the full grid per
    // detection (let alone resizing the full frame) is wasteful when only the
    // box is kept.
    let fx = f64::from(proto_width) / f64::from(config.input_width);
    let fy = f64::from(proto_height) / f64::from(config.input_height);
    let to_proto_x = |sx: i32| (f64::from(transform.left) + f64::from(sx) * transform.scale) * fx;
    let to_proto_y = |sy: i32| (f64::from(transform.top) + f64::from(sy) * transform.scale) * fy;

    let x0 = (to_proto_x(bbox.x).floor() as i32).clamp(0, proto_width - 1);
    let y0 = (to_proto_y(bbox.y).floor() as i32).clamp(0, proto_height - 1);
    let x1 = (to_proto_x(bbox.x + bbox.width).ceil() as i32).clamp(x0 + 1, proto_width);
    let y1 = (to_proto_y(bbox.y + bbox.height).ceil() as i32).clamp(y0 + 1, proto_height);
    let region_width = (x1 - x0) as usize;
    let region_height = (y1 - y0) as usize;

    // logits[p] = sum over channels of coefficient[c] * prototype[c][p],
    // accumulated row by row over the cropped region only.
    let grid = (proto_height * proto_width) as usize;
    let stride = proto_width as usize;
    let origin = (y0 as usize) * stride + x0 as usize;
    let mut logits = vec![0.0_f32; region_height * region_width];
    for (channel, &coefficient) in coefficients.iter().enumerate().take(channels) {
        let plane = &prototypes.data[channel * grid..(channel + 1) * grid];
        for row in 0..region_height {
            let source = &plane[origin + row * stride..][..region_width];
            let target = &mut logits[row * region_width..][..region_width];
            for (accumulator, &prototype) in target.iter_mut().zip(source) {
                *accumulator += coefficient * prototype;
            }
        }
    }
    for value in &mut logits {
        *value = 1.0 / (1.0 + (-*value).exp());
    }

    let probabilities = Mat::from_slice(&logits)?;
    let proto_region = probabilities.reshape(1, region_height as i32)?;
    let mut box_region = Mat::default();
    opencv::imgproc::resize(
        &proto_region,
        &mut box_region,
        bbox.size(),
        0.0,
        0.0,
        opencv::imgproc::INTER_LINEAR,
    )?;

    let mut box_mask = Mat::default();
    core::compare(
        &box_region,
        &Scalar::all(f64::from(config.mask_threshold)),
        &mut box_mask,
        core::CMP_GT,
    )?;
    Ok(box_mask)
}

fn validate_outputs(detections: &TensorView<'_>, prototypes: &TensorView<'_>) -> Result<()> {
    if detections.shape.len() != 3 || detections.shape[0] != 1 || detections.shape[2] < 7 {
        return Err(Error::ModelOutput(
            "Unexpected YOLO26 detection tensor shape".to_owned(),
        ));
    }
    if prototypes.shape.len() != 4 || prototypes.shape[0] != 1 {
        return Err(Error::ModelOutput(
            "Unexpected YOLO26 prototype tensor shape".to_owned(),
        ));
    }
    if detections.shape[2] != prototypes.shape[1] + 6 {
        return Err(Error::ModelOutput(
            "Detection mask coefficients do not match prototype channels".to_owned(),
        ));
    }
    Ok(())
}

/// Loaded YOLO26 segmentation model. Mirrors C++ `Yolo26Segmenter`.
pub struct Yolo26Segmenter {
    config: Yolo26Config,
    backend: Box<dyn InferenceBackend>,
    blob: Vec<f32>,
}

impl Yolo26Segmenter {
    pub fn new(model_path: &Path, config: Yolo26Config) -> Result<Self> {
        if config.input_width <= 0 || config.input_height <= 0 {
            return Err(Error::Config(
                "YOLO26 input dimensions must be positive".to_owned(),
            ));
        }

        Ok(Self {
            config,
            backend: make_backend(config.engine, model_path)?,
            blob: Vec::new(),
        })
    }

    /// Letterbox-resizes the image and writes the normalized RGB planes of the
    /// NCHW blob directly, fusing the border padding, BGR->RGB swap, float
    /// conversion and HWC->CHW transposition into one pass.
    fn fill_blob(&mut self, image: &Mat) -> Result<Letterbox> {
        let input_width = self.config.input_width;
        let input_height = self.config.input_height;
        let scale = f64::min(
            f64::from(input_width) / f64::from(image.cols()),
            f64::from(input_height) / f64::from(image.rows()),
        );
        let resized_width = (f64::from(image.cols()) * scale).round() as i32;
        let resized_height = (f64::from(image.rows()) * scale).round() as i32;

        let mut resized = Mat::default();
        if image.cols() != resized_width || image.rows() != resized_height {
            opencv::imgproc::resize(
                image,
                &mut resized,
                Size::new(resized_width, resized_height),
                0.0,
                0.0,
                opencv::imgproc::INTER_LINEAR,
            )?;
        } else {
            resized = image.clone();
        }

        let left = ((f64::from(input_width - resized_width) / 2.0) - 0.1).round() as i32;
        let top = ((f64::from(input_height - resized_height) / 2.0) - 0.1).round() as i32;

        let plane_size = (input_width * input_height) as usize;
        self.blob.clear();
        self.blob.resize(3 * plane_size, PAD_VALUE);

        let source = resized.data_bytes()?;
        let source_stride = (resized_width * 3) as usize;
        let blob_stride = input_width as usize;
        let content_origin = (top as usize) * blob_stride + left as usize;
        // Blob channel order is RGB; the source rows are BGR.
        for channel in 0..3_usize {
            let source_channel = 2 - channel;
            let plane = &mut self.blob[channel * plane_size..][..plane_size];
            for row in 0..resized_height as usize {
                let source_row = &source[row * source_stride..][..source_stride];
                let target =
                    &mut plane[content_origin + row * blob_stride..][..resized_width as usize];
                for (target_value, pixel) in target
                    .iter_mut()
                    .zip(source_row[source_channel..].iter().step_by(3))
                {
                    *target_value = f32::from(*pixel) * PIXEL_SCALE;
                }
            }
        }

        Ok(Letterbox { scale, left, top })
    }

    pub fn predict(&mut self, image: &Mat) -> Result<Prediction> {
        if image.empty() || image.typ() != core::CV_8UC3 {
            return Err(Error::Input(
                "YOLO26 input must be a non-empty CV_8UC3 image".to_owned(),
            ));
        }

        let total_start = Instant::now();

        let preprocess_start = Instant::now();
        let transform = self.fill_blob(image)?;
        let preprocess_ms = elapsed_ms(preprocess_start);

        let inference_start = Instant::now();
        let blob = std::mem::take(&mut self.blob);
        let shape = [1, 3, self.config.input_height, self.config.input_width];
        let outputs = self.backend.forward(&blob, shape)?;
        let inference_ms = elapsed_ms(inference_start);

        let postprocess_start = Instant::now();
        let detection_tensor = outputs.detections;
        let prototypes = outputs.prototypes;
        validate_outputs(&detection_tensor, &prototypes)?;

        let row_count = detection_tensor.shape[1] as usize;
        let row_width = detection_tensor.shape[2] as usize;
        let source = image.size()?;

        let mut detections = Vec::with_capacity(row_count);
        for row_index in 0..row_count {
            let row = &detection_tensor.data[row_index * row_width..(row_index + 1) * row_width];
            if !row[4].is_finite() || row[4] < self.config.confidence_threshold {
                continue;
            }

            let bbox = map_box_to_source(row, &transform, source);
            if bbox.width == 0 || bbox.height == 0 {
                continue;
            }
            let mask =
                reconstruct_box_mask(&row[6..], &prototypes, &transform, bbox, &self.config)?;
            detections.push(Detection {
                class_id: row[5].round() as i32,
                confidence: row[4],
                bbox,
                mask,
            });
        }
        let postprocess_ms = elapsed_ms(postprocess_start);
        self.blob = blob;

        Ok(Prediction {
            detections,
            timing: StageTiming {
                preprocess_ms,
                inference_ms,
                postprocess_ms,
                total_ms: elapsed_ms(total_start),
            },
        })
    }
}
