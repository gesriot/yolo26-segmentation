use std::path::Path;
use std::time::Instant;

use opencv::core::{self, Mat, MatTraitConst, Rect, Scalar, Size};
use opencv::dnn::{self, NetTrait, NetTraitConst};
use opencv::prelude::*;

use crate::error::Error;
use crate::Result;

/// Decoding/preprocessing parameters. Mirrors C++ `Yolo26Config`.
#[derive(Debug, Clone, Copy)]
pub struct Yolo26Config {
    pub input_width: i32,
    pub input_height: i32,
    pub confidence_threshold: f32,
    pub mask_threshold: f32,
}

impl Default for Yolo26Config {
    fn default() -> Self {
        Self {
            input_width: 640,
            input_height: 640,
            confidence_threshold: 0.25,
            mask_threshold: 0.5,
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
    image: Mat,
    scale: f64,
    left: i32,
    top: i32,
}

fn elapsed_ms(start: Instant) -> f64 {
    start.elapsed().as_secs_f64() * 1000.0
}

fn letterbox(source: &Mat, target_width: i32, target_height: i32) -> Result<Letterbox> {
    let cols = source.cols();
    let rows = source.rows();
    let scale = f64::min(
        f64::from(target_width) / f64::from(cols),
        f64::from(target_height) / f64::from(rows),
    );
    let resized_width = (f64::from(cols) * scale).round() as i32;
    let resized_height = (f64::from(rows) * scale).round() as i32;

    let mut resized = Mat::default();
    if cols != resized_width || rows != resized_height {
        opencv::imgproc::resize(
            source,
            &mut resized,
            Size::new(resized_width, resized_height),
            0.0,
            0.0,
            opencv::imgproc::INTER_LINEAR,
        )?;
    } else {
        resized = source.clone();
    }

    let half_width = f64::from(target_width - resized_width) / 2.0;
    let half_height = f64::from(target_height - resized_height) / 2.0;
    let left = (half_width - 0.1).round() as i32;
    let top = (half_height - 0.1).round() as i32;
    let right = (half_width + 0.1).round() as i32;
    let bottom = (half_height + 0.1).round() as i32;

    let mut image = Mat::default();
    core::copy_make_border(
        &resized,
        &mut image,
        top,
        bottom,
        left,
        right,
        core::BORDER_CONSTANT,
        Scalar::new(114.0, 114.0, 114.0, 0.0),
    )?;

    Ok(Letterbox {
        image,
        scale,
        left,
        top,
    })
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
    prototypes: &Mat,
    transform: &Letterbox,
    bbox: Rect,
    config: &Yolo26Config,
) -> Result<Mat> {
    let proto_size = prototypes.mat_size();
    let channels = proto_size[1] as usize;
    let proto_height = proto_size[2];
    let proto_width = proto_size[3];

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
    let proto_data = prototypes.data_typed::<f32>()?;
    let mut logits = vec![0.0_f32; region_height * region_width];
    for (channel, &coefficient) in coefficients.iter().enumerate().take(channels) {
        let plane = &proto_data[channel * grid..(channel + 1) * grid];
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

/// Loaded YOLO26 segmentation model. Mirrors C++ `Yolo26Segmenter`.
pub struct Yolo26Segmenter {
    config: Yolo26Config,
    net: dnn::Net,
    output_names: core::Vector<String>,
}

impl Yolo26Segmenter {
    pub fn new(model_path: &Path, config: Yolo26Config) -> Result<Self> {
        if config.input_width <= 0 || config.input_height <= 0 {
            return Err(Error::Config(
                "YOLO26 input dimensions must be positive".to_owned(),
            ));
        }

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
            config,
            net,
            output_names,
        })
    }

    pub fn predict(&mut self, image: &Mat) -> Result<Prediction> {
        if image.empty() || image.typ() != core::CV_8UC3 {
            return Err(Error::Input(
                "YOLO26 input must be a non-empty CV_8UC3 image".to_owned(),
            ));
        }

        let total_start = Instant::now();

        let preprocess_start = Instant::now();
        let transform = letterbox(image, self.config.input_width, self.config.input_height)?;
        let blob = dnn::blob_from_image(
            &transform.image,
            1.0 / 255.0,
            Size::new(self.config.input_width, self.config.input_height),
            Scalar::default(),
            true,
            false,
            core::CV_32F,
        )?;
        let preprocess_ms = elapsed_ms(preprocess_start);

        let inference_start = Instant::now();
        self.net.set_input(&blob, "", 1.0, Scalar::default())?;
        let mut outputs = core::Vector::<Mat>::new();
        self.net.forward(&mut outputs, &self.output_names)?;
        let inference_ms = elapsed_ms(inference_start);

        let postprocess_start = Instant::now();
        validate_outputs(&outputs)?;
        let detection_tensor = outputs.get(0)?;
        let prototypes = outputs.get(1)?;

        let detection_size = detection_tensor.mat_size();
        let row_count = detection_size[1];
        let row_width = detection_size[2] as usize;
        let source = image.size()?;
        let data = detection_tensor.data_typed::<f32>()?;

        let mut detections = Vec::with_capacity(row_count as usize);
        for row_index in 0..row_count as usize {
            let row = &data[row_index * row_width..(row_index + 1) * row_width];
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

fn validate_outputs(outputs: &core::Vector<Mat>) -> Result<()> {
    if outputs.len() != 2 {
        return Err(Error::ModelOutput(
            "YOLO26 requires exactly two output tensors".to_owned(),
        ));
    }
    let detection = outputs.get(0)?;
    let prototypes = outputs.get(1)?;
    let det_size = detection.mat_size();
    let proto_size = prototypes.mat_size();

    if detection.dims() != 3 || det_size[0] != 1 || det_size[2] < 7 {
        return Err(Error::ModelOutput(
            "Unexpected YOLO26 detection tensor shape".to_owned(),
        ));
    }
    if prototypes.dims() != 4 || proto_size[0] != 1 {
        return Err(Error::ModelOutput(
            "Unexpected YOLO26 prototype tensor shape".to_owned(),
        ));
    }
    if det_size[2] != proto_size[1] + 6 {
        return Err(Error::ModelOutput(
            "Detection mask coefficients do not match prototype channels".to_owned(),
        ));
    }
    Ok(())
}
