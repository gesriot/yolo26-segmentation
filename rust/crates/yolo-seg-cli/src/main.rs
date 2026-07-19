use std::fmt::Write as _;
use std::fs;
use std::path::{Path, PathBuf};

use anyhow::{bail, Context, Result};
use clap::{Parser, ValueEnum};
use opencv::core::{self, Mat, Point, Scalar};
use opencv::prelude::*;
use opencv::{imgcodecs, imgproc};
use yolo_seg::{Detection, Engine, Yolo26Config, Yolo26Segmenter};

#[derive(Clone, Copy, ValueEnum)]
enum EngineArg {
    /// ONNX Runtime (default)
    Ort,
    /// OpenCV DNN
    Opencv,
}

impl From<EngineArg> for Engine {
    fn from(argument: EngineArg) -> Self {
        match argument {
            EngineArg::Ort => Engine::OnnxRuntime,
            EngineArg::Opencv => Engine::OpencvDnn,
        }
    }
}

/// YOLO26 segmentation over a single image, emitting a rendered PNG and JSON.
#[derive(Parser)]
#[command(name = "yolo26-seg")]
struct Args {
    #[arg(long)]
    model: PathBuf,
    #[arg(long)]
    input: PathBuf,
    #[arg(long)]
    output: PathBuf,
    #[arg(long)]
    json: PathBuf,
    #[arg(long)]
    classes: Option<PathBuf>,
    #[arg(long, value_enum, default_value_t = EngineArg::Ort)]
    engine: EngineArg,
    #[arg(long, default_value_t = 0.25)]
    conf: f32,
    #[arg(long = "mask-threshold", default_value_t = 0.5)]
    mask_threshold: f32,
    #[arg(long, default_value_t = 1)]
    warmup: u32,
    #[arg(long, default_value_t = 1)]
    iterations: u32,
}

fn load_class_names(path: Option<&Path>) -> Result<Vec<String>> {
    let Some(path) = path else {
        return Ok(Vec::new());
    };
    let contents =
        fs::read_to_string(path).with_context(|| format!("cannot open class list: {path:?}"))?;
    Ok(contents
        .lines()
        .map(str::trim_end)
        .filter(|line| !line.is_empty())
        .map(ToOwned::to_owned)
        .collect())
}

fn class_name_for(class_id: i32, class_names: &[String]) -> &str {
    usize::try_from(class_id)
        .ok()
        .and_then(|id| class_names.get(id))
        .map(String::as_str)
        .unwrap_or("")
}

fn color_for_class(class_id: i32) -> Scalar {
    Scalar::new(
        f64::from((37 * class_id + 53).rem_euclid(256)),
        f64::from((17 * class_id + 149).rem_euclid(256)),
        f64::from((29 * class_id + 97).rem_euclid(256)),
        0.0,
    )
}

fn render_result(source: &Mat, detections: &[Detection], class_names: &[String]) -> Result<Mat> {
    let mut rendered = source.clone();
    let mut mask_overlay = source.clone();

    for detection in detections {
        let color = color_for_class(detection.class_id);
        imgproc::rectangle(&mut rendered, detection.bbox, color, 2, imgproc::LINE_8, 0)?;

        if !detection.mask.empty() && detection.mask.size()? == detection.bbox.size() {
            let mut region = mask_overlay.roi_mut(detection.bbox)?;
            region.set_to(&color, &detection.mask)?;
        }

        let name = class_name_for(detection.class_id, class_names);
        let label = if name.is_empty() {
            format!("class-{}:{:.4}", detection.class_id, detection.confidence)
        } else {
            format!("{name}:{:.4}", detection.confidence)
        };
        let top = detection.bbox.y.max(18);
        imgproc::put_text(
            &mut rendered,
            &label,
            Point::new(detection.bbox.x, top),
            imgproc::FONT_HERSHEY_SIMPLEX,
            0.6,
            color,
            2,
            imgproc::LINE_AA,
            false,
        )?;
    }

    let mut blended = Mat::default();
    core::add_weighted(&rendered, 0.5, &mask_overlay, 0.5, 0.0, &mut blended, -1)?;
    Ok(blended)
}

fn json_escape(value: &str) -> String {
    let mut escaped = String::with_capacity(value.len());
    for ch in value.chars() {
        match ch {
            '\\' => escaped.push_str("\\\\"),
            '"' => escaped.push_str("\\\""),
            '\n' => escaped.push_str("\\n"),
            '\r' => escaped.push_str("\\r"),
            '\t' => escaped.push_str("\\t"),
            _ => escaped.push(ch),
        }
    }
    escaped
}

fn write_json(
    args: &Args,
    image: &Mat,
    detections: &[Detection],
    class_names: &[String],
) -> Result<()> {
    let model = args
        .model
        .file_name()
        .map(|n| n.to_string_lossy().into_owned())
        .unwrap_or_default();
    let input = args
        .input
        .file_name()
        .map(|n| n.to_string_lossy().into_owned())
        .unwrap_or_default();

    let mut out = String::new();
    writeln!(out, "{{")?;
    writeln!(out, "  \"schema_version\": 1,")?;
    writeln!(out, "  \"implementation\": \"yolo26-rust\",")?;
    writeln!(
        out,
        "  \"engine\": \"{}\",",
        Engine::from(args.engine).as_str()
    )?;
    writeln!(out, "  \"opencv_version\": \"{}\",", core::CV_VERSION)?;
    writeln!(out, "  \"model\": \"{}\",", json_escape(&model))?;
    writeln!(out, "  \"input\": \"{}\",", json_escape(&input))?;
    writeln!(
        out,
        "  \"image_size\": {{\"width\": {}, \"height\": {}}},",
        image.cols(),
        image.rows()
    )?;
    writeln!(out, "  \"detections\": [")?;

    for (index, detection) in detections.iter().enumerate() {
        let name = class_name_for(detection.class_id, class_names);
        let mask_pixels = if detection.mask.empty() {
            0
        } else {
            core::count_non_zero(&detection.mask)?
        };
        let comma = if index + 1 != detections.len() {
            ","
        } else {
            ""
        };
        writeln!(
            out,
            "    {{\"class_id\": {}, \"class_name\": \"{}\", \"confidence\": {:.6}, \"box\": {{\"x\": {}, \"y\": {}, \"width\": {}, \"height\": {}}}, \"mask_pixels\": {}}}{}",
            detection.class_id,
            json_escape(name),
            detection.confidence,
            detection.bbox.x,
            detection.bbox.y,
            detection.bbox.width,
            detection.bbox.height,
            mask_pixels,
            comma
        )?;
    }
    writeln!(out, "  ]")?;
    writeln!(out, "}}")?;

    fs::write(&args.json, out).with_context(|| format!("cannot write JSON: {:?}", args.json))?;
    Ok(())
}

fn ensure_parent_directory(path: &Path) -> Result<()> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)?;
        }
    }
    Ok(())
}

fn main() -> Result<()> {
    let args = Args::parse();
    if args.iterations < 1 {
        bail!("--iterations must be >= 1");
    }
    if !args.model.is_file() {
        bail!("model does not exist: {:?}", args.model);
    }
    if !args.input.is_file() {
        bail!("input image does not exist: {:?}", args.input);
    }

    let class_names = load_class_names(args.classes.as_deref())?;

    let image = imgcodecs::imread(&args.input.to_string_lossy(), imgcodecs::IMREAD_COLOR)?;
    if image.empty() {
        bail!("OpenCV cannot decode input image: {:?}", args.input);
    }

    let config = Yolo26Config {
        confidence_threshold: args.conf,
        mask_threshold: args.mask_threshold,
        engine: args.engine.into(),
        ..Yolo26Config::default()
    };
    let mut segmenter = Yolo26Segmenter::new(&args.model, config)?;

    for _ in 0..args.warmup {
        segmenter.predict(&image)?;
    }
    let mut prediction = segmenter.predict(&image)?;
    let mut inference_samples = vec![prediction.timing.inference_ms];
    for _ in 1..args.iterations {
        prediction = segmenter.predict(&image)?;
        inference_samples.push(prediction.timing.inference_ms);
    }

    ensure_parent_directory(&args.output)?;
    ensure_parent_directory(&args.json)?;

    let rendered = render_result(&image, &prediction.detections, &class_names)?;
    if !imgcodecs::imwrite(
        &args.output.to_string_lossy(),
        &rendered,
        &core::Vector::new(),
    )? {
        bail!("OpenCV cannot write output image: {:?}", args.output);
    }
    write_json(&args, &image, &prediction.detections, &class_names)?;

    let t = prediction.timing;
    println!(
        "OpenCV {}, engine {}",
        core::CV_VERSION,
        Engine::from(args.engine).as_str()
    );
    println!("Detections: {}", prediction.detections.len());
    println!(
        "Timing (last iteration): preprocess {:.2} ms, inference {:.2} ms, postprocess {:.2} ms, total {:.2} ms",
        t.preprocess_ms, t.inference_ms, t.postprocess_ms, t.total_ms
    );
    if args.iterations > 1 {
        inference_samples.sort_by(f64::total_cmp);
        println!(
            "Inference over {} iterations: min {:.2} ms, median {:.2} ms",
            args.iterations,
            inference_samples[0],
            inference_samples[inference_samples.len() / 2]
        );
    }
    println!("Image: {:?}", args.output);
    println!("JSON: {:?}", args.json);
    Ok(())
}
