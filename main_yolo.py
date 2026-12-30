"""Draw YOLO World boxes and export detections from a finished video."""
import argparse
import csv
import json
import os
import math
import shutil
from contextlib import ExitStack
from tempfile import TemporaryDirectory
import subprocess
import sys
import time
from pathlib import Path

import cv2
from detection_tracking import infer, Tracker, display_class
from source_detection import SourceDetector
from minimap import digest


ROOT = Path(__file__).resolve().parent
DEFAULT_CLASSES = (0, 1, 2, 3)  # person, bicycle, car, motorcycle (COCO)
COLORS = {0: (64, 220, 80), 1: (255, 190, 70), 2: (60, 165, 255), 3: (200, 100, 255)}


def ffmpeg_executable():
    if binary := os.getenv("IMAGEIO_FFMPEG_EXE") or shutil.which("ffmpeg"):
        return binary
    import imageio_ffmpeg
    return imageio_ffmpeg.get_ffmpeg_exe()


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=ROOT / "output1" / "panorama_stabilized_source.mp4")
    parser.add_argument("--output", type=Path, default=ROOT / "output1" / "panorama_yolo.mp4")
    parser.add_argument("--model", type=Path, default=ROOT / "models" / "yolov8s-worldv2.pt")
    parser.add_argument("--classes", default=",".join(map(str, DEFAULT_CLASSES)), help="COCO class IDs; use 'all' for all classes")
    parser.add_argument("--confidence", type=float, default=0.25)
    parser.add_argument("--weak-confidence", type=float, default=0.12, help="Keep recurring low-score vehicle boxes instead of discarding their tracks")
    parser.add_argument("--weak-confirmations", type=int, default=3)
    parser.add_argument("--image-size", type=int, default=960)
    parser.add_argument("--tile-size", type=int, default=640, help="Overlapping crop size; 0 disables tiled inference")
    parser.add_argument("--panorama-only", action="store_true", help="Ignore source projection sidecars; compare panorama inference only")
    parser.add_argument("--raw", action="store_true", help="Original single-pass per-frame baseline; no temporal tracking")
    parser.add_argument("--start", type=float, default=0, help="Start seconds, for reproducible evaluation clips")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--seconds", type=float, help="Only process the first N seconds")
    return parser.parse_args()


def draw_boxes(frame, result, class_names, writer, frame_index, fps):
    boxes = result.boxes
    for xyxy, conf, cls in zip(boxes.xyxy.cpu().numpy(), boxes.conf.cpu().numpy(), boxes.cls.cpu().numpy()):
        class_id = int(cls)
        x1, y1, x2, y2 = (int(round(v)) for v in xyxy)
        color = COLORS.get(class_id, (230, 220, 60))
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2, cv2.LINE_AA)
        label = f"{class_names[class_id]} {float(conf):.2f}"
        (tw, th), baseline = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
        top = max(0, y1 - th - baseline - 8)
        cv2.rectangle(frame, (x1, top), (x1 + tw + 10, top + th + baseline + 8), color, -1)
        cv2.putText(frame, label, (x1 + 5, top + th + 3), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 2, cv2.LINE_AA)
        writer.writerow((frame_index, f"{frame_index / fps:.3f}", class_id, class_names[class_id], f"{float(conf):.4f}", x1, y1, x2, y2))
    return len(boxes)


def clipped_track_box(track,width,height):
    x1,y1,x2,y2=(int(round(v)) for v in track.box)
    x1,x2=max(0,min(width-1,x1)),max(0,min(width-1,x2))
    y1,y2=max(0,min(height-1,y1)),max(0,min(height-1,y2))
    return (x1,y1,x2,y2) if x2>x1 and y2>y1 else None


def render_tracks(frame, tracks, names, writer, index, fps):
    height,width = frame.shape[:2]
    drawn=0
    for track in tracks:
        valid_box=clipped_track_box(track,width,height)
        if valid_box is None:continue
        cls=display_class(track)
        name=names[cls] if cls>=0 else "vehicle?"
        color=COLORS.get(cls,(80,210,230))
        x1,y1,x2,y2=valid_box
        if track.observed:
            cv2.rectangle(frame,(x1,y1),(x2,y2),color,2,cv2.LINE_AA)
        else:
            for x in range(x1,x2,12):
                cv2.line(frame,(x,y1),(min(x+6,x2),y1),color,1)
                cv2.line(frame,(x,y2),(min(x+6,x2),y2),color,1)
            for y in range(y1,y2,12):
                cv2.line(frame,(x1,y),(x1,min(y+6,y2)),color,1)
                cv2.line(frame,(x2,y),(x2,min(y+6,y2)),color,1)
        label=f"{name} {track.score:.2f}"+ (" pred" if not track.observed else "")
        (tw,th),baseline=cv2.getTextSize(label,cv2.FONT_HERSHEY_SIMPLEX,.45,1)
        tx=max(0,min(x1,width-tw-6));top=max(0,y1-th-baseline-5)
        cv2.rectangle(frame,(tx,top),(min(width-1,tx+tw+6),top+th+baseline+5),color,-1)
        cv2.putText(frame,label,(tx+3,top+th+2),cv2.FONT_HERSHEY_SIMPLEX,.45,(0,0,0),1,cv2.LINE_AA)
        writer.writerow((index,f"{index/fps:.3f}",cls,name,f"{track.score:.4f}",x1,y1,x2,y2,
                         track.id,"observed" if track.observed else "predicted",track.cls))
        drawn+=1
    return drawn


def main():
    args = arguments()
    for path in (args.input, args.model):
        if not path.is_file():
            raise FileNotFoundError(path)
    if args.input.resolve() == args.output.resolve():
        raise ValueError("Input and output paths must differ")
    if not 0 <= args.confidence <= 1 or not 0 <= args.weak_confidence <= 1 or args.weak_confirmations < 2 or args.image_size <= 0 or args.threads <= 0:
        raise ValueError("confidence must be 0..1; image-size and threads must be positive")
    if not math.isfinite(args.start) or args.start < 0 or (args.tile_size and args.tile_size < 128):
        raise ValueError("Invalid start time or tile size")
    if args.seconds is not None and (not math.isfinite(args.seconds) or args.seconds <= 0):
        raise ValueError("--seconds must be finite and positive")
    if args.output.suffix.lower() != ".mp4":
        raise ValueError("Expected an MP4 output")
    for target in (args.output, args.output.with_suffix(".csv")):
        if target.exists():
            raise FileExistsError(f"Choose another --output to preserve {target}")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("YOLO_CONFIG_DIR", str(args.output.parent / ".yolo_config"))
    os.environ.setdefault("YOLO_OFFLINE", "true")
    import torch
    from ultralytics import YOLOWorld

    torch.set_num_threads(args.threads)
    with ExitStack() as stack:
        capture = cv2.VideoCapture(str(args.input))
        stack.callback(capture.release)
        temp = stack.enter_context(TemporaryDirectory(dir=args.output.parent))
        source_detector = None
        if not args.raw and not args.panorama_only and args.input.with_suffix('.projection.json').exists():
            source_detector=SourceDetector(args.input)
            stack.callback(source_detector.close)
        annotate(args, capture, YOLOWorld, Path(temp), source_detector)


def annotate(args, capture, model_type, temp, source_detector=None):

    if not capture.isOpened():
        raise RuntimeError(f"Cannot open {args.input}")
    fps = capture.get(cv2.CAP_PROP_FPS)
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    expected = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    if fps <= 0 or width <= 0 or height <= 0:
        raise RuntimeError("Invalid video metadata")
    if args.start:
        offset = int(round(args.start * fps))
        if expected > 0 and offset >= expected: raise ValueError("Start is past the video end")
        capture.set(cv2.CAP_PROP_POS_FRAMES, offset)
        expected = max(0, expected-offset)
    if args.seconds is not None:
        limit = math.ceil(args.seconds * fps)
        expected = min(expected, limit) if expected > 0 else limit
    model = model_type(str(args.model))
    classes = None if args.classes.lower() == "all" else [int(v) for v in args.classes.split(",")]

    partial_video = temp / "video.mp4"
    csv_path = args.output.with_suffix(".csv")
    partial_csv = temp / "boxes.csv"
    ffmpeg_log = temp / "encoder.log"
    command = [ffmpeg_executable(), "-hide_banner", "-loglevel", "error", "-y",
               "-f", "rawvideo", "-pixel_format", "bgr24", "-video_size", f"{width}x{height}",
               "-framerate", f"{fps:.8f}", "-i", "pipe:0", "-an", "-c:v", "libx264",
               "-preset", "fast", "-crf", "20", "-pix_fmt", "yuv420p", "-movflags", "+faststart",
               str(partial_video)]
    start = time.monotonic()
    count = 0
    detections = 0
    predicted = 0
    raw_count = 0
    weak_floor=min(args.weak_confidence,args.confidence)
    tracker = Tracker(fps, threshold=args.confidence, weak_threshold=weak_floor, weak_hits=args.weak_confirmations)
    with partial_csv.open("w", newline="", encoding="utf-8") as csv_file, ffmpeg_log.open("wb") as log_file:
        writer = csv.writer(csv_file)
        header = ("frame", "seconds", "class_id", "class", "confidence", "x1", "y1", "x2", "y2")
        writer.writerow(header if args.raw else (*header,"track_id","state","track_class_id"))
        encoder = subprocess.Popen(command, stdin=subprocess.PIPE, stderr=log_file)
        try:
            while args.seconds is None or count < expected:
                ok, frame = capture.read()
                if not ok:
                    break
                if args.raw:
                    result = model.predict(frame, imgsz=args.image_size, conf=args.confidence,
                                           classes=classes, verbose=False, device="cpu")[0]
                    drawn = draw_boxes(frame, result, model.names, writer, count, fps)
                    raw_count += drawn
                else:
                    if source_detector is not None:
                        candidates=source_detector.at(args.start+count/fps,model,args.image_size,weak_floor,classes)
                    else:
                        candidates = infer(model, frame, args.image_size, weak_floor, classes, args.tile_size)
                    raw_count += len(candidates)
                    tracks = tracker.update(candidates)
                    drawn = render_tracks(frame, tracks, model.names, writer, count, fps)
                    predicted += sum(not t.observed and clipped_track_box(t,width,height) is not None for t in tracks)
                detections += drawn
                encoder.stdin.write(memoryview(frame))
                count += 1
                if count % 30 == 0:
                    print(f"{count}/{expected} frames, {detections} boxes, {time.monotonic()-start:.0f}s", flush=True)
            encoder.stdin.close()
            if encoder.wait() != 0:
                raise RuntimeError(ffmpeg_log.read_text(errors="replace") or "FFmpeg failed")
        except BaseException:
            if encoder.poll() is None:
                encoder.kill()
                encoder.wait()
            raise
    if not count or (expected > 0 and count != expected):
        raise RuntimeError(f"Decoded {count} of {expected} expected frames")
    partial_video.replace(args.output)
    partial_csv.replace(csv_path)
    args.output.with_suffix(".detection.json").write_text(json.dumps({
        "mode": "raw" if args.raw else "source_projected_temporal" if source_detector is not None else "tiled_temporal", "frames": count, "fps": fps,
        "startSeconds": args.start, "inputVideoSha256": digest(args.input), "drawnBoxObservations": detections,
        "predictedBoxObservations": predicted, "fusedCandidateObservations": raw_count,
        "tileSize": 0 if args.raw else args.tile_size, "maxPredictionSeconds": tracker.max_gap/fps,
        "trackBirthConfidence": args.confidence, "weakVehicleBirthConfidence": weak_floor, "weakVehicleConfirmationFrames": args.weak_confirmations,
        "scoreMeaning": "raw model score in baseline; smoothed model score for tracks, not calibrated probability",
        "limitations": ["not unique-object counting", "no ground-truth accuracy measured", "prediction is bounded, dashed and marked pred", "small/occluded/warped objects can remain missed or misclassified"]}, indent=2), encoding="utf-8")
    print(f"DONE {args.output} | frames={count} fps={fps:.3f} boxes={detections} elapsed={time.monotonic()-start:.1f}s", flush=True)


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        raise
