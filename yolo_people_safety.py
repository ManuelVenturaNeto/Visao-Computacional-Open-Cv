from typing import Tuple, List, Optional
import argparse
import os
import sys
import subprocess
import cv2
from ultralytics import YOLO


def parse_args() -> argparse.Namespace:
    """
    Parse CLI arguments for running image tests, downloading/processing a YouTube video,
    and running a real-time safety proximity monitor filtered to persons.
    """
    parser = argparse.ArgumentParser(
        description="YOLO-based people proximity monitor for collaborative robotics."
    )

    # Common
    parser.add_argument("--weights", type=str, default="yolo11n.pt",
                        help="Path to YOLO weights (.pt). Default: yolo11n.pt")

    # Image tests
    parser.add_argument("--image1", type=str, default=None,
                        help="Path to image 1 for the general object test.")
    parser.add_argument("--image2", type=str, default=None,
                        help="Path to image 2 for the general object test.")
    parser.add_argument("--out_dir", type=str, default="outputs",
                        help="Output directory to save results.")

    # YouTube video
    parser.add_argument("--youtube_url", type=str, default=None,
                        help="YouTube URL to download and run detection on.")
    parser.add_argument("--download_only", action="store_true",
                        help="Only download the YouTube video and exit.")
    parser.add_argument("--sample_sec", type=float, default=2.0,
                        help="Interval in seconds between sampled frames from the YouTube video.")

    # Safety monitor (video source)
    parser.add_argument("--video", type=str, default=None,
                        help="Path to a local video file. If omitted, uses webcam.")
    parser.add_argument("--camera_index", type=int, default=0,
                        help="Webcam index if --video is not provided. Default: 0")
    parser.add_argument("--save_video", action="store_true",
                        help="Save annotated video to outputs/monitor_annotated.mp4")

    # Proximity thresholds (USAMOS ALTURA RELATIVA: bbox_h / frame_h)
    parser.add_argument("--far_t", type=float, default=0.70,
                        help="Height ratio threshold between FREE and Limit speed. Default: 0.70")
    parser.add_argument("--mid_t", type=float, default=0.80,
                        help="Height ratio threshold between 'limit speed' and 'limit speed & force'. Default: 0.80")
    parser.add_argument("--near_t", type=float, default=0.90,
                        help="Height ratio threshold to STOP. Default: 0.90")

    # Confidence / IOU
    parser.add_argument("--conf", type=float, default=0.35,
                        help="Confidence threshold for YOLO inference. Default: 0.35")
    parser.add_argument("--iou", type=float, default=0.45,
                        help="NMS IoU threshold for YOLO. Default: 0.45")

    # Display
    parser.add_argument("--display_scale", type=float, default=1.0,
                        help="Resize display scale (e.g., 0.8 = shrink window).")

    return parser.parse_args()


def ensure_out_dir(output_dir: str) -> None:
    """
    Ensure that the output directory exists.
    """
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)


def download_youtube_video(youtube_url: str, output_dir: str) -> Optional[str]:
    """
    Download a YouTube video using yt-dlp and return the local file path.
    Returns None on failure.
    """
    try:
        ensure_out_dir(output_dir)
        # best mp4
        command = [
            sys.executable, "-m", "yt_dlp",
            "-f", "mp4",
            "-o", os.path.join(output_dir, "youtube_input.%(ext)s"),
            youtube_url
        ]
        subprocess.run(command, check=True)
        # find resulting file
        for file_name in os.listdir(output_dir):
            if file_name.startswith("youtube_input.") and file_name.lower().endswith(".mp4"):
                return os.path.join(output_dir, file_name)
        return None
    except Exception as error:
        print(f"[ERROR] Failed to download YouTube video: {error}")
        return None


def run_image_test_general(model: YOLO, image_paths: List[str], output_dir: str) -> None:
    """
    Run a person-only detection on provided images and save annotated results.
    """
    for image_path in image_paths:
        if image_path is None:
            continue
        try:
            # SOMENTE PESSOAS
            results = model.predict(image_path, conf=0.25, classes=[0])  # persons only
            for result in results:
                result.save(filename=os.path.join(
                    output_dir,
                    f"general_{os.path.basename(image_path)}"
                ))
            print(f"[OK] Person-only detection (general test) saved for {image_path}")
        except Exception as error:
            print(f"[WARN] Could not process {image_path}: {error}")


def run_image_test_persons_only(model: YOLO, image_paths: List[str], output_dir: str) -> None:
    """
    Run a person-only detection (COCO class 0) on provided images and save annotated results.
    """
    for image_path in image_paths:
        if image_path is None:
            continue
        try:
            results = model.predict(
                image_path,
                conf=0.25,
                classes=[0]  # person only
            )
            for result in results:
                result.save(filename=os.path.join(
                    output_dir,
                    f"persons_{os.path.basename(image_path)}"
                ))
            print(f"[OK] Person-only detection saved for {image_path}")
        except Exception as error:
            print(f"[WARN] Could not process {image_path}: {error}")


def decide_status(area_ratio: float,
                  far_t: float,
                  mid_t: float,
                  near_t: float) -> Tuple[str, Tuple[int, int, int]]:
    """
    Decide the safety message and color based on the person size metric (height ratio).
    Returns (message_pt, bgr_color).
    """
    # 1) Nenhuma pessoa ou pessoa muito pequena (longe)
    if area_ratio < far_t:
        return "Operando no modo livre", (0, 200, 0)  # verde

    # 2) Pessoa longe
    if area_ratio < mid_t:
        return "Limitando a velocidade", (0, 255, 255)  # amarelo

    # 3) Pessoa mais próxima
    if area_ratio < near_t:
        return "Limitando a velocidade e forca", (0, 165, 255)  # laranja

    # 4) Pessoa muito próxima
    return "Robo parado", (0, 0, 255)  # vermelho


def draw_hud(frame_bgr: "cv2.Mat",
             message: str,
             color_bgr: Tuple[int, int, int],
             max_area_ratio: float) -> None:
    """
    Draw the large status banner and a small telemetry line on the frame.
    """
    height, width = frame_bgr.shape[:2]

    # Banner
    margin = 20
    thickness = 2
    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = 1.0

    cv2.rectangle(frame_bgr, (margin, margin), (width - margin, 100),
                  color_bgr, thickness=2)
    cv2.putText(frame_bgr, message, (margin + 15, 70),
                font, scale, color_bgr, thickness, cv2.LINE_AA)

    # Telemetria (mostra a métrica usada: altura relativa)
    telem = f"height_ratio={max_area_ratio:.3f}"
    cv2.putText(frame_bgr, telem, (margin + 15, 120),
                font, 0.7, (255, 255, 255), 1, cv2.LINE_AA)


def run_safety_monitor(weights_path: str,
                       video_path: Optional[str],
                       camera_index: int,
                       output_dir: str,
                       save_video: bool,
                       far_t: float,
                       mid_t: float,
                       near_t: float,
                       conf: float,
                       iou: float,
                       display_scale: float) -> None:
    """
    Run the real-time safety monitor. If video_path is None, opens webcam.
    Filters detections to persons only and decides status by HEIGHT ratio (bbox_h/frame_h).
    """
    ensure_out_dir(output_dir)

    # Load model once
    model = YOLO(weights_path)

    # Open source
    cap = None
    if video_path is not None:
        cap = cv2.VideoCapture(video_path)
    else:
        cap = cv2.VideoCapture(camera_index)

    if not cap.isOpened():
        print("[ERROR] Could not open video source.")
        return

    # Prepare writer if requested
    writer = None
    if save_video:
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        fps = max(10.0, cap.get(cv2.CAP_PROP_FPS) or 30.0)
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        out_path = os.path.join(output_dir, "monitor_annotated.mp4")
        writer = cv2.VideoWriter(out_path, fourcc, fps, (width, height))
        print(f"[INFO] Saving annotated video to: {out_path}")

    window_name = "YOLO People Safety Monitor (q=quit)"
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break

            frame_h, frame_w = frame.shape[:2]
            frame_area = float(frame_h * frame_w)  # não usamos mais na métrica, mas mantido por compatibilidade

            # Inference: persons only
            results = model.predict(
                source=frame,
                conf=conf,
                iou=iou,
                classes=[0],      # person only
                verbose=False
            )

            # Track MAX height ratio among persons
            max_area_ratio = 0.0

            # Annotate boxes
            for result in results:
                if result.boxes is None:
                    continue

                for box in result.boxes:
                    xyxy = box.xyxy
                    if xyxy is None:
                        continue

                    x1 = float(xyxy[0][0])
                    y1 = float(xyxy[0][1])
                    x2 = float(xyxy[0][2])
                    y2 = float(xyxy[0][3])

                    bbox_w = max(0.0, x2 - x1)
                    bbox_h = max(0.0, y2 - y1)

                    if frame_h > 0:
                        area_ratio = bbox_h / frame_h
                    else:
                        area_ratio = 0.0

                    if area_ratio > max_area_ratio:
                        max_area_ratio = area_ratio

                    # Desenho
                    cv2.rectangle(frame,
                                  (int(x1), int(y1)),
                                  (int(x2), int(y2)),
                                  (255, 255, 0), 2)

                    conf_val = float(box.conf[0]) if box.conf is not None else 0.0
                    label = f"person {conf_val:.2f}"
                    cv2.putText(frame, label,
                                (int(x1), max(0, int(y1) - 10)),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                                (255, 255, 0), 2, cv2.LINE_AA)

            # Decide status e HUD
            message, color_bgr = decide_status(
                area_ratio=max_area_ratio,
                far_t=far_t, mid_t=mid_t, near_t=near_t
            )
            draw_hud(frame, message, color_bgr, max_area_ratio)

            # Display scale
            if display_scale != 1.0:
                resized_w = int(frame_w * display_scale)
                resized_h = int(frame_h * display_scale)
                frame_to_show = cv2.resize(frame, (resized_w, resized_h))
            else:
                frame_to_show = frame

            cv2.imshow(window_name, frame_to_show)

            if writer is not None:
                writer.write(frame)

            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
    finally:
        cap.release()
        if writer is not None:
            writer.release()
        cv2.destroyAllWindows()


def main() -> None:
    """
    Main entrypoint: optional image tests, optional YouTube download+test, then optional safety monitor.
    """
    args = parse_args()
    ensure_out_dir(args.out_dir)

    # Load model once for image tests
    try:
        model_for_tests = YOLO(args.weights)
    except Exception as error:
        print(f"[ERROR] Could not load YOLO weights '{args.weights}': {error}")
        return

    # 1) Teste geral em imagens (somente pessoas)
    image_list = []
    if args.image1 is not None:
        image_list.append(args.image1)
    if args.image2 is not None:
        image_list.append(args.image2)
    if len(image_list) > 0:
        run_image_test_general(model_for_tests, image_list, args.out_dir)

        # 2) Teste apenas pessoas (mantido)
        run_image_test_persons_only(model_for_tests, image_list, args.out_dir)

    # 3) Baixar e processar o vídeo do YouTube (opcional)
    local_video_path = None
    if args.youtube_url is not None:
        local_video_path = download_youtube_video(args.youtube_url, args.out_dir)
        if local_video_path is not None:
            print(f"[OK] YouTube downloaded: {local_video_path}")
            if args.download_only:
                return

            cap = cv2.VideoCapture(local_video_path)
            try:
                fps = cap.get(cv2.CAP_PROP_FPS)
                if fps is None or fps <= 0:
                    fps = 30.0  # fallback seguro
                frame_step = max(1, int(fps * args.sample_sec))

                frame_index = 0
                saved_count = 0
                while True:
                    ok, frame = cap.read()
                    if not ok:
                        break

                    if frame_index % frame_step == 0:
                        # SOMENTE PESSOAS
                        results = model_for_tests.predict(frame, conf=0.25, classes=[0])
                        for result in results:
                            out_frame_path = os.path.join(
                                args.out_dir, f"youtube_frame_{saved_count:04d}.jpg"
                            )
                            result.save(filename=out_frame_path)
                        saved_count += 1

                    frame_index += 1
            finally:
                cap.release()
        else:
            print("[WARN] Could not download the YouTube video.")

    # 4) Safety monitor (pessoas + 4 mensagens)
    video_src = args.video if args.video is not None else local_video_path
    run_safety_monitor(weights_path=args.weights,
                       video_path=video_src,
                       camera_index=args.camera_index,
                       output_dir=args.out_dir,
                       save_video=args.save_video,
                       far_t=args.far_t,
                       mid_t=args.mid_t,
                       near_t=args.near_t,
                       conf=args.conf,
                       iou=args.iou,
                       display_scale=args.display_scale)


if __name__ == "__main__":
    main()
