import streamlit as st
import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
import numpy as np
import tempfile
import os
import urllib.request
import subprocess

# 1. Page Configuration & Custom Styling
st.set_page_config(page_title="CourtVision AI | Stroke-by-Stroke Analysis", page_icon="🎾", layout="wide")

st.markdown("""
    <style>
    .main-header {font-size: 2.1rem; font-weight: 700; color: #1E3A8A; margin-bottom: 0;}
    .sub-header {font-size: 1.0rem; color: #4B5563; margin-bottom: 1.2rem;}
    .stroke-card {
        background-color: #F8FAFC;
        padding: 16px;
        border-radius: 10px;
        border-left: 5px solid #2563EB;
        margin-bottom: 12px;
    }
    </style>
""", unsafe_allow_html=True)

# 2. Automatic Model Download (with Fallback Mirror)
MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "pose_landmarker_lite.task")
MODEL_URLS = [
    "https://googleapis.com",
    "https://huggingface.co"
]

@st.cache_resource
def ensure_model_exists():
    if os.path.exists(MODEL_PATH) and os.path.getsize(MODEL_PATH) > 1_000_000:
        return True
    for url in MODEL_URLS:
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=30) as response, open(MODEL_PATH, "wb") as out_file:
                out_file.write(response.read())
            if os.path.exists(MODEL_PATH) and os.path.getsize(MODEL_PATH) > 1_000_000:
                return True
        except Exception:
            continue
    return False

if not ensure_model_exists():
    st.error("Model file `pose_landmarker_lite.task` missing. Please check your internet connection.")
    st.stop()

# 3. Biomechanics & Visual Line Helpers
POSE_CONNECTIONS = [
    (11, 12), (11, 13), (13, 15), (12, 14), (14, 16),  # Arms & Shoulders
    (11, 23), (12, 24), (23, 24),                      # Torso
    (23, 25), (25, 27), (24, 26), (26, 28)             # Legs
]

def calculate_angle(a, b, c):
    """Calculates the angle (in degrees) at vertex b given three (x, y) points."""
    a, b, c = np.array(a), np.array(b), np.array(c)
    radians = np.arctan2(c[1] - b[1], c[0] - b[0]) - np.arctan2(a[1] - b[1], a[0] - b[0])
    angle = np.abs(radians * 180.0 / np.pi)
    return 360 - angle if angle > 180.0 else angle

def format_timestamp(seconds):
    mins = int(seconds // 60)
    secs = seconds % 60
    return f"{mins:02d}:{secs:04.1f}s"

def draw_analysis_lines(frame, landmarks, width, height, knee_angle, elbow_angle, stroke_num, active_cues, wrist_trail):
    points = {}
    for idx, lm in enumerate(landmarks):
        cx, cy = int(lm.x * width), int(lm.y * height)
        points[idx] = (cx, cy)

    # Draw Swing Path Trail (Wrist Trajectory Line)
    if len(wrist_trail) > 1:
        for i in range(1, len(wrist_trail)):
            thickness = max(1, int((i / len(wrist_trail)) * 4))
            cv2.line(frame, wrist_trail[i - 1], wrist_trail[i], (0, 215, 255), thickness, cv2.LINE_AA)

    # Draw Hip & Shoulder Alignment Reference Lines
    if 23 in points and 24 in points:
        hip_y = int((points[23][1] + points[24][1]) / 2)
        cv2.line(frame, (points[23][0] - 60, hip_y), (points[24][0] + 60, hip_y), (255, 200, 0), 2, cv2.LINE_AA)

    # Draw Skeleton Bones
    for start_idx, end_idx in POSE_CONNECTIONS:
        if start_idx in points and end_idx in points:
            line_color = (255, 255, 255)
            if (start_idx, end_idx) in [(12, 14), (14, 16), (11, 13), (13, 15)] and elbow_angle > 172:
                line_color = (0, 69, 255)  # Highlight over-extended arm line in red-orange
            elif (start_idx, end_idx) in [(24, 26), (26, 28), (23, 25), (25, 27)] and knee_angle > 165:
                line_color = (0, 140, 255)  # Highlight stiff leg line in orange
            cv2.line(frame, points[start_idx], points[end_idx], line_color, 3, cv2.LINE_AA)

    # Draw Joint Nodes
    for idx in range(11, 29):
        if idx in points:
            node_color = (0, 255, 127)
            if idx in (25, 26) and knee_angle > 165:
                node_color = (0, 69, 255)
            if idx in (13, 14) and elbow_angle > 172:
                node_color = (0, 69, 255)
            cv2.circle(frame, points[idx], 6, node_color, -1, cv2.LINE_AA)
            cv2.circle(frame, points[idx], 7, (15, 23, 42), 1, cv2.LINE_AA)

    # Top-Left Telemetry & Live Coaching Banner
    overlay = frame.copy()
    cv2.rectangle(overlay, (15, 15), (710, 155), (15, 23, 42), -1)
    cv2.addWeighted(overlay, 0.80, frame, 0.20, 0, frame)

    stroke_label = f"STROKE #{stroke_num}" if stroke_num > 0 else "READY POSITION"
    cv2.putText(
        frame,
        f"720p @ 60 FPS | {stroke_label} | Knee: {int(knee_angle)} deg | Elbow: {int(elbow_angle)} deg",
        (28, 46), cv2.FONT_HERSHEY_SIMPLEX, 0.60, (255, 255, 255), 2, cv2.LINE_AA
    )

    if not active_cues:
        cv2.putText(
            frame, "Line Check: Optimal Kinetic Chain & Joint Flexion",
            (28, 88), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (0, 255, 127), 2, cv2.LINE_AA
        )
    else:
        for idx, cue in enumerate(active_cues[:2]):
            cv2.putText(
                frame, f"Comment: {cue}", (28, 86 + idx * 32),
                cv2.FONT_HERSHEY_SIMPLEX, 0.58, (0, 190, 255), 2, cv2.LINE_AA
            )

def convert_to_browser_h264(raw_path, final_path):
    """Encodes video to web-friendly H.264 MP4 so browsers play it smoothly."""
    try:
        import imageio_ffmpeg
        ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
        cmd = [
            ffmpeg_exe, "-y", "-i", raw_path,
            "-vcodec", "libx264", "-pix_fmt", "yuv420p", "-preset", "fast",
            final_path
        ]
        subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)
        return True
    except Exception:
        return False

def generate_stroke_commentary(knee_angle, elbow_angle, shoulder_turn_ok, stroke_type):
    """Generates specific coaching comments and corrective actions for a single stroke."""
    comments = []
    drills = []
    deductions = 0

    if knee_angle > 165:
        deductions += 22
        comments.append(f"Stiff knees ({int(knee_angle)}°) at impact — high center of gravity limited ground power.")
        drills.append("Drop hips 4–6 inches during the split step and drive upward into contact.")
    else:
        comments.append(f"Good athletic knee bend ({int(knee_angle)}°) — strong lower-body load.")

    if elbow_angle > 172:
        deductions += 25
        comments.append(f"Over-extended hitting arm ({int(elbow_angle)}°) — lost racket lag and topspin whip.")
        drills.append("Maintain a relaxed 140°–165° elbow bend through the forward swing slot.")
    else:
        comments.append(f"Solid arm flexion ({int(elbow_angle)}°) — preserved racket-head lag.")

    if not shoulder_turn_ok:
        deductions += 20
        comments.append("Chest opened early — insufficient sideways unit turn before forward swing.")
        drills.append("Keep non-dominant hand on the racket throat until shoulders coil 90° sideways.")
    else:
        comments.append("Clean early unit turn — effective torso coil into the hitting zone.")

    score = max(35, 100 - deductions)
    if not drills:
        drills.append(f"Maintain this exact {stroke_type.lower()} kinetic sequence while increasing rally tempo.")

    return score, comments, drills

# 4. Main Video Processing & Per-Stroke Analysis Pipeline
def analyze_video_by_stroke(input_path, dominant_hand, stroke_type, progress_bar):
    cap = cv2.VideoCapture(input_path)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 1
    orig_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    orig_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    orig_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0

    target_width, target_height = 1280, 720
    target_fps = 60.0

    raw_out = tempfile.NamedTemporaryFile(delete=False, suffix=".mp4").name
    final_out = tempfile.NamedTemporaryFile(delete=False, suffix=".mp4").name

    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(raw_out, fourcc, target_fps, (target_width, target_height))

    with open(MODEL_PATH, "rb") as f:
        model_data = f.read()

    base_options = python.BaseOptions(model_asset_buffer=model_data)
    options = vision.PoseLandmarkerOptions(
        base_options=base_options,
        running_mode=vision.RunningMode.VIDEO,
        min_pose_detection_confidence=0.5,
        min_tracking_confidence=0.5
    )

    frame_records = []
    wrist_trail = []
    prev_wrist = None
    velocities = []

    # Pass 1: Extract Pose Landmarks & Wrist Velocity per Frame
    with vision.PoseLandmarker.create_from_options(options) as landmarker:
        frame_idx = 0
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break

            frame_idx += 1
            progress_bar.progress(min((frame_idx / total_frames) * 0.65, 0.65))

            resized = cv2.resize(frame, (target_width, target_height), interpolation=cv2.INTER_AREA)
            rgb_frame = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)

            timestamp_ms = int((frame_idx / target_fps) * 1000)
            result = landmarker.detect_for_video(mp_image, timestamp_ms)

            record = {
                "frame_idx": frame_idx,
                "time_sec": (frame_idx - 1) / orig_fps,
                "image": resized,
                "landmarks": None,
                "velocity": 0.0,
                "knee_angle": 150.0,
                "elbow_angle": 155.0,
                "shoulder_turn_ok": True,
                "cues": []
            }

            if result.pose_landmarks:
                landmarks = result.pose_landmarks[0]
                record["landmarks"] = landmarks

                def get_coords(idx):
                    return [landmarks[idx].x * target_width, landmarks[idx].y * target_height]

                if dominant_hand == "Right":
                    shoulder, elbow, wrist = get_coords(12), get_coords(14), get_coords(16)
                    hip, knee, ankle = get_coords(24), get_coords(26), get_coords(28)
                    non_dom_shoulder = get_coords(11)
                else:
                    shoulder, elbow, wrist = get_coords(11), get_coords(13), get_coords(15)
                    hip, knee, ankle = get_coords(23), get_coords(25), get_coords(27)
                    non_dom_shoulder = get_coords(12)

                elbow_angle = calculate_angle(shoulder, elbow, wrist)
                knee_angle = calculate_angle(hip, knee, ankle)
                shoulder_width_px = abs(shoulder[0] - non_dom_shoulder[0])
                shoulder_turn_ok = shoulder_width_px <= (target_width * 0.16)

                cues = []
                if knee_angle > 165:
                    cues.append("Bend knees lower to load power")
                if elbow_angle > 172:
                    cues.append("Keep slight elbow bend for lag")
                if not shoulder_turn_ok:
                    cues.append("Coil shoulders sideways earlier")

                record["knee_angle"] = knee_angle
                record["elbow_angle"] = elbow_angle
                record["shoulder_turn_ok"] = shoulder_turn_ok
                record["cues"] = cues
                record["wrist_pt"] = (int(wrist[0]), int(wrist[1]))

                if prev_wrist is not None:
                    dist = np.linalg.norm(np.array(wrist) - np.array(prev_wrist))
                    record["velocity"] = dist
                prev_wrist = wrist

            velocities.append(record["velocity"])
            frame_records.append(record)

    cap.release()

    # Pass 2: Segment Individual Strokes from Wrist Velocity Peaks
    strokes = []
    if len(velocities) > 5:
        smooth_vel = np.convolve(velocities, np.ones(5) / 5, mode='same')
        vel_threshold = max(14.0, np.percentile(smooth_vel, 75))
        min_gap_frames = int(orig_fps * 0.9)  # At least 0.9s between distinct strokes

        peak_indices = []
        for i in range(2, len(smooth_vel) - 2):
            if (
                smooth_vel[i] > vel_threshold
                and smooth_vel[i] >= smooth_vel[i - 1]
                and smooth_vel[i] >= smooth_vel[i + 1]
            ):
                if not peak_indices or (i - peak_indices[-1]) >= min_gap_frames:
                    peak_indices.append(i)

        # Fallback: treat whole clip as 1 stroke if player is detected
        if not peak_indices and any(r["landmarks"] is not None for r in frame_records):
            valid_indices = [i for i, r in enumerate(frame_records) if r["landmarks"] is not None]
            peak_indices = [valid_indices[len(valid_indices) // 2]]

        window_half = int(orig_fps * 0.45)
        for s_num, p_idx in enumerate(peak_indices, start=1):
            start_i = max(0, p_idx - window_half)
            end_i = min(len(frame_records) - 1, p_idx + window_half)
            window_recs = [r for r in frame_records[start_i:end_i + 1] if r["landmarks"] is not None]

            if not window_recs:
                continue

            peak_rec = frame_records[p_idx] if frame_records[p_idx]["landmarks"] else window_recs[len(window_recs) // 2]
            avg_knee = np.mean([r["knee_angle"] for r in window_recs])
            avg_elbow = np.mean([r["elbow_angle"] for r in window_recs])
            turn_ratio = np.mean([1.0 if r["shoulder_turn_ok"] else 0.0 for r in window_recs])

            score, comments, drills = generate_stroke_commentary(
                avg_knee, avg_elbow, turn_ratio >= 0.5, stroke_type
            )

            strokes.append({
                "stroke_num": s_num,
                "start_frame": start_i,
                "end_frame": end_i,
                "impact_frame": p_idx,
                "timestamp": format_timestamp(peak_rec["time_sec"]),
                "knee_angle": avg_knee,
                "elbow_angle": avg_elbow,
                "turn_ok": turn_ratio >= 0.5,
                "score": score,
                "comments": comments,
                "drills": drills
            })

    # Pass 3: Render Lines, Stroke Labels & Write 720p @ 60 FPS Video
    key_frames = []
    total_recs = max(1, len(frame_records))

    for idx, rec in enumerate(frame_records):
        progress_bar.progress(min(0.65 + ((idx + 1) / total_recs) * 0.35, 1.0))
        annotated = rec["image"].copy()

        # Find which stroke this frame belongs to
        current_stroke = 0
        for s in strokes:
            if s["start_frame"] <= idx <= s["end_frame"]:
                current_stroke = s["stroke_num"]
                break

        if rec["landmarks"] is not None:
            if "wrist_pt" in rec:
                wrist_trail.append(rec["wrist_pt"])
                if len(wrist_trail) > 18:
                    wrist_trail.pop(0)

            draw_analysis_lines(
                annotated,
                rec["landmarks"],
                target_width,
                target_height,
                rec["knee_angle"],
                rec["elbow_angle"],
                current_stroke,
                rec["cues"],
                wrist_trail
            )
        else:
            wrist_trail.clear()

        out.write(annotated)
        rec["annotated_rgb"] = cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB)

        if idx % 3 == 0:
            key_frames.append((idx + 1, rec["annotated_rgb"]))

    out.release()

    # Attach annotated impact snapshot to each stroke entry
    for s in strokes:
        s["impact_image"] = frame_records[s["impact_frame"]]["annotated_rgb"]

    if convert_to_browser_h264(raw_out, final_out):
        os.remove(raw_out)
        playable_path = final_out
    else:
        os.remove(final_out)
        playable_path = raw_out

    return {
        "video_path": playable_path,
        "orig_meta": f"{orig_w}x{orig_h} @ {orig_fps:.0f} FPS",
        "strokes": strokes,
        "key_frames": key_frames
    }

# 5. Client Demo Interface
st.markdown('<p class="main-header">🎾 CourtVision AI — Line & Stroke-by-Stroke Video Analysis</p>', unsafe_allow_html=True)
st.markdown('<p class="sub-header">720p @ 60 FPS Standardization • Trajectory & Skeletal Lines • Automated Per-Stroke Coaching Comments</p>', unsafe_allow_html=True)

with st.sidebar:
    st.header("Session Configuration")
    player_name = st.text_input("Player Name", value="Demo Player")
    dominant_hand = st.radio("Dominant Hand", ["Right", "Left"], horizontal=True)
    stroke_type = st.selectbox("Primary Stroke", ["Forehand", "Backhand", "Serve"])
    st.divider()
    st.caption(
        "**Visual Line Legend:**\n"
        "- 🟡 **Gold Line:** Racket-hand swing trajectory\n"
        "- 🔵 **Cyan Line:** Hip-level center-of-gravity line\n"
        "- ⚪ **White Lines:** Optimal skeletal alignment\n"
        "- 🔴 **Red/Orange Lines:** Joint angle flaw alert"
    )

uploaded_file = st.file_uploader("Upload Tennis Practice or Match Video (MP4, MOV, AVI)", type=["mp4", "mov", "avi"])

if uploaded_file is not None:
    if "input_path" not in st.session_state or st.session_state.get("last_file") != uploaded_file.name:
        tfile = tempfile.NamedTemporaryFile(delete=False, suffix=".mp4")
        tfile.write(uploaded_file.read())
        tfile.close()
        st.session_state["input_path"] = tfile.name
        st.session_state["last_file"] = uploaded_file.name
        st.session_state.pop("results", None)

    if st.button("🚀 Analyze Video & Generate Stroke Comments", type="primary", use_container_width=True):
        progress_text = st.empty()
        progress_text.info("Converting to 720p @ 60 FPS, drawing trajectory lines, and segmenting strokes...")
        progress_bar = st.progress(0)

        st.session_state["results"] = analyze_video_by_stroke(
            st.session_state["input_path"], dominant_hand, stroke_type, progress_bar
        )
        progress_text.empty()
        progress_bar.empty()

# 6. Display Client Results Dashboard
if "results" in st.session_state:
    res = st.session_state["results"]
    strokes = res["strokes"]

    # Top KPI Summary Row
    avg_score = int(np.mean([s["score"] for s in strokes])) if strokes else 0
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Output Format", "1280×720 @ 60 FPS")
    k2.metric("Strokes Detected", f"{len(strokes)} Shots")
    k3.metric("Session Avg Score", f"{avg_score} / 100")
    k4.metric("Input Source", res["orig_meta"])

    tab1, tab2, tab3 = st.tabs([
        "📝 Stroke-by-Stroke Comments & Snapshots",
        "🎥 Full 720p/60fps Video & Scrubber",
        "📋 Exportable Coaching Summary"
    ])

    with tab1:
        st.subheader(f"Individual Stroke Breakdown for {player_name}")
        if not strokes:
            st.warning("No clear player strokes detected. Ensure the athlete's full body is visible in the frame.")
        else:
            for s in strokes:
                with st.container():
                    st.markdown(f"""
                        <div class="stroke-card">
                            <h4 style="margin:0; color:#1E3A8A;">
                                Stroke #{s['stroke_num']} ({stroke_type}) — Timestamp: {s['timestamp']} • Efficiency Score: {s['score']}/100
                            </h4>
                        </div>
                    """, unsafe_allow_html=True)

                    c_img, c_text = st.columns([1.15, 1.35])
                    with c_img:
                        st.image(
                            s["impact_image"],
                            caption=f"Stroke #{s['stroke_num']} Contact Frame ({s['timestamp']})",
                            use_container_width=True
                        )
                    with c_text:
                        m_a, m_b, m_c = st.columns(3)
                        m_a.metric("Knee Angle", f"{int(s['knee_angle'])}°", "Optimal" if s["knee_angle"] <= 165 else "Too Straight", delta_color="normal" if s["knee_angle"] <= 165 else "inverse")
                        m_b.metric("Elbow Angle", f"{int(s['elbow_angle'])}°", "Optimal" if s["elbow_angle"] <= 172 else "Locked", delta_color="normal" if s["elbow_angle"] <= 172 else "inverse")
                        m_c.metric("Unit Turn", "Coiled" if s["turn_ok"] else "Open", "Good" if s["turn_ok"] else "Late", delta_color="normal" if s["turn_ok"] else "inverse")

                        st.markdown("**Automated Coaching Comments:**")
                        for comment in s["comments"]:
                            st.write(f"- {comment}")

                        st.markdown("**Corrective Action:**")
                        for drill in s["drills"]:
                            st.info(drill)
                    st.divider()

    with tab2:
        col1, col2 = st.columns(2)
        with col1:
            st.subheader(f"Original Video ({res['orig_meta']})")
            st.video(st.session_state["input_path"])
        with col2:
            st.subheader("Analyzed Line Video (720p @ 60 FPS)")
            st.video(res["video_path"])
            with open(res["video_path"], "rb") as f:
                st.download_button(
                    label="⬇️ Download 720p @ 60 FPS Analyzed Video",
                    data=f,
                    file_name=f"{player_name.replace(' ', '_')}_720p60_line_analysis.mp4",
                    mime="video/mp4",
                    use_container_width=True
                )

        if res["key_frames"]:
            st.divider()
            st.subheader("🔍 Frame-by-Frame Line Inspector")
            selected_idx = st.slider(
                "Scrub Video Frame",
                min_value=0,
                max_value=len(res["key_frames"]) - 1,
                value=len(res["key_frames"]) // 2
            )
            f_num, f_img = res["key_frames"][selected_idx]
            st.image(f_img, caption=f"Frame #{f_num} | 720p Skeletal & Swing-Path Overlay", use_container_width=True)

    with tab3:
        st.subheader("Client Session Report")
        if strokes:
            report_lines = [
                f"COURTVISION AI - TENNIS BIOMECHANICS REPORT",
                f"Player: {player_name} | Dominant Hand: {dominant_hand} | Stroke: {stroke_type}",
                f"Video Standard: 1280x720 (720p) @ 60 FPS | Average Score: {avg_score}/100",
                "-" * 60
            ]
            for s in strokes:
                report_lines.append(f"\nSTROKE #{s['stroke_num']} @ {s['timestamp']} (Score: {s['score']}/100)")
                report_lines.append(f"  Metrics: Knee={int(s['knee_angle'])} deg | Elbow={int(s['elbow_angle'])} deg | Unit Turn={'Yes' if s['turn_ok'] else 'No'}")
                for c in s["comments"]:
                    report_lines.append(f"  Comment: {c}")
                for d in s["drills"]:
                    report_lines.append(f"  Corrective Action: {d}")

            report_text = "\n".join(report_lines)
            st.text_area("Formatted Report Preview", value=report_text, height=320)
            st.download_button(
                label="📄 Download Coaching Report (.txt)",
                data=report_text,
                file_name=f"{player_name.replace(' ', '_')}_stroke_report.txt",
                mime="text/plain"
            )
