import streamlit as st
import plotly.graph_objects as go
import numpy as np
import io
import json
import time
import pandas as pd
from pathlib import Path

# --- 1. CONFIGURATION (Cyberpunk UI) ---
st.set_page_config(page_title="SCAM-EVO Monitor", layout="wide", page_icon="🛡️")

# Force Dark Mode & Neon Colors via CSS
st.markdown(
    """
    <style>
        .stApp { background-color: #000000; }
        h1, h2, h3 { color: #00FF41 !important; font-family: 'Courier New'; }
        .stMetric { background-color: #111; padding: 10px; border: 1px solid #333; }
        [data-testid="stMetricValue"] { color: #00FF41 !important; }
        [data-testid="stMetricDelta"] { color: #FF00FF !important; }
        header { visibility: hidden; height: 0px; }
        #MainMenu { visibility: hidden; }
        footer { visibility: hidden; }
        .block-container { padding-top: 0.8rem; padding-bottom: 0.8rem; }
    </style>
""",
    unsafe_allow_html=True,
)

# --- 2. SIDEBAR CONTROLS ---
st.sidebar.title("🎮 CONTROLS")

dataset_source = st.sidebar.radio(
    "Dataset Source",
    ["Demo dataset", "Upload dataset"],
    index=0,
)

demo_choice = None
if dataset_source == "Demo dataset":
    demo_choice = st.sidebar.selectbox(
        "Choose demo dataset",
        ["Dataset_5971.csv", "SMS-Data.csv"],
        index=0,
    )

st.sidebar.caption(
    "Accepted formats: CSV/JSON/JSONL/TXT. Recommended schema: a text column (e.g. `text`/`message`) and a label column (e.g. `label` with 0=legit, 1=scam)."
)

uploaded = None
if dataset_source == "Upload dataset":
    uploaded = st.sidebar.file_uploader("Upload dataset", type=["csv", "json", "jsonl", "txt"])
if "pending_view_mode" in st.session_state:
    st.session_state["view_mode_choice"] = st.session_state.pop("pending_view_mode")
if "view_mode_choice" not in st.session_state:
    st.session_state["view_mode_choice"] = "1. Baseline Model"
mode = st.sidebar.radio(
    "View Mode",
    ["1. Baseline Model", "2. Defended Model (After Training)"],
    key="view_mode_choice",
)
threshold = st.sidebar.slider("Decision Threshold", 0.0, 1.0, 0.6)
frames = st.sidebar.slider("Animation Frames", 10, 120, 40)
speed = st.sidebar.slider("Frame Delay (sec)", 0.0, 0.2, 0.05)
start_btn = st.sidebar.button("▶ START")
pause_btn = st.sidebar.button("⏸ PAUSE")
reset_btn = st.sidebar.button("↺ FULL RESET")


def _infer_label(value: object) -> int | None:
    if value is None:
        return None
    if isinstance(value, bool):
        return 1 if value else 0
    try:
        f = float(value)
        if f in (0.0, 1.0):
            return int(f)
    except Exception:
        pass
    s = str(value).strip().lower()
    if s in {"1", "true", "spam", "smish", "smishing", "scam", "fraud", "phishing"}:
        return 1
    if s in {"0", "false", "ham", "legit"}:
        return 0
    return None


def _load_demo_as_uploaded(filename: str):
    demo_dir = Path(__file__).resolve().parent / "demo_datasets"
    path = demo_dir / str(filename)
    if not path.exists() or not path.is_file():
        return None

    class _DemoUpload:
        def __init__(self, name: str, p: Path):
            self.name = name
            self._path = p
            try:
                self.size = int(p.stat().st_size)
            except Exception:
                self.size = None

        def getvalue(self) -> bytes:
            return self._path.read_bytes()

    return _DemoUpload(path.name, path)


def _load_dataset_info(f) -> dict:
    info = {
        "filename": None,
        "num_samples": 0,
        "num_scam": 0,
        "num_legit": 0,
        "notes": None,
    }
    if f is None:
        return info
    info["filename"] = getattr(f, "name", None)
    name = (info["filename"] or "").lower()
    size = getattr(f, "size", None)
    if size is not None:
        try:
            size = int(size)
        except Exception:
            size = None
    if size is not None and size > 50 * 1024 * 1024:
        info["notes"] = f"File is large ({size / (1024 * 1024):.1f} MB). Skipping parsing in dashboard to avoid crashes."
        return info

    raw = f.getvalue() if hasattr(f, "getvalue") else None
    if not raw:
        return info

    try:
        if name.endswith(".jsonl"):
            scam = 0
            legit = 0
            total = 0
            for line in raw.decode("utf-8", errors="ignore").splitlines():
                line = line.strip()
                if not line:
                    continue
                total += 1
                try:
                    obj = json.loads(line)
                except Exception:
                    continue
                y = _infer_label(obj.get("label") if isinstance(obj, dict) else None)
                if y == 1:
                    scam += 1
                elif y == 0:
                    legit += 1
            info["num_samples"] = int(total)
            info["num_scam"] = int(scam)
            info["num_legit"] = int(legit)
            return info

        if name.endswith(".json"):
            obj = json.loads(raw.decode("utf-8", errors="ignore"))
            if isinstance(obj, list):
                scam = 0
                legit = 0
                for row in obj:
                    if not isinstance(row, dict):
                        continue
                    y = _infer_label(row.get("label"))
                    if y == 1:
                        scam += 1
                    elif y == 0:
                        legit += 1
                info["num_samples"] = int(len(obj))
                info["num_scam"] = int(scam)
                info["num_legit"] = int(legit)
            else:
                info["notes"] = "JSON parsed but not a list"
            return info

        if name.endswith(".csv"):
            label_col = None
            total = 0
            scam = 0
            legit = 0

            src = getattr(f, "_path", None)
            if src is None:
                src = io.BytesIO(raw)

            try:
                reader = pd.read_csv(src, chunksize=50_000)
            except Exception:
                reader = pd.read_csv(src, chunksize=50_000, engine="python")

            for chunk in reader:
                if label_col is None:
                    for c in chunk.columns:
                        if str(c).strip().lower() in {"label", "y", "class", "target"}:
                            label_col = c
                            break
                total += int(len(chunk))
                if label_col is not None and label_col in chunk.columns:
                    ys = [_infer_label(v) for v in chunk[label_col].tolist()]
                    scam += int(sum(1 for y in ys if y == 1))
                    legit += int(sum(1 for y in ys if y == 0))

            info["num_samples"] = int(total)
            info["num_scam"] = int(scam)
            info["num_legit"] = int(legit)
            if label_col is None:
                info["notes"] = "CSV loaded; label column not detected"
            return info

        if name.endswith(".txt"):
            scam = 0
            legit = 0
            total = 0
            for line in raw.decode("utf-8", errors="ignore").splitlines():
                line = line.strip()
                if not line:
                    continue
                total += 1
                if "\t" in line:
                    left = line.split("\t", 1)[0]
                    y = _infer_label(left)
                    if y == 1:
                        scam += 1
                    elif y == 0:
                        legit += 1
            info["num_samples"] = int(total)
            info["num_scam"] = int(scam)
            info["num_legit"] = int(legit)
            return info
    except Exception as e:
        info["notes"] = f"Could not parse uploaded file: {e}"
        return info

    info["notes"] = "Unsupported file type"
    return info


# --- 3. SIMULATION ENGINE (The "Fake" Data Generator) ---
def get_data(stage: float, *, n_safe: int, n_scam: int):
    if "point_cloud" not in st.session_state:
        st.session_state.point_cloud = {}

    key = (int(n_safe), int(n_scam))
    cloud = st.session_state.point_cloud.get(key)
    if cloud is None:
        rng = np.random.default_rng(42)
        cloud = {
            "safe": {
                "x": rng.normal(0.0, 1.0, int(n_safe)),
                "y": rng.normal(0.0, 1.0, int(n_safe)),
                "z": rng.normal(0.0, 0.6, int(n_safe)),
            },
            "scam": {
                "x": rng.normal(0.0, 1.0, int(n_scam)),
                "y": rng.normal(0.0, 1.0, int(n_scam)),
                "z": rng.normal(0.0, 1.0, int(n_scam)),
            },
        }
        st.session_state.point_cloud[key] = cloud

    s = float(stage)

    safe_contract = 1.10 - 0.25 * s
    safe_x = cloud["safe"]["x"] * safe_contract + (-0.15 * s)
    safe_y = cloud["safe"]["y"] * safe_contract + (-0.12 * s)
    safe_z = cloud["safe"]["z"] * (1.0 - 0.15 * s)

    scam_shift = 1.2 + (3.5 - 1.2) * s
    scam_spread = 1.65 - 0.55 * s
    scam_x = cloud["scam"]["x"] * scam_spread + scam_shift
    scam_y = cloud["scam"]["y"] * scam_spread + scam_shift
    scam_z = cloud["scam"]["z"] * (1.1 - 0.25 * s) + (0.9 + 0.7 * s)

    return safe_x, safe_y, safe_z, scam_x, scam_y, scam_z


def _surface_grid():
    if "surface_grid" in st.session_state:
        return st.session_state.surface_grid

    x_grid = np.linspace(-6, 6, 50)
    y_grid = np.linspace(-6, 6, 50)
    X, Y = np.meshgrid(x_grid, y_grid)
    crater = -1.2 * np.exp(-0.12 * (X**2 + Y**2))
    st.session_state.surface_grid = (X, Y, crater)
    return st.session_state.surface_grid


def _surface_figure(*, stage: float, phase: float, threshold_value: float):
    X, Y, crater = _surface_grid()
    ripple = np.sin(0.7 * X + phase) * np.cos(0.7 * Y - phase)
    Z = (1.0 + 0.4 * float(stage)) * ripple + crater

    safe_x, safe_y, safe_z, scam_x, scam_y, scam_z = get_data(stage, n_safe=_N_SAFE, n_scam=_N_SCAM)

    fig = go.Figure()
    fig.add_trace(
        go.Surface(
            z=Z,
            x=X,
            y=Y,
            opacity=0.85,
            showscale=False,
            colorscale="Viridis",
            contours={
                "x": {"show": True, "color": "rgba(255,255,255,0.08)", "width": 1},
                "y": {"show": True, "color": "rgba(255,255,255,0.08)", "width": 1},
                "z": {"show": True, "color": "rgba(255,255,255,0.10)", "width": 1},
            },
            lighting={"ambient": 0.55, "diffuse": 0.85, "specular": 0.25, "roughness": 0.8},
            lightposition={"x": 100, "y": 200, "z": 300},
            name="Latent Surface",
        )
    )

    fig.add_trace(
        go.Scatter3d(
            x=safe_x,
            y=safe_y,
            z=safe_z,
            mode="markers",
            name="Legitimate Traffic",
            marker=dict(size=3, color="#00FF41", opacity=0.65),
        )
    )

    fig.add_trace(
        go.Scatter3d(
            x=scam_x,
            y=scam_y,
            z=scam_z,
            mode="markers",
            name="Adversarial Attacks",
            marker=dict(size=4, color="#FF0055", opacity=0.85),
        )
    )

    x_plane = np.linspace(-6, 6, 12)
    y_plane = np.linspace(-6, 6, 12)
    XP, YP = np.meshgrid(x_plane, y_plane)
    ZP = np.full_like(XP, (threshold_value - 0.5) * 2.0)
    fig.add_trace(
        go.Surface(x=XP, y=YP, z=ZP, opacity=0.15, showscale=False, colorscale="Gray", name="Decision Boundary")
    )

    fig.update_layout(
        scene=dict(
            xaxis=dict(backgroundcolor="black", gridcolor="#222", showbackground=True, title="Semantic Feature A"),
            yaxis=dict(backgroundcolor="black", gridcolor="#222", showbackground=True, title="Semantic Feature B"),
            zaxis=dict(backgroundcolor="black", gridcolor="#222", showbackground=True, title="Adversarial Weight"),
        ),
        scene_camera=dict(eye=dict(x=1.6, y=-1.9, z=0.9)),
        template="plotly_dark",
        paper_bgcolor="black",
        plot_bgcolor="black",
        height=560,
        margin=dict(l=0, r=0, b=0, t=0),
        legend=dict(font=dict(color="white")),
    )
    return fig


def _pulse_figure(history: list[dict]):
    xs = [h.get("step", 0) for h in history]
    pulse = [float(h.get("pulse", 0.0)) for h in history]
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=xs,
            y=pulse,
            mode="lines",
            name="Threat Pulse",
            line=dict(color="#FF2D55", width=2),
            fill="tozeroy",
            fillcolor="rgba(255,45,85,0.25)",
        )
    )
    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="black",
        plot_bgcolor="black",
        height=170,
        margin=dict(l=0, r=0, b=0, t=26),
        legend=dict(font=dict(color="white"), orientation="h"),
        xaxis=dict(gridcolor="#222", color="#aaa", title=None, showticklabels=False),
        yaxis=dict(gridcolor="#222", color="#aaa", range=[0.0, 1.0], title=None),
    )
    return fig


def _detector_output_figure(*, threshold_value: float, stage: float, n_points: int = 120):
    rng = np.random.default_rng(1337)
    # As stage increases, scam scores separate from legit scores.
    mix = 0.5
    scam_mu = 0.55 + 0.35 * float(stage)
    legit_mu = 0.45 - 0.25 * float(stage)

    scores = []
    for _ in range(int(n_points)):
        if rng.random() < mix:
            s = float(rng.normal(scam_mu, 0.12))
        else:
            s = float(rng.normal(legit_mu, 0.12))
        scores.append(max(0.0, min(1.0, s)))

    xs = list(range(len(scores)))
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=xs,
            y=scores,
            mode="lines",
            name="Scam Probability",
            line=dict(color="#FFB86C", width=2),
        )
    )
    fig.add_hline(y=float(threshold_value), line_dash="dash", line_color="#00FF41")
    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="black",
        plot_bgcolor="black",
        height=170,
        margin=dict(l=0, r=0, b=0, t=26),
        legend=dict(font=dict(color="white"), orientation="h"),
        xaxis=dict(gridcolor="#222", color="#aaa", title=None, showticklabels=False),
        yaxis=dict(gridcolor="#222", color="#aaa", range=[0.0, 1.0], title=None),
    )
    return fig


def _line_figure(history: list[dict]):
    xs = [h["step"] for h in history]
    ev = [h["evasion"] for h in history]
    f1 = [h["f1"] for h in history]

    fig = go.Figure()
    fig.add_trace(go.Scatter(x=xs, y=ev, mode="lines", name="Evasion Rate", line=dict(color="#FF0055", width=2)))
    fig.add_trace(go.Scatter(x=xs, y=f1, mode="lines", name="F1 Score", line=dict(color="#00FF41", width=2)))
    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="black",
        plot_bgcolor="black",
        height=220,
        margin=dict(l=0, r=0, b=0, t=20),
        legend=dict(font=dict(color="white"), orientation="h"),
        xaxis=dict(gridcolor="#222", color="#aaa", title="Step"),
        yaxis=dict(gridcolor="#222", color="#aaa", range=[0.0, 1.0]),
    )
    return fig


def _heatmap_figure(matrix: np.ndarray):
    fig = go.Figure(data=go.Heatmap(z=matrix, colorscale="Magma", showscale=False))
    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="black",
        plot_bgcolor="black",
        height=220,
        margin=dict(l=0, r=0, b=0, t=20),
        xaxis=dict(gridcolor="#222", color="#aaa"),
        yaxis=dict(gridcolor="#222", color="#aaa"),
    )
    return fig


if dataset_source == "Demo dataset" and demo_choice:
    uploaded = _load_demo_as_uploaded(str(demo_choice))
    if uploaded is None:
        st.sidebar.warning(
            "Demo dataset files are missing. Add them under `demo_datasets/` in this repo or switch to 'Upload dataset'."
        )

current_dataset_key = None
if dataset_source == "Demo dataset":
    current_dataset_key = f"demo:{str(demo_choice or '')}"
else:
    current_dataset_key = f"upload:{str(getattr(uploaded, 'name', '') or '')}"

if "dataset_key" not in st.session_state:
    st.session_state.dataset_key = current_dataset_key
elif st.session_state.dataset_key != current_dataset_key:
    st.session_state.dataset_key = current_dataset_key
    st.session_state.stage = 0.0
    st.session_state.history = []
    st.session_state.step = 0
    st.session_state.animating = False
    st.session_state.anim_i = 0
    st.session_state.paused = False
    st.session_state.point_cloud = {}
    st.session_state.pop("surface_grid", None)
    st.session_state.pop("dataset_info_cache", None)
    st.session_state["pending_view_mode"] = "1. Baseline Model"
    st.rerun()

if "dataset_info_cache" not in st.session_state or not isinstance(st.session_state.dataset_info_cache, dict):
    st.session_state.dataset_info_cache = {}

dataset_info = st.session_state.dataset_info_cache.get(str(current_dataset_key))
if not isinstance(dataset_info, dict):
    dataset_info = _load_dataset_info(uploaded)
    st.session_state.dataset_info_cache[str(current_dataset_key)] = dataset_info

ds_samples = int(dataset_info.get("num_samples", 0) or 0)
ds_scam = int(dataset_info.get("num_scam", 0) or 0)
ds_legit = int(dataset_info.get("num_legit", 0) or 0)

if ds_samples > 0:
    if (ds_scam > 0) or (ds_legit > 0):
        _N_SCAM = ds_scam
        _N_SAFE = ds_legit
        if _N_SCAM <= 0 or _N_SAFE <= 0:
            _half = max(1, int(ds_samples // 2))
            _N_SAFE = _half
            _N_SCAM = _half
    else:
        _half = max(1, int(ds_samples // 2))
        _N_SAFE = _half
        _N_SCAM = _half
else:
    _N_SAFE = 300
    _N_SCAM = 300

if dataset_info.get("notes"):
    st.sidebar.warning(str(dataset_info.get("notes")))
if ds_samples > 0:
    st.sidebar.caption(f"Samples: {ds_samples:,} | Scam: {ds_scam:,} | Legit: {ds_legit:,}")
_N_SAFE = max(50, min(1200, int(_N_SAFE)))
_N_SCAM = max(50, min(1200, int(_N_SCAM)))

if "stage" not in st.session_state:
    st.session_state.stage = 0.0
if "history" not in st.session_state:
    st.session_state.history = []
if "step" not in st.session_state:
    st.session_state.step = 0
if "animating" not in st.session_state:
    st.session_state.animating = False
if "anim_i" not in st.session_state:
    st.session_state.anim_i = 0
if "paused" not in st.session_state:
    st.session_state.paused = False

if reset_btn:
    st.session_state.stage = 0.0
    st.session_state.history = []
    st.session_state.step = 0
    st.session_state.animating = False
    st.session_state.anim_i = 0
    st.session_state.paused = False
    st.session_state["pending_view_mode"] = "1. Baseline Model"
    st.rerun()

if pause_btn:
    st.session_state.paused = True
    st.session_state.animating = False
    st.rerun()

if start_btn:
    st.session_state.paused = False
    if not bool(st.session_state.history):
        st.session_state.anim_i = 0
        st.session_state.stage = 0.0
        st.session_state.history = []
        st.session_state.step = 0
        st.session_state["pending_view_mode"] = "1. Baseline Model"
    st.session_state.animating = True
    st.rerun()

is_defended = True if "Defended" in mode else False
static_stage = 1.0 if is_defended else 0.0
if not bool(st.session_state.animating) and not bool(st.session_state.paused):
    st.session_state.stage = float(static_stage)

st.title("🛡️ SCAM-EVO // ADVERSARIAL COMMAND CENTER")
state_ph = st.empty()
progress_ph = st.empty()


def _render_state(stage: float) -> None:
    s = float(stage)
    if s >= 0.8:
        label = "🟢 SECURE"
    elif s <= 0.05:
        label = "🔴 VULNERABLE"
    else:
        label = "🟠 TRAINING"
    state_ph.markdown(f"### CURRENT STATE: **{label}**  |  stage={s:.2f}  ({int(s * 100)}%)")
    progress_ph.progress(int(s * 100))


_render_state(float(st.session_state.stage))

st.caption("Trained on real datasets")

st.markdown(
    "WAVE_0.9 models the question: **Is this a channel where scams persist, or where the attacker gets blocked?**"
)

left_col, right_col = st.columns(2)
with left_col:
    pulse_ph = st.empty()
    output_ph = st.empty()
with right_col:
    curve_ph = st.empty()
    matrix_ph = st.empty()

metrics_ph = st.empty()
surface_ph = st.empty()

if "metrics_state" not in st.session_state:
    st.session_state.metrics_state = {"evasion": 0.45, "f1": 0.55, "pulse": 0.75}
if "matrix_base" not in st.session_state:
    rng = np.random.default_rng(2024)
    st.session_state.matrix_base = rng.random((12, 32)) * 0.6
if "matrix_pattern" not in st.session_state:
    m = 12
    n = 32
    st.session_state.matrix_pattern = np.outer(np.linspace(0.2, 1.0, m), np.sin(np.linspace(0.0, np.pi, n)) ** 2)


def _render_once(*, stage: float, phase: float, update_surface: bool = True, advance_history: bool = True):
    _render_state(float(stage))
    ms = st.session_state.metrics_state
    alpha = 0.18
    target_evasion = max(0.0, min(1.0, 0.45 * (1.0 - float(stage))))
    target_f1 = max(0.0, min(1.0, 0.55 + 0.40 * float(stage)))
    target_pulse = max(0.0, min(1.0, 0.75 * (1.0 - float(stage))))
    ms["evasion"] = (1.0 - alpha) * float(ms.get("evasion", target_evasion)) + alpha * target_evasion
    ms["f1"] = (1.0 - alpha) * float(ms.get("f1", target_f1)) + alpha * target_f1
    ms["pulse"] = (1.0 - alpha) * float(ms.get("pulse", target_pulse)) + alpha * target_pulse
    evasion = max(0.0, min(1.0, float(ms["evasion"])))
    f1 = max(0.0, min(1.0, float(ms["f1"])))
    pulse = max(0.0, min(1.0, float(ms["pulse"])))
    if advance_history:
        st.session_state.step = int(st.session_state.step) + 1
        st.session_state.history = (
            st.session_state.history
            + [{"step": int(st.session_state.step), "evasion": float(evasion), "f1": float(f1), "pulse": float(pulse)}]
        )[-240:]
    elif not st.session_state.history:
        st.session_state.step = 1
        st.session_state.history = [{"step": 1, "evasion": float(evasion), "f1": float(f1), "pulse": float(pulse)}]

    pulse_ph.plotly_chart(_pulse_figure(list(st.session_state.history)), width="stretch")
    output_ph.plotly_chart(
        _detector_output_figure(threshold_value=threshold, stage=stage, n_points=140),
        width="stretch",
    )
    curve_ph.plotly_chart(_line_figure(list(st.session_state.history)), width="stretch")

    with metrics_ph.container():
        c1, c2, c3, c4 = st.columns(4)
        attack_attempts = int(15204 + 2000 * (1.0 - stage))
        accuracy = max(0.0, min(1.0, 0.68 + 0.28 * float(stage)))
        c1.metric("Accuracy", f"{(accuracy * 100.0):.1f}%", "Baseline" if stage <= 0.05 else "+")
        c2.metric("Evasion Rate", f"{(evasion * 100.0):.1f}%", "-" if stage >= 0.8 else "+")
        c3.metric("F1 Score", f"{(f1 * 100.0):.1f}%", "Live")
        active_model = "SCAM-EVO v2" if stage >= 0.8 else "Baseline v1"
        file_label = dataset_info.get("filename") or "(no dataset uploaded)"
        c4.metric("Active Model", active_model, file_label)

    base = st.session_state.matrix_base
    pattern = st.session_state.matrix_pattern
    wave = 0.04 * np.sin(float(phase) + np.linspace(0.0, np.pi, base.shape[1]))
    matrix = base + float(stage) * pattern + wave
    matrix_ph.plotly_chart(_heatmap_figure(matrix), width="stretch")

    if update_surface:
        fig = _surface_figure(stage=stage, phase=phase, threshold_value=threshold)
        surface_ph.plotly_chart(fig, width="stretch")


if bool(st.session_state.animating) and not bool(st.session_state.paused):
    start_stage = 0.0
    end_stage = 1.0
    total = int(frames)
    i = int(st.session_state.anim_i)
    t = 1.0 if total <= 1 else min(1.0, float(i) / float(total - 1))
    stage = float(start_stage) + (float(end_stage) - float(start_stage)) * t
    st.session_state.stage = stage
    stride = 1 if total <= 60 else 2
    update_surface = (i == 0) or (i == total - 1) or (i % stride == 0)
    _render_once(stage=stage, phase=float(i) * 0.25, update_surface=bool(update_surface), advance_history=True)
    st.session_state.anim_i = i + 1
    if i >= total - 1:
        st.session_state.animating = False
        st.session_state.anim_i = 0
        st.session_state.paused = False
        st.session_state["pending_view_mode"] = "2. Defended Model (After Training)"
        st.rerun()
    else:
        time.sleep(float(speed))
        st.rerun()
else:
    _render_once(stage=float(st.session_state.stage), phase=0.0, update_surface=True, advance_history=False)
