import streamlit as st
import streamlit.components.v1 as components
import pandas as pd
import numpy as np
import json

st.set_page_config(
    page_title="CNN NanoVision Studio | Neural SEM Classifier",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# ---------------------------------------------------------------------------
# Custom Dark-Obsidian & Cyber-Cyan Workstation Theme (Hides Default Sidebar)
# ---------------------------------------------------------------------------
st.markdown(
    """
    <style>
      /* Hide default Streamlit sidebar & header bar for a bespoke workstation look */
      [data-testid="stSidebar"], [data-testid="collapsedControl"] { display: none !important; }
      header[data-testid="stHeader"] { background: transparent !important; height: 0px !important; }
      .block-container {
        padding-top: 1.1rem !important;
        padding-bottom: 1.5rem !important;
        max-width: 1440px !important;
      }
      .stApp {
        background: radial-gradient(circle at 15% 10%, #111827 0%, #070B14 55%, #05080F 100%);
        color: #E2E8F0;
      }
      /* Hero Banner */
      .hero-box {
        background: linear-gradient(135deg, rgba(15, 23, 42, 0.92) 0%, rgba(30, 27, 75, 0.85) 100%);
        border: 1px solid rgba(56, 189, 248, 0.28);
        border-radius: 14px;
        padding: 16px 22px;
        margin-bottom: 14px;
        box-shadow: 0 8px 30px rgba(0, 0, 0, 0.45);
        display: flex;
        flex-wrap: wrap;
        justify-content: space-between;
        align-items: center;
        gap: 12px;
      }
      .hero-title {
        font-size: 1.55rem;
        font-weight: 800;
        background: linear-gradient(90deg, #38BDF8 0%, #00F5D4 50%, #A78BFA 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin: 0;
        letter-spacing: -0.3px;
      }
      .hero-sub {
        color: #94A3B8;
        font-size: 0.88rem;
        margin: 3px 0 0 0;
      }
      .badge-strip {
        display: flex;
        gap: 8px;
        flex-wrap: wrap;
      }
      .tech-pill {
        background: rgba(15, 23, 42, 0.85);
        border: 1px solid rgba(0, 245, 212, 0.35);
        color: #00F5D4;
        padding: 4px 11px;
        border-radius: 999px;
        font-size: 0.76rem;
        font-family: monospace;
        font-weight: 600;
      }
      /* Metric Cards */
      div[data-testid="stMetric"] {
        background: rgba(15, 23, 42, 0.78);
        border: 1px solid rgba(148, 163, 184, 0.18);
        border-radius: 10px;
        padding: 10px 14px;
      }
      div[data-testid="stMetricLabel"] { color: #94A3B8 !important; font-size: 0.78rem !important; }
      div[data-testid="stMetricValue"] { color: #F8FAFC !important; font-size: 1.25rem !important; }
      /* Tabs Styling */
      button[data-baseweb="tab"] {
        background: rgba(15, 23, 42, 0.65) !important;
        border-radius: 8px 8px 0 0 !important;
        color: #94A3B8 !important;
        font-weight: 600 !important;
        padding: 8px 18px !important;
      }
      button[data-baseweb="tab"][aria-selected="true"] {
        background: rgba(30, 41, 59, 0.95) !important;
        color: #00F5D4 !important;
        border-bottom: 2px solid #00F5D4 !important;
      }
    </style>
    """,
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------------------
# Hero Header Banner
# ---------------------------------------------------------------------------
st.markdown(
    """
    <div class="hero-box">
      <div>
        <div class="hero-title">🧠 CNN NanoVision Studio // Computational SEM Vision</div>
        <div class="hero-sub">Multi-Channel Convolutional Feature Extraction, Nonlinear Activation, 2D FFT Reciprocal Space & Grad-CAM Saliency</div>
      </div>
      <div class="badge-strip">
        <span class="tech-pill">4-Ch Conv2D</span>
        <span class="tech-pill">2D FFT Spectrum</span>
        <span class="tech-pill">Grad-CAM XAI</span>
        <span class="tech-pill">Zero-CDN WebGL/2D</span>
      </div>
    </div>
    """,
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------------------
# Top Command Deck (Replaces Sidebar Completely)
# ---------------------------------------------------------------------------
KERNELS = {
    "Vertical Edge (Sobel Gx)": [[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]],
    "Horizontal Edge (Sobel Gy)": [[-1, -2, -1], [0, 0, 0], [1, 2, 1]],
    "Diagonal Lattice (45°)": [[0, 1, 2], [-1, 0, 1], [-2, -1, 0]],
    "Laplacian Grain Detector": [[0, -1, 0], [-1, 4, -1], [0, -1, 0]],
    "Custom 3×3 Kernel": [[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]],
}

with st.container(border=True):
    c1, c2, c3, c4, c5, c6 = st.columns([1.45, 1.35, 1.15, 0.85, 0.85, 0.95])
    with c1:
        sample_choice = st.selectbox(
            "🔬 SEM Input Morphology",
            [
                "SnO₂ Nanowire Network (1D)",
                "Au Spherical Nanoparticles (0D)",
                "WO₃ / Graphene Nanosheets (2D)",
                "ZnO Core-Shell Hybrid Composite",
                "Custom Freehand SEM Grid (Draw)",
            ],
            index=0,
        )
    with c2:
        kernel_preset = st.selectbox("🎛️ Primary Filter K₀", list(KERNELS.keys()), index=0)
    with c3:
        activation_fn = st.selectbox(
            "⚡ Activation f(z)",
            ["ReLU: max(0, z)", "Leaky ReLU (α=0.15)", "GELU (Gaussian)", "Tanh: tanh(z)"],
            index=0,
        )
    with c4:
        stride = st.selectbox("📏 Stride (S)", [1, 2], index=0)
    with c5:
        padding_mode = st.selectbox("🔲 Padding", ["Valid (P=0)", "Same (P=1)"], index=0)
    with c6:
        pool_mode = st.selectbox("📉 Pooling", ["Max 2×2", "Avg 2×2"], index=0)

    s1, s2, s3, s4 = st.columns([1.2, 1.2, 1.0, 1.2])
    with s1:
        noise_level = st.slider("📡 SEM Shot Noise (σ)", 0.0, 0.25, 0.04, step=0.01)
    with s2:
        anim_speed = st.slider("⏩ Forward Scan Speed", 1, 16, 5)
    with s3:
        show_gradcam = st.toggle("🔥 Grad-CAM Saliency", value=False)
    with s4:
        st.caption("💡 Tip: Switch to **Custom Freehand SEM Grid** to draw directly on the dark-mode sensor canvas.")

pad_val = 1 if "Same" in padding_mode else 0

# Custom Kernel State
if "custom_k0" not in st.session_state:
    st.session_state.custom_k0 = [[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]]

k0_mat = st.session_state.custom_k0 if kernel_preset == "Custom 3×3 Kernel" else KERNELS[kernel_preset]

# ---------------------------------------------------------------------------
# Generate 20x20 Synthetic SEM Nanostructure Grids + 2D FFT
# ---------------------------------------------------------------------------
N = 20
rng = np.random.default_rng(42)

def add_sem_noise(arr):
    if noise_level > 0:
        arr = arr + rng.normal(0.0, noise_level, size=arr.shape)
    return np.clip(arr, 0.02, 1.0)

def make_nanowires():
    g = np.full((N, N), 0.08)
    wires = [
        [(r, 3) for r in range(2, 18)],
        [(r, 4) for r in range(2, 18)],
        [(r, 9 + (r // 7)) for r in range(1, 19)],
        [(r, 15) for r in range(3, 17)],
        [(r, 16) for r in range(3, 17)],
    ]
    for pts in wires:
        for r, c in pts:
            if 0 <= r < N and 0 <= c < N:
                g[r][c] = 0.95
    for c in range(3, 17):
        g[10, c] = 0.85
    return add_sem_noise(g)

def make_nanoparticles():
    g = np.full((N, N), 0.08)
    centers = [(4, 4, 2.3), (4, 14, 2.5), (13, 5, 2.6), (14, 15, 2.3), (9, 10, 2.0)]
    for r in range(N):
        for c in range(N):
            for cr, cc, rad in centers:
                d = np.hypot(r - cr, c - cc)
                if d <= rad:
                    g[r, c] = max(g[r, c], 1.0 - 0.25 * (d / rad))
                elif d <= rad + 0.85:
                    g[r, c] = max(g[r, c], 0.45)
    return add_sem_noise(g)

def make_nanosheets():
    g = np.full((N, N), 0.08)
    g[2:7, 2:15] = 0.55
    g[7:13, 4:17] = 0.78
    g[13:18, 3:16] = 0.94
    g[2, 2:15] = 1.0
    g[7, 4:17] = 1.0
    g[13, 3:16] = 1.0
    return add_sem_noise(g)

def make_hybrid():
    g = np.maximum(make_nanowires() * 0.85, make_nanoparticles() * 0.92)
    return np.clip(g, 0.02, 1.0)

if "Nanowire" in sample_choice:
    init_grid = make_nanowires()
elif "Nanoparticle" in sample_choice:
    init_grid = make_nanoparticles()
elif "Nanosheet" in sample_choice:
    init_grid = make_nanosheets()
elif "Hybrid" in sample_choice:
    init_grid = make_hybrid()
else:
    init_grid = make_nanowires()

fft_mag = np.log1p(np.abs(np.fft.fftshift(np.fft.fft2(init_grid - np.mean(init_grid)))))
fft_norm = (fft_mag / (np.max(fft_mag) + 1e-8)).round(3).tolist()

out_dim = ((N - 3 + 2 * pad_val) // stride) + 1
pool_dim = out_dim // 2
total_params = (4 * 9 + 4) + (4 * pool_dim * pool_dim * 12 + 12) + (12 * 3 + 3)

# Live Tensor Metrics Strip
m1, m2, m3, m4, m5 = st.columns(5)
m1.metric("Input SEM Tensor", f"1 × {N} × {N}")
m2.metric("Conv2D Output (4 Ch)", f"4 × {out_dim} × {out_dim}", f"S={stride}, P={pad_val}")
m3.metric("Pooled Feature Map", f"4 × {pool_dim} × {pool_dim}")
m4.metric("Nonlinearity", activation_fn.split(":")[0])
m5.metric("Model Parameters", f"{total_params:,}")

# ---------------------------------------------------------------------------
# Segmented Workstation Tabs
# ---------------------------------------------------------------------------
tab_live, tab_kernel, tab_arch = st.tabs([
    "⚡ Live Dark-Mode Neural Pipeline",
    "🎛️ 3×3 Kernel Designer & Matrix Inspector",
    "📐 Layer Architecture & Tensor Export",
])

with tab_live:
    act_key = "relu" if "ReLU:" in activation_fn else "leaky" if "Leaky" in activation_fn else "gelu" if "GELU" in activation_fn else "tanh"
    config_json = json.dumps({
        "grid": np.round(init_grid, 3).tolist(),
        "fft": fft_norm,
        "kernels": [
            k0_mat,
            KERNELS["Horizontal Edge (Sobel Gy)"],
            KERNELS["Diagonal Lattice (45°)"],
            KERNELS["Laplacian Grain Detector"],
        ],
        "kernelNames": ["Ch0: Primary K₀", "Ch1: Sobel Gy", "Ch2: Diag 45°", "Ch3: Laplacian"],
        "stride": stride,
        "pad": pad_val,
        "act": act_key,
        "poolMode": "max" if "Max" in pool_mode else "avg",
        "gradCam": show_gradcam,
        "speed": anim_speed,
        "drawable": "Custom" in sample_choice,
    })

    html_code = f"""
    <!DOCTYPE html>
    <html>
    <head>
    <meta charset="utf-8" />
    <style>
      * {{ box-sizing: border-box; font-family: "Inter", -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; }}
      body {{ margin: 0; padding: 6px; background: #070B14; color: #E2E8F0; }}
      .toolbar {{
        display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between;
        gap: 10px; background: linear-gradient(90deg, #0F172A, #1E1B4B);
        border: 1px solid rgba(56, 189, 248, 0.3);
        padding: 10px 16px; border-radius: 10px; margin-bottom: 10px;
      }}
      .btn-group {{ display: flex; gap: 8px; flex-wrap: wrap; }}
      button {{
        background: linear-gradient(135deg, #0284C7, #2563EB); color: #fff;
        border: 1px solid rgba(56, 189, 248, 0.45); padding: 7px 14px;
        border-radius: 7px; font-weight: 600; font-size: 12.5px; cursor: pointer;
        box-shadow: 0 2px 10px rgba(2, 132, 199, 0.35);
      }}
      button:hover {{ filter: brightness(1.12); }}
      button.secondary {{ background: #1E293B; border-color: #475569; box-shadow: none; }}
      button.secondary:hover {{ background: #334155; }}
      .status-pill {{
        font-size: 12.5px; color: #00F5D4; font-family: "JetBrains Mono", monospace;
        background: rgba(0, 245, 212, 0.08); padding: 5px 10px; border-radius: 6px;
        border: 1px solid rgba(0, 245, 212, 0.25);
      }}
      .canvas-wrap {{ width: 100%; overflow-x: auto; display: flex; justify-content: center; }}
      canvas {{
        background: #090D16; border: 1px solid rgba(56, 189, 248, 0.28); border-radius: 12px;
        box-shadow: 0 10px 32px rgba(0, 0, 0, 0.65); max-width: 100%; height: auto;
        touch-action: none;
      }}
    </style>
    </head>
    <body>
      <div class="toolbar">
        <div class="btn-group">
          <button id="btnPlay">⏸ Pause</button>
          <button id="btnStep" class="secondary">⏭ Step (+1)</button>
          <button id="btnReset" class="secondary">↺ Replay Forward Pass</button>
          <button id="btnClear" class="secondary" style="display:{'inline-block' if 'Custom' in sample_choice else 'none'};">🧹 Clear Sensor Grid</button>
        </div>
        <div class="status-pill" id="statusText">Initializing dark-mode neural pipeline...</div>
      </div>
      <div class="canvas-wrap">
        <canvas id="cnnCanvas" width="980" height="835"></canvas>
      </div>

    <script>
    const CFG = {config_json};
    const canvas = document.getElementById("cnnCanvas");
    const ctx = canvas.getContext("2d");

    let grid = CFG.grid.map(r => [...r]);
    const N = grid.length;
    const S = CFG.stride;
    const P = CFG.pad;
    const OUT_N = Math.floor((N - 3 + 2 * P) / S) + 1;
    const TOTAL_STEPS = OUT_N * OUT_N;

    let step = 0;
    let playing = true;
    let frameTick = 0;
    let isDrawing = false;

    function applyActivation(z) {{
      if (CFG.act === "relu") return Math.max(0, z);
      if (CFG.act === "leaky") return z >= 0 ? z : 0.15 * z;
      if (CFG.act === "gelu") {{
        const c = Math.sqrt(2 / Math.PI);
        return 0.5 * z * (1 + Math.tanh(c * (z + 0.044715 * Math.pow(z, 3))));
      }}
      return Math.tanh(z);
    }}

    function getPaddedPixel(r, c) {{
      const rr = r - P;
      const cc = c - P;
      if (rr < 0 || rr >= N || cc < 0 || cc >= N) return 0.0;
      return grid[rr][cc];
    }}

    function computeAllChannels() {{
      const channels = [], rawChannels = [], maxVals = [];
      for (let ch = 0; ch < 4; ch++) {{
        const K = CFG.kernels[ch];
        const actMap = Array.from({{ length: OUT_N }}, () => Array(OUT_N).fill(0));
        const rawMap = Array.from({{ length: OUT_N }}, () => Array(OUT_N).fill(0));
        let mAbs = 0.001;
        for (let i = 0; i < OUT_N; i++) {{
          for (let j = 0; j < OUT_N; j++) {{
            let sum = 0;
            for (let m = 0; m < 3; m++) {{
              for (let n = 0; n < 3; n++) {{
                sum += getPaddedPixel(i * S + m, j * S + n) * K[m][n];
              }}
            }}
            rawMap[i][j] = sum;
            const a = applyActivation(sum);
            actMap[i][j] = a;
            if (Math.abs(a) > mAbs) mAbs = Math.abs(a);
          }}
        }}
        channels.push(actMap);
        rawChannels.push(rawMap);
        maxVals.push(mAbs);
      }}
      return {{ channels, rawChannels, maxVals }};
    }}

    function classifyMorphology() {{
      let vertE = 0, horizE = 0, isoE = 0, totalBright = 0;
      for (let r = 1; r < N - 1; r++) {{
        for (let c = 1; c < N - 1; c++) {{
          const v = grid[r][c];
          totalBright += v;
          const gx = Math.abs(grid[r][c + 1] - grid[r][c - 1]);
          const gy = Math.abs(grid[r + 1][c] - grid[r - 1][c]);
          vertE += gx;
          horizE += gy;
          isoE += Math.min(gx, gy) * 2.2;
        }}
      }}
      if (totalBright < 5) return [33, 34, 33];
      const zWire = 2.6 * (vertE / (horizE + 1.0)) + 0.04 * vertE;
      const zPart = 2.4 * (isoE / (totalBright * 0.25 + 1.0)) + 1.1;
      const zSheet = 2.5 * (horizE / (vertE + 1.0)) + 0.03 * totalBright;
      const maxZ = Math.max(zWire, zPart, zSheet);
      const e1 = Math.exp(zWire - maxZ), e2 = Math.exp(zPart - maxZ), e3 = Math.exp(zSheet - maxZ);
      const sum = e1 + e2 + e3;
      const p1 = Math.round((e1 / sum) * 100);
      const p2 = Math.round((e2 / sum) * 100);
      const p3 = Math.max(0, 100 - p1 - p2);
      return [p1, p2, p3];
    }}

    function plasmaHeat(normVal) {{
      // Cyberpunk Viridis/Plasma dark-mode colormap
      const v = Math.max(0, Math.min(1, normVal));
      if (v < 0.25) {{
        const t = v / 0.25;
        return `rgb(${{Math.round(13 + t * 45)}}, ${{Math.round(18 + t * 35)}}, ${{Math.round(48 + t * 110)}})`;
      }} else if (v < 0.6) {{
        const t = (v - 0.25) / 0.35;
        return `rgb(${{Math.round(58 - t * 40)}}, ${{Math.round(53 + t * 185)}}, ${{Math.round(158 + t * 65)}})`;
      }} else {{
        const t = (v - 0.6) / 0.4;
        return `rgb(${{Math.round(18 + t * 235)}}, ${{Math.round(238 - t * 30)}}, ${{Math.round(223 - t * 165)}})`;
      }}
    }}

    function drawGlassCard(x, y, w, h, title, accent = "#38BDF8") {{
      ctx.save();
      ctx.fillStyle = "rgba(15, 23, 42, 0.88)";
      ctx.strokeStyle = "rgba(56, 189, 248, 0.28)";
      ctx.lineWidth = 1.4;
      ctx.beginPath();
      ctx.roundRect(x, y, w, h, 10);
      ctx.fill();
      ctx.stroke();

      // Top accent bar
      ctx.fillStyle = accent;
      ctx.fillRect(x + 14, y, 48, 2.5);

      ctx.fillStyle = "#F8FAFC";
      ctx.font = "bold 14px sans-serif";
      ctx.textAlign = "center";
      ctx.fillText(title, x + w / 2, y + 23);
      ctx.restore();
    }}

    function render() {{
      ctx.clearRect(0, 0, canvas.width, canvas.height);

      // Subtle Blueprint Grid Background
      ctx.strokeStyle = "rgba(30, 41, 59, 0.45)";
      ctx.lineWidth = 0.7;
      for (let gx = 0; gx < canvas.width; gx += 28) {{
        ctx.beginPath(); ctx.moveTo(gx, 0); ctx.lineTo(gx, canvas.height); ctx.stroke();
      }}
      for (let gy = 0; gy < canvas.height; gy += 28) {{
        ctx.beginPath(); ctx.moveTo(0, gy); ctx.lineTo(canvas.width, gy); ctx.stroke();
      }}

      const {{ channels, rawChannels, maxVals }} = computeAllChannels();
      const curIdx = Math.min(step, TOTAL_STEPS - 1);
      const curR = Math.floor(curIdx / OUT_N);
      const curC = curIdx % OUT_N;
      const progress = step / TOTAL_STEPS;

      // ---------------------------------------------------------------------
      // 1. INPUT SEM + 2D FFT SPECTRUM (Top-Left)
      // ---------------------------------------------------------------------
      drawGlassCard(18, 16, 420, 325, CFG.drawable ? "01 // Input Sensor (Drag to Paint)" : "01 // Input SEM Micrograph & 2D FFT", "#00F5D4");
      const inX = 34, inY = 56, cellS = 12.2;

      for (let r = 0; r < N; r++) {{
        for (let c = 0; c < N; c++) {{
          const val = grid[r][c];
          // Phosphor SEM green-cyan phosphor luminescence
          const gCol = Math.round(18 + val * 225);
          const bCol = Math.round(28 + val * 205);
          const rCol = Math.round(10 + val * 45);
          ctx.fillStyle = `rgb(${{rCol}}, ${{gCol}}, ${{bCol}})`;
          ctx.fillRect(inX + c * cellS, inY + r * cellS, cellS, cellS);

          if (CFG.gradCam && val > 0.35) {{
            ctx.fillStyle = `rgba(244, 63, 94, ${{(val - 0.3) * 0.72}})`;
            ctx.fillRect(inX + c * cellS, inY + r * cellS, cellS, cellS);
          }}
          ctx.strokeStyle = "rgba(15, 23, 42, 0.65)";
          ctx.lineWidth = 0.6;
          ctx.strokeRect(inX + c * cellS, inY + r * cellS, cellS, cellS);
        }}
      }}

      const rfR = Math.max(0, curR * S - P);
      const rfC = Math.max(0, curC * S - P);
      const rfX = inX + rfC * cellS;
      const rfY = inY + rfR * cellS;
      ctx.fillStyle = "rgba(244, 63, 94, 0.25)";
      ctx.strokeStyle = "#F43F5E";
      ctx.lineWidth = 2.2;
      ctx.fillRect(rfX, rfY, cellS * 3, cellS * 3);
      ctx.strokeRect(rfX, rfY, cellS * 3, cellS * 3);

      ctx.fillStyle = "#94A3B8";
      ctx.font = "11px monospace";
      ctx.textAlign = "center";
      ctx.fillText(`SPATIAL (${{N}}×${{N}})`, inX + (N * cellS) / 2, inY + N * cellS + 17);

      // 2D FFT Spectrum
      const fftX = 302, fftY = 78, fftS = 5.8;
      for (let r = 0; r < N; r++) {{
        for (let c = 0; c < N; c++) {{
          ctx.fillStyle = plasmaHeat(CFG.fft[r][c]);
          ctx.fillRect(fftX + c * fftS, fftY + r * fftS, fftS, fftS);
        }}
      }}
      ctx.strokeStyle = "#38BDF8";
      ctx.lineWidth = 1.1;
      ctx.strokeRect(fftX, fftY, N * fftS, N * fftS);
      ctx.fillStyle = "#E2E8F0";
      ctx.font = "bold 11px monospace";
      ctx.fillText("2D FFT |F(u,v)|", fftX + (N * fftS) / 2, fftY - 8);
      ctx.fillStyle = "#94A3B8";
      ctx.font = "10.5px monospace";
      ctx.fillText("RECIPROCAL", fftX + (N * fftS) / 2, fftY + N * fftS + 15);

      // ---------------------------------------------------------------------
      // 2. CONV2D + NONLINEAR ACTIVATION (Top-Right)
      // ---------------------------------------------------------------------
      drawGlassCard(454, 16, 508, 325, "02 // Conv2D Kernel K₀ & Nonlinear Activation f(z)", "#A78BFA");

      const kX = 474, kY = 66, kS = 28;
      for (let r = 0; r < 3; r++) {{
        for (let c = 0; c < 3; c++) {{
          const kv = CFG.kernels[0][r][c];
          ctx.fillStyle = kv < 0 ? "#1D4ED8" : kv > 0 ? "#BE123C" : "#334155";
          ctx.fillRect(kX + c * kS, kY + r * kS, kS, kS);
          ctx.strokeStyle = "#0F172A";
          ctx.lineWidth = 1.2;
          ctx.strokeRect(kX + c * kS, kY + r * kS, kS, kS);

          ctx.fillStyle = "#F8FAFC";
          ctx.font = "bold 12px monospace";
          ctx.textAlign = "center";
          ctx.fillText(kv.toString(), kX + c * kS + kS / 2, kY + r * kS + 18);
        }}
      }}
      ctx.fillStyle = "#A78BFA";
      ctx.font = "bold 12px monospace";
      ctx.fillText("FILTER K₀", kX + (kS * 3) / 2, kY + kS * 3 + 17);

      // Dark-mode Activation Function Curve
      const actX = 470, actY = 188, actW = 94, actH = 68;
      ctx.fillStyle = "#070B14";
      ctx.strokeStyle = "#475569";
      ctx.lineWidth = 1;
      ctx.fillRect(actX, actY, actW, actH);
      ctx.strokeRect(actX, actY, actW, actH);
      ctx.strokeStyle = "#1E293B";
      ctx.beginPath();
      ctx.moveTo(actX, actY + actH / 2); ctx.lineTo(actX + actW, actY + actH / 2);
      ctx.moveTo(actX + actW / 2, actY); ctx.lineTo(actX + actW / 2, actY + actH);
      ctx.stroke();

      ctx.strokeStyle = "#00F5D4";
      ctx.lineWidth = 2;
      ctx.beginPath();
      for (let px = 0; px <= actW; px += 2) {{
        const zVal = ((px / actW) - 0.5) * 6;
        const aVal = applyActivation(zVal);
        const py = actY + actH / 2 - Math.max(-1.4, Math.min(1.4, aVal / 2.2)) * (actH / 2.8);
        if (px === 0) ctx.moveTo(actX + px, py);
        else ctx.lineTo(actX + px, py);
      }}
      ctx.stroke();

      const curRawZ = rawChannels[0][curR][curC];
      const curActA = channels[0][curR][curC];
      ctx.fillStyle = "#38BDF8";
      ctx.font = "10.5px monospace";
      ctx.fillText(`z=${{curRawZ.toFixed(2)}} → a=${{curActA.toFixed(2)}}`, actX + actW / 2, actY + actH + 15);

      // Arrow
      ctx.strokeStyle = "#00F5D4";
      ctx.lineWidth = 1.8;
      ctx.beginPath();
      ctx.moveTo(574, 108); ctx.lineTo(628, 108);
      ctx.lineTo(621, 103); ctx.moveTo(628, 108); ctx.lineTo(621, 113);
      ctx.stroke();

      // Primary Feature Map
      const hmArea = 228;
      const hmS = hmArea / OUT_N;
      const hmX = 646, hmY = 48;

      for (let i = 0; i < OUT_N; i++) {{
        for (let j = 0; j < OUT_N; j++) {{
          const idx = i * OUT_N + j;
          if (idx <= step) {{
            const norm = Math.abs(channels[0][i][j]) / maxVals[0];
            ctx.fillStyle = plasmaHeat(norm);
          }} else {{
            ctx.fillStyle = "#1E293B";
          }}
          ctx.fillRect(hmX + j * hmS, hmY + i * hmS, hmS, hmS);
          ctx.strokeStyle = "rgba(15, 23, 42, 0.45)";
          ctx.lineWidth = 0.5;
          ctx.strokeRect(hmX + j * hmS, hmY + i * hmS, hmS, hmS);
        }}
      }}

      const outPxX = hmX + curC * hmS;
      const outPxY = hmY + curR * hmS;
      ctx.strokeStyle = "#F43F5E";
      ctx.lineWidth = 2;
      ctx.strokeRect(outPxX, outPxY, hmS, hmS);

      ctx.save();
      ctx.setLineDash([4, 4]);
      ctx.strokeStyle = "rgba(244, 63, 94, 0.65)";
      ctx.lineWidth = 1.2;
      ctx.beginPath();
      ctx.moveTo(rfX + cellS * 3, rfY); ctx.lineTo(outPxX, outPxY);
      ctx.moveTo(rfX + cellS * 3, rfY + cellS * 3); ctx.lineTo(outPxX, outPxY + hmS);
      ctx.stroke();
      ctx.restore();

      ctx.fillStyle = "#CBD5E1";
      ctx.font = "12px monospace";
      ctx.textAlign = "center";
      ctx.fillText(`A₀(i,j) = f( Σ I(i·S+m, j·S+n)·K₀(m,n) )  [${{OUT_N}}×${{OUT_N}}]`, 706, 315);

      // ---------------------------------------------------------------------
      // 3. 4-CHANNEL PARALLEL FEATURE BANK (Middle-Left)
      // ---------------------------------------------------------------------
      drawGlassCard(18, 356, 464, 196, "03 // 4-Channel Parallel Feature Bank", "#38BDF8");
      for (let ch = 0; ch < 4; ch++) {{
        const cardX = 34 + ch * 111;
        const cardY = 396;
        const miniArea = 96;
        const miniS = miniArea / OUT_N;

        for (let i = 0; i < OUT_N; i++) {{
          for (let j = 0; j < OUT_N; j++) {{
            const idx = i * OUT_N + j;
            if (idx <= step) {{
              const norm = Math.abs(channels[ch][i][j]) / maxVals[ch];
              ctx.fillStyle = plasmaHeat(norm);
            }} else {{
              ctx.fillStyle = "#1E293B";
            }}
            ctx.fillRect(cardX + j * miniS, cardY + i * miniS, miniS, miniS);
          }}
        }}
        ctx.strokeStyle = "rgba(56, 189, 248, 0.45)";
        ctx.lineWidth = 1.2;
        ctx.strokeRect(cardX, cardY, miniArea, miniArea);

        ctx.fillStyle = "#E2E8F0";
        ctx.font = "bold 11px monospace";
        ctx.textAlign = "center";
        ctx.fillText(CFG.kernelNames[ch], cardX + miniArea / 2, cardY + miniArea + 18);
      }}

      // ---------------------------------------------------------------------
      // 4. POOLING LAYER (Middle-Right)
      // ---------------------------------------------------------------------
      drawGlassCard(498, 356, 464, 196, CFG.poolMode === "max" ? "04 // Max Pooling (2×2, Stride 2)" : "04 // Average Pooling (2×2, Stride 2)", "#F59E0B");
      const poolIn = Array.from({{ length: 4 }}, (_, r) =>
        Array.from({{ length: 4 }}, (_, c) => {{
          const sr = Math.min(OUT_N - 1, r * Math.max(1, Math.floor(OUT_N / 4)));
          const sc = Math.min(OUT_N - 1, c * Math.max(1, Math.floor(OUT_N / 4)));
          return Math.min(9, Math.round((Math.abs(channels[0][sr][sc]) / maxVals[0]) * 9));
        }})
      );

      const pX = 534, pY = 400, pS = 29;
      const poolStage = Math.min(4, Math.floor(Math.max(0, (progress - 0.3) / 0.55) * 4));

      for (let r = 0; r < 4; r++) {{
        for (let c = 0; c < 4; c++) {{
          const quad = Math.floor(r / 2) * 2 + Math.floor(c / 2);
          ctx.fillStyle = (quad === poolStage - 1 && progress > 0.3) ? "rgba(245, 158, 11, 0.35)" : "#0F172A";
          ctx.strokeStyle = "#475569";
          ctx.lineWidth = 1.1;
          ctx.fillRect(pX + c * pS, pY + r * pS, pS, pS);
          ctx.strokeRect(pX + c * pS, pY + r * pS, pS, pS);

          ctx.fillStyle = "#F8FAFC";
          ctx.font = "bold 13px monospace";
          ctx.textAlign = "center";
          ctx.fillText(poolIn[r][c].toString(), pX + c * pS + pS / 2, pY + r * pS + 19);
        }}
      }}

      ctx.strokeStyle = "#F59E0B";
      ctx.lineWidth = 1.8;
      ctx.beginPath();
      ctx.moveTo(674, 458); ctx.lineTo(734, 458);
      ctx.lineTo(727, 453); ctx.moveTo(734, 458); ctx.lineTo(727, 463);
      ctx.stroke();

      const poX = 764, poY = 422, poS = 35;
      for (let qr = 0; qr < 2; qr++) {{
        for (let qc = 0; qc < 2; qc++) {{
          const qIdx = qr * 2 + qc;
          const vals = [
            poolIn[qr * 2][qc * 2], poolIn[qr * 2][qc * 2 + 1],
            poolIn[qr * 2 + 1][qc * 2], poolIn[qr * 2 + 1][qc * 2 + 1],
          ];
          const res = CFG.poolMode === "max"
            ? Math.max(...vals)
            : Math.round(vals.reduce((a, b) => a + b, 0) / 4);

          ctx.fillStyle = qIdx < poolStage ? "rgba(0, 245, 212, 0.18)" : "#0F172A";
          ctx.strokeStyle = qIdx < poolStage ? "#00F5D4" : "#475569";
          ctx.lineWidth = 1.4;
          ctx.fillRect(poX + qc * poS, poY + qr * poS, poS, poS);
          ctx.strokeRect(poX + qc * poS, poY + qr * poS, poS, poS);

          if (qIdx < poolStage) {{
            ctx.fillStyle = "#00F5D4";
            ctx.font = "bold 15px monospace";
            ctx.fillText(res.toString(), poX + qc * poS + poS / 2, poY + qr * poS + 23);
          }}
        }}
      }}

      // ---------------------------------------------------------------------
      // 5. DENSE CLASSIFIER NETWORK (Bottom-Left)
      // ---------------------------------------------------------------------
      drawGlassCard(18, 568, 622, 250, "05 // Dense Fully Connected Classifier (Flatten → FC1 → FC2 → Logits)", "#8B5CF6");
      const layers = [8, 10, 10, 6, 3];
      const layerX = [68, 195, 322, 455, 580];
      const nodes = [];

      for (let l = 0; l < layers.length; l++) {{
        const count = layers[l];
        const spacing = 20;
        const totalH = (count - 1) * spacing;
        const startY = 702 - totalH / 2;
        const colNodes = [];
        for (let idx = 0; idx < count; idx++) {{
          colNodes.push({{ x: layerX[l], y: startY + idx * spacing }});
        }}
        nodes.push(colNodes);
      }}

      const fcActive = progress > 0.72;
      for (let l = 0; l < nodes.length - 1; l++) {{
        for (let i = 0; i < nodes[l].length; i++) {{
          for (let j = 0; j < nodes[l + 1].length; j++) {{
            ctx.strokeStyle = fcActive ? "rgba(0, 245, 212, 0.25)" : "rgba(71, 85, 105, 0.32)";
            ctx.lineWidth = 0.8;
            ctx.beginPath();
            ctx.moveTo(nodes[l][i].x, nodes[l][i].y);
            ctx.lineTo(nodes[l + 1][j].x, nodes[l + 1][j].y);
            ctx.stroke();
          }}
        }}
      }}

      const probs = classifyMorphology();
      const topClass = probs.indexOf(Math.max(...probs));

      for (let l = 0; l < nodes.length; l++) {{
        for (let i = 0; i < nodes[l].length; i++) {{
          const nd = nodes[l][i];
          const rad = l === nodes.length - 1 ? 8.5 : 6.0;
          ctx.beginPath();
          ctx.arc(nd.x, nd.y, rad, 0, Math.PI * 2);
          if (l === nodes.length - 1 && progress >= 0.96 && i === topClass) {{
            ctx.fillStyle = "#00F5D4";
          }} else if (fcActive) {{
            ctx.fillStyle = "#38BDF8";
          }} else {{
            ctx.fillStyle = "#475569";
          }}
          ctx.fill();
          ctx.strokeStyle = "#0F172A";
          ctx.lineWidth = 1.4;
          ctx.stroke();
        }}
      }}

      // ---------------------------------------------------------------------
      // 6. OUTPUT SOFTMAX PROBABILITIES (Bottom-Right)
      // ---------------------------------------------------------------------
      drawGlassCard(656, 568, 306, 250, "06 // Softmax Output Inference", "#00F5D4");
      const labels = ["Nanowires (1D)", "Nanoparticles (0D)", "Nanosheets (2D)"];
      const displayProbs = progress >= 0.92
        ? probs
        : probs.map(p => Math.round(p * Math.max(0, (progress - 0.7) / 0.22)));

      for (let i = 0; i < 3; i++) {{
        const oy = 634 + i * 64;
        ctx.save();
        ctx.setLineDash([4, 4]);
        ctx.strokeStyle = "#38BDF8";
        ctx.lineWidth = 1.2;
        ctx.beginPath();
        ctx.moveTo(nodes[4][i].x + 9, nodes[4][i].y);
        ctx.lineTo(684, oy + 6);
        ctx.stroke();
        ctx.restore();

        ctx.fillStyle = "#F8FAFC";
        ctx.font = "bold 13.5px sans-serif";
        ctx.textAlign = "left";
        ctx.fillText(labels[i], 690, oy);

        const barX = 690, barY = oy + 9, barW = 195, barH = 12;
        ctx.fillStyle = "#1E293B";
        ctx.strokeStyle = "#475569";
        ctx.lineWidth = 1;
        ctx.fillRect(barX, barY, barW, barH);
        ctx.strokeRect(barX, barY, barW, barH);

        const fillW = (displayProbs[i] / 100) * barW;
        ctx.fillStyle = (i === topClass && progress >= 0.92) ? "#00F5D4" : "#38BDF8";
        ctx.fillRect(barX, barY, fillW, barH);

        ctx.fillStyle = (i === topClass && progress >= 0.92) ? "#00F5D4" : "#E2E8F0";
        ctx.font = "bold 13.5px monospace";
        ctx.fillText(`${{displayProbs[i]}}%`, barX + barW + 10, barY + 11);
      }}

      document.getElementById("statusText").textContent =
        progress < 1
          ? `SCANNING (${{curR + 1}},${{curC + 1}}) | z=${{curRawZ.toFixed(2)}} → f(z)=${{curActA.toFixed(2)}} | ${{Math.round(progress * 100)}}%`
          : `INFERENCE READY → ${{labels[topClass].toUpperCase()}} (${{probs[topClass]}}%)`;
    }}

    function tick() {{
      if (playing) {{
        frameTick++;
        if (frameTick % 2 === 0 && step < TOTAL_STEPS) {{
          step = Math.min(TOTAL_STEPS, step + CFG.speed);
        }}
      }}
      render();
      requestAnimationFrame(tick);
    }}

    function paintAt(clientX, clientY) {{
      if (!CFG.drawable) return;
      const rect = canvas.getBoundingClientRect();
      const scaleX = canvas.width / rect.width;
      const scaleY = canvas.height / rect.height;
      const x = (clientX - rect.left) * scaleX;
      const y = (clientY - rect.top) * scaleY;
      const inX = 34, inY = 56, cellS = 12.2;
      const c = Math.floor((x - inX) / cellS);
      const r = Math.floor((y - inY) / cellS);
      if (r >= 0 && r < N && c >= 0 && c < N) {{
        grid[r][c] = 0.96;
        step = TOTAL_STEPS;
      }}
    }}

    canvas.addEventListener("pointerdown", e => {{ isDrawing = true; paintAt(e.clientX, e.clientY); }});
    canvas.addEventListener("pointermove", e => {{ if (isDrawing) paintAt(e.clientX, e.clientY); }});
    window.addEventListener("pointerup", () => {{ isDrawing = false; }});

    document.getElementById("btnPlay").addEventListener("click", (e) => {{
      playing = !playing;
      e.target.textContent = playing ? "⏸ Pause" : "▶ Play";
    }});
    document.getElementById("btnStep").addEventListener("click", () => {{
      playing = false;
      document.getElementById("btnPlay").textContent = "▶ Play";
      step = Math.min(TOTAL_STEPS, step + 1);
    }});
    document.getElementById("btnReset").addEventListener("click", () => {{
      step = 0;
      playing = true;
      document.getElementById("btnPlay").textContent = "⏸ Pause";
    }});
    document.getElementById("btnClear").addEventListener("click", () => {{
      grid = Array.from({{ length: N }}, () => Array(N).fill(0.06));
      step = 0;
    }});

    requestAnimationFrame(tick);
    </script>
    </body>
    </html>
    """
    components.html(html_code, height=905)

with tab_kernel:
    st.subheader("🎛️ Interactive 3×3 Primary Kernel (K₀) Designer")
    st.caption("Select **Custom 3×3 Kernel** in the top bar to apply your custom weights to Channel 0 in real time.")
    kc1, kc2 = st.columns([1.0, 1.4])
    with kc1:
        new_k = []
        for r in range(3):
            cols = st.columns(3)
            row_v = []
            for c in range(3):
                val = cols[c].number_input(
                    f"K₀[{r},{c}]",
                    min_value=-9,
                    max_value=9,
                    value=int(st.session_state.custom_k0[r][c]),
                    key=f"tab_k_{r}_{c}",
                )
                row_v.append(int(val))
            new_k.append(row_v)
        st.session_state.custom_k0 = new_k
    with kc2:
        st.markdown("**Active Channel 0 Kernel Matrix ($K_0$):**")
        st.dataframe(pd.DataFrame(k0_mat, columns=["Col 0", "Col 1", "Col 2"], index=["Row 0", "Row 1", "Row 2"]), width="stretch")

with tab_arch:
    st.subheader("📐 Layer-by-Layer Tensor Dimensions & Parameter Audit")
    arch_df = pd.DataFrame([
        {"Layer": "0. Input SEM Micrograph", "Operation": "Normalized Intensity + Shot Noise", "Output Shape": f"(1, {N}, {N})", "Kernel / Stride": "—", "Parameters": 0},
        {"Layer": "1. Conv2D Filter Bank", "Operation": f"4 Parallel 3×3 Kernels ({padding_mode})", "Output Shape": f"(4, {out_dim}, {out_dim})", "Kernel / Stride": f"3×3, S={stride}, P={pad_val}", "Parameters": 4 * 9 + 4},
        {"Layer": "2. Activation Layer", "Operation": activation_fn, "Output Shape": f"(4, {out_dim}, {out_dim})", "Kernel / Stride": "Element-wise", "Parameters": 0},
        {"Layer": "3. Spatial Pooling", "Operation": pool_mode, "Output Shape": f"(4, {pool_dim}, {pool_dim})", "Kernel / Stride": "2×2, S=2", "Parameters": 0},
        {"Layer": "4. Dense Classifier (FC)", "Operation": "Flatten → Dense(12) → Softmax(3)", "Output Shape": "(3,)", "Kernel / Stride": "All-to-All", "Parameters": (4 * pool_dim * pool_dim * 12 + 12) + (12 * 3 + 3)},
    ])
    st.dataframe(arch_df, width="stretch", hide_index=True)

    export_df = pd.DataFrame(init_grid, columns=[f"x_{c}" for c in range(N)])
    st.download_button(
        label="📥 Download Synthetic SEM Micrograph Tensor (CSV)",
        data=export_df.to_csv(index=False).encode("utf-8"),
        file_name="cnn_nanovision_sem_tensor.csv",
        mime="text/csv",
    )