"""Generate the ADS layer diagram and interface tables from one data-flow model.

Run from any directory with a Python that has matplotlib:

    python architecture_docs/tools/make_diagrams.py

Outputs (overwritten on each run):
    architecture_docs/images/layers.pdf, .png  layer diagram
    architecture_docs/tex/generated/*.tex      interface tables used by the LaTeX sources

Every interface table and the flow catalog come from FLOWS below, so the
document stays consistent when a flow is added, renamed or rerouted.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
IMAGES = ROOT / "images"
GENERATED = ROOT / "tex" / "generated"

# --------------------------------------------------------------------------
# Model
# --------------------------------------------------------------------------
LAYERS = {
    "CL": ("Client Layer", "#dbeafe", "#1d4ed8"),
    "SI": ("Service Interface Layer", "#ede9fe", "#6d28d9"),
    "JM": ("Job Management Layer", "#ffedd5", "#c2410c"),
    "VA": ("Visual Analysis Layer", "#dcfce7", "#15803d"),
    "AA": ("Audio Analysis Layer", "#fce7f3", "#be185d"),
}

SUBSYSTEMS = {
    "CL1": "Connection\nSettings",
    "CL2": "Video\nUpload",
    "CL3": "Job\nMonitor",
    "CL4": "Results\nViewer",
    "CL5": "Desktop\nWeb UI",
    "SI1": "Secure\nTunnel",
    "SI2": "Auth &\nSecurity",
    "SI3": "REST API\nRouter",
    "SI4": "Upload\nIntake",
    "JM1": "Configuration",
    "JM2": "Job\nManager",
    "JM3": "Worker\nSupervisor",
    "JM4": "Job Storage &\nRetention",
    "VA1": "Frame\nDecoder",
    "VA2": "Dog\nDetector",
    "VA3": "Breed\nClassifier",
    "VA4": "Tracker &\nID Consensus",
    "VA5": "Video\nRenderer",
    "AA1": "Audio & Clock\nExtractor",
    "AA2": "Bark Event\nDetector",
    "AA3": "Detection\nGate Builder",
    "AA4": "Mouth-Motion\nAnalyzer",
    "AA5": "Acoustic\nSignature",
    "AA6": "Bark\nAttribution",
    "AA7": "Result\nPublisher",
}


def full_name(sid: str) -> str:
    return SUBSYSTEMS[sid].replace("\n", " ")


# id, source, destinations, name, forward elements, backward elements, mechanism, bidirectional
FLOWS = [
    (1, "CL1", ["CL2", "CL3", "CL4"], "Connection profile",
     ["HTTPS base URL", "Bearer token"], [],
     "In-app state, persisted with Expo SecureStore", False),
    (2, "CL2", ["SI1"], "Video upload request",
     ["POST /jobs", "Raw video bytes (MP4, MOV, WebM)", "Bearer token"],
     ["HTTP 202 job record (id, status)", "HTTP 4xx error (413, 415, 429)"],
     "HTTPS through Tailscale Serve (port 8444), raw binary body", False),
    (3, "CL3", ["SI1"], "Status poll and cancel",
     ["GET /jobs/{id}", "DELETE /jobs/{id}"],
     ["Job status JSON (status, progress, counts)"],
     "HTTPS JSON polling; idempotent DELETE", False),
    (4, "CL4", ["SI1"], "Result download",
     ["GET /jobs/{id}/video", "GET /jobs/{id}/bark-playback", "GET /jobs/{id}/audio-visual/{format}"],
     ["Rendered MP4 stream", "Bark playback MP4", "JSONL or CSV events"],
     "HTTPS streamed file responses", False),
    (5, "CL5", ["SI2"], "Local browser requests",
     ["GET /ui, /ui/app.js, /ui/styles.css", "Same REST calls as the phone"],
     ["UI HTML, CSS and JavaScript", "API responses"],
     "HTTP on 127.0.0.1:8002 (same PC only)", False),
    (6, "SI1", ["SI2"], "Proxied HTTP request",
     ["HTTP request forwarded to 127.0.0.1:8002"], ["HTTP response"],
     "Tailscale Serve reverse proxy", False),
    (7, "SI2", ["SI3"], "Authenticated request",
     ["Request with verified bearer token"], ["Response with security headers"],
     "FastAPI dependency and middleware", False),
    (8, "SI3", ["SI4"], "Upload stream",
     ["Request body chunks", "Content-Type and Content-Length"], ["Job record or HTTP error"],
     "ASGI request stream", False),
    (9, "SI4", ["JM2"], "Reserved job submission",
     ["Job ID", "input.video file", "Source SHA-256 digest"], [],
     "In-process call (JobManager.submit)", False),
    (10, "SI3", ["JM2"], "Job query and control",
     ["Job ID lookup", "Delete request"], ["Job payload", "Ready, failed or expired state"],
     "In-process call under the manager lock", True),
    (11, "JM4", ["SI3"], "Leased result file",
     ["result.mp4", "bark-playback.mp4", "JSONL or CSV export", "Reader lease release"], [],
     "Leased file response with reader counting", False),
    (12, "JM1", ["JM2"], "Validated settings",
     ["Limits and timeouts", "Model weight paths", "Interpreter paths", "Detection scope and opt-in flags"], [],
     "Settings dataclass loaded from private JSON", False),
    (13, "JM2", ["JM3"], "Processing request",
     ["Job directory", "Phase (gate, render, match)", "Cancel event"], [],
     "Thread-pool executor with one processing worker", False),
    (14, "JM3", ["AA1"], "Audio worker launch",
     ["Source video path", "Audio configuration path", "Matching flag"], [],
     "Isolated CPU subprocess", False),
    (15, "AA7", ["JM3"], "Bark analysis result",
     ["Bounded result JSON", "Bark status and intervals", "Matches and abstentions"], [],
     "Size-limited JSON result file (IPC)", False),
    (16, "JM3", ["VA1"], "Visual worker launch",
     ["Source video path", "Detector and breed weights", "Detection gate file", "Tracking parameters"], [],
     "CUDA subprocess command-line arguments", False),
    (17, "VA5", ["JM3"], "Visual progress records",
     ["Stage and progress", "Detection and track counts", "Dog statistics", "Performance timings"], [],
     "JSON lines on worker stdout", False),
    (18, "JM3", ["JM2"], "Status update",
     ["Status and progress", "Error text", "Audio-visual summary"], [],
     "JobManager.update under the lock", False),
    (19, "JM2", ["JM4"], "Job directory lifecycle",
     ["Create, expire or delete job", "Retained file list"], ["Reader count", "Removal result"],
     "File-system operations on the job directory", True),
    (20, "VA1", ["VA2"], "Frame batches",
     ["Decoded BGR frames", "Frame index and timestamp", "Gate selection flag"], [],
     "Bounded prefetch queue", False),
    (21, "VA2", ["VA3"], "Dog detections",
     ["Dog boxes (xyxy)", "Detection confidence", "Dog crops"], [],
     "In-memory arrays", False),
    (22, "VA3", ["VA4"], "Breed hypotheses",
     ["Breed label (130 classes)", "Breed confidence or unknown"], [],
     "In-memory per-detection records", False),
    (23, "VA4", ["VA5"], "Final tracks",
     ["Final display IDs", "Per-frame boxes", "Breed consensus per dog"], [],
     "In-memory track table", False),
    (24, "VA5", ["JM4"], "Rendered outputs",
     ["result.mp4 (H.264 with source audio)", "Private observation sidecar"], [],
     "Files written to the job directory", False),
    (25, "AA1", ["AA2"], "Model audio view",
     ["32 kHz mono waveform", "Source clock map"], [],
     "NumPy arrays from FFmpeg PCM decode", False),
    (26, "AA2", ["AA3"], "Bark proposals",
     ["Bark intervals (start, end)", "Window scores"], [],
     "Validated event list", False),
    (27, "AA3", ["VA1"], "Detection gate",
     ["Padded analysis ranges", "Unpadded draw ranges", "Source SHA-256 and frame count"], [],
     "Private gate JSON in the job directory", False),
    (28, "VA4", ["AA4", "AA6"], "Observation sidecar",
     ["Raw tracklets and boxes", "Final display IDs", "Original frame indices", "Visual breed per dog"], [],
     "Private sidecar bound to the source hash", False),
    (29, "AA1", ["AA4"], "Audio energy envelope",
     ["Source-clock RMS envelope", "Original PCM samples"], [],
     "NumPy arrays", False),
    (30, "AA1", ["AA5"], "Bark audio segments",
     ["Two-second 16 kHz segments", "Event sample bounds"], [],
     "NumPy arrays", False),
    (31, "AA4", ["AA6"], "Mouth-motion evidence",
     ["Mouth score per candidate dog", "Control margins", "Coverage and pair count"], [],
     "Per-event evidence records", False),
    (32, "AA5", ["AA6"], "Acoustic signature",
     ["256-dimensional signature", "Five-breed acoustic scores"], [],
     "Normalized feature vectors", False),
    (33, "AA6", ["AA7"], "Attribution decisions",
     ["Suggested dog ID or unknown", "Match method", "Abstention reason"], [],
     "Per-event decision records", False),
    (34, "AA2", ["AA7"], "Bark events",
     ["Category events", "Bark intervals and scores"], [],
     "Validated event list", False),
    (35, "AA7", ["JM4"], "Approved exports",
     ["Events JSONL", "Events CSV", "bark-playback.mp4"], [],
     "Approved files in the job directory", False),
    (36, "CL3", ["CL4"], "Completed job",
     ["Ready job payload", "Dog statistics", "Bark summary"], [],
     "React component state", False),
]
FLOW = {f[0]: f for f in FLOWS}

# --------------------------------------------------------------------------
# Drawing helpers
# --------------------------------------------------------------------------
BOX_W, BOX_H = 2.6, 1.0
FONT = 12


class Canvas:
    def __init__(self, width, height, unit=0.55):
        self.fig, self.ax = plt.subplots(figsize=(width * unit, height * unit))
        self.ax.set_xlim(0, width)
        self.ax.set_ylim(0, height)
        self.ax.axis("off")
        self.ax.set_aspect("equal")
        self.pos: dict[str, tuple[float, float, float, float]] = {}

    def band(self, layer, y0, y1, x0=0.0, x1=None, label=None):
        face, edge = LAYERS[layer][1], LAYERS[layer][2]
        x1 = self.ax.get_xlim()[1] if x1 is None else x1
        self.ax.add_patch(FancyBboxPatch((x0 + 0.1, y0), x1 - x0 - 0.2, y1 - y0,
                                         boxstyle="round,pad=0,rounding_size=0.25",
                                         fc=face, ec=edge, lw=1.0, alpha=0.45, zorder=0))
        short = {"CL": "Client\nLayer", "SI": "Service\nInterface", "JM": "Job\nManagement",
                 "VA": "Visual\nAnalysis", "AA": "Audio\nAnalysis"}[layer]
        self.ax.text(x0 + 0.6, (y0 + y1) / 2, label or short, rotation=90, linespacing=1.0,
                     ha="center", va="center", fontsize=FONT - 1, fontweight="bold",
                     color=edge, zorder=1)

    def box(self, sid, x, y, w=BOX_W, h=BOX_H, text=None, bold=False, dashed=False, layer=None):
        layer = layer or sid[:2]
        face, edge = LAYERS[layer][1], LAYERS[layer][2]
        self.ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h,
                                         boxstyle="round,pad=0,rounding_size=0.15",
                                         fc="white" if dashed else face, ec=edge,
                                         lw=2.2 if bold else 1.4,
                                         ls="--" if dashed else "-", zorder=3))
        label = text if text is not None else f"{sid}\n{SUBSYSTEMS[sid]}"
        self.ax.text(x, y, label, ha="center", va="center", fontsize=FONT - 1,
                     fontweight="bold" if bold else "normal", color="#111827", zorder=4,
                     linespacing=1.05)
        self.pos[sid] = (x, y, w, h)

    # Ports on box edges; offset measured along the edge.
    def top(self, sid, dx=0.0):
        x, y, w, h = self.pos[sid]
        return (x + dx, y + h / 2)

    def bottom(self, sid, dx=0.0):
        x, y, w, h = self.pos[sid]
        return (x + dx, y - h / 2)

    def left(self, sid, dy=0.0):
        x, y, w, h = self.pos[sid]
        return (x - w / 2, y + dy)

    def right(self, sid, dy=0.0):
        x, y, w, h = self.pos[sid]
        return (x + w / 2, y + dy)

    def route(self, points, label=None, at=None, both=False, color="#374151"):
        """Draw an orthogonal or straight polyline with an arrowhead at the end."""
        for (xa, ya), (xb, yb) in zip(points[:-2], points[1:-1]):
            self.ax.plot([xa, xb], [ya, yb], color=color, lw=1.3, zorder=2,
                         solid_capstyle="round")
        style = "<|-|>" if both and len(points) == 2 else "-|>"
        self.ax.add_patch(FancyArrowPatch(points[-2], points[-1], arrowstyle=style,
                                          mutation_scale=14, color=color, lw=1.3,
                                          shrinkA=0, shrinkB=0, zorder=2))
        if both and len(points) > 2:
            self.ax.add_patch(FancyArrowPatch(points[1], points[0], arrowstyle="-|>",
                                              mutation_scale=14, color=color, lw=1.3,
                                              shrinkA=0, shrinkB=0, zorder=2))
        if label:
            if at is None:
                segs = list(zip(points[:-1], points[1:]))
                (xa, ya), (xb, yb) = max(segs, key=lambda s: abs(s[0][0] - s[1][0]) + abs(s[0][1] - s[1][1]))
                at = ((xa + xb) / 2, (ya + yb) / 2)
            self.ax.text(at[0], at[1], label, ha="center", va="center", fontsize=FONT - 2,
                         fontweight="bold", color="#111827", zorder=5,
                         bbox=dict(boxstyle="round,pad=0.18", fc="white", ec=color, lw=0.8))

    def save(self, name):
        self.fig.tight_layout(pad=0.2)
        for ext in ("pdf", "png"):
            self.fig.savefig(IMAGES / f"{name}.{ext}", dpi=170, bbox_inches="tight", pad_inches=0.05)
        plt.close(self.fig)


def mid(a, b, t=0.5):
    return (a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t)


# --------------------------------------------------------------------------
# Figure 1: layers
# --------------------------------------------------------------------------
def layer_diagram():
    c = Canvas(20, 13.4, unit=0.5)
    ax = c.ax

    def layer_box(code, x, y, w, h, subtitle, title_dy=0.3, sub_dy=-0.38):
        face, edge = LAYERS[code][1], LAYERS[code][2]
        ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0,rounding_size=0.3",
                                    fc=face, ec=edge, lw=2.0, zorder=3))
        ax.text(x, y + title_dy, LAYERS[code][0], ha="center", va="center", fontsize=FONT + 2,
                fontweight="bold", color="black", zorder=4)
        ax.text(x, y + sub_dy, subtitle, ha="center", va="center", fontsize=FONT - 1,
                color="black", zorder=4)

    layer_box("CL", 10.5, 12.0, 15, 1.7, "Android app (React Native / Expo)  |  local desktop web UI")
    layer_box("SI", 10.5, 9.0, 15, 1.7, "Tailscale Serve HTTPS  |  FastAPI REST API  |  bearer authentication  |  upload intake")
    layer_box("JM", 10.5, 6.0, 15, 1.7, "settings  |  job manager  |  worker supervisor  |  temporary job storage")
    layer_box("VA", 6.5, 2.3, 7.0, 2.4, "GPU subprocess\ndecode, detect, classify,\ntrack, render", 0.75, -0.3)
    layer_box("AA", 14.5, 2.3, 7.0, 2.4, "CPU subprocesses\nbark detection, gating,\nmouth motion, attribution",
              0.75, -0.3)

    def arrow(a, b, text, tx, both=True):
        ax.add_patch(FancyArrowPatch(a, b, arrowstyle="<|-|>" if both else "-|>", mutation_scale=16,
                                     color="#374151", lw=1.6, zorder=2))
        ax.text(tx[0], tx[1], text, ha="left", va="center", fontsize=FONT - 2, color="black")

    arrow((10.5, 11.15), (10.5, 9.85), "HTTPS requests with bearer token (private tailnet)", (10.8, 10.5))
    arrow((10.5, 8.15), (10.5, 6.85), "in-process calls: job records, status, leased files", (10.8, 7.5))
    arrow((7.2, 5.15), (6.6, 3.5), "CLI arguments /\nJSON-line progress", (3.2, 4.3))
    arrow((13.8, 5.15), (14.4, 3.5), "subprocess launch /\nbounded JSON result", (14.5, 4.3))
    ax.add_patch(FancyArrowPatch((10.05, 2.3), (10.95, 2.3), arrowstyle="<|-|>", mutation_scale=16,
                                 color="#374151", lw=1.6, zorder=2))
    ax.text(10.5, 0.55, "detection gate  /  observation sidecar\n(files in the job directory)",
            ha="center", va="center", fontsize=FONT - 2, color="black")
    # Device brackets
    for (y0, y1, text) in [(11.1, 12.9, "Phone /\nbrowser"), (0.9, 9.9, "Windows PC\n(private server)")]:
        ax.plot([1.9, 1.6, 1.6, 1.9], [y0, y0, y1, y1], color="#6b7280", lw=1.4)
        ax.text(0.9, (y0 + y1) / 2, text, rotation=90, ha="center", va="center", fontsize=FONT - 1,
                color="black")
    c.save("layers")


# --------------------------------------------------------------------------
# LaTeX tables
# --------------------------------------------------------------------------
def tex(text: str) -> str:
    out = []
    for ch in text:
        out.append({"&": r"\&", "%": r"\%", "$": r"\$", "#": r"\#", "_": r"\_",
                    "{": r"\{", "}": r"\}", "~": r"\textasciitilde{}", "^": r"\^{}",
                    "<": r"\textless{}", ">": r"\textgreater{}", "|": r"\textbar{}"}.get(ch, ch))
    return "".join(out).replace("/", r"/\allowbreak{}")


def cell(items):
    if not items:
        return r"\pbox{3cm}{N/A}"
    return r"\pbox{3cm}{" + r" \\ ".join(tex(i) for i in items) + "}"


def interface_table(sid):
    rows = []
    for fid, src, dsts, name, fwd, back, mech, both in FLOWS:
        if src != sid and sid not in dsts:
            continue
        if src == sid:
            peers = ", ".join(f"{d} {full_name(d)}" for d in dsts)
            word = "between this subsystem and" if both else "to"
            inputs, outputs = back, fwd
        else:
            peers = f"{src} {full_name(src)}"
            word = "between this subsystem and" if both else "from"
            inputs, outputs = fwd, back
        desc = f"{tex(name)} {word} {tex(peers)}. {tex(mech)}."
        rows.append(f"    \\#{fid} & {desc} & {cell(inputs)} & {cell(outputs)} \\\\ \\hline")
    caption = f"{sid} {tex(full_name(sid))} interfaces"
    return "\n".join([
        r"\begin {table}[H]",
        f"\\caption {{{caption}}}",
        r"\begin{center}",
        r"    \begin{tabular}{ | p{1cm} | p{6cm} | p{3cm} | p{3cm} |}",
        r"    \hline",
        r"    ID & Description & Inputs & Outputs \\ \hline",
        *rows,
        r"    \end{tabular}",
        r"\end{center}",
        r"\end{table}",
        "",
    ])


def flow_catalog():
    lines = [
        r"\begin{longtable}{ | p{0.8cm} | p{2.8cm} | p{2.3cm} | p{4.8cm} | p{3.2cm} |}",
        r"\caption{Data flow catalog} \label{tab:flows} \\",
        r"\hline",
        r"ID & Data flow & Source $\rightarrow$ destination & Data elements & Mechanism \\ \hline",
        r"\endfirsthead",
        r"\hline",
        r"ID & Data flow & Source $\rightarrow$ destination & Data elements & Mechanism \\ \hline",
        r"\endhead",
    ]
    for fid, src, dsts, name, fwd, back, mech, both in FLOWS:
        arrow = r"$\leftrightarrow$" if both else r"$\rightarrow$"
        route = f"{src} {arrow} " + ", ".join(dsts)
        elements = "; ".join(tex(e) for e in fwd)
        if back:
            elements += r" \newline \emph{Return:} " + "; ".join(tex(e) for e in back)
        lines.append(f"\\#{fid} & {tex(name)} & {route} & {elements} & {tex(mech)} \\\\ \\hline")
    lines += [r"\end{longtable}", ""]
    return "\n".join(lines)


def main():
    IMAGES.mkdir(parents=True, exist_ok=True)
    GENERATED.mkdir(parents=True, exist_ok=True)
    layer_diagram()
    for sid in SUBSYSTEMS:
        (GENERATED / f"if_{sid}.tex").write_text(interface_table(sid), encoding="ascii", newline="\n")
    (GENERATED / "flow_catalog.tex").write_text(flow_catalog(), encoding="ascii", newline="\n")
    # Every subsystem must touch at least one flow, and every endpoint must exist.
    for fid, src, dsts, *_ in FLOWS:
        assert src in SUBSYSTEMS and all(d in SUBSYSTEMS for d in dsts), fid
    for sid in SUBSYSTEMS:
        assert any(sid == f[1] or sid in f[2] for f in FLOWS), sid
    print(f"wrote 1 diagram and {len(SUBSYSTEMS) + 1} tables")


if __name__ == "__main__":
    main()
