import tempfile
from pathlib import Path

import cv2
import pandas as pd
import streamlit as st
from ultralytics import YOLO

from config import IMGSZ
from counting import BottleCounter, annotate

st.set_page_config(page_title="Bottle Inspection", layout="wide")
st.title("Bottle Quality Inspection")

# ---- find every trained model automatically ----
options = [p.as_posix() for p in sorted(Path("runs").rglob("best.pt"))]
if not options:
    st.error("No trained models found under the 'runs' folder. Train a model first.")
    st.stop()


def default_index(opts):
    for key in ("/final/", "/opt_nadam/"):
        for i, o in enumerate(opts):
            if key in o:
                return i
    return 0


# ---- sidebar ----
weights = st.sidebar.selectbox("Model weights", options, index=default_index(options))
conf = st.sidebar.slider("Confidence threshold", 0.1, 0.95, 0.5, 0.05)
min_frames = st.sidebar.slider("Frames needed to confirm a bottle", 1, 15, 5)
upload = st.sidebar.file_uploader("Upload video", type=["mp4", "avi", "mov"])
path = st.sidebar.text_input("...or video path", "videos/bottles_inspection_result.mp4")
col_a, col_b = st.sidebar.columns(2)
start = col_a.button("Start", type="primary")
stop = col_b.button("Stop")   # clicking any button makes Streamlit interrupt the running loop

# ---- placeholders ----
c1, c2, c3 = st.columns(3)
m_good, m_bad, m_tot = c1.empty(), c2.empty(), c3.empty()
progress = st.empty()
view = st.empty()
table_area = st.empty()


def show_result(res, finished):
    m_good.metric("Good bottles", res["good"])
    m_bad.metric("Deformed bottles", res["bad"])
    m_tot.metric("Total", res["good"] + res["bad"])
    if res["frame"] is not None:
        view.image(res["frame"], channels="BGR", use_container_width=True)
    if finished:
        df = pd.DataFrame(res["rows"])
        table_area.dataframe(df, use_container_width=True)
        st.download_button("Download report (CSV)", df.to_csv(index=False), "report.csv")


if start:
    src = path
    if upload:
        tmp = tempfile.NamedTemporaryFile(delete=False, suffix=".mp4")
        tmp.write(upload.read())
        tmp.close()
        src = tmp.name

    if not Path(src).exists():
        st.error(f"Video not found: {src}")
        st.stop()

    cap = cv2.VideoCapture(src)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 1
    cap.release()

    model = YOLO(weights)        # fresh model each run so tracker state resets
    counter = BottleCounter(model.names, min_frames)
    st.session_state["result"] = {"good": 0, "bad": 0, "frame": None, "rows": [], "done": False}
    bar = progress.progress(0.0, text="Inspecting...")

    for i, r in enumerate(model.track(source=src, stream=True, persist=True,
                                      tracker="bytetrack.yaml", conf=conf,
                                      imgsz=IMGSZ, verbose=False)):
        frame = annotate(r, counter)
        good, bad = counter.counts()
        # keep the latest state so it is still shown if the user presses Stop
        st.session_state["result"].update(good=good, bad=bad, frame=frame, rows=counter.rows())
        m_good.metric("Good bottles", good)
        m_bad.metric("Deformed bottles", bad)
        m_tot.metric("Total", good + bad)
        view.image(frame, channels="BGR", use_container_width=True)
        bar.progress(min((i + 1) / total_frames, 1.0), text=f"Frame {i + 1} / {total_frames}")

    st.session_state["result"]["done"] = True
    progress.empty()
    st.success("Inspection finished (end of video)")
    show_result(st.session_state["result"], finished=True)

elif "result" in st.session_state:
    # shown after pressing Stop (or after any other interaction)
    res = st.session_state["result"]
    if res["done"]:
        st.info("Showing the last completed inspection.")
    else:
        st.warning("Inspection was stopped. Showing the counts at the moment you stopped.")
    show_result(res, finished=True)
else:
    st.info("Choose a model and a video in the sidebar, then press Start.")