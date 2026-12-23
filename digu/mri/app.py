import json, subprocess, sys, time, joblib, pandas as pd, matplotlib.pyplot as plt, streamlit as st
from pathlib import Path
import core

HERE = Path(__file__).resolve().parent
OUT = HERE / "outputs"

st.set_page_config(page_title="Brain MRI image lab", layout="wide")
st.title("Brain MRI image lab")
st.warning("Coursework demonstration only. Not for diagnosis.")

if not (OUT / "model.joblib").exists():
    st.info(f"No trained model in {OUT}. Train once to enable classification and evaluation.")
    folder = st.text_input("Dataset folder with Training/ and Testing/ (leave empty to download from Kaggle)")
    if st.button("Train model"):
        script = ["train.py", "--data", str(Path(folder).expanduser().resolve())] if folder else ["download_and_train.py"]
        with st.spinner("Training. This can take a long while; keep this tab open."):
            run = subprocess.run([sys.executable, *script], cwd=HERE, capture_output=True, text=True)
        if run.returncode == 0: st.rerun()
        st.error("Training failed. The error is below.")
        st.code((run.stdout + run.stderr)[-4000:])
up = st.file_uploader("Upload an MRI slice", type=["jpg", "jpeg", "png", "bmp", "tif", "tiff"])
if not up: st.info("Upload a test image to start."); st.stop()
try: rgb, info = core.load_image(up.getvalue())
except ValueError as e: st.error(str(e)); st.stop()
st.caption(f"{info['width']} x {info['height']} pixels, {info['channels']} channel(s)")

def grid(images):
    cols = st.columns(4)
    for i, (name, img) in enumerate(images.items()): cols[i % 4].image(img, caption=name, width="stretch")

p = core.preprocess(rgb); gray = p["gray"]
tabs = st.tabs(["Enhance", "Frequency", "Segment", "Features", "Classify", "Evaluation"])
with tabs[0]:
    grid({k: v for k, v in p.items() if k != "hsv"})
    grid(dict(zip(["Hue", "Saturation", "Value"], core.cv2.split(p["hsv"]))))
    fig, ax = plt.subplots(figsize=(8, 2.5))
    for k in ("gray", "hist_eq", "clahe"): ax.hist(p[k].ravel(), 256, (0, 256), histtype="step", label=k)
    ax.set_yscale("log"); ax.legend(); st.pyplot(fig)
    st.dataframe(pd.DataFrame([{"output": k, "PSNR vs gray (dB)": core.psnr(gray, p[k]), "SSIM vs gray": core.ssim(gray, p[k])}
                               for k in ("median", "gaussian", "hist_eq", "clahe", "sharpened")]))
with tabs[1]:
    r = st.slider("Filter radius", 5, 100, 30); spec, lo, hi = core.fft_filter(gray, r)
    grid({"FFT spectrum": spec, "Low-pass": lo, "High-pass": hi})
    keep = st.slider("Wavelet coefficients kept (%)", 1, 50, 10) / 100
    rec, ratio = core.wavelet_compress(gray, keep); grid({"Original": gray, "Haar reconstruction": rec})
    st.write(f"PSNR {core.psnr(gray, rec):.2f} dB, SSIM {core.ssim(gray, rec):.3f}, "
             f"coefficient reduction {ratio:.1f}:1 (not a file-size ratio)")
with tabs[2]:
    s = core.segment(p["clahe"]); grid(s)
    over = p["rgb"].copy()
    c, _ = core.cv2.findContours(s["bright_region"], core.cv2.RETR_EXTERNAL, core.cv2.CHAIN_APPROX_SIMPLE)
    core.cv2.drawContours(over, c, -1, (255, 0, 0), 2)
    st.image(over, caption="Bright-region outline (intensity based, not a tumour mask)", width=384)
start = time.perf_counter(); feats = core.extract_features(rgb); ms = 1000 * (time.perf_counter() - start)
table = pd.DataFrame([feats])
with tabs[3]:
    st.dataframe(table.T.rename(columns={0: "value"}))
    st.download_button("Download features (CSV)", table.to_csv(index=False), "features.csv")
with tabs[4]:
    if not (OUT / "model.joblib").exists(): st.info("No model yet. Use the Train model button at the top.")
    else:
        m = joblib.load(OUT / "model.joblib")  # only load model files you created
        t = time.perf_counter(); prob = m.predict_proba(table)[0]; pms = 1000 * (time.perf_counter() - t)
        result = pd.DataFrame({"class": m.classes_, "probability": prob}).sort_values("probability", ascending=False)
        st.subheader(f"Predicted: {result.iloc[0, 0]}")
        st.bar_chart(result, x="class", y="probability")
        st.caption(f"Features {ms:.0f} ms, prediction {pms:.1f} ms")
        st.download_button("Download result (CSV)", result.assign(file=up.name).to_csv(index=False), "prediction.csv")
with tabs[5]:
    if (OUT / "model_comparison.csv").exists():
        st.dataframe(pd.read_csv(OUT / "model_comparison.csv"))
        st.json(json.loads((OUT / "summary.json").read_text()))
        st.image(str(OUT / "confusion_matrix.png")); st.text((OUT / "report.txt").read_text())
    else: st.info("Train the model to create evaluation results.")
