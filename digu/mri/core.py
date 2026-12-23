"""Shared modules. Images are uint8 RGB arrays unless stated."""
import cv2, numpy as np

CLASSES = ["glioma", "meningioma", "notumor", "pituitary"]
SIZE = 256

# 1. Acquisition
def load_image(data: bytes):
    img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_UNCHANGED)
    if img is None: raise ValueError("Not a readable image file")
    if img.dtype != np.uint8:
        img = cv2.normalize(img, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    if min(img.shape[:2]) < 64: raise ValueError("Image must be at least 64x64")
    ch = 1 if img.ndim == 2 else img.shape[2]
    code = {1: cv2.COLOR_GRAY2RGB, 3: cv2.COLOR_BGR2RGB, 4: cv2.COLOR_BGRA2RGB}.get(ch)
    if code is None: raise ValueError(f"Unsupported channel count: {ch}")
    return cv2.cvtColor(img, code), {"height": img.shape[0], "width": img.shape[1], "channels": ch}

# 2. Preprocessing and enhancement
def preprocess(rgb):
    rgb = cv2.resize(rgb, (SIZE, SIZE), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    denoised = cv2.medianBlur(gray, 3)
    smooth = cv2.GaussianBlur(denoised, (5, 5), 1)
    clahe = cv2.createCLAHE(2.0, (8, 8)).apply(denoised)
    blur = cv2.GaussianBlur(clahe, (0, 0), 2)
    sharp = cv2.addWeighted(clahe, 1.5, blur, -0.5, 0)
    return {"rgb": rgb, "gray": gray, "hsv": cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV),
            "median": denoised, "gaussian": smooth, "hist_eq": cv2.equalizeHist(gray),
            "clahe": clahe, "sharpened": sharp}

# 3. Frequency analysis
def fft_filter(gray, radius=30):
    F = np.fft.fftshift(np.fft.fft2(gray))
    y, x = np.ogrid[:gray.shape[0], :gray.shape[1]]
    d2 = (y - gray.shape[0] // 2) ** 2 + (x - gray.shape[1] // 2) ** 2
    low = np.exp(-d2 / (2 * radius ** 2))  # Gaussian mask
    inv = lambda G: np.real(np.fft.ifft2(np.fft.ifftshift(G)))
    spec = cv2.normalize(np.log1p(np.abs(F)), None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    return spec, np.clip(inv(F * low), 0, 255).astype(np.uint8), np.clip(np.abs(inv(F * (1 - low))), 0, 255).astype(np.uint8)

def _haar(a):  # one orthonormal 2D Haar level
    s = np.sqrt(2)
    lo, hi = (a[:, ::2] + a[:, 1::2]) / s, (a[:, ::2] - a[:, 1::2]) / s
    f = lambda m: np.vstack([(m[::2] + m[1::2]) / s, (m[::2] - m[1::2]) / s])
    return np.hstack([f(lo), f(hi)])

def _ihaar(c):
    s, h, w = np.sqrt(2), c.shape[0] // 2, c.shape[1] // 2
    def f(m):
        out = np.empty((2 * h, m.shape[1]))
        out[::2], out[1::2] = (m[:h] + m[h:]) / s, (m[:h] - m[h:]) / s
        return out
    lo, hi = f(c[:, :w]), f(c[:, w:])
    a = np.empty_like(c)
    a[:, ::2], a[:, 1::2] = (lo + hi) / s, (lo - hi) / s
    return a

def wavelet_compress(gray, keep=0.10, levels=3):
    """Keep the largest `keep` fraction of Haar coefficients. Dimensions divisible by 2**levels."""
    c = gray.astype(float)
    for i in range(levels):
        h, w = c.shape[0] >> i, c.shape[1] >> i
        c[:h, :w] = _haar(c[:h, :w])
    c[np.abs(c) < np.quantile(np.abs(c), 1 - keep)] = 0
    nonzero = int(np.count_nonzero(c))
    for i in reversed(range(levels)):
        h, w = c.shape[0] >> i, c.shape[1] >> i
        c[:h, :w] = _ihaar(c[:h, :w])
    return np.clip(np.round(c), 0, 255).astype(np.uint8), gray.size / max(nonzero, 1)

# Quality metrics
def psnr(a, b): return cv2.PSNR(a, b)

def ssim(a, b):
    a, b = a.astype(float), b.astype(float)
    g = lambda x: cv2.GaussianBlur(x, (11, 11), 1.5)
    ma, mb = g(a), g(b)
    va, vb, cov = g(a*a) - ma*ma, g(b*b) - mb*mb, g(a*b) - ma*mb
    C1, C2 = 6.5025, 58.5225
    return float(np.mean((2*ma*mb + C1) * (2*cov + C2) / ((ma*ma + mb*mb + C1) * (va + vb + C2))))

# 4. Segmentation
def segment(gray):
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    _, otsu = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    morph = cv2.morphologyEx(cv2.morphologyEx(otsu, cv2.MORPH_OPEN, k), cv2.MORPH_CLOSE, k, iterations=2)
    cnts, _ = cv2.findContours(morph, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    head = np.zeros_like(gray)
    if cnts: cv2.drawContours(head, [max(cnts, key=cv2.contourArea)], -1, 255, -1)
    # Region-based: K-means on intensity; brightest cluster inside the eroded head
    cv2.setRNGSeed(0)
    _, lab, cen = cv2.kmeans(blur.reshape(-1, 1).astype(np.float32), 4, None,
        (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 20, 1.0), 3, cv2.KMEANS_PP_CENTERS)
    bright = ((lab.reshape(gray.shape) == cen.argmax()) * 255).astype(np.uint8)
    inner = cv2.erode(head, k, iterations=5)
    region = cv2.morphologyEx(cv2.bitwise_and(bright, inner), cv2.MORPH_OPEN, k)
    sx, sy = cv2.Sobel(blur, cv2.CV_64F, 1, 0), cv2.Sobel(blur, cv2.CV_64F, 0, 1)
    return {"otsu": otsu, "morphology": morph, "head_mask": head, "bright_region": region,
            "canny": cv2.Canny(blur, 50, 150), "sobel": cv2.convertScaleAbs(np.hypot(sx, sy))}

# 5. Features
def _shape(mask, name):
    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    keys = ["area", "circularity", "solidity", "extent", "aspect"] + [f"hu{i}" for i in range(7)]
    v = [0.0] * len(keys)
    if cnts:
        c = max(cnts, key=cv2.contourArea); A = cv2.contourArea(c); P = cv2.arcLength(c, True)
        x, y, w, h = cv2.boundingRect(c); H = cv2.contourArea(cv2.convexHull(c))
        hu = cv2.HuMoments(cv2.moments(c)).ravel()
        v = [A / mask.size, 4*np.pi*A / (P*P + 1e-9), A / (H + 1e-9), A / (w*h), w / h,
             *(-np.sign(hu) * np.log10(np.abs(hu) + 1e-30))]
    return {f"{name}_{k}": float(x) for k, x in zip(keys, v)}

def _glcm(gray, levels=16):
    q = (gray // (256 // levels)).astype(int); out = {}
    i, j = np.indices((levels, levels))
    for d in (1, 4):
        P = np.zeros((levels, levels))
        for a, b in ((q[:, :-d], q[:, d:]), (q[:-d], q[d:]), (q[d:, :-d], q[:-d, d:]), (q[:-d, :-d], q[d:, d:])):
            np.add.at(P, (a.ravel(), b.ravel()), 1)
        P = P + P.T; P /= P.sum()
        mu = (i*P).sum(); var = ((i-mu)**2 * P).sum()
        out.update({f"contrast{d}": ((i-j)**2 * P).sum(), f"homogeneity{d}": (P / (1 + (i-j)**2)).sum(),
                    f"energy{d}": np.sqrt((P**2).sum()), f"correlation{d}": ((i-mu)*(j-mu)*P).sum() / (var + 1e-9),
                    f"entropy{d}": -(P[P > 0] * np.log2(P[P > 0])).sum()})
    return out

def extract_features(rgb):
    p = preprocess(rgb); s = segment(p["clahe"]); g = p["clahe"]
    f = {**_shape(s["head_mask"], "head"), **_shape(s["bright_region"], "region"), **_glcm(g)}
    for n, c in zip("HSV", cv2.split(p["hsv"])): f[f"{n}_mean"], f[f"{n}_std"] = c.mean(), c.std()
    for k, h in enumerate(np.histogram(p["gray"], 16, (0, 256))[0]): f[f"hist{k}"] = h / g.size
    # coarse spatial layout: intensity and edge density on a 4x4 grid
    for name, m in (("int", g), ("edge", s["canny"])):
        for k, v in enumerate(cv2.resize(m, (4, 4), interpolation=cv2.INTER_AREA).ravel()): f[f"{name}{k}"] = v / 255
    # HOG: local edge orientations (anatomy and lesion outlines)
    hog = cv2.HOGDescriptor((128, 128), (32, 32), (16, 16), (16, 16), 9)
    small = cv2.resize(g, (128, 128), interpolation=cv2.INTER_AREA)
    for k, v in enumerate(hog.compute(small).ravel()): f[f"hog{k}"] = v
    return {k: float(v) for k, v in f.items()}
