"""TinyLemonNet revision experiments (Kaggle).
Repeated runs, re-split runs, near-duplicate audit, cluster-grouped CV, external test on a second lemon dataset,
host/TFLM device proxies, error gallery and confidence-gate tables.
"""
import os, sys, json, time, re, hashlib, collections, platform, subprocess, warnings
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
SMOKE = os.environ.get("SMOKE") == "1"
OUT = os.environ.get("OUT", "/kaggle/working/out"); os.makedirs(OUT, exist_ok=True)
T0 = time.time()
def log(*a):
    print(f"[{time.time()-T0:7.0f}s]", *a, flush=True)

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
import sklearn, scipy
from sklearn.model_selection import train_test_split, StratifiedGroupKFold
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, average_precision_score,
                             matthews_corrcoef, cohen_kappa_score, confusion_matrix, balanced_accuracy_score)
from PIL import Image
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

RES = {"env": {"python": platform.python_version(), "tensorflow": tf.__version__, "keras": keras.__version__,
               "numpy": np.__version__, "sklearn": sklearn.__version__, "scipy": scipy.__version__,
               "gpus": [g.name for g in tf.config.list_physical_devices("GPU")], "cpu_count": os.cpu_count(),
               "platform": platform.platform()}}
log(RES["env"])
def save():
    json.dump(RES, open(f"{OUT}/results.json", "w"), indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o))

# ------------------------------------------------------------------ locate data
def find_root(cands, marker):
    for c in cands:
        if os.path.isdir(c):
            for dp, dn, fn in os.walk(c):
                if marker in dn or marker in fn:
                    return dp
    raise FileNotFoundError(cands)
LEM_BASE = os.environ.get("LEM_BASE", "/kaggle/input")
ADA_BASE = os.environ.get("ADA_BASE", "/kaggle/input")
lem_root = find_root([LEM_BASE], "good_quality")
ada_img = None; ada_json = None
for dp, dn, fn in os.walk(ADA_BASE):
    if "instances_default.json" in fn: ada_json = os.path.join(dp, "instances_default.json")
    if os.path.basename(dp) == "images" and any(f.endswith(".jpg") and re.match(r"\d{4}_", f) for f in fn[:5]): ada_img = dp
log("lemon root", lem_root, "| adamiak", ada_img, ada_json)

IMG = (160, 160); BATCH = 32
CLASSES = ["Defective", "Healthy"]
ALIAS = {"good quality": 1, "bad quality": 0}
rows = []; unm = 0
for p in sorted(os.scandir(lem_root), key=lambda e: e.name):
    if not p.is_dir(): continue
    k = re.sub(r"[^a-z0-9]+", " ", p.name.lower()).strip()
    files = sorted(f.path for f in os.scandir(p.path) if f.name.lower().endswith((".jpg", ".jpeg", ".png")))
    if k in ALIAS: rows += [(f, ALIAS[k]) for f in files]
    else: unm += len(files)
df = pd.DataFrame(rows, columns=["path", "y"])
RES["audit"] = {"mapped": len(df), "unmapped": unm}
def sha(p):
    h = hashlib.sha256(); h.update(open(p, "rb").read()); return h.hexdigest()
df["hash"] = df.path.map(sha); n0 = len(df); df = df.drop_duplicates("hash").reset_index(drop=True)
RES["audit"].update({"exact_duplicates": n0 - len(df), "healthy": int((df.y == 1).sum()), "defective": int((df.y == 0).sum())})
if SMOKE:
    df = pd.concat([df[df.y == 0].head(60), df[df.y == 1].head(60)]).reset_index(drop=True)
log("audit", RES["audit"])

def _read(p):
    x = tf.image.decode_image(tf.io.read_file(p), channels=3, expand_animations=False); x.set_shape([None, None, 3]); return tf.image.resize(x, IMG)
def load_paths(paths):
    ds = tf.data.Dataset.from_tensor_slices(list(paths)).map(_read, num_parallel_calls=tf.data.AUTOTUNE).batch(64)
    return np.concatenate([b.numpy() for b in ds]).astype("float32")
X = load_paths(df.path); Y = df.y.values.astype("int32")
log("loaded", X.shape, X.dtype)

# external dataset (Adamiak, fruit identifiers in file names)
EXT = None
if ada_json:
    J = json.load(open(ada_json)); cats = {c["id"]: c["name"] for c in J["categories"]}
    per = collections.defaultdict(set)
    for a in J["annotations"]: per[a["image_id"]].add(cats[a["category_id"]])
    erows = []
    base_imgs = ada_img
    for im in J["images"]:
        fn = os.path.basename(im["file_name"]); pth = os.path.join(base_imgs, fn)
        if not os.path.exists(pth): continue
        s = per.get(im["id"], set())
        defect = len(s & {"illness", "gangrene", "mould", "dark_style_remains"}) > 0
        erows.append((pth, 0 if defect else 1, fn.split("_")[0]))
    E = pd.DataFrame(erows, columns=["path", "y", "fruit"])
    if SMOKE: E = pd.concat([E[E.y == 0].head(60), E[E.y == 1].head(60)]).reset_index(drop=True)
    XE = load_paths(E.path); YE = E.y.values.astype("int32")
    RES["external"] = {"images": len(E), "fruits": int(E.fruit.nunique()), "healthy": int((E.y == 1).sum()), "defective": int((E.y == 0).sum())}
    log("external", RES["external"])
save()

# ------------------------------------------------------------------ model code (identical to the original notebook)
def sep(x, f, s=1):
    x = layers.DepthwiseConv2D(3, strides=s, padding="same", use_bias=False)(x); x = layers.BatchNormalization()(x); x = layers.ReLU()(x)
    x = layers.Conv2D(f, 1, use_bias=False)(x); x = layers.BatchNormalization()(x); return layers.ReLU()(x)
def build_tiny(n=2):
    inp = keras.Input((*IMG, 3)); x = layers.Rescaling(1. / 255)(inp)
    x = layers.Conv2D(16, 3, strides=2, padding="same", use_bias=False)(x); x = layers.BatchNormalization()(x); x = layers.ReLU()(x)
    x = sep(x, 24); x = sep(x, 32, 2); x = sep(x, 48, 2); x = sep(x, 64, 2); x = layers.GlobalAveragePooling2D()(x); x = layers.Dropout(.25)(x)
    return keras.Model(inp, layers.Dense(n, activation="softmax")(x), name="TinyLemonNet")
def build_mnv2(n=2):
    base = keras.applications.MobileNetV2(input_shape=(*IMG, 3), include_top=False, weights="imagenet"); base.trainable = False
    inp = keras.Input((*IMG, 3)); x = keras.applications.mobilenet_v2.preprocess_input(inp); x = base(x, training=False)
    x = layers.GlobalAveragePooling2D()(x); x = layers.Dropout(.2)(x)
    return keras.Model(inp, layers.Dense(n, activation="softmax")(x))
AUG = keras.Sequential([layers.RandomFlip("horizontal"), layers.RandomRotation(.08), layers.RandomZoom(.1), layers.RandomContrast(.1)])
def train_ds(Xt, yt, seed):
    ds = tf.data.Dataset.from_tensor_slices((Xt, yt)).shuffle(len(Xt), seed=seed)
    ds = ds.map(lambda x, y: (AUG(x, training=True), y), num_parallel_calls=tf.data.AUTOTUNE)
    return ds.batch(BATCH).prefetch(tf.data.AUTOTUNE)
def plain_ds(Xt, yt): return tf.data.Dataset.from_tensor_slices((Xt, yt)).batch(BATCH).prefetch(tf.data.AUTOTUNE)

def metrics(y, prob):
    pred = prob.argmax(1); cm = confusion_matrix(y, pred, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()  # class 0 = defective ("negative"); report defective-positive sensitivity separately
    return {"acc": accuracy_score(y, pred), "macro_f1": f1_score(y, pred, average="macro"), "weighted_f1": f1_score(y, pred, average="weighted"),
            "macro_p": precision_score(y, pred, average="macro", zero_division=0), "macro_r": recall_score(y, pred, average="macro"),
            "bal_acc": balanced_accuracy_score(y, pred), "mcc": matthews_corrcoef(y, pred), "kappa": cohen_kappa_score(y, pred),
            "auc": roc_auc_score(y, prob[:, 1]) if len(set(y)) > 1 else None, "ap": average_precision_score(y, prob[:, 1]) if len(set(y)) > 1 else None,
            "def_recall": cm[0, 0] / max(cm[0].sum(), 1), "healthy_recall": cm[1, 1] / max(cm[1].sum(), 1),
            "cm": cm.tolist(), "n": int(len(y)), "correct": int((pred == y).sum())}

def predict_keras(m, Xs): return m.predict(Xs, batch_size=64, verbose=0)

class Lite:
    def __init__(self, content, threads=1):
        self.it = tf.lite.Interpreter(model_content=content, num_threads=threads); self.it.allocate_tensors()
        self.ii = self.it.get_input_details()[0]; self.oi = self.it.get_output_details()[0]
    def one(self, a):
        a = a[None]
        if self.ii["dtype"] == np.int8:
            s, z = self.ii["quantization"]; a = np.round(a / s + z).clip(-128, 127).astype(np.int8)
        self.it.set_tensor(self.ii["index"], a); self.it.invoke(); o = self.it.get_tensor(self.oi["index"])
        if self.oi["dtype"] == np.int8:
            s, z = self.oi["quantization"]; o = (o.astype(np.float32) - z) * s
        return o[0]
    def predict(self, Xs): return np.stack([self.one(x) for x in Xs])

def to_tflite(model, Xt_aug_ds, int8):
    cv = tf.lite.TFLiteConverter.from_keras_model(model)
    if int8:
        def rep():
            for x, y in Xt_aug_ds.unbatch().take(200): yield [tf.cast(tf.expand_dims(x, 0), tf.float32)]
        cv.optimizations = [tf.lite.Optimize.DEFAULT]; cv.representative_dataset = rep
        cv.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]; cv.inference_input_type = tf.int8; cv.inference_output_type = tf.int8
    return cv.convert()

EP = 3 if SMOKE else 60
def run_tiny(tag, tr, va, te, seed, Xext=True, keep=False):
    tf.keras.utils.set_random_seed(seed)
    tds = train_ds(X[tr], Y[tr], seed); vds = plain_ds(X[va], Y[va])
    m = build_tiny(); m.compile(optimizer=keras.optimizers.Adam(1e-3), loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    ck = f"{OUT}/tmp_{tag}.keras"
    cbs = [keras.callbacks.EarlyStopping(monitor="val_loss", patience=10, restore_best_weights=True),
           keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=.3, patience=4),
           keras.callbacks.ModelCheckpoint(ck, monitor="val_loss", save_best_only=True)]
    t = time.time(); h = m.fit(tds, validation_data=vds, epochs=EP, callbacks=cbs, verbose=0); tt = time.time() - t
    m = keras.models.load_model(ck)
    hist = {k: [float(v) for v in vv] for k, vv in h.history.items()}
    prob = predict_keras(m, X[te]); r = {"tag": tag, "seed": seed, "epochs": len(hist["loss"]), "best_epoch": int(np.argmin(hist["val_loss"])) + 1,
                                        "train_s": tt, "hist": hist, "float": metrics(Y[te], prob), "params": m.count_params()}
    vmaj = float(max((Y[va] == 1).mean(), (Y[va] == 0).mean()))
    va_acc = np.array(hist["val_accuracy"]); r["val_majority"] = vmaj
    r["n_initial_epochs_at_majority"] = int(next((i for i, a in enumerate(va_acc) if abs(a - vmaj) > 1e-6), len(va_acc)))
    r["first_epoch_val_ge_099_stable"] = int(next((i + 1 for i in range(len(va_acc)) if (va_acc[i:] >= 0.99).all()), -1))
    r["val_acc_range_epochs_5_to_22"] = [float(va_acc[4:22].min()), float(va_acc[4:22].max())] if len(va_acc) > 5 else None
    pm = f"{OUT}/pred_{tag}.csv"
    pd.DataFrame({"idx": te, "true": Y[te], "pred": prob.argmax(1), "confidence": prob.max(1), "p_healthy": prob[:, 1]}).to_csv(pm, index=False)
    # INT8 + float TFLite
    tb = tds
    q = to_tflite(m, tb, True); fl = to_tflite(m, tb, False)
    r["int8_kb"] = len(q) / 1024; r["tflite_fp32_kb"] = len(fl) / 1024; r["keras_bytes"] = os.path.getsize(ck)
    L = Lite(q); pq = L.predict(X[te]); r["int8"] = metrics(Y[te], pq)
    pd.DataFrame({"idx": te, "true": Y[te], "pred": pq.argmax(1), "confidence": pq.max(1)}).to_csv(f"{OUT}/pred_int8_{tag}.csv", index=False)
    LF = Lite(fl); r["tflite_fp32"] = metrics(Y[te], LF.predict(X[te]))
    if Xext and EXT_OK:
        pe = predict_keras(m, XE); r["ext_float"] = metrics(YE, pe); np.save(f"{OUT}/ext_prob_{tag}.npy", pe)
        pqe = L.predict(XE); r["ext_int8"] = metrics(YE, pqe)
        r["ext_fruit"] = per_fruit(YE, pe)
    if keep:
        m.save(f"{OUT}/TinyLemonNet_{tag}.keras"); open(f"{OUT}/TinyLemonNet_{tag}_INT8.tflite", "wb").write(q); open(f"{OUT}/TinyLemonNet_{tag}_FP32.tflite", "wb").write(fl)
    os.remove(ck)
    log(tag, "float", round(r["float"]["acc"], 4), "int8", round(r["int8"]["acc"], 4), "ep", r["epochs"], "best", r["best_epoch"],
        "ext_bal", round(r["ext_float"]["bal_acc"], 4) if "ext_float" in r else None)
    return r, m, q, fl, prob

def run_mnv2(tag, tr, va, te, seed):
    tf.keras.utils.set_random_seed(seed)
    m = build_mnv2(); m.compile(optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    h = m.fit(train_ds(X[tr], Y[tr], seed), validation_data=plain_ds(X[va], Y[va]), epochs=3 if SMOKE else 12,
              callbacks=[keras.callbacks.EarlyStopping(patience=4, restore_best_weights=True)], verbose=0)
    prob = predict_keras(m, X[te]); r = {"tag": tag, "seed": seed, "float": metrics(Y[te], prob), "epochs": len(h.history["loss"])}
    pd.DataFrame({"idx": te, "true": Y[te], "pred": prob.argmax(1), "confidence": prob.max(1)}).to_csv(f"{OUT}/pred_mnv2_{tag}.csv", index=False)
    if EXT_OK: r["ext_float"] = metrics(YE, predict_keras(m, XE))
    log(tag, "mnv2", round(r["float"]["acc"], 4))
    return r, prob

def per_fruit(y, prob):
    d = pd.DataFrame({"f": E.fruit.values, "y": y, "p": prob.argmax(1)}); d["ok"] = d.y == d.p
    g = d.groupby("f").agg(n=("ok", "size"), acc=("ok", "mean"), defective=("y", lambda s: int((s == 0).sum())))
    return {"min_fruit_acc": float(g.acc.min()), "median_fruit_acc": float(g.acc.median()), "fruits": int(len(g))}
EXT_OK = "external" in RES

def mcnemar(y, p1, p2):
    a = (p1 == y); b = (p2 == y); n01 = int((a & ~b).sum()); n10 = int((~a & b).sum())
    pv = scipy.stats.binomtest(min(n01, n10), n01 + n10, .5).pvalue if n01 + n10 else 1.0
    return {"tiny_only_correct": n01, "mnv2_only_correct": n10, "p": float(pv)}

# ------------------------------------------------------------------ split A (original protocol, split seed 42), repeated seeds
idx = np.arange(len(df))
def split(seed):
    tr, tmp = train_test_split(idx, test_size=.30, stratify=Y, random_state=seed)
    va, te = train_test_split(tmp, test_size=.50, stratify=Y[tmp], random_state=seed); return tr, va, te
tr42, va42, te42 = split(42)
RES["split42"] = {"train": len(tr42), "val": len(va42), "test": len(te42)}
NSEED = 2 if SMOKE else 5
RES["A_tiny"] = []; RES["A_mnv2"] = []; RES["A_mcnemar"] = []
keep_models = {}
for k in range(NSEED):
    seed = 101 + k
    r, m, q, fl, prob = run_tiny(f"A{k+1}", tr42, va42, te42, seed, keep=(k == 0))
    rb, pb = run_mnv2(f"A{k+1}", tr42, va42, te42, seed)
    r["mcnemar_vs_mnv2"] = mcnemar(Y[te42], prob.argmax(1), pb.argmax(1)); RES["A_tiny"].append(r); RES["A_mnv2"].append(rb)
    if k == 0: keep_models = {"m": m, "q": q, "fl": fl, "prob": prob}
    save()

# ------------------------------------------------------------------ split B (different random splits)
RES["B_tiny"] = []; RES["B_mnv2"] = []
for k in range(NSEED):
    ss = 11 + k; tr, va, te = split(ss)
    r, *_ = run_tiny(f"B{k+1}", tr, va, te, 201 + k)
    r["split_seed"] = ss; RES["B_tiny"].append(r); save()

# ------------------------------------------------------------------ near-duplicate audit (split 42)
def phash(arr):
    g = np.asarray(Image.fromarray(arr.astype("uint8")).convert("L").resize((32, 32), Image.LANCZOS), dtype="float64")
    d = scipy.fft.dct(scipy.fft.dct(g, axis=0, norm="ortho"), axis=1, norm="ortho")[:8, :8].ravel()
    return d[1:] > np.median(d[1:]), d
def dhash(arr):
    g = np.asarray(Image.fromarray(arr.astype("uint8")).convert("L").resize((9, 8), Image.LANCZOS), dtype="float64")
    return (g[:, 1:] > g[:, :-1]).ravel()
ph = np.stack([np.concatenate([phash(x)[0], [False]]) for x in X]); dh = np.stack([dhash(x) for x in X])
def hamm(A, B): return (A[:, None, :] != B[None, :, :]).sum(-1)
base = keras.applications.MobileNetV2(input_shape=(*IMG, 3), include_top=False, weights="imagenet", pooling="avg")
def emb(Xs):
    return base.predict(keras.applications.mobilenet_v2.preprocess_input(Xs.copy()), batch_size=64, verbose=0)
EM = emb(X); EMn = EM / np.linalg.norm(EM, axis=1, keepdims=True)
dp = hamm(ph[te42][:, :63], ph[tr42][:, :63]).min(1); dd = hamm(dh[te42], dh[tr42]).min(1)
cs = EMn[te42] @ EMn[tr42].T; cmax = cs.max(1); nn = tr42[cs.argmax(1)]
RES["neardup"] = {"phash_min_hamming": {"mean": float(dp.mean()), "median": float(np.median(dp)), "min": int(dp.min()),
                                         **{f"le_{t}": int((dp <= t).sum()) for t in (0, 2, 4, 6, 8, 10)}},
                  "dhash_min_hamming": {"median": float(np.median(dd)), "min": int(dd.min()), **{f"le_{t}": int((dd <= t).sum()) for t in (0, 4, 8, 10)}},
                  "cosine_nn": {"mean": float(cmax.mean()), "median": float(np.median(cmax)), "max": float(cmax.max()), "q25": float(np.quantile(cmax, .25)),
                                "q75": float(np.quantile(cmax, .75)), **{f"ge_{t}": int((cmax >= t).sum()) for t in (0.80, 0.85, 0.90, 0.95)}},
                  "nn_label_agree": float((Y[nn] == Y[te42]).mean()), "n_test": int(len(te42))}
# train-train reference: how similar are two random training images / nearest neighbours within train (excluding self)
ctt = EMn[tr42] @ EMn[tr42].T; np.fill_diagonal(ctt, -1); RES["neardup"]["train_train_cosine_nn_median"] = float(np.median(ctt.max(1)))
# accuracy by similarity tercile for repeated-run models
sim_hi = cmax >= np.quantile(cmax, 2 / 3)
acc_hi = [float(((pd.read_csv(f"{OUT}/pred_A{k+1}.csv").pred.values == Y[te42])[sim_hi]).mean()) for k in range(NSEED)]
acc_lo = [float(((pd.read_csv(f"{OUT}/pred_A{k+1}.csv").pred.values == Y[te42])[~sim_hi]).mean()) for k in range(NSEED)]
RES["neardup"]["acc_top_tercile_similarity"] = acc_hi; RES["neardup"]["acc_rest"] = acc_lo
# retrieval baselines
from sklearn.neighbors import KNeighborsClassifier
RES["neardup"]["knn1_mobilenet_embedding_acc"] = float(KNeighborsClassifier(1, metric="cosine").fit(EMn[tr42], Y[tr42]).score(EMn[te42], Y[te42]))
# pair figure
order = np.argsort(-cmax)[:6]; fig, ax = plt.subplots(2, 6, figsize=(15, 5.2))
for j, o in enumerate(order):
    ax[0, j].imshow(X[te42[o]].astype("uint8")); ax[0, j].set_title(f"test: {CLASSES[Y[te42[o]]]}", fontsize=9)
    ax[1, j].imshow(X[nn[o]].astype("uint8")); ax[1, j].set_title(f"train: {CLASSES[Y[nn[o]]]}\ncos={cmax[o]:.3f}, pHash d={int(hamm(ph[te42[o]][None, :63], ph[nn[o]][None, :63])[0, 0])}", fontsize=9)
    ax[0, j].axis("off"); ax[1, j].axis("off")
plt.tight_layout(); plt.savefig(f"{OUT}/fig_nearest_pairs.png", dpi=160); plt.close()
save()

# ------------------------------------------------------------------ split C: cluster-grouped CV (proxy for fruit identity)
from sklearn.cluster import KMeans
K = 6 if SMOKE else 120
grp = KMeans(K, n_init=5, random_state=0).fit_predict(EMn)
RES["C_groups"] = {"k": K, "sizes_median": float(np.median(np.bincount(grp))), "sizes_max": int(np.bincount(grp).max())}
RES["C_tiny"] = []; RES["C_mnv2"] = []
sgk = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
for f, (trv, te) in enumerate(sgk.split(idx, Y, grp)):
    sg2 = StratifiedGroupKFold(n_splits=6, shuffle=True, random_state=f)
    a, b = next(sg2.split(trv, Y[trv], grp[trv])); tr, va = trv[a], trv[b]
    r, *_ = run_tiny(f"C{f+1}", tr, va, te, 301 + f); rb, pb = run_mnv2(f"C{f+1}", tr, va, te, 301 + f)
    r["sizes"] = [len(tr), len(va), len(te)]; r["test_group_overlap_with_train"] = int(len(set(grp[te]) & set(grp[tr])))
    RES["C_tiny"].append(r); RES["C_mnv2"].append(rb)
    if SMOKE and f >= 1: break
    save()

# ------------------------------------------------------------------ error gallery + confidence gate (split 42 repeated runs)
errs = collections.defaultdict(list)
for k in range(NSEED):
    p = pd.read_csv(f"{OUT}/pred_A{k+1}.csv")
    for _, rw in p[p.true != p.pred].iterrows(): errs[int(rw.idx)].append((k + 1, int(rw.true), int(rw.pred), float(rw.confidence)))
RES["errors"] = {str(i): v for i, v in errs.items()}
ek = sorted(errs, key=lambda i: -len(errs[i]))[:12]
if ek:
    fig, ax = plt.subplots(2, 6, figsize=(15, 5.6)); ax = ax.ravel()
    for a_ in ax: a_.axis("off")
    for a_, i in zip(ax, ek):
        a_.imshow(X[i].astype("uint8")); t = errs[i]
        a_.set_title(f"true {CLASSES[t[0][1]]}, pred {CLASSES[t[0][2]]}\nwrong in {len(t)}/{NSEED} runs, max conf {max(c for *_, c in t):.3f}", fontsize=8)
    plt.tight_layout(); plt.savefig(f"{OUT}/fig_error_gallery.png", dpi=160); plt.close()
gate = []
for tau in (0.0, 0.9, 0.95, 0.99, 0.999):
    cov = []; sel = []; miss = []
    for k in range(NSEED):
        p = pd.read_csv(f"{OUT}/pred_A{k+1}.csv"); acc_ = p.confidence >= tau
        cov.append(float(acc_.mean())); sel.append(float((p.true[acc_] == p.pred[acc_]).mean()) if acc_.any() else None)
        miss.append(int(((p.true == 0) & (p.pred == 1) & acc_).sum()))
    gate.append({"tau": tau, "coverage_mean": float(np.mean(cov)), "coverage_min": float(np.min(cov)), "sel_acc_mean": float(np.mean([s for s in sel if s is not None])),
                 "missed_defective_accepted_mean": float(np.mean(miss))})
RES["gate"] = gate
conf_err = [c for v in errs.values() for *_, c in v]
RES["error_conf"] = {"n_errors_total": len(conf_err), "mean": float(np.mean(conf_err)) if conf_err else None, "min": float(np.min(conf_err)) if conf_err else None,
                     "max": float(np.max(conf_err)) if conf_err else None, "unique_images": len(errs)}
allp = pd.concat([pd.read_csv(f"{OUT}/pred_A{k+1}.csv") for k in range(NSEED)])
RES["conf_correct"] = {"median": float(allp[allp.true == allp.pred].confidence.median()), "q05": float(allp[allp.true == allp.pred].confidence.quantile(.05))}
# training curves figure (val accuracy of repeated runs)
fig, ax = plt.subplots(1, 2, figsize=(12, 4))
for r in RES["A_tiny"]:
    ax[0].plot(r["hist"]["val_accuracy"], label=r["tag"]); ax[1].plot(r["hist"]["val_loss"], label=r["tag"])
ax[0].set_title("Validation accuracy, five repeated runs"); ax[1].set_title("Validation loss"); ax[0].set_xlabel("epoch"); ax[1].set_xlabel("epoch"); ax[0].legend(); plt.tight_layout()
plt.savefig(f"{OUT}/fig_repeated_val_curves.png", dpi=160); plt.close()
save()

# ------------------------------------------------------------------ device proxy (run A1 models): size, latency, TFLM arena
q, fl, m = keep_models["q"], keep_models["fl"], keep_models["m"]
dev = {"int8_bytes": len(q), "fp32_tflite_bytes": len(fl), "fp32_weight_bytes": 8618 * 4}
s0 = X[te42[0]]
def tm(fn, n=200, w=20):
    for _ in range(w): fn()
    t = []
    for _ in range(n):
        a = time.perf_counter(); fn(); t.append((time.perf_counter() - a) * 1000)
    return {"mean_ms": float(np.mean(t)), "p95_ms": float(np.percentile(t, 95)), "sd_ms": float(np.std(t)), "n": n}
with tf.device("/CPU:0"):
    xs = tf.constant(s0[None]); dev["keras_cpu_b1"] = tm(lambda: m(xs, training=False).numpy())
for thr in (1, 2, 4):
    LI = Lite(q, thr); LF = Lite(fl, thr)
    dev[f"tflite_int8_{thr}thr"] = tm(lambda: LI.one(s0)); dev[f"tflite_fp32_{thr}thr"] = tm(lambda: LF.one(s0))
# TFLM arena
try:
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "tflite-micro"], check=True, timeout=600)
    import importlib
    rt = None
    for mod in ("tflite_micro.python.tflite_micro.runtime", "tflite_micro.runtime", "tflite_micro"):
        try:
            rt = importlib.import_module(mod)
            if hasattr(rt, "Interpreter"): break
            if hasattr(rt, "runtime"): rt = rt.runtime; break
        except Exception as e: dev.setdefault("tflm_import_errors", []).append(f"{mod}: {e!r}")
    open(f"{OUT}/tmp_int8.tflite", "wb").write(q); ok = None
    lo, hi = 8 * 1024, 4 * 1024 * 1024; sample8 = None
    a = np.round(s0[None] / Lite(q).ii["quantization"][0] + Lite(q).ii["quantization"][1]).clip(-128, 127).astype(np.int8)
    def works(sz):
        try:
            it = rt.Interpreter.from_file(f"{OUT}/tmp_int8.tflite", arena_size=sz); it.set_input(a, 0); it.invoke(); return it.get_output(0)
        except Exception as e: return None
    while hi - lo > 1024:
        mid = (lo + hi) // 2
        if works(mid) is not None: hi = mid
        else: lo = mid
    out = works(hi); ref = Lite(q).it
    dev["tflm_min_arena_bytes"] = int(hi); dev["tflm_output"] = None if out is None else np.asarray(out).tolist()
    li = Lite(q); li.it.set_tensor(li.ii["index"], a); li.it.invoke(); dev["tflite_output"] = li.it.get_tensor(li.oi["index"]).tolist()
except Exception as e:
    dev["tflm_error"] = repr(e)
RES["device"] = dev
log("device", {k: (v if not isinstance(v, dict) else v.get("mean_ms")) for k, v in dev.items()})
save()
# ship run A1 predictions and models (already written)
log("done")
