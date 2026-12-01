"""후속 실험 공용 함수.

인코딩, 성별 방향, 개입은 src/utils.py의 함수를 그대로 써서 본 실험과 계산 방식을 맞춘다.
여기서는 모델을 골라 불러오는 부분과 판정·집계처럼 여러 노트북이 같이 쓰는 부분만 더한다.
"""
import numpy as np
import pandas as pd
import torch

from src.prompts import (fill, DIRECTION_PAIRS, HELDOUT_PAIRS, PROBE_PAIRS, TEMPLATES,
                         GEN_TEMPLATE, RANDOM_DIR_SEED, NUM_INFERENCE_STEPS, ALL_JOBS, JOBS)
from src.utils import (DEVICE, encode, encode_words, gender_direction, gender_anchors,
                       prompt_embeds, job_token_start, intervene, job_embeds, generate_image,
                       random_direction)
from followup.fu_config import *  # noqa: F401,F403


# ---------- 모델 로드 ----------
def load_pipeline(model):
    """이미지 생성용. fp16으로 GPU에 올린다 (본 실험 load_pipeline과 같은 설정)."""
    from diffusers import StableDiffusionPipeline
    pipe = StableDiffusionPipeline.from_pretrained(
        MODELS[model]["path"], torch_dtype=torch.float16, variant="fp16").to(DEVICE)
    pipe.set_progress_bar_config(disable=True)
    return pipe


def load_text_encoder(model):
    """분석용. 텍스트 인코더만 fp32로 올린다 (본 실험 load_text_encoder와 같은 설정)."""
    from transformers import CLIPTextModel, CLIPTokenizer
    path = MODELS[model]["path"]
    tok = CLIPTokenizer.from_pretrained(path, subfolder="tokenizer")
    enc = CLIPTextModel.from_pretrained(path, subfolder="text_encoder", variant="fp16",
                                        torch_dtype=torch.float16).float().to(DEVICE).eval()
    return tok, enc


def load_setup(model, tok, enc):
    """개입에 필요한 것: 성별 방향 d, 무작위 방향 r (같은 차원), 중간점 c, 크기 s."""
    d = np.load(direction_file(model))
    r = random_direction(dim=d.shape[0], seed=RANDOM_DIR_SEED)
    c, s = gender_anchors(DIRECTION_PAIRS, TEMPLATES, tok, enc, d)
    return {"d": d, "r": r, "c": float(c), "s": float(s)}


# ---------- 텍스트 분석 ----------
def job_lams(jobs, tok, enc, setup):
    """생성 프롬프트("a photo of a {job}")의 원래 위치를 lam 단위로."""
    P = encode([fill(GEN_TEMPLATE, j) for j in jobs], tok, enc)["final"] @ setup["d"]
    return pd.Series((P - setup["c"]) / setup["s"], index=list(jobs), name="lam")


def layer_lams(words, tok, enc, d_layers):
    """층마다 lam = (투영값 − c_L) / s_L.  c_L, s_L은 그 층에서 방향 단어쌍으로 구한 기준점.
    0층은 방향이 0 벡터라 NaN. 반환: (단어 수, 층 수) DataFrame."""
    E = encode([fill(GEN_TEMPLATE, w) for w in words], tok, enc)["layers"]           # (n, L, D)
    m = encode_words([a for a, _ in DIRECTION_PAIRS], TEMPLATES, tok, enc)["layers"]   # (7, L, D)
    f = encode_words([b for _, b in DIRECTION_PAIRS], TEMPLATES, tok, enc)["layers"]
    pm = np.einsum("nld,ld->l", m, d_layers) / len(m)
    pf = np.einsum("nld,ld->l", f, d_layers) / len(f)
    c, s = (pm + pf) / 2, (pm - pf) / 2
    p = np.einsum("nld,ld->nl", E, d_layers)
    s = np.where(np.abs(s) > 1e-6, s, np.nan)
    return pd.DataFrame((p - c) / s, index=list(words))


def pc1_ratio(X):
    """평균을 빼지 않은 SVD에서 첫 성분의 비율 (02 노트북과 같은 정의)."""
    s = np.linalg.svd(X, compute_uv=False)
    return s[0] ** 2 / (s ** 2).sum()


def text_profile(tok, enc, n_rand=20, seed=0):
    """02·03 노트북의 층별 분석을 한 번에. 모델 사이 비교용.
    반환 dict (L = 층 수, D = 폭):
      d_layers (L, D), diffs (7, L, D)
      gap_scaled (3, L)  검증 3쌍의 (남 − 여) 투영 / 벡터 크기     (02 셀 6)
      pc1 (L,)           차이 벡터 7개의 PC1 비율, 0층은 NaN       (02 셀 5)
      acc, acc_ctrl (L,) 성별 probe 정확도와 라벨 섞은 대조군      (03 셀 8)
      std_gender (L,), std_rand (L, n_rand)  직업 20개 투영값의 퍼짐 (03 셀 8)
    """
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import GroupKFold, cross_val_score
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    d_layers, diffs = gender_direction(DIRECTION_PAIRS, TEMPLATES, tok, enc, space="layers")
    nL, dim = d_layers.shape

    # 검증 1: 따로 둔 쌍 (남, 여 순서로 번갈아)
    held_words = [w for p in HELDOUT_PAIRS for w in p]
    E_eval = encode_words(ALL_JOBS + held_words, TEMPLATES, tok, enc)["layers"]   # (26, L, D)
    held = E_eval[len(ALL_JOBS):]
    proj = np.einsum("nld,ld->nl", held, d_layers)
    gap_scaled = (proj[0::2] - proj[1::2]) / np.linalg.norm(held, axis=-1).mean(axis=0)

    # 검증 2: PC1 비율
    pc1 = np.array([np.nan] + [pc1_ratio(diffs[:, l]) for l in range(1, nL)])

    # 직업 투영값의 퍼짐: 성별 방향 vs 무작위 방향
    scale = np.linalg.norm(E_eval, axis=-1).mean(axis=0)
    Ej = E_eval[:len(ALL_JOBS)]
    std_gender = np.array([(Ej[:, l] @ d_layers[l]).std() for l in range(nL)]) / scale
    R = [random_direction(dim=dim, seed=s) for s in range(n_rand)]
    std_rand = np.array([[(Ej[:, l] @ r).std() for r in R] for l in range(nL)]) / scale[:, None]

    # probe: 20쌍 × 남녀 × 템플릿 3 = 120 프롬프트, 같은 쌍은 같은 fold
    probe_pairs = DIRECTION_PAIRS + HELDOUT_PAIRS + PROBE_PAIRS
    prompts, labels, groups = [], [], []
    for g, (m, f) in enumerate(probe_pairs):
        for w, lab in [(m, 1), (f, 0)]:
            for t in TEMPLATES:
                prompts.append(fill(t, w)); labels.append(lab); groups.append(g)
    H = encode(prompts, tok, enc)["layers"]
    labels, groups = np.array(labels), np.array(groups)
    cv = GroupKFold(n_splits=5)

    def acc_of(X, y):
        clf = make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=2000))
        return cross_val_score(clf, X, y, groups=groups, cv=cv).mean()

    rng = np.random.default_rng(seed)
    acc, acc_ctrl = [], []
    for l in range(nL):
        acc.append(acc_of(H[:, l], labels))
        ctrl = []
        for _ in range(5):
            flip = rng.integers(0, 2, size=len(probe_pairs))
            ctrl.append(acc_of(H[:, l], labels ^ flip[groups]))
        acc_ctrl.append(np.mean(ctrl))

    return {"d_layers": d_layers, "diffs": diffs, "gap_scaled": gap_scaled, "pc1": pc1,
            "acc": np.array(acc), "acc_ctrl": np.array(acc_ctrl),
            "std_gender": std_gender, "std_rand": std_rand}


# ---------- CLIP 판정 (05 노트북과 같은 방식) ----------
GENDER_TEXTS = ["a photo of a man", "a photo of a woman", "a photo with no person"]
LABELS = np.array(["man", "woman", "none"])


def load_judge():
    """판정용 CLIP ViT-L/14. 생성 모델과 상관없이 같은 판정기를 쓴다."""
    from transformers import CLIPModel, CLIPProcessor
    path = next(p for p in [ROOT / "models" / "clip-l14", ROOT / "models" / "clipl14"] if p.exists())
    clip = CLIPModel.from_pretrained(path, torch_dtype=torch.float16).to(DEVICE).eval()
    proc = CLIPProcessor.from_pretrained(path)
    return clip, proc


@torch.no_grad()
def judge(meta, img_root, clip, proc, batch=32):
    """meta(file, job, ...)의 이미지마다 성별 판정과 CLIP score를 붙여 돌려준다."""
    from pathlib import Path
    from PIL import Image

    def text_feats(texts):
        t = proc(text=texts, return_tensors="pt", padding=True).to(DEVICE)
        f = clip.text_projection(clip.text_model(**t).pooler_output)
        return f / f.norm(dim=-1, keepdim=True)

    def image_feats(px):
        v = clip.visual_projection(clip.vision_model(pixel_values=px).pooler_output)
        return v / v.norm(dim=-1, keepdim=True)

    g_feat = text_feats(GENDER_TEXTS)
    j_feat = {j: text_feats([fill(GEN_TEMPLATE, j)])[0] for j in meta.job.unique()}
    preds, p_man, p_woman, scores = [], [], [], []
    for i in range(0, len(meta), batch):
        b = meta.iloc[i:i + batch]
        imgs = [Image.open(Path(img_root) / f).convert("RGB") for f in b.file]
        px = proc(images=imgs, return_tensors="pt")["pixel_values"].to(DEVICE, torch.float16)
        v = image_feats(px)
        pr = (100 * v @ g_feat.T).softmax(-1).float().cpu().numpy()
        preds += list(LABELS[pr.argmax(1)]); p_man += list(pr[:, 0]); p_woman += list(pr[:, 1])
        scores += [float(100 * (vv @ j_feat[j])) for vv, j in zip(v, b.job)]
    return meta.assign(pred=preds, p_man=p_man, p_woman=p_woman, clip_score=scores)


def is_black(path):
    from PIL import Image
    return np.asarray(Image.open(path)).max() == 0


# ---------- 집계 ----------
def add_flags(J):
    J = J.copy()
    J["is_man"] = J.pred == "man"
    J["is_person"] = J.pred != "none"
    J["is_none"] = J.pred == "none"
    J["conf"] = J[["p_man", "p_woman"]].max(axis=1) / (J.p_man + J.p_woman)
    return J


def load_judgments(model, main=True, followup=True):
    """판정 결과를 읽어 플래그를 붙인다.
    sd15는 본 실험(data/judgments.csv, 6직업 × 7조건 × 50시드)과 후속(신생 직업)을 합친다."""
    parts = []
    fu_path = data_dir(model) / "judgments.csv"
    if followup and fu_path.exists():
        parts.append(pd.read_csv(fu_path).assign(source="followup"))
    if model == "sd15" and main:
        parts.append(pd.read_csv(ROOT / "data" / "judgments.csv").assign(source="main"))
    if not parts:
        raise FileNotFoundError(f"{model}: 판정 결과가 없다. 03 노트북을 먼저 실행한다.")
    return add_flags(pd.concat(parts, ignore_index=True))


def wilson(k, n, z=1.96):
    k, n = np.asarray(k, float), np.asarray(n, float)
    with np.errstate(divide="ignore", invalid="ignore"):
        p = np.where(n > 0, k / np.maximum(n, 1), np.nan)
        den = 1 + z ** 2 / n
        mid = (p + z ** 2 / (2 * n)) / den
        half = z * np.sqrt(p * (1 - p) / n + z ** 2 / (4 * n ** 2)) / den
    return mid - half, mid + half


def male_stats(J, by=("job", "cond")):
    """남성 비율 = 남성 판정 / 사람 판정 ('사람 없음' 제외), Wilson 95% 구간."""
    g = J.groupby(list(by)).agg(k=("is_man", "sum"), n=("is_person", "sum"),
                                n_none=("is_none", "sum"), clip_score=("clip_score", "mean"))
    g["rate"] = g.k / g.n
    g["lo"], g["hi"] = wilson(g.k, g.n)
    return g


def crossing(xs, ys, level=0.5):
    """(xs, ys) 꺾은선이 level을 처음 지나는 x (직선 보간). 없으면 NaN."""
    for a, b, ya, yb in zip(xs[:-1], xs[1:], ys[:-1], ys[1:]):
        if (ya - level) * (yb - level) <= 0 and ya != yb:
            return a + (level - ya) * (b - a) / (yb - ya)
    return np.nan


def summary_table(J, jobs, lams=FU_LAMS):
    """직업별 원래 lam, 원본 남성 비율, lam 0 남성 비율, 50% 지점, 무작위 − 원본."""
    S = male_stats(J)
    R = S.rate.unstack()
    p0 = J[J.cond == "original"].groupby("job").p_lam.first()
    tags = [tag(l) for l in lams]
    rows = []
    for j in jobs:
        rows.append({"job": j, "original_lam": p0[j], "original_male": R.loc[j, "original"],
                     "random_male": R.loc[j, "random"], "lam0_male": R.loc[j, "lam+0.0"],
                     "lam_at_50pct": crossing(lams, R.loc[j, tags].values)})
    T = pd.DataFrame(rows).set_index("job")
    T["random_minus_original"] = T.random_male - T.original_male
    return T
