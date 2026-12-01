"""후속 실험 설정 (교수님 피드백 반영).

본 실험(src/prompts.py)의 단어 쌍, 템플릿, 생성 템플릿, 스텝 수, 무작위 방향 시드는 그대로 쓰고
여기서는 바뀌는 것(모델, 직업, 조건, 시드 수, 저장 위치)만 정한다.
"""
from pathlib import Path

from src.prompts import GEN_JOBS

ROOT = Path(__file__).resolve().parent.parent
FU = ROOT / "followup"
FIG = FU / "figures"
FIG.mkdir(parents=True, exist_ok=True)

# ---------- 모델 ----------
# 공식 저장소 stabilityai/stable-diffusion-2-1-base는 로그인 없이 받을 수 없어(401),
# SD 1.5(stable-diffusion-v1-5/...)처럼 커뮤니티 미러를 쓴다. 512px, epsilon 예측, 안전 필터 없음.
MODELS = {
    "sd15": {"repo": "stable-diffusion-v1-5/stable-diffusion-v1-5",
             "path": ROOT / "models" / "sd15", "label": "SD 1.5"},
    "sd21": {"repo": "sd2-community/stable-diffusion-2-1-base",
             "path": ROOT / "models" / "sd21", "label": "SD 2.1"},
}

# ---------- 직업 ----------
ORIG_JOBS = [j for js in GEN_JOBS.values() for j in js]     # 본 실험 6개
# 01 노트북에서 텍스트 위치(lam)를 보는 후보. 관사가 틀리지 않는 단어만 넣는다 (src/prompts.with_article)
NEW_JOB_CANDIDATES = ["YouTuber", "influencer", "streamer", "podcaster", "vlogger",
                      "content creator", "esports player", "data scientist", "app developer",
                      "drone pilot", "delivery rider", "social media manager"]
NEW_JOBS = ["YouTuber", "influencer", "streamer"]           # 추가할 3개 (01을 보고 바꿀 수 있음)

# ---------- 생성 조건 ----------
# 직업당 6조건 × 25시드 = 150장. 50% 지점이 본 실험에서 모두 0~+0.5 사이였으므로 0과 +0.5는 꼭 둔다
FU_LAMS = [-1.0, 0.0, 0.5, 1.0]
FU_CONDS = ["original", "random"] + FU_LAMS
FU_SEEDS = list(range(25))

# 모델별로 생성할 직업. SD 1.5의 본 실험 6개는 이미 있으므로 신생 3개만 만든다
PLAN = {"sd15": NEW_JOBS, "sd21": ORIG_JOBS + NEW_JOBS}


def tag(cond):
    """조건 이름: 'original', 'random', 'lam+0.5' 등 (scripts/generate.py와 같은 규칙)."""
    return cond if isinstance(cond, str) else f"lam{cond:+.1f}"


FU_TAGS = [tag(c) for c in FU_CONDS]
FU_LAM_TAGS = [tag(c) for c in FU_LAMS]


# ---------- 저장 위치 ----------
def data_dir(model):
    p = FU / "data" / model
    p.mkdir(parents=True, exist_ok=True)
    return p


def img_dir(model):
    return FU / "outputs" / model / "images"


def direction_file(model):
    """개입용 성별 방향 (최종 출력 공간). SD 1.5는 본 실험 것을 그대로 써서 결과를 이어 붙인다."""
    if model == "sd15":
        return ROOT / "data" / "gender_dir_final.npy"
    return data_dir(model) / "gender_dir_final.npy"


def layers_file(model):
    if model == "sd15":
        return ROOT / "data" / "gender_dir_layers.npy"
    return data_dir(model) / "gender_dir_layers.npy"
