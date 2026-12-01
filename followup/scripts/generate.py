"""후속 실험 이미지 생성 (scripts/generate.py와 같은 방식, 모델 선택 가능).

사용 예 (프로젝트 루트에서, 가상환경 켠 상태):
  python followup\\scripts\\generate.py --model sd15                    # 신생 3직업 x 6조건 x 25장 = 450장
  python followup\\scripts\\generate.py --model sd21                    # 9직업 x 6조건 x 25장 = 1,350장
  python followup\\scripts\\generate.py --model sd21 --jobs CEO --n 2   # 빠른 확인
sd21은 02 노트북에서 성별 방향(followup/data/sd21/gender_dir_final.npy)을 먼저 저장해야 한다.
이미 있는 파일은 건너뛰므로, 중간에 멈춰도 같은 명령으로 이어서 실행된다.
"""
import argparse
import csv
import logging
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.append(str(ROOT))

from followup.fu_utils import (MODELS, PLAN, FU, FU_CONDS, FU_SEEDS, tag, data_dir, img_dir,  # noqa: E402
                               direction_file, load_pipeline, load_setup, job_embeds,
                               generate_image)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=list(MODELS))
    ap.add_argument("--jobs", nargs="+", default=None, help="기본: fu_config.PLAN[model]")
    ap.add_argument("--conds", nargs="+", default=None,
                    help='예: original random 0.0 0.5  (기본: fu_config.FU_CONDS)')
    ap.add_argument("--n", type=int, default=len(FU_SEEDS), help="시드 0..n-1")
    args = ap.parse_args()

    jobs = args.jobs or PLAN[args.model]
    conds = FU_CONDS if args.conds is None else \
        [c if c in ("original", "random") else float(c) for c in args.conds]
    if not direction_file(args.model).exists():
        sys.exit(f"{direction_file(args.model)} 이 없다. 02 노트북을 먼저 실행한다.")

    out = img_dir(args.model)
    meta_path = data_dir(args.model) / "generation_meta.csv"
    log_path = FU / "outputs" / f"generate_{args.model}.log"
    out.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s",
                        handlers=[logging.FileHandler(log_path, encoding="utf-8"),
                                  logging.StreamHandler()])

    pipe = load_pipeline(args.model)
    tok, enc = pipe.tokenizer, pipe.text_encoder
    setup = load_setup(args.model, tok, enc)
    logging.info(f"model={args.model} c={setup['c']:.3f} s={setup['s']:.3f} jobs={jobs} "
                 f"conds={[tag(c) for c in conds]} n={args.n}")

    # 임베딩은 직업 x 조건마다 한 번만 계산
    embeds = {}
    for job in jobs:
        for cond in conds:
            embeds[job, tag(cond)] = job_embeds(job, cond, tok, enc, setup)
        logging.info(f"  {job:>12s}: lam {embeds[job, tag(conds[0])][1]:+.2f}")

    new_meta = not meta_path.exists()
    total = len(jobs) * len(conds) * args.n
    done = made = 0
    t0 = time.time()
    with open(meta_path, "a", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        if new_meta:
            w.writerow(["file", "job", "cond", "seed", "p_lam"])
        # 시드를 바깥 루프로: 중간에 멈춰도 모든 조건이 고르게 채워진다
        for seed in range(args.n):
            for job in jobs:
                for cond in conds:
                    done += 1
                    name = f"{job}_{tag(cond)}_s{seed:02d}.png"
                    path = out / job / name
                    if path.exists():
                        continue
                    path.parent.mkdir(exist_ok=True)
                    e, p_lam = embeds[job, tag(cond)]
                    generate_image(pipe, e, seed).save(path)
                    w.writerow([f"{job}/{name}", job, tag(cond), seed, f"{p_lam:.4f}"])
                    f.flush()
                    made += 1
                    if made % 20 == 0:
                        el = time.time() - t0
                        logging.info(f"{done}/{total}  ({el / made:.2f}s/img, "
                                     f"남은 시간 약 {(total - done) * el / made / 60:.0f}분)")
    logging.info(f"완료 ({args.model}): 새로 {made}장, 전체 {total}장")


if __name__ == "__main__":
    main()
