r"""표 1 1행의 **모델평균 AUC 에 대한 올바른 널** — 감사 지적 A1.

무엇이 틀렸나. `cr_layer_matched_null.py` 는 모델평균 0.850 을 **모델별 95% 상한의 평균**
(0.83)과 비교했다. 그건 검정이 아니다 — `mean(상한) != 상한(mean)` 이고, 세 모델이 독립
추출이면 평균의 분포는 개별 분포보다 **좁다**(분산이 1/3). 즉 그 비교는 보수적인지
반보수적인지조차 정해지지 않는다.

옳은 절차: **회차마다** 세 모델의 AUC 를 평균 내서 그 평균의 분포를 만들고, 그 95% 선과
관측 평균을 비교한다. 회차별 AUC 는 로그에 저장돼 있지 않지만 `_perm_list` 가
`default_rng(0)` 으로 순열을 고정하므로 **그대로 재계산된다**(CPU, GPU 0).

재현 게이트 둘 — 통과하지 못하면 멈춘다:
  (1) 원점수가 `cr_layer_matched.txt` 의 L/2 값과 소수 셋째 자리까지 같다.
  (2) 모델별 널 95% 구간이 `cr_layer_matched_null.txt` 에 적힌 값과 소수 둘째 자리까지 같다.
→ 둘이 통과하면 "같은 널을 다시 재서 집계만 바꿨다" 가 보장된다.

부수로 A2(a) 를 **세어서** 보고한다: 폴드는 참 라벨로 층화해 한 번 고정되므로, 섞은 라벨
아래에서는 폴드가 한 클래스로 퇴화할 수 있다. 그러면 `nested_scores` 가 그 폴드 점수를 0 으로
두거나 C 를 기본값으로 떨어뜨려 **널을 아래로 끌어내린다**(= 반보수적). 그 빈도를 적합 없이
폴드 구조와 순열만으로 정확히 센다.

원본 로그·결과 파일은 건드리지 않는다 — 새 파일에만 쓴다.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "analysis"))

from probe_final_eval import (  # noqa: E402
    _perm_list, auc_of, make_plan, nested_scores, null_band, resid,
)

P = ROOT / "experiments" / "results" / "probe"
OUT = ROOT / "experiments" / "results" / "cr_meanauc_null.txt"

#  별칭, npz, 기대 행 수, L/2 고정 AUC(로그), L/2 층, 로그에 적힌 널 [lo, hi]
MODELS = [
    ("Skywork", "Skywork-OR1-Math-7B_gen2048.npz", 30, 0.990, 14, (0.10, 0.84)),
    ("Olmo", "Olmo-3-7B-Think_gen2048.npz", 31, 0.686, 16, (0.20, 0.75)),
    ("DeepSeek", "DeepSeek-R1-0528-Qwen3-8B_gen2048_supp.npz", 32, 0.874, 18, (0.06, 0.92)),
]

LINES: list[str] = []


def say(s: str = "") -> None:
    LINES.append(s)
    print(s)


def degeneracy(yps, plan) -> tuple[int, int]:
    """적합 없이 센다: 섞은 라벨에서 (외부 훈련분이 한 클래스) · (내부 훈련분이 한 클래스) 회차 수."""
    n_out = n_in = 0
    for yp in yps:
        bad_out = any(len(set(yp[tr].tolist())) < 2 for tr, _ in plan["outer"])
        bad_in = False
        for fi, (tr, _) in enumerate(plan["outer"]):
            for itr, _ in plan["inner"][fi]:
                if len(set(yp[tr][itr].tolist())) < 2:
                    bad_in = True
                    break
            if bad_in:
                break
        n_out += bool(bad_out)
        n_in += bool(bad_in)
    return n_out, n_in


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--perms", type=int, default=1000)
    ap.add_argument("--jobs", type=int, default=10)
    a = ap.parse_args()

    say("# 표 1 1행 — 모델평균 AUC 의 올바른 널 (감사 A1)")
    say("=" * 96)
    say("회차마다 세 모델 AUC 를 평균 낸 분포의 95% 선과 관측 평균을 비교한다.")
    say("'모델별 상한의 평균' 과의 비교는 검정이 아니다 — mean(상한) != 상한(mean).")
    say("설계·순열 수열은 cr_layer_matched_null.py 와 같다(시드 고정 재계산). null %d회." % a.perms)
    say("")

    per_auc, per_res, aucs, resids, names = [], [], [], [], []
    for alias, fname, n_exp, auc_exp, mid, band_exp in MODELS:
        z = np.load(P / fname, allow_pickle=True)
        k8 = np.asarray(z["gen_k"], int) == 8
        y = np.asarray(z["y"], int)[k8]
        words = np.asarray(z["words"], float)[k8]
        if len(y) != n_exp:
            raise SystemExit("%s 행 수 %d != %d" % (alias, len(y), n_exp))
        lw = np.log(np.maximum(1.0, words))

        pf = {mid: z["h%d" % mid][k8]}
        plan = make_plan(pf, y, [mid], 5, 0)
        s, _ = nested_scores(y, [mid], plan)
        auc = float(auc_of(y, s))
        ra = float(auc_of(y, resid(s, lw)))
        if abs(auc - auc_exp) >= 5e-4:
            raise SystemExit("게이트1 실패 %s: %.4f vs 로그 %.3f" % (alias, auc, auc_exp))

        nl, nlr = null_band(y, [mid], plan, words, a.perms, a.jobs)
        nl, nlr = np.asarray(nl, float), np.asarray(nlr, float)
        lo, hi = float(np.percentile(nl, 2.5)), float(np.percentile(nl, 97.5))
        if abs(lo - band_exp[0]) > 0.005 or abs(hi - band_exp[1]) > 0.005:
            raise SystemExit("게이트2 실패 %s: [%.3f, %.3f] vs 로그 [%.2f, %.2f]"
                             % (alias, lo, hi, *band_exp))

        yps = _perm_list(y, a.perms)
        d_out, d_in = degeneracy(yps, plan)
        #  퇴화가 널을 끌어내린다는 것을 **단정하지 않고 재서** 보고한다.
        #  회차 순서가 `null_band` 와 같으므로(둘 다 _perm_list) 인덱스가 짝이 맞는다.
        flag = np.array([any(len(set(yp[tr][itr].tolist())) < 2
                             for fi, (tr, _) in enumerate(plan["outer"])
                             for itr, _ in plan["inner"][fi])
                         for yp in yps[:len(nl)]])
        degen_note = "퇴화 회차가 없다" if flag.all() or (~flag).all() else (
            "퇴화 회차 평균 AUC %.3f vs 정상 회차 %.3f (차 %+.3f) · 97.5%%ile %.2f vs %.2f"
            % (nl[flag].mean(), nl[~flag].mean(), nl[flag].mean() - nl[~flag].mean(),
               np.percentile(nl[flag], 97.5), np.percentile(nl[~flag], 97.5)))
        say("## %s · n %d (robust %d / spurious %d) · 층 %d · 유효 순열 %d"
            % (alias, len(y), int(y.sum()), int((1 - y).sum()), mid, len(nl)))
        say("   AUC **%.3f** · 널 95%% [%.2f, %.2f]%s   (게이트 통과: 로그와 같은 널)"
            % (auc, lo, hi, " ▲" if auc > hi else ""))
        say("   길이잔차 %.3f · 널 [%.2f, %.2f]" % (ra, float(np.percentile(nlr, 2.5)),
                                                 float(np.percentile(nlr, 97.5))))
        say("   퇴화 회차: 외부 훈련분 한 클래스 **%d/%d** · 내부 훈련분 한 클래스 **%d/%d**"
            % (d_out, len(nl), d_in, len(nl)))
        say("   퇴화 영향: %s" % degen_note)
        say("")
        per_auc.append(nl); per_res.append(nlr)
        aucs.append(auc); resids.append(ra); names.append(alias)

    #  회차별 평균 — 유효 순열 수가 모델마다 다를 수 있어 공통 길이로 자른다
    m = min(len(x) for x in per_auc)
    A = np.vstack([x[:m] for x in per_auc])
    R = np.vstack([x[:m] for x in per_res])
    mean_draws, mean_draws_r = A.mean(0), R.mean(0)
    obs, obs_r = float(np.mean(aucs)), float(np.mean(resids))

    #  짝짓기에 기대지 않는다는 확인 — 모델별 회차를 무작위로 다시 짝지어 10,000회
    rng = np.random.default_rng(1)
    idx = [rng.integers(0, m, 10000) for _ in range(len(per_auc))]
    dec = np.mean([A[i][ix] for i, ix in enumerate(idx)], axis=0)
    dec_r = np.mean([R[i][ix] for i, ix in enumerate(idx)], axis=0)

    say("=" * 96)
    say("## 모델평균의 널 (회차마다 세 모델 AUC 를 평균) · 공통 회차 %d" % m)
    say("")
    say("| 지표 | 관측 | **평균의 95% 선** | 판정 | (참고) 상한의 평균 |")
    say("|---|---:|---:|---|---:|")
    for lab, o, dr, ups in (("AUC", obs, mean_draws, [np.percentile(x, 97.5) for x in per_auc]),
                            ("길이잔차", obs_r, mean_draws_r, [np.percentile(x, 97.5) for x in per_res])):
        p95 = float(np.percentile(dr, 95))
        p975 = float(np.percentile(dr, 97.5))
        pv = float((np.sum(dr >= o) + 1) / (len(dr) + 1))
        say("| %s | %.3f | 95%%ile **%.3f** · 97.5%%ile %.3f | %s (단측 p = **%.3f**) | %.3f |"
            % (lab, o, p95, p975, "넘는다" if o > p95 else "**못 넘는다**", pv, float(np.mean(ups))))
    say("")
    say("무작위 재짝짓기 10,000회(짝짓기 의존성 점검): AUC 95%%ile %.3f · 길이잔차 %.3f"
        % (float(np.percentile(dec, 95)), float(np.percentile(dec_r, 95))))
    say("")
    say("## 읽는 법")
    say("* 평균의 널은 개별 모델의 널보다 **좁다**(독립 추출 셋의 평균이라 분산이 약 1/3).")
    say("  그래서 '상한의 평균' 과의 비교는 방향조차 정해지지 않은 어림이었다.")
    say("* 퇴화 회차는 널을 **아래로** 끌어내린다(그 폴드 점수가 0 또는 기본 C). 위 표의 수가")
    say("  크면 이 널은 반보수적이고, 작으면 그 걱정이 실측으로 배제된다.")

    OUT.write_text("\n".join(LINES) + "\n", encoding="utf-8")
    print("\n저장 %s" % OUT)
    return 0


if __name__ == "__main__":
    sys.exit(main())
