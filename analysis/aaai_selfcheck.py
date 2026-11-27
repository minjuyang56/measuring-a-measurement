"""자체 점검 — 논문의 주장마다 (근거 숫자, 그 숫자가 있어야 하는 결과 파일) 을 적어 두고
**그 파일 안에** 그 숫자가 있는지 확인한다.

`report_numbers_check.py` 는 숫자가 `experiments/results/` **어딘가**에 있는지만 본다.
그건 날조는 잡지만 "엉뚱한 실험의 숫자를 가져다 붙인 것" 은 못 잡는다. 이 스크립트는
주장 ↔ 숫자 ↔ 파일을 1:1 로 묶어 **지정한 파일에서** 찾는다.

CLAIMS 의 주장 문구는 사람이 쓴 것이다(판단이므로). 기계가 확인하는 것은 숫자와 파일이다.

실행: .venv/Scripts/python.exe analysis/aaai_selfcheck.py
출력: results/SELFCHECK.md   (종료코드 1 = 실패 항목 있음)
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
R = ROOT / "experiments/results"
OUT = ROOT / "results/SELFCHECK.md"

#  (논문 절, 주장, 근거 숫자들, 그 숫자가 있어야 하는 파일)
CLAIMS = [
    ("§3(i)", "라벨 해상도는 1/k 이고 k=8 이면 md 격자가 0.125 다",
     ["0.125"], "aaai_stability_report.txt"),
    ("§3(i)", "주최측 라벨 격자는 0.01 = 약 100샘플 → 우리보다 12배 세밀",
     ["0.01"], "org_label_rule.txt"),
    ("§3(ii)", "독립 실행 두 번의 라벨 일치: k=8 94.1%(16/17) · k=4 73.7%(14/19)",
     ["94.1", "73.7", "16/17", "14/19"], "aaai/label_repro.txt"),
    ("§3(iii)", "시험지 A 에서 길이 단독 AUC 0.671",
     ["0.671"], "aaai_probe_report.txt"),
    ("§3(iii)", "같은 30문제에서 길이 AUC 가 k=8 0.668 · k=4 0.394 로 부호 반전, 라벨 일치 23/30",
     ["0.668", "0.394", "23/30"], "aaai/length_sign.txt"),
    ("§4", "M3 계측 게이트: 잔차화 뒤 특징-길이 최대 상관 0.0000",
     ["0.0000"], "aaai_probe_report.txt"),
    ("§4", "M3 가 ρ(점수,길이) 를 −0.402 에서 +0.069 로 옮긴다",
     ["-0.402", "+0.069"], "aaai_probe_report.txt"),
    ("§5.1", "전이 AUC: B0 0.6282 · M1 0.6218 · M2 0.6359 · M3 0.5449 · M5 0.5269",
     ["0.6282", "0.6218", "0.6359", "0.5449", "0.5269"], "aaai_probe_report.txt"),
    ("§5.1", "자체 CV: B0 0.8364 · M2 0.8404",
     ["0.8364", "0.8404"], "aaai_probe_report.txt"),
    ("§5.1", "B0 모델별 부트스트랩 구간 (0.665 / 0.650 / 0.569)",
     ["0.665", "0.650", "0.569"], "aaai_probe_report.txt"),
    ("§5.2", "해상도를 내리면 B0 이 0.628 에서 0.606 으로 내려간다",
     ["0.628", "0.606"], "aaai_stability_report.txt"),
    ("§5.2", "k'=2 에서 라벨 불일치 5.3% · 16.6% · 2.2%",
     ["5.3%", "16.6%", "2.2%"], "aaai_stability_report.txt"),
    ("§5.2", "짝 비교: M1 +0.0122 / −0.0064 · M2 +0.0078~+0.0109 · M3 −0.0751~−0.0858",
     ["+0.0122", "-0.0064", "+0.0078", "+0.0109", "-0.0751", "-0.0858"],
     "aaai_stability_paired.txt"),
    ("§5.3", "심은 신호: 잠재값=길이면 M3 가 0.963 -> 0.540",
     ["0.963", "0.540"], "aaai_planted_report.txt"),
    ("§5.3", "심은 신호: 잠재값 무상관이면 M3 가 0.967 -> 0.964 로 보존",
     ["0.967", "0.964"], "aaai_planted_report.txt"),
    ("§5.4", "희소 방향(좌표축)은 σ=20 에서도 0.52 근처",
     ["0.523"], "aaai_planted_report.txt"),
    ("§5.4", "PCA 24 가 희소 방향을 남기는 비율 0.005~0.008 (= NPC/d 우연 수준)",
     ["0.005", "0.008"], "aaai_planted_report.txt"),
    ("§5.4", "조밀 방향은 0.646~0.728 로 남는다",
     ["0.646", "0.728"], "aaai_planted_report.txt"),
    ("§7", "팔 C 가 M2 에 불리: 실제 라벨의 클래스 안 가중치 퍼짐 3.8~4.8배",
     ["3.8", "4.8"], "aaai_planted_report.txt"),
    ("게이트", "학습셋과 시험지 A 의 문제 겹침 0 · G1~G4 통과",
     ["겹침 0"], "aaai_probe_report.txt"),
]

#  근거 파일이 없으면 주장 자체가 성립하지 않는 것들
NEED_FILES = sorted({c[3] for c in CLAIMS})


def main():
    L, bad = [], []

    def say(s=""):
        print(s, flush=True)
        L.append(s)

    say("# 자체 점검 — 주장 ↔ 숫자 ↔ 결과 파일")
    say()
    say("생성: `analysis/aaai_selfcheck.py`. 기계가 확인하는 것은 **그 숫자가 그 파일에**")
    say("있는지다(전역 검색이 아니라 지정 파일). 주장 문구는 사람이 쓴 것이다.")
    say()

    #  파일 존재
    say("## 근거 파일")
    say()
    say("| 파일 | 있음 | 크기 |")
    say("|---|---|---:|")
    txt = {}
    for f in NEED_FILES:
        p = R / f
        ok = p.is_file()
        if ok:
            txt[f] = p.read_text(encoding="utf-8", errors="replace")
        else:
            bad.append("파일 없음: %s" % f)
        say("| `%s` | %s | %s |" % (f, "O" if ok else "**X**",
                                    ("%.1f kB" % (p.stat().st_size / 1024)) if ok else "—"))
    say()

    #  주장별
    say("## 주장별 확인")
    say()
    say("| 절 | 주장 | 근거 숫자 | 파일 | 결과 |")
    say("|---|---|---|---|---|")
    for sec, claim, nums, f in CLAIMS:
        t = txt.get(f)
        if t is None:
            say("| %s | %s | %s | `%s` | **파일 없음** |"
                % (sec, claim, ", ".join(nums), f))
            continue
        miss = []
        for v in nums:
            #  부호 표기 차이(+0.0122 vs 0.0122) 와 음수 기호(− vs -) 를 모두 시도
            cands = {v, v.lstrip("+"), v.replace("-", "−"), v.replace("−", "-")}
            if not any(c in t for c in cands):
                miss.append(v)
        if miss:
            bad.append("%s %s — %s 에서 못 찾음: %s" % (sec, claim[:40], f, miss))
            say("| %s | %s | %s | `%s` | **못 찾음: %s** |"
                % (sec, claim, ", ".join(nums), f, ", ".join(miss)))
        else:
            say("| %s | %s | %s | `%s` | O |" % (sec, claim, ", ".join(nums), f))
    say()

    #  논문 전체 숫자 검증 결과도 같이 적는다
    nc = R / "aaai_paper_numbers_strict.txt"
    if nc.is_file():
        head = [ln for ln in nc.read_text(encoding="utf-8").splitlines()
                if "확인됨" in ln or "뽑은 서로 다른" in ln]
        say("## 논문 전체 숫자 (별도 검사기, 화이트리스트 없이)")
        say()
        for ln in head:
            say("* %s" % ln.strip())
        say()
        say("출처 `experiments/results/aaai_paper_numbers_strict.txt`")
        say("(`analysis/report_numbers_check.py --tex paper/main.tex`)")
        say()

    say("## 판정")
    say()
    if bad:
        say("**실패 %d건** — 아래를 고치기 전에는 제출하지 않는다." % len(bad))
        say()
        for b in bad:
            say("* %s" % b)
    else:
        say("**전 항목 통과.** 논문의 주장마다 근거 숫자가 지정된 결과 파일 안에 있다.")
    say()
    say("이 검사가 보장하지 **않는** 것: 그 실험 설계가 그 주장에 적절한가 (사람 판단) ·")
    say("사전등록 시점이 맞는가 (`prereg/` 와 git 로그로 확인) · 숫자의 통계적 유의성.")

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n[기록] %s" % OUT)
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
