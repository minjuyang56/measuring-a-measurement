r"""카메라레디 산출물을 한 곳에서 만든다 — 복사본이 낡는 사고를 막는다.

왜 필요한가. `reports/aimo_interp_report.{tex,pdf}` 가 정본인데, 지시의 산출물 1번이
`paper/` 아래 PDF 를 요구해서 복사본을 뒀다. 그 복사본이 **본문 수정 뒤 자동으로 낡는다** —
실제로 20:08 복사본이 그날 들어간 커밋 세 개(부록 H 오명칭 · 표 1 캡션 · 초록 재작성)를
빠뜨린 채 남아 있었다. 잘못 제출하면 되돌릴 수 없으므로 복사·압축을 스크립트로 고정한다.

하는 일 셋:
  1. `paper/camera_ready_aimo44.{tex,pdf}` 를 정본에서 다시 복사하고 **sha256 이 같은지 확인**.
  2. `dist/camera_ready_aimo44_overleaf.zip` 을 만든다 (tex + README).
     **익명 심사판 `dist/aimo_interp_report_overleaf.zip` 은 건드리지 않는다** — 그쪽은
     `Anonymous Author(s)` · 5쪽 규칙 · TODO 1개가 든 다른 문서이고, 기록으로 남겨야 한다.
  3. 정본이 카메라레디인지 **게이트로 확인**: 저자명이 들어갔는지 · `\TODO` 가 0인지 ·
     공개 저장소 URL 이 있는지. 하나라도 어긋나면 멈춘다(익명판을 카메라레디로 포장하는 사고 방지).
"""
from __future__ import annotations

import hashlib
import shutil
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC_TEX = ROOT / "reports" / "aimo_interp_report.tex"
SRC_PDF = ROOT / "reports" / "aimo_interp_report.pdf"
DST_TEX = ROOT / "paper" / "camera_ready_aimo44.tex"
DST_PDF = ROOT / "paper" / "camera_ready_aimo44.pdf"
ZIP = ROOT / "dist" / "camera_ready_aimo44_overleaf.zip"

README = """AIMO Interp Challenge — OpenReview submission #44, CAMERA-READY (de-anonymised)
================================================================================
1. Upload aimo_interp_report.tex to a new Overleaf project.
2. For the NeurIPS workshop style add neurips_2026.sty and swap the two [NEURIPS] lines
   marked near the top of the file.
3. pdfLaTeX. The bibliography is inline — no .bib needed.

PAGE BUDGET (camera-ready): the 6-page limit covers the abstract and Sections 1-7 only.
Limitations, the AI-usage statement, references and the appendices are excluded.
As built with the fallback preamble: counted region 6 pages, whole PDF 14 pages.
After adding neurips_2026.sty, re-run analysis/report_pagecount.py and confirm 6 pages —
the style changes margins and can change pagination. That is the last gate before submitting.

NOT anonymous: the author line reads "Minju Yang" and the code link is the public repository.
This bundle is NOT the anonymous review version — that one is
dist/aimo_interp_report_overleaf.zip (Anonymous Author(s), 5-page rule), kept for the record.

Checks run by analysis/build_camera_ready_bundle.py: author present, zero \\TODO placeholders,
public repository URL present, and paper/ copies byte-identical to reports/.
"""


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def gate(tex: str) -> None:
    if "Minju Yang" not in tex:
        raise SystemExit("게이트 실패: 저자명이 없다 — 익명판을 카메라레디로 포장하려는 것 아닌가")
    # 주석 줄은 세지 않는다 — 머리말이 `\TODO{}` 규약을 설명한다.
    # (`\newcommand{\TODO}[1]` 은 `\TODO{` 가 아니라 `\TODO}` 라 애초에 안 걸린다.)
    # report_pagecount.py 와 같은 규칙이다.
    todo = sum(ln.count(chr(92) + "TODO{") for ln in tex.splitlines()
               if not ln.lstrip().startswith("%"))
    if todo:
        raise SystemExit("게이트 실패: 남은 자리표시 %d개" % todo)
    # URL 에 줄바꿈 허용자(`\allowbreak`)가 박혀 있다(넘침 수정 때 넣었다) → 정규화 후 검사.
    flat = tex.replace(chr(92) + "allowbreak", "").replace(" ", "").replace("\n", "")
    if "minjuyang56/measuring-a-measurement" not in flat:
        raise SystemExit("게이트 실패: 공개 저장소 URL 이 없다")


def main() -> int:
    for p in (SRC_TEX, SRC_PDF):
        if not p.exists():
            raise SystemExit("정본이 없다: %s" % p)
    tex = SRC_TEX.read_text(encoding="utf-8")
    gate(tex)

    DST_TEX.parent.mkdir(parents=True, exist_ok=True)
    ZIP.parent.mkdir(parents=True, exist_ok=True)
    stale = []
    for src, dst in ((SRC_TEX, DST_TEX), (SRC_PDF, DST_PDF)):
        before = sha(dst) if dst.exists() else None
        shutil.copy2(src, dst)
        if before is not None and before != sha(dst):
            stale.append(dst.name)
        if sha(src) != sha(dst):
            raise SystemExit("복사 검증 실패: %s" % dst)

    with zipfile.ZipFile(ZIP, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("aimo_interp_report.tex", tex)
        z.writestr("READ_ME_FIRST.txt", README)

    print("정본      %s  sha256 %s" % (SRC_PDF.relative_to(ROOT), sha(SRC_PDF)[:16]))
    print("          %s  sha256 %s" % (SRC_TEX.relative_to(ROOT), sha(SRC_TEX)[:16]))
    print("복사본    %s · %s — 정본과 바이트 동일 확인"
          % (DST_TEX.relative_to(ROOT), DST_PDF.relative_to(ROOT)))
    if stale:
        print("          (갱신됨: %s — 전 복사본이 낡아 있었다)" % ", ".join(stale))
    print("Overleaf  %s  %d B  sha256 %s"
          % (ZIP.relative_to(ROOT), ZIP.stat().st_size, sha(ZIP)[:16]))
    print("          익명 심사판 dist/aimo_interp_report_overleaf.zip 은 건드리지 않았다")
    return 0


if __name__ == "__main__":
    sys.exit(main())
