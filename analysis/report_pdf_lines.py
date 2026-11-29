r"""PDF 여백에 **실제로 찍힌** lineno 줄 번호 → 그 줄의 본문을 뽑는다.

왜 필요한가. 응답 노트의 `L###` 은 `.aux` 의 `\linelabel` 에서 나오는데, aux 값은
라벨을 붙인 위치 때문에 **여백 번호와 1 어긋날 수 있다**(그래서 `response_note_lines.py`
가 −1 보정을 하고 있다). 심사자는 여백 번호를 보므로, 보정이 맞는지 **PDF 쪽에서 직접**
확인해야 한다. 이 스크립트가 그 대조표를 만든다 — 줄 번호와 **그 줄의 첫 단어**.

읽는 법: 내용 스트림을 풀어 텍스트 보여주기 연산자마다 (x, y) 를 기록한다.
`lineno` 는 줄 번호를 **왼쪽 여백**(본문보다 작은 x)에 같은 베이스라인(y)으로 찍으므로,
  (a) 숫자만으로 된 항목을 모으고 (b) x 가 같은 열끼리 묶어 **증가 수열이 가장 긴 열**을
여백 열로 고른다 (본문 안의 숫자는 그 열에 모이지 않는다) (c) 같은 y 의 오른쪽 항목을
x 순으로 이어 그 줄의 본문으로 읽는다.

쓰는 법:
  python analysis/report_pdf_lines.py <pdf> [--lines 248-252] [--json out.json]
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import zlib
from pathlib import Path

BS = chr(92)

#  이 문서 부분집합 폰트에서 증거로 확인된 합자 코드 (pdfctx.py 와 같은 매핑)
LIG = {0x02: "fi", 0x03: "fl", 0x0B: "ff", 0x0C: "fi", 0x0D: "fl", 0x0E: "ffi", 0x0F: "ffl"}
ESC = {"n": "\n", "r": "\r", "t": "\t", "b": "\b", "f": "\f", "(": "(", ")": ")", BS: BS}


def unescape(raw: bytes) -> str:
    out, i, n = [], 0, len(raw)
    while i < n:
        c = raw[i:i + 1].decode("latin-1")
        if c == BS and i + 1 < n:
            nxt = raw[i + 1:i + 2].decode("latin-1")
            if nxt in "01234567":
                j = i + 1
                while j < n and j < i + 4 and raw[j:j + 1].decode("latin-1") in "01234567":
                    j += 1
                out.append(chr(int(raw[i + 1:j], 8)))
                i = j
                continue
            out.append(ESC.get(nxt, nxt))
            i += 2
            continue
        out.append(c)
        i += 1
    return "".join(LIG.get(ord(ch), ch) for ch in "".join(out))


def streams(pdf: bytes) -> list[bytes]:
    """압축을 풀 수 있는 모든 스트림. 페이지 객체를 따라가지 않아도 되는 이유:
    줄 번호가 문서 전체에서 유일하므로 스트림 순서만 알면 된다."""
    out = []
    for m in re.finditer(rb"stream\r?\n", pdf):
        end = pdf.find(b"endstream", m.end())
        if end < 0:
            continue
        body = pdf[m.end():end]
        try:
            out.append(zlib.decompress(body))
        except Exception:
            pass
    return out


TOK = re.compile(rb"""
      (?P<str>\((?:[^()\\]|\\.|\((?:[^()\\]|\\.)*\))*\))
    | (?P<hex><[0-9A-Fa-f\s]*>)
    | (?P<num>[-+]?[0-9]*\.?[0-9]+)
    | (?P<name>/[^\s/\[\]<>(){}]*)
    | (?P<arr>[\[\]])
    | (?P<op>[A-Za-z'"*][A-Za-z0-9'"*]*)
""", re.X)


def items(stream: bytes, page: int) -> list[tuple[int, float, float, str]]:
    """(page, x, y, text) — 텍스트 보여주기 연산마다 시작 위치."""
    out: list[tuple[int, float, float, str]] = []
    stack: list = []
    tx = ty = 0.0        # 현재 텍스트 행렬 이동분
    lx = ly = 0.0        # 줄 시작(텍스트 줄 행렬)
    leading = 0.0
    in_arr = False
    arr: list[str] = []
    for m in TOK.finditer(stream):
        kind = m.lastgroup
        tokv = m.group()
        if kind == "arr":
            if tokv == b"[":
                in_arr, arr = True, []
            else:
                in_arr = False
                stack.append("".join(arr))
            continue
        if kind == "str":
            s = unescape(tokv[1:-1])
            if in_arr:
                arr.append(s)
            else:
                stack.append(s)
            continue
        if kind == "hex":
            h = re.sub(rb"\s", b"", tokv[1:-1])
            try:
                s = unescape(bytes.fromhex(h.decode("latin-1")))
            except Exception:
                s = ""
            (arr.append(s) if in_arr else stack.append(s))
            continue
        if kind == "num":
            v = float(tokv)
            #  TJ 배열 안의 수는 커닝이다. 낱말 사이는 −250 / −374 처럼 크고, 글자 사이
            #  미세 조정은 +4 ~ +24 다(실측: `(and)-250(our)` vs `(or)17(g)5(anisers')`).
            #  그래서 −100 보다 큰 음수 이동만 공백으로 읽는다.
            (arr.append(" " if v <= -100 else "") if in_arr else stack.append(v))
            continue
        if kind == "name":
            stack.append(tokv.decode("latin-1"))
            continue
        op = tokv.decode("latin-1")
        if op == "BT":
            tx = ty = lx = ly = 0.0
        elif op == "Tm" and len(stack) >= 6:
            nums = [v for v in stack[-6:] if isinstance(v, float)]
            if len(nums) == 6:
                lx, ly = nums[4], nums[5]
                tx, ty = lx, ly
        elif op in ("Td", "TD") and len(stack) >= 2:
            a, b = stack[-2], stack[-1]
            if isinstance(a, float) and isinstance(b, float):
                if op == "TD":
                    leading = -b
                lx, ly = lx + a, ly + b
                tx, ty = lx, ly
        elif op == "TL" and stack and isinstance(stack[-1], float):
            leading = stack[-1]
        elif op == "T*":
            lx, ly = lx, ly - leading
            tx, ty = lx, ly
        elif op in ("Tj", "TJ", "'", '"'):
            if op in ("'", '"'):
                lx, ly = lx, ly - leading
                tx, ty = lx, ly
            s = ""
            for v in reversed(stack):
                if isinstance(v, str) and not v.startswith("/"):
                    s = v
                    break
            if s.strip():
                out.append((page, round(tx, 1), round(ty, 1), s))
        if op not in ("Tf",):
            stack = []
        else:
            stack = []
    return out


def line_map(pdf_path: Path) -> dict[int, str]:
    pdf = pdf_path.read_bytes()
    all_items: list[tuple[int, float, float, str]] = []
    for i, st in enumerate(streams(pdf)):
        if b"BT" in st:
            all_items.extend(items(st, i))

    #  (b) 본문 왼쪽 끝보다 **더 왼쪽**에 있는 숫자 항목만 여백 번호다.
    #     한 열로 묶으면 안 된다 — lineno 는 번호를 오른쪽 맞춤으로 찍어서 두 자리(x≈19)와
    #     세 자리(x≈16)가 **다른 x** 에 온다. 첫 구현이 가장 긴 열만 골라 L100 미만을 전부
    #     놓쳤다(실측: 찾은 범위가 100~612 로 시작해 L28·L61 이 '없음' 이었다).
    xs = [x for _, x, _, _ in all_items]
    body_x = max(set(xs), key=xs.count)          # 가장 흔한 x = 본문 왼쪽 끝
    marg: list[tuple[int, float, float, int]] = []
    for pg, x, y, s in all_items:
        t = s.strip()
        if re.fullmatch(r"\d{1,4}", t) and x < body_x - 5:
            marg.append((pg, x, y, int(t)))
    run = sum(1 for a, b in zip(marg, marg[1:]) if b[3] == a[3] + 1)
    if run < 50:
        sys.exit("여백 줄번호를 못 찾았다 (본문 x=%.1f · 최장 증가 런 %d)" % (body_x, run))

    #  (c) 같은 y 의 오른쪽 텍스트를 이어 붙인다
    out: dict[int, str] = {}
    for pg, x, y, n in marg:
        same = [(xx, s) for p2, xx, yy, s in all_items
                if p2 == pg and abs(yy - y) <= 1.5 and xx > x + 2]
        txt = " ".join(s for _, s in sorted(same))
        txt = re.sub(r"\s+", " ", txt).strip()
        if txt:
            out[n] = txt
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("pdf")
    ap.add_argument("--lines", default="", help="예: 248-252,378")
    ap.add_argument("--json", default="")
    ap.add_argument("--first-word", action="store_true", help="첫 단어만 보여준다")
    a = ap.parse_args()

    mp = line_map(Path(a.pdf))
    print("여백 줄번호 %d개 (%d ~ %d)" % (len(mp), min(mp), max(mp)))

    want: list[int] = []
    for part in a.lines.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            lo, hi = part.split("-")
            want.extend(range(int(lo), int(hi) + 1))
        else:
            want.append(int(part))
    for n in want:
        s = mp.get(n, "(없음)")
        if a.first_word:
            s = s.split(" ")[0]
        print("L%-4d %s" % (n, s))
    if a.json:
        Path(a.json).write_text(json.dumps(mp, ensure_ascii=False, indent=0), encoding="utf-8")
        print("저장:", a.json)
    return 0


if __name__ == "__main__":
    sys.exit(main())
