"""Kaggle 커널 헤더 (genlab v2, 지휘 #33)."""

import os
import subprocess
import os as _os
import sys

# 2026-10-04: Kaggle 이미지의 torch(cu13.0) / torchaudio(cu12.8) CUDA 불일치로 transformers.audio_utils 가
# RuntimeError 를 내고, 그 경로가 vllm import 안에 있다(커널 3개가 2분 안에 ERROR). 오디오는 안 쓰므로 지운다.
subprocess.run([sys.executable, "-m", "pip", "uninstall", "-y", "-q", "torchaudio"], check=False)
#  2026-11-18: 맨 `vllm` 은 최신판을 끌어오는데 그 kernel_warmup 이 minimax_m3 경로에서
#  `import cutlass` 를 해 캐글 이미지에서 ModuleNotFoundError 로 엔진 초기화가 죽는다
#  (10/4 torchaudio 사고와 같은 계열: 환경은 코드와 함께 늙지 않는다).
#  **발견셋 라벨을 만든 RunPod 실행이 vllm 0.31.0 이었으므로 그 버전으로 고정한다** —
#  고장을 피하는 동시에 검증 요구사항(발견셋과 같은 설정)에도 더 가까워진다.
subprocess.run([sys.executable, "-m", "pip", "install", "-q",
                "vllm==" + _os.environ.get("LG_VLLM", "0.31.0")], check=False)
subprocess.run([sys.executable, "-m", "pip", "uninstall", "-y", "-q", "torchaudio"], check=False)
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "pandas", "pyarrow"], check=False)

#  캐글 T4x2 에서는 HF 폴백이 cap 32768 을 못 버틴다(샤딩 없음 · 단일 T4 14.56 GiB OOM 실측).
#  폴백에 세션 시간을 태우면 선별 산출물조차 못 남기므로 **즉시 중단**으로 둔다.
_os.environ.setdefault("LG_NO_HF", "1")
import importlib.util                 # import 하면 그 RuntimeError 가 바로 터지므로 find_spec 으로만 확인
if importlib.util.find_spec("torchaudio") is None:
    print("[env] torchaudio 제거 확인", flush=True)
else:
    print("[env] torchaudio 가 남아 있다 → sys.modules 차단", flush=True)
    sys.modules["torchaudio"] = None

os.environ.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("VLLM_LOGGING_LEVEL", "WARNING")

RUN_MODELS = ["__MODEL__"]
RUN_N = __N__
RUN_K = __K__
RUN_MAX_NEW = __MAXNEW__
RUN_SOURCE = "__SOURCE__"
RUN_MAX_SEQS = __MAXSEQS__
RUN_SCREEN = __SCREEN__
RUN_CAP = __CAP__
RUN_OFFSET = __OFFSET__
#  문제 고정 — `load_pool(n)` 은 n 이 달라지면 같은 pidx 가 다른 문제를 가리키므로(#TEMP-SENS),
#  풀 호출을 전체로 고정한 뒤 여기 적힌 pidx 만 남긴다. None 이면 아무 일도 하지 않는다.
RUN_PIDX = __PIDX__
# 궤적(greedy 1회 + hidden) 은 쓰지 않는다 — 프로브 특징은 로컬 forward 로 뽑고,
# 파일럿2 에서 이 단계가 OOM 10건을 냈다. 라벨 생성에 불필요하므로 끈다.
sys.argv = ["genlab_v2.py", "--out", "/kaggle/working/genlab", "--no-traj"]
