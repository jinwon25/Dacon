"""제주 데이터 분석 AI Agent."""
import os
from pathlib import Path

__version__ = "0.1.0"


def _load_dotenv(path: Path) -> None:
    """프로젝트 폴더의 .env를 읽어 환경변수로 넣는다(추가 설치 없이).

    센터 운영자가 API 키·모델을 파일 하나로 설정하도록 한다(공식 Q&A Q05: 키 설정 방법 제공 권장).
    이미 설정된 환경변수는 덮어쓰지 않는다. 형식: KEY=VALUE, '#'으로 시작하는 줄은 주석.
    """
    try:
        lines = path.read_text(encoding="utf-8-sig").splitlines()
    except OSError:
        return
    for line in lines:
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, val = line.split("=", 1)
        key, val = key.strip(), val.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = val


# 테스트 중에는 개발자 PC의 .env가 결과를 바꾸지 않도록 건너뛴다
if not os.getenv("JEJU_SKIP_DOTENV"):
    _load_dotenv(Path(os.getenv("JEJU_ENV_FILE", str(Path(__file__).resolve().parents[2] / ".env"))))
