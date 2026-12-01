"""한 브라우저 세션의 업로드·의미 계층·분석 연결을 함께 관리한다."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from .query import Engine
from .semantic import DATASETS, new_catalog


@dataclass
class Workspace:
    imports: dict = field(default_factory=dict)
    catalog: dict = field(default_factory=new_catalog)
    revision: int = 0
    _engine: Engine | None = field(default=None, repr=False)
    _engine_key: tuple | None = field(default=None, repr=False)

    def activate(self):
        return DATASETS.bind(self.catalog)

    def _invalidate(self) -> None:
        if self._engine is not None:
            self._engine.close()
        self._engine = None
        self._engine_key = None
        self.revision += 1

    def put(self, imported) -> None:
        self._invalidate()
        key = imported.dataset.key
        self.imports[key] = imported
        self.catalog[key] = imported.dataset

    def remove(self, key: str) -> None:
        self._invalidate()
        self.imports.pop(key, None)
        if key.startswith("u_"):
            self.catalog.pop(key, None)

    def clear(self) -> None:
        self._invalidate()
        self.imports.clear()
        for key in list(self.catalog):
            if key.startswith("u_"):
                del self.catalog[key]

    def engine(self, db: str | Path) -> Engine:
        key = (str(db), self.revision)
        if self._engine is None or self._engine_key != key:
            extra = {imp.dataset.table: imp.table for imp in self.imports.values()}
            self._engine = Engine(db, extra or None)
            self._engine_key = key
        return self._engine


def clear_user_state(state) -> None:
    """분석 전 미리보기 표·업로드 위젯·보류 질문도 다음 이용자에게 남기지 않는다."""
    workspace = state.get("workspace")
    if workspace is not None:
        workspace.clear()
    for key in list(state):
        if key.startswith(("u_", "fb-", "chat-")) or key in {
            "agent", "agent_key", "pending_q", "chat_q", "llm_probe_at", "focus_answer",
            "_answer_figs",                    # 지난 답 차트 캐시: 다음 이용자에게 이전 결과가 남지 않게
        }:
            del state[key]
    state["chats"] = [{"id": 1, "history": []}]
    state["cur_chat"] = 1
    state["nav"] = "질문하기"
