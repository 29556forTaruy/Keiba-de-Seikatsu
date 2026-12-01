"""LLM作業者 (Claude API と Claude Code CLI).

役割 (config.toml の [workers]):
  news    直前情報の収集 (Web検索)
  predict 統計モデルとデータを読んで印・買い目・見解を書く
  review  予想のセカンドオピニオン (予想とは別の呼び出しで点検する)
"""

from keiba.llm.base import Worker, WorkerError, WorkerResult, make_worker

__all__ = ["Worker", "WorkerError", "WorkerResult", "make_worker"]
