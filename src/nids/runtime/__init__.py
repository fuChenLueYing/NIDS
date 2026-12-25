"""运行时实时检测、流处理与 Web API 子模块导出。"""

from nids.runtime.api import create_app
from nids.runtime.detector import DetectionResult, RealtimeNidsDetector
from nids.runtime.stream import replay_zeek_jsonl, run_live_watcher, tail_zeek_log

__all__ = [
    "DetectionResult",
    "RealtimeNidsDetector",
    "replay_zeek_jsonl",
    "tail_zeek_log",
    "run_live_watcher",
    "create_app",
]
