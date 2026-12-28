"""运行时实时检测、零日保形护栏、TreeSHAP 归因、概念漂移监测与 Web API 子模块导出。"""

from nids.runtime.api import create_app
from nids.runtime.conformal import ConformalDecision, SplitConformalGuardrail
from nids.runtime.detector import DetectionResult, RealtimeNidsDetector
from nids.runtime.drift import AdwinDetector, OnlineDriftMonitor
from nids.runtime.explain import ThreatExplainer
from nids.runtime.stream import replay_zeek_jsonl, run_live_watcher, tail_zeek_log

__all__ = [
    "AdwinDetector",
    "ConformalDecision",
    "SplitConformalGuardrail",
    "OnlineDriftMonitor",
    "ThreatExplainer",
    "DetectionResult",
    "RealtimeNidsDetector",
    "replay_zeek_jsonl",
    "tail_zeek_log",
    "run_live_watcher",
    "create_app",
]
