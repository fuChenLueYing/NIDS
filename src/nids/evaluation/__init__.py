"""可审计、可复现的同源测试集基准评估与实战压力测试子模块。"""

from nids.evaluation.benchmark import (
    benchmark_stage0_and_treeshap_latency,
    compute_bundle_sha256,
    run_full_benchmark_suite,
    run_leave_one_attack_out_zeroday_eval,
    run_production_stress_suite,
)

__all__ = [
    "compute_bundle_sha256",
    "benchmark_stage0_and_treeshap_latency",
    "run_production_stress_suite",
    "run_leave_one_attack_out_zeroday_eval",
    "run_full_benchmark_suite",
]
