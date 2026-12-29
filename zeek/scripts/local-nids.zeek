##! =============================================================================
##! NIDS v2.1 (v2.x 引擎系列) - Zeek 站点配置文件 (local-nids.zeek)
##! =============================================================================
##! 部署示例 (Linux / WSL2 / Docker):
##!   zeek -C -i eth0 /opt/nids/zeek/scripts/local-nids.zeek
##! 离线 PCAP 回放示例:
##!   zeek -C -r sample.pcap /opt/nids/zeek/scripts/local-nids.zeek
##! =============================================================================

@load base/frameworks/notice
@load policy/tuning/json-logs
@load policy/protocols/conn/community-id-logging
@load policy/protocols/ssl/validate-certs
@load ./__load__

## 强制全部日志使用 ISO-8601 / Epoch JSON 格式，适配实时流式读取
redef LogAscii::use_json = T;
redef LogAscii::json_timestamps = JSON::TS_EPOCH;

## 忽略网卡硬件校验和卸载导致的丢包告警
redef ignore_checksums = T;

## 缩短日志轮转与缓冲间隔，降低实时检测端到端延迟
redef Log::default_rotation_interval = 1hr;
redef Log::flush_write_buffer_interval = 1sec;
