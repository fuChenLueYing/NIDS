##! NIDS v2.1 (v2.x 引擎系列) Zeek 套件入口脚本
##! 用法: zeek -r capture.pcap ./zeek/scripts
##! 或在 local.zeek 中 @load nids-features

@load base/protocols/conn
@load base/protocols/dns
@load base/protocols/http
@load base/protocols/ssl
@load policy/tuning/json-logs
@load policy/protocols/conn/community-id-logging

@load ./nids_features
