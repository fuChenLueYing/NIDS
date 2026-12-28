##! =============================================================================
##! NIDS v2.0 - Zeek 6/7/8 现代全加密流量与无身份归纳主机图谱实时采集脚本
##! =============================================================================
##! 核心能力：
##!   1. 采用现代 Zeek 6/7/8 命名空间与 Log Framework，直接输出结构化 JSONL (`nids_features.log`)
##!   2. 覆盖 L3/L4 基础流统计、TCP 握手 RTT/SYN-ACK 时延、双向对称性与 TCP 标志历史解析
##!   3. 深度适配 TLS 1.3 / QUIC (HTTP/3) / DoH 加密网络：原生采集 JA4 / JA4S 风格握手指纹与 SNI 熵
##!   4. 原生 O(1) `&create_expire` 滑动窗口：计算 2s 突发错误率与 10s 无身份归纳主机图谱（源出度 + 目的入度）
##! =============================================================================

@load base/protocols/conn
@load base/protocols/dns
@load base/protocols/http
@load base/protocols/ssl
@load base/utils/strings

module NIDSFeatures;

export {
    ## 注册自定义 NIDS 特征日志流，默认写入 nids_features.log (JSON 格式)
    redef enum Log::ID += { LOG };

    ## 滑动时间窗口长度（短窗 2s 捕获突发 DDoS/扫描，长窗 10s 构建无身份归纳主机图谱）
    const short_window: interval = 2sec &redef;
    const long_window: interval = 10sec &redef;

    ## 结构化流特征记录（直接与 C++20 聚合器及 Python 76 维零碰撞 Canonical Schema 对齐）
    type Info: record {
        ## 基础标识与五元组
        ts: time &log;
        uid: string &log;
        community_id: string &log &optional;
        orig_h: addr &log;
        orig_p: port &log;
        resp_h: addr &log;
        resp_p: port &log;
        proto: transport_proto &log;
        service: string &log &default="unknown";
        conn_state: string &log &default="OTH";
        history: string &log &default="";

        ## 流量规模与双向不对称特征
        duration: double &log &default=0.0;
        orig_bytes: count &log &default=0;
        resp_bytes: count &log &default=0;
        orig_ip_bytes: count &log &default=0;
        resp_ip_bytes: count &log &default=0;
        orig_pkts: count &log &default=0;
        resp_pkts: count &log &default=0;
        missed_bytes: count &log &default=0;
        local_orig: bool &log &default=F;
        local_resp: bool &log &default=F;

        ## TCP 握手动力学时延（毫秒；非 TCP 或未观测到完整握手时为 -1.0，由聚合器映射为 NaN）
        tcp_rtt_ms: double &log &default=-1.0;
        tcp_synack_ms: double &log &default=-1.0;

        ## L7 应用层与现代加密流量上下文（TLS 1.3 / JA4 / JA4S / QUIC / DoH / DNS / HTTP）
        tls_present: bool &log &default=F;
        tls_version: string &log &default="";
        tls_sni_len: count &log &default=0;
        tls_sni_entropy: double &log &default=0.0;
        tls_established: bool &log &default=F;
        ja4: string &log &default="";
        ja4s: string &log &default="";
        quic_present: bool &log &default=F;
        doh_suspect: bool &log &default=F;

        dns_present: bool &log &default=F;
        dns_qtype: count &log &default=0;
        dns_rcode: count &log &default=0;
        dns_query_len: count &log &default=0;
        dns_query_entropy: double &log &default=0.0;
        dns_answer_cnt: count &log &default=0;
        dns_rejected: bool &log &default=F;

        http_present: bool &log &default=F;
        http_method: string &log &default="";
        http_status_code: count &log &default=0;
        http_uri_len: count &log &default=0;
        http_uri_entropy: double &log &default=0.0;
        http_req_body_len: count &log &default=0;
        http_resp_body_len: count &log &default=0;
        http_suspicious_uri: bool &log &default=F;

        ## Zeek 侧原生 O(1) 滑动时间窗与无身份归纳主机图谱统计
        win2s_dst_conn_cnt: count &log &default=0;
        win2s_dst_syn_err_cnt: count &log &default=0;
        win2s_dst_rej_err_cnt: count &log &default=0;
        win2s_src_conn_cnt: count &log &default=0;
        win2s_src_uniq_dport_cnt: count &log &default=0;
        win10s_dst_conn_cnt: count &log &default=0;
        win10s_src_uniq_dst_cnt: count &log &default=0;
        win10s_dst_uniq_src_cnt: count &log &default=0;
    };

    ## 日志过滤回调钩子（便于用户二次扩展）
    global log_nids_features: event(rec: Info);
}

## 连接级 L7 与握手动力学扩展上下文（挂载在 connection 记录上，随连接销毁自动回收）
type ConnL7State: record {
    syn_ts: double &default=-1.0;
    synack_ts: double &default=-1.0;
    tcp_synack_ms: double &default=-1.0;
    tcp_rtt_ms: double &default=-1.0;

    tls_present: bool &default=F;
    tls_version: string &default="";
    tls_client_ver_code: string &default="00";
    tls_sni_len: count &default=0;
    tls_sni_entropy: double &default=0.0;
    tls_established: bool &default=F;
    tls_has_sni: bool &default=F;
    tls_cipher_cnt: count &default=0;
    tls_sorted_cipher_cnt: count &default=0;
    tls_ext_cnt: count &default=0;
    tls_ciphers_sig: string &default="";
    tls_server_cipher: count &default=0;
    ja4: string &default="";
    ja4s: string &default="";
    quic_present: bool &default=F;
    doh_suspect: bool &default=F;

    dns_present: bool &default=F;
    dns_qtype: count &default=0;
    dns_rcode: count &default=0;
    dns_query_len: count &default=0;
    dns_query_entropy: double &default=0.0;
    dns_answer_cnt: count &default=0;
    dns_rejected: bool &default=F;

    http_present: bool &default=F;
    http_method: string &default="";
    http_status_code: count &default=0;
    http_uri_len: count &default=0;
    http_uri_entropy: double &default=0.0;
    http_req_body_len: count &default=0;
    http_resp_body_len: count &default=0;
    http_suspicious_uri: bool &default=F;
};

redef record connection += {
    nids_l7: ConnL7State &optional;
};

## 目的主机 2s 窗口统计结构
type DstWinStats: record {
    conn_cnt: count &default=0;
    syn_err_cnt: count &default=0;
    rej_err_cnt: count &default=0;
};

## 源主机 2s 行为统计结构（识别端口扫描、主机扫描、僵尸网络扩散）
type SrcWinStats: record {
    conn_cnt: count &default=0;
    dports: set[port] &default=set();
};

## 自动过期内存受控滑动窗口表（O(1) 查找与更新，构建无 IP 泄漏归纳图谱度数）
global dst_win_2s: table[addr] of DstWinStats &create_expire=short_window;
global dst_win_10s: table[addr] of count &default=0 &create_expire=long_window;
global dst_in_deg_10s: table[addr] of set[addr] &create_expire=long_window;
global src_win_2s: table[addr] of SrcWinStats &create_expire=short_window;
global src_out_deg_10s: table[addr] of set[addr] &create_expire=long_window;

## 常见 Web 注入/路径遍历特征模式（辅助 WebAttack 维度信号）
const suspicious_uri_pattern: pattern = /(\.\.\/|union[+%20]+select|<script|cmd=|\/etc\/passwd|sleep\(|benchmark\(|xp_cmdshell)/i;

## 常见 DNS-over-HTTPS (DoH) 路径或知名公共解析域名模式（用于识别隐蔽加密 DNS 隧道/C2）
const doh_uri_pattern: pattern = /(\/dns-query|\/resolve\?name=|application\/dns-message)/i;
const doh_sni_pattern: pattern = /(dns\.google|cloudflare-dns\.com|dns\.quad9\.net|doh\.opendns\.com|mozilla\.cloudflare-dns\.com)/i;

## 辅助函数：确保连接已初始化 L7 状态记录
function ensure_l7_state(c: connection): ConnL7State
    {
    if ( ! c?$nids_l7 )
        c$nids_l7 = ConnL7State();
    return c$nids_l7;
    }

## 辅助函数：计算字符串香农熵（用于检测 DGA 域名、DNS 隧道、加密/混淆载荷）
function safe_entropy(s: string): double
    {
    if ( |s| == 0 )
        return 0.0;
    local res = find_entropy(s);
    return res$entropy;
    }

## 辅助函数：将 TLS 版本号映射为 JA4 风格两位代号
function tls_ver_code(ver: count): string
    {
    if ( ver == 0x0304 ) return "13";
    if ( ver == 0x0303 ) return "12";
    if ( ver == 0x0302 ) return "11";
    if ( ver == 0x0301 ) return "10";
    return "00";
    }

## 辅助函数：判断连接状态是否属于 SYN 异常或连接拒绝
function is_syn_error(state: string): bool
    {
    return state == "S0" || state == "S1" || state == "S2" || state == "S3" || state == "SH";
    }

function is_rej_error(state: string): bool
    {
    return state == "REJ" || state == "RSTO" || state == "RSTR" || state == "RSTOS0" || state == "RSTRH";
    }

## Zeek 初始化：注册 JSON 日志流
event zeek_init() &priority=5
    {
    Log::create_stream(NIDSFeatures::LOG, [
        $columns=Info,
        $ev=log_nids_features,
        $path="nids_features"
    ]);
    }

## 捕获 TCP 三次握手精确时延（SYN -> SYN-ACK 与完整 RTT，毫秒级）
event connection_SYN_packet(c: connection, pkt: SYN_packet)
    {
    local st = ensure_l7_state(c);
    local now_sec = time_to_double(network_time());
    if ( pkt$is_orig && st$syn_ts < 0.0 )
        st$syn_ts = now_sec;
    else if ( ! pkt$is_orig && st$syn_ts >= 0.0 && st$synack_ts < 0.0 )
        {
        st$synack_ts = now_sec;
        st$tcp_synack_ms = (now_sec - st$syn_ts) * 1000.0;
        if ( st$tcp_synack_ms < 0.0 )
            st$tcp_synack_ms = 0.0;
        }
    }

event connection_established(c: connection)
    {
    if ( ! c?$nids_l7 )
        return;
    local st = c$nids_l7;
    if ( st$syn_ts >= 0.0 && st$tcp_rtt_ms < 0.0 )
        {
        local now_sec = time_to_double(network_time());
        st$tcp_rtt_ms = (now_sec - st$syn_ts) * 1000.0;
        if ( st$tcp_rtt_ms < 0.0 )
            st$tcp_rtt_ms = 0.0;
        }
    }

## 捕获 TLS 1.3 / SSL 握手与 JA4 风格客户端指纹特征（抗 Chrome 扩展乱序）
event ssl_client_hello(c: connection, version: count, record_version: count,
                       possible_ts: time, client_random: string, session_id: string,
                       ciphers: index_vec, comp_methods: index_vec)
    {
    local st = ensure_l7_state(c);
    st$tls_present = T;
    st$tls_cipher_cnt = |ciphers|;
    if ( c?$ssl && c$ssl?$version )
        st$tls_version = c$ssl$version;

    ## 排序非 GREASE 加密套件构造顺序无关的 JA4 摘要片段
    local sorted_ciphers: vector of count = vector();
    for ( idx in ciphers )
        {
        local cid = ciphers[idx];
        ## 过滤 RFC 8701 GREASE 值（0x?a?a）
        if ( (cid & 0x0f0f) != 0x0a0a )
            sorted_ciphers += cid;
        }
    sort(sorted_ciphers);
    local cipher_buf = "";
    for ( k in sorted_ciphers )
        cipher_buf += fmt("%04x,", sorted_ciphers[k]);
    st$tls_ciphers_sig = sha256_hash(cipher_buf)[0:12];
    st$tls_client_ver_code = tls_ver_code(version);
    st$tls_sorted_cipher_cnt = |sorted_ciphers|;
    }

event ssl_extension(c: connection, is_client: bool, code: count, val: string)
    {
    if ( ! is_client )
        return;
    local st = ensure_l7_state(c);
    st$tls_present = T;
    if ( (code & 0x0f0f) != 0x0a0a )
        st$tls_ext_cnt += 1;
    }

event ssl_extension_server_name(c: connection, is_client: bool, names: string_vec)
    {
    if ( ! is_client || |names| == 0 )
        return;
    local st = ensure_l7_state(c);
    st$tls_present = T;
    st$tls_has_sni = T;
    st$tls_sni_len = |names[0]|;
    st$tls_sni_entropy = safe_entropy(names[0]);
    if ( doh_sni_pattern in names[0] )
        st$doh_suspect = T;
    }

event ssl_server_hello(c: connection, version: count, record_version: count,
                       possible_ts: time, server_random: string, session_id: string,
                       cipher: count, comp_method: count)
    {
    local st = ensure_l7_state(c);
    st$tls_present = T;
    st$tls_server_cipher = cipher;
    local proto_ch = (get_port_transport_proto(c$id$resp_p) == udp) ? "q" : "t";
    st$ja4s = fmt("%s%s_%04x", proto_ch, tls_ver_code(version), cipher);
    }

event ssl_established(c: connection)
    {
    local st = ensure_l7_state(c);
    st$tls_present = T;
    st$tls_established = T;
    if ( c?$ssl && c$ssl?$version )
        st$tls_version = c$ssl$version;
    }

## 捕获 DNS 查询与响应特征（识别 DrDoS_DNS、DNS 放大与隧道攻击）
event dns_request(c: connection, msg: dns_msg, query: string, qtype: count, qclass: count)
    {
    local st = ensure_l7_state(c);
    st$dns_present = T;
    st$dns_qtype = qtype;
    st$dns_query_len = |query|;
    st$dns_query_entropy = safe_entropy(query);
    }

event dns_end(c: connection, msg: dns_msg)
    {
    local st = ensure_l7_state(c);
    st$dns_present = T;
    st$dns_rcode = msg$rcode;
    st$dns_answer_cnt = msg$num_answers;
    st$dns_rejected = (msg$rcode != 0);
    }

## 捕获 HTTP 请求与响应特征（识别 WebAttack / SQLi / XSS / BruteForce / DoH）
event http_request(c: connection, method: string, original_URI: string,
                   unescaped_URI: string, version: string)
    {
    local st = ensure_l7_state(c);
    st$http_present = T;
    st$http_method = method;
    st$http_uri_len = |original_URI|;
    st$http_uri_entropy = safe_entropy(original_URI);
    if ( suspicious_uri_pattern in unescaped_URI )
        st$http_suspicious_uri = T;
    if ( doh_uri_pattern in unescaped_URI )
        st$doh_suspect = T;
    }

event http_reply(c: connection, version: string, code: count, reason: string)
    {
    local st = ensure_l7_state(c);
    st$http_present = T;
    st$http_status_code = code;
    }

event http_message_done(c: connection, is_orig: bool, stat: http_message_stat)
    {
    local st = ensure_l7_state(c);
    st$http_present = T;
    if ( is_orig )
        st$http_req_body_len += stat$body_length;
    else
        st$http_resp_body_len += stat$body_length;
    }

## 连接结束钩子：聚合 L3/L4 + L7 (JA4/QUIC/DoH) + 无身份归纳图谱并写入 nids_features.log
event connection_state_remove(c: connection) &priority=-5
    {
    local orig_h = c$id$orig_h;
    local resp_h = c$id$resp_h;
    local resp_p = c$id$resp_p;
    local tp = get_port_transport_proto(resp_p);

    local cstate = (c?$conn && c$conn?$conn_state) ? c$conn$conn_state : "OTH";
    local hist = (c?$conn && c$conn?$history) ? c$conn$history : "";
    local svc = (c?$conn && c$conn?$service) ? c$conn$service : "unknown";
    local dur = (c?$conn && c$conn?$duration) ? interval_to_double(c$conn$duration) : 0.0;

    ## 更新目的主机 2s / 10s 滑动窗口计数与 10s 入度（独立源主机数）
    if ( resp_h !in dst_win_2s )
        dst_win_2s[resp_h] = DstWinStats();
    dst_win_2s[resp_h]$conn_cnt += 1;
    if ( is_syn_error(cstate) )
        dst_win_2s[resp_h]$syn_err_cnt += 1;
    if ( is_rej_error(cstate) )
        dst_win_2s[resp_h]$rej_err_cnt += 1;

    dst_win_10s[resp_h] += 1;
    if ( resp_h !in dst_in_deg_10s )
        dst_in_deg_10s[resp_h] = set();
    add dst_in_deg_10s[resp_h][orig_h];

    ## 更新源主机 2s 端口扇出与 10s 出度（独立目的主机数）
    if ( orig_h !in src_win_2s )
        src_win_2s[orig_h] = SrcWinStats();
    src_win_2s[orig_h]$conn_cnt += 1;
    add src_win_2s[orig_h]$dports[resp_p];

    if ( orig_h !in src_out_deg_10s )
        src_out_deg_10s[orig_h] = set();
    add src_out_deg_10s[orig_h][resp_h];

    ## 检测 QUIC (HTTP/3): Zeek 服务识别为 quic 或 UDP/443
    local is_quic = (to_lower(svc) == "quic" || (tp == udp && port_to_count(resp_p) == 443));

    ## 构造输出特征记录
    local rec: Info = [
        $ts = c$start_time,
        $uid = c$uid,
        $orig_h = orig_h,
        $orig_p = c$id$orig_p,
        $resp_h = resp_h,
        $resp_p = resp_p,
        $proto = tp,
        $service = svc,
        $conn_state = cstate,
        $history = hist,
        $duration = dur,
        $orig_bytes = (c?$conn && c$conn?$orig_bytes) ? c$conn$orig_bytes : 0,
        $resp_bytes = (c?$conn && c$conn?$resp_bytes) ? c$conn$resp_bytes : 0,
        $orig_ip_bytes = (c?$conn && c$conn?$orig_ip_bytes) ? c$conn$orig_ip_bytes : 0,
        $resp_ip_bytes = (c?$conn && c$conn?$resp_ip_bytes) ? c$conn$resp_ip_bytes : 0,
        $orig_pkts = (c?$conn && c$conn?$orig_pkts) ? c$conn$orig_pkts : 0,
        $resp_pkts = (c?$conn && c$conn?$resp_pkts) ? c$conn$resp_pkts : 0,
        $missed_bytes = (c?$conn && c$conn?$missed_bytes) ? c$conn$missed_bytes : 0,
        $local_orig = (c?$conn && c$conn?$local_orig) ? c$conn$local_orig : F,
        $local_resp = (c?$conn && c$conn?$local_resp) ? c$conn$local_resp : F,
        $quic_present = is_quic,
        $win2s_dst_conn_cnt = dst_win_2s[resp_h]$conn_cnt,
        $win2s_dst_syn_err_cnt = dst_win_2s[resp_h]$syn_err_cnt,
        $win2s_dst_rej_err_cnt = dst_win_2s[resp_h]$rej_err_cnt,
        $win2s_src_conn_cnt = src_win_2s[orig_h]$conn_cnt,
        $win2s_src_uniq_dport_cnt = |src_win_2s[orig_h]$dports|,
        $win10s_dst_conn_cnt = dst_win_10s[resp_h],
        $win10s_src_uniq_dst_cnt = |src_out_deg_10s[orig_h]|,
        $win10s_dst_uniq_src_cnt = |dst_in_deg_10s[resp_h]|
    ];

    if ( c?$conn && c$conn?$community_id )
        rec$community_id = c$conn$community_id;

    ## 填充 L7 协议深度特征与握手 RTT
    if ( c?$nids_l7 )
        {
        local l7 = c$nids_l7;
        rec$tcp_rtt_ms = l7$tcp_rtt_ms;
        rec$tcp_synack_ms = l7$tcp_synack_ms;

        rec$tls_present = l7$tls_present;
        rec$tls_version = l7$tls_version;
        rec$tls_sni_len = l7$tls_sni_len;
        rec$tls_sni_entropy = l7$tls_sni_entropy;
        rec$tls_established = l7$tls_established;
        if ( l7$tls_ciphers_sig != "" )
            {
            local proto_ch = (tp == udp) ? "q" : "t";
            local sni_ch = l7$tls_has_sni ? "d" : "i";
            local c_cnt = l7$tls_sorted_cipher_cnt > 99 ? 99 : l7$tls_sorted_cipher_cnt;
            local e_cnt = l7$tls_ext_cnt > 99 ? 99 : l7$tls_ext_cnt;
            rec$ja4 = fmt("%s%s%s%02d%02d_%s", proto_ch, l7$tls_client_ver_code, sni_ch,
                          c_cnt, e_cnt, l7$tls_ciphers_sig);
            }
        else
            rec$ja4 = l7$ja4;
        rec$ja4s = l7$ja4s;
        rec$quic_present = (is_quic || l7$quic_present);
        rec$doh_suspect = l7$doh_suspect;

        rec$dns_present = l7$dns_present;
        rec$dns_qtype = l7$dns_qtype;
        rec$dns_rcode = l7$dns_rcode;
        rec$dns_query_len = l7$dns_query_len;
        rec$dns_query_entropy = l7$dns_query_entropy;
        rec$dns_answer_cnt = l7$dns_answer_cnt;
        rec$dns_rejected = l7$dns_rejected;

        rec$http_present = l7$http_present;
        rec$http_method = l7$http_method;
        rec$http_status_code = l7$http_status_code;
        rec$http_uri_len = l7$http_uri_len;
        rec$http_uri_entropy = l7$http_uri_entropy;
        rec$http_req_body_len = l7$http_req_body_len;
        rec$http_resp_body_len = l7$http_resp_body_len;
        rec$http_suspicious_uri = l7$http_suspicious_uri;
        }

    Log::write(NIDSFeatures::LOG, rec);
    }
