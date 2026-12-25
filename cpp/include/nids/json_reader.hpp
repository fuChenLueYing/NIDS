#pragma once

#include "nids/types.hpp"

#include <string>
#include <vector>

namespace nids {

/// 轻量级零依赖 Zeek JSONL 解析工具（解析单行 JSON 对象为 ZeekFlowRecord）
bool parse_zeek_json_line(const std::string& line, ZeekFlowRecord& out_record);

/// 读取数值型 CSV 文件（支持可选首行表头）为行主序 DenseMatrix
DenseMatrix load_numeric_csv(const std::string& path, bool has_header = false);

/// 将 DenseMatrix 写出为 CSV 文件
void save_numeric_csv(const std::string& path, const DenseMatrix& matrix,
                      const std::vector<std::string>& header = {});

} // namespace nids
