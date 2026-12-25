<#
.SYNOPSIS
    使用本机 Visual Studio 2026 (MSVC C++20 + CMake + Ninja + OpenMP) 编译 Modern NIDS C++20 核心引擎并运行 CTest。
.PARAMETER Config
    构建配置：Release（默认，开启 /O2 /GL /LTCG 与 OpenMP）或 Debug。
.PARAMETER GenerateSolution
    同时生成 Visual Studio 18 2026 (.sln/.vcxproj) 解决方案以便在 IDE 中直接浏览和调试。
.PARAMETER OpenIDE
    编译完成后自动调用本机 Visual Studio (E:\Visual Studio\Community\Common7\IDE\devenv.exe) 打开项目。
#>
param(
    [ValidateSet("Release", "Debug")]
    [string]$Config = "Release",
    [switch]$GenerateSolution,
    [switch]$OpenIDE
)

$ErrorActionPreference = "Stop"

$VsRoot = "E:\Visual Studio\Community"
$VcvarsBat = Join-Path $VsRoot "VC\Auxiliary\Build\vcvars64.bat"
$CmakeDir = Join-Path $VsRoot "Common7\IDE\CommonExtensions\Microsoft\CMake\CMake\bin"
$NinjaDir = Join-Path $VsRoot "Common7\IDE\CommonExtensions\Microsoft\CMake\Ninja"
$CmakeExe = Join-Path $CmakeDir "cmake.exe"
$DevenvExe = Join-Path $VsRoot "Common7\IDE\devenv.exe"
$ProjectRoot = Split-Path -Parent $PSScriptRoot
$BuildDir = Join-Path $ProjectRoot ("build\vs-x64-" + $Config.ToLower())

if (-not (Test-Path $VcvarsBat)) {
    throw "未找到 Visual Studio MSVC 环境脚本: $VcvarsBat"
}

Write-Host "==> [1/3] 初始化 Visual Studio MSVC x64 环境并编译 C++20 引擎 ($Config)..." -ForegroundColor Cyan

$BatchPath = Join-Path $ProjectRoot "build\_run_msvc_build.cmd"
New-Item -ItemType Directory -Force -Path (Split-Path -Parent $BatchPath) | Out-Null

$BatchContent = @"
@echo off
setlocal
set "PATH=$CmakeDir;$NinjaDir;%PATH%"
call "$VcvarsBat"
if errorlevel 1 exit /b %errorlevel%
cmake -S "$ProjectRoot" -B "$BuildDir" -G Ninja -DCMAKE_BUILD_TYPE=$Config -DCMAKE_MSVC_DEBUG_INFORMATION_FORMAT=Embedded -DNIDS_BUILD_TESTS=ON -DNIDS_ENABLE_OPENMP=ON
if errorlevel 1 exit /b %errorlevel%
cmake --build "$BuildDir" --parallel
if errorlevel 1 exit /b %errorlevel%
ctest --test-dir "$BuildDir" --output-on-failure
exit /b %errorlevel%
"@

Set-Content -Path $BatchPath -Value $BatchContent -Encoding ASCII
try {
    & cmd.exe /d /c "`"$BatchPath`""
    if ($LASTEXITCODE -ne 0) {
        throw "C++20 核心引擎构建或 CTest 失败，退出码: $LASTEXITCODE"
    }
} finally {
    Remove-Item -Force $BatchPath -ErrorAction SilentlyContinue
}

$ExePath = Join-Path $BuildDir "nids-core.exe"
if (Test-Path $ExePath) {
    Write-Host "==> [2/3] 运行 C++20 AFCM++ 吞吐量基准测试..." -ForegroundColor Green
    & $ExePath benchmark --samples 20000 --dims 52 --clusters 8
    if ($LASTEXITCODE -ne 0) {
        throw "C++20 基准测试运行失败"
    }
}

if ($GenerateSolution) {
    $SlnDir = Join-Path $ProjectRoot "build\vs2026-sln"
    Write-Host "==> [3/3] 生成 Visual Studio 18 2026 解决方案 ($SlnDir)..." -ForegroundColor Cyan
    & $CmakeExe -S $ProjectRoot -B $SlnDir -G "Visual Studio 18 2026" -A x64 -DNIDS_BUILD_TESTS=ON -DNIDS_ENABLE_OPENMP=ON
    if ($LASTEXITCODE -ne 0) {
        Write-Warning "生成 .sln 失败（退出码 $LASTEXITCODE），可使用常规用户终端重试。"
    }
}

if ($OpenIDE -and (Test-Path $DevenvExe)) {
    Write-Host "==> 正在通过 Visual Studio 打开工程: $ProjectRoot" -ForegroundColor Yellow
    Start-Process $DevenvExe -ArgumentList "`"$ProjectRoot`""
}
