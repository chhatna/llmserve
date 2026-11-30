# Builds llmserve with g++ (MSYS2 / MinGW-w64) without needing CMake.
# Usage: .\build.ps1 [-Debug]
param([switch]$Debug)

$ErrorActionPreference = "Continue"
Set-Location $PSScriptRoot
New-Item -ItemType Directory -Force build/obj | Out-Null

$flags = @("-std=c++20", "-Wall", "-Wextra", "-Wpedantic", "-pthread", "-mavx2", "-mfma", "-Iinclude", "-Isrc", "-Itests")
if ($Debug) { $flags += @("-O0", "-g") } else { $flags += @("-O3", "-DNDEBUG") }
$libs = @("-lws2_32")

$lib = Get-ChildItem -Recurse src -Filter *.cpp | ForEach-Object { $_.FullName }

$objs = @()
foreach ($src in $lib) {
  $obj = "build/obj/" + ([IO.Path]::GetFileNameWithoutExtension($src)) + ".o"
  if (-not (Test-Path $obj) -or (Get-Item $src).LastWriteTime -gt (Get-Item $obj).LastWriteTime -or
      (Get-ChildItem -Recurse include, src -Filter *.h | Where-Object { $_.LastWriteTime -gt (Get-Item $obj).LastWriteTime })) {
    & g++ @flags -c $src -o $obj
    if ($LASTEXITCODE -ne 0) { throw "compile failed: $src" }
  }
  $objs += $obj
}

$targets = @{
  "llmserve"       = @("tools/llmserve_main.cpp")
  "llmbench"       = @("tools/llmbench.cpp")
  "llmserve_tests" = @(Get-ChildItem tests -Filter *.cpp | ForEach-Object { $_.FullName })
}
foreach ($name in $targets.Keys) {
  & g++ @flags @($targets[$name]) @objs @libs -o "build/$name"
  if ($LASTEXITCODE -ne 0) { throw "link failed: $name" }
  Write-Host "built build/$name"
}
