# Build the Fahdon SKSE plugin with the Visual Studio 2022 Build Tools (MSVC + CMake + Ninja + vcpkg).
# Usage:  powershell -ExecutionPolicy Bypass -File build.ps1
# Output: build\release\Fahdon.dll
$ErrorActionPreference = "Stop"
$bt = "${env:ProgramFiles(x86)}\Microsoft Visual Studio\2022\BuildTools"
$env:VCPKG_ROOT = "$bt\VC\vcpkg"
$vcvars = "$bt\VC\Auxiliary\Build\vcvars64.bat"
$cmakeDir = "$bt\Common7\IDE\CommonExtensions\Microsoft\CMake"
$installer = "${env:ProgramFiles(x86)}\Microsoft Visual Studio\Installer"     # vcvars64 needs vswhere.exe from here
Push-Location $PSScriptRoot
try {
    # cmd expands %PATH% when it parses the line, so PATH must be extended *before* vcvars64 runs,
    # otherwise the MSVC paths vcvars adds are thrown away (and any other compiler on PATH wins).
    $ninja = "$cmakeDir\Ninja\ninja.exe"
    # vcpkg sometimes can't rename a freshly extracted folder while antivirus is still scanning it: retry
    for ($attempt = 1; $attempt -le 3; $attempt++) {
        Get-ChildItem "$env:LOCALAPPDATA\vcpkg\registries\git-trees" -Directory -Filter "*.tmp" -ErrorAction SilentlyContinue |
            Remove-Item -Recurse -Force -ErrorAction SilentlyContinue
        cmd /c "set `"PATH=$installer;$cmakeDir\CMake\bin;$cmakeDir\Ninja;%PATH%`" && call `"$vcvars`" >nul && cmake --preset release -DCMAKE_MAKE_PROGRAM=`"$ninja`" && cmake --build --preset release"
        if ($LASTEXITCODE -eq 0) { break }
        if ($attempt -lt 3) { Write-Host "build attempt $attempt failed, retrying in 10 s"; Start-Sleep -Seconds 10 }
    }
    if ($LASTEXITCODE -ne 0) { throw "build failed ($LASTEXITCODE)" }
    Get-Item "build\release\Fahdon.dll" | Select-Object FullName, Length, LastWriteTime
} finally {
    Pop-Location
}
