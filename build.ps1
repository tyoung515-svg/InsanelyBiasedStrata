param(
    [Parameter(Position = 0)]
    [ValidateSet("frontend", "test", "poly", "gpu-test", "build", "inkling", "clean")]
    [string]$Target = "poly",

    [string]$CudaArchs = "89",
    [string]$BuildDir = "build",
    [int]$Jobs = 16
)

$ErrorActionPreference = "Stop"
$RepoRoot = Split-Path -Parent $MyInvocation.MyCommand.Path

function Find-VsVars {
    $candidates = @(
        "C:\Program Files\Microsoft Visual Studio\2022\Enterprise\VC\Auxiliary\Build\vcvars64.bat",
        "C:\Program Files\Microsoft Visual Studio\2022\Professional\VC\Auxiliary\Build\vcvars64.bat",
        "C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat",
        "C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat"
    )
    foreach ($p in $candidates) {
        if (Test-Path $p) { return $p }
    }
    throw "vcvars64.bat not found. Install Visual Studio 2022 or Build Tools with C++ workload."
}

function Find-Ninja {
    $cmd = Get-Command ninja -ErrorAction SilentlyContinue
    if ($cmd) { return $cmd.Source }
    $candidates = @(
        "C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\Common7\IDE\CommonExtensions\Microsoft\CMake\Ninja\ninja.exe",
        "C:\Program Files\Microsoft Visual Studio\2022\Community\Common7\IDE\CommonExtensions\Microsoft\CMake\Ninja\ninja.exe",
        "C:\Program Files\Microsoft Visual Studio\2022\Professional\Common7\IDE\CommonExtensions\Microsoft\CMake\Ninja\ninja.exe",
        "C:\Program Files\Microsoft Visual Studio\2022\Enterprise\Common7\IDE\CommonExtensions\Microsoft\CMake\Ninja\ninja.exe"
    )
    foreach ($p in $candidates) {
        if (Test-Path $p) { return $p }
    }
    return $null
}

function Import-MsvcEnv {
    if (Get-Command cl.exe -ErrorAction SilentlyContinue) { return }
    $vcvars = Find-VsVars
    $lines = & cmd.exe /d /c "call `"$vcvars`" >nul && set"
    if ($LASTEXITCODE -ne 0) {
        throw "vcvars64.bat failed with exit code $LASTEXITCODE"
    }
    foreach ($line in $lines) {
        $eq = $line.IndexOf('=')
        if ($eq -gt 0) {
            $k = $line.Substring(0, $eq)
            $v = $line.Substring($eq + 1)
            [System.Environment]::SetEnvironmentVariable($k, $v, "Process")
        }
    }
}

function Run-Checked([string]$Exe, [string[]]$CmdArgs) {
    & $Exe @CmdArgs
    if ($LASTEXITCODE -ne 0) {
        throw "$Exe failed with exit code $LASTEXITCODE"
    }
}

Push-Location $RepoRoot
try {
    if ($Target -eq "clean") {
        foreach ($d in @($BuildDir, "$BuildDir-frontend")) {
            if (Test-Path $d) { Remove-Item -Recurse -Force $d }
        }
        return
    }

    if (-not (Test-Path "third_party/llama.cpp/ggml/CMakeLists.txt")) {
        throw "third_party/llama.cpp is empty: run 'git submodule update --init' first"
    }

    Import-MsvcEnv
    $ninja = Find-Ninja
    if ($ninja) {
        $ninjaDir = Split-Path -Parent $ninja
        $env:PATH = "$ninjaDir;$env:PATH"
    }
    $genArgs = if ($ninja) { @("-G", "Ninja") } else { @() }

    if ($Target -eq "frontend" -or $Target -eq "test") {
        $fdir = "$BuildDir-frontend"
        $binDir = (Join-Path $RepoRoot "$fdir\bin") -replace "\\", "/"
        Run-Checked cmake (@(
            "-S", ".", "-B", $fdir
        ) + $genArgs + @(
            "-DCMAKE_BUILD_TYPE=Release",
            "-DCMAKE_POLICY_DEFAULT_CMP0141=NEW",
            "-DCMAKE_MSVC_DEBUG_INFORMATION_FORMAT=Embedded",
            "-DSTRATA_ENABLE_CUDA=OFF",
            "-DSTRATA_BUILD_TESTS=OFF",
            "-DCMAKE_RUNTIME_OUTPUT_DIRECTORY=$binDir"
        ))
        if ($Target -eq "frontend") {
            Run-Checked cmake @("--build", $fdir, "-j", "$Jobs", "--target", "unbiased-strata")
        } else {
            Run-Checked cmake @("--build", $fdir, "-j", "$Jobs", "--target",
                "unbiased-strata", "engine_test", "literals_test", "picture_cache_test", "hy4_sampling_test")
            $py = (Get-Command python -ErrorAction SilentlyContinue).Source
            if ($py) { $env:PYTHON = $py }
            Run-Checked "$fdir\bin\engine_test.exe" @("frontend\tests\fake-engine.py")
            Run-Checked "$fdir\bin\hy4_sampling_test.exe" @()
            Run-Checked "$fdir\bin\literals_test.exe" @()
            Run-Checked "$fdir\bin\picture_cache_test.exe" @()
        }
        return
    }

    $binDir = (Join-Path $RepoRoot "$BuildDir\bin") -replace "\\", "/"
    $buildIk2 = if ($Target -eq "inkling") { "ON" } else { "OFF" }
    $buildDsv41 = if ($Target -eq "build") { "ON" } else { "OFF" }
    Run-Checked cmake (@(
        "-S", ".", "-B", $BuildDir
    ) + $genArgs + @(
        "-DCMAKE_BUILD_TYPE=Release",
        "-DCMAKE_POLICY_DEFAULT_CMP0141=NEW",
        "-DCMAKE_MSVC_DEBUG_INFORMATION_FORMAT=Embedded",
        "-DSTRATA_ENABLE_CUDA=ON",
        "-DSTRATA_NATIVE_EXPERTS=ON",
        "-DSTRATA_MMQ_KQUANTS=ON",
        "-DSTRATA_Q6K_EXPERTS=ON",
        "-DSTRATA_BUILD_DSV41=$buildDsv41",
        "-DSTRATA_BUILD_IK2=$buildIk2",
        "-DSTRATA_BUILD_TESTS=OFF",
        "-DCMAKE_CUDA_ARCHITECTURES=$CudaArchs",
        "-DCMAKE_RUNTIME_OUTPUT_DIRECTORY=$binDir",
        "-DCMAKE_LIBRARY_OUTPUT_DIRECTORY=$binDir"
    ))

    switch ($Target) {
        "poly"     { Run-Checked cmake @("--build", $BuildDir, "-j", "$Jobs", "--target", "strata-poly", "unbiased-strata") }
        "gpu-test" {
            Run-Checked cmake @("--build", $BuildDir, "-j", "$Jobs", "--target", "strata-poly", "unbiased-strata", "poly_route_test", "poly_norm_q8_test", "poly_workers_test", "poly_bailing_test", "poly_qwen4_test")
            Run-Checked "$BuildDir\bin\poly_route_test.exe" @()
            Run-Checked "$BuildDir\bin\poly_norm_q8_test.exe" @()
            Run-Checked "$BuildDir\bin\poly_workers_test.exe" @()
            Run-Checked "$BuildDir\bin\poly_bailing_test.exe" @()
            Run-Checked "$BuildDir\bin\poly_qwen4_test.exe" @()
            Run-Checked python @("tools\test_bailingmoe3_parity.py", "$BuildDir\bin\strata-poly.exe")
        }
        "inkling"  { Run-Checked cmake @("--build", $BuildDir, "-j", "$Jobs", "--target", "strata-ik2", "unbiased-strata") }
        "build"    { Run-Checked cmake @("--build", $BuildDir, "-j", "$Jobs", "--target", "strata", "strata-poly", "strata-dsv41", "strata_kq", "unbiased-strata") }
    }
}
finally {
    Pop-Location
}
