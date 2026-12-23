param([Parameter(Mandatory=$true)][string]$Bundle)
$ErrorActionPreference = "Stop"
Push-Location $Bundle
try {
    g++ -std=c++11 -O2 host.cpp -o nst_host.exe
    if ($LASTEXITCODE -ne 0) { throw "C++ compilation failed" }
    .\nst_host.exe
    if ($LASTEXITCODE -ne 0) { throw "Golden comparison failed" }
} finally { Pop-Location }
