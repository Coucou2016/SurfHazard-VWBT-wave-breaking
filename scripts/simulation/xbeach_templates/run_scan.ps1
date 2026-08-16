# XBeach parameter scan runner (requires built xbeach binary)
$xb = Join-Path $PSScriptRoot '..\..\repos\xbeach\xbeach\xbeach.exe'
if (-not (Test-Path $xb)) { Write-Host 'Build XBeach first'; exit 1 }
Write-Host 'Run individual cases from params.txt templates'
