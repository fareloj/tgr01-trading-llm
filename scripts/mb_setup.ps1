$ErrorActionPreference = "Stop"

$repoRoot = Split-Path -Parent $PSScriptRoot
$envPath = Join-Path $repoRoot ".env"

$clientIdSecure = Read-Host "MB_CLIENT_ID" -AsSecureString
$clientSecretSecure = Read-Host "MB_CLIENT_SECRET" -AsSecureString
$pinSecure = Read-Host "MB_API_PIN (opcional, pode deixar vazio)" -AsSecureString

$clientId = [Runtime.InteropServices.Marshal]::PtrToStringUni([Runtime.InteropServices.Marshal]::SecureStringToBSTR($clientIdSecure))
$clientSecret = [Runtime.InteropServices.Marshal]::PtrToStringUni([Runtime.InteropServices.Marshal]::SecureStringToBSTR($clientSecretSecure))
$pin = [Runtime.InteropServices.Marshal]::PtrToStringUni([Runtime.InteropServices.Marshal]::SecureStringToBSTR($pinSecure))

$lines = @(
  "MB_CLIENT_ID=$clientId",
  "MB_CLIENT_SECRET=$clientSecret",
  "MB_API_PIN=$pin"
)

Set-Content -Path $envPath -Value $lines -Encoding UTF8
Write-Output "OK: arquivo .env criado em $envPath"
