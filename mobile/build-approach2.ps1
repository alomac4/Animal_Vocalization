[CmdletBinding()]
param()
$ErrorActionPreference = 'Stop'
$env:JAVA_HOME = 'C:\Program Files\Java\jdk-23'
$env:ANDROID_HOME = 'C:\Work\AndroidSdk'
$env:PATH = "$env:JAVA_HOME\bin;$env:ANDROID_HOME\platform-tools;$env:PATH"
$env:CI = '1'
$env:NODE_ENV = 'production'
$env:EXPO_NO_TELEMETRY = '1'
Set-Location -LiteralPath $PSScriptRoot
foreach ($file in @("$env:JAVA_HOME\bin\java.exe", "$env:ANDROID_HOME\platforms\android-36\android.jar", 'node_modules\expo\bin\cli')) {
    if (-not (Test-Path -LiteralPath $file)) { throw "Required build input missing: $file" }
}
& npm.cmd run typecheck
if ($LASTEXITCODE -ne 0) { throw 'Typecheck failed' }
& npm.cmd test
if ($LASTEXITCODE -ne 0) { throw 'Mobile tests failed' }
& node.exe '.\node_modules\expo\bin\cli' prebuild --platform android --no-install
if ($LASTEXITCODE -ne 0) { throw 'Android prebuild failed' }
[System.IO.File]::WriteAllText((Join-Path $PSScriptRoot 'android\local.properties'), "sdk.dir=$($env:ANDROID_HOME.Replace('\','/'))`n", (New-Object System.Text.UTF8Encoding($false)))
Push-Location -LiteralPath (Join-Path $PSScriptRoot 'android')
try {
    & '.\gradlew.bat' :app:assembleRelease '-PreactNativeArchitectures=arm64-v8a' --max-workers=2 --no-daemon '-Dorg.gradle.jvmargs=-Xmx3072m -XX:MaxMetaspaceSize=1024m'
    if ($LASTEXITCODE -ne 0) { throw 'Android build failed' }
} finally { Pop-Location }
$destination = Join-Path $PSScriptRoot 'dist\bark-approach2.apk'
New-Item -ItemType Directory -Force -Path (Split-Path $destination) | Out-Null
Copy-Item -LiteralPath (Join-Path $PSScriptRoot 'android\app\build\outputs\apk\release\app-release.apk') -Destination $destination -Force
& "$env:ANDROID_HOME\build-tools\36.0.0\apksigner.bat" verify --verbose $destination
if ($LASTEXITCODE -ne 0) { throw 'APK signature verification failed' }
Write-Output "Approach 2 personal-test APK (debug signed, ARM64): $destination"