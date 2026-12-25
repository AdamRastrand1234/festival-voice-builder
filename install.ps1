param([switch]$Unattended)

$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot
$fvbRuntime = Join-Path $PSScriptRoot '.runtime'
$UvVersion = '0.13.5'
$UvHash = 'a38b8d1902b7cfbc76b423ba1bb456f623f42064cdc72628b6075b89afd1019a'
$PythonVersion = '3.11.17'

function Invoke-Checked([string]$Executable, [string[]]$Arguments) {
    & $Executable @Arguments
    if ($LASTEXITCODE -ne 0) {
        throw "$Executable exited with code $LASTEXITCODE. Correct the reported error and run install.bat again."
    }
}

function Get-ArchiveHash([string]$File, [string]$Kind = 'SHA256') {
    $Algorithm = if ($Kind -eq 'SHA512') { [System.Security.Cryptography.SHA512]::Create() }
                 else { [System.Security.Cryptography.SHA256]::Create() }
    $Stream = [System.IO.File]::OpenRead($File)
    try { return [System.BitConverter]::ToString($Algorithm.ComputeHash($Stream)).Replace('-', '').ToLowerInvariant() }
    finally { $Stream.Dispose(); $Algorithm.Dispose() }
}

function Get-VerifiedDownload([string]$Address, [string]$File, [string]$Expected, [string]$HashAlgorithm = 'SHA256') {
    if ((Test-Path -LiteralPath $File) -and (Get-ArchiveHash $File $HashAlgorithm) -ieq $Expected) { return }
    $Staged = "$File.part"
    $Verified = (Test-Path -LiteralPath $Staged) -and (Get-ArchiveHash $Staged $HashAlgorithm) -ieq $Expected
    for ($Attempt = 0; -not $Verified -and $Attempt -lt 6; $Attempt++) {
        $Offset = if (Test-Path -LiteralPath $Staged) { (Get-Item -LiteralPath $Staged).Length } else { 0 }
        $CurlArgs = @('--fail', '--silent', '--location', '--show-error', '--connect-timeout', '15',
            '--speed-limit', '4096', '--speed-time', '35', '--max-time', '240', '--output', $Staged)
        if ($Offset -gt 0) {
            Write-Host "Resuming $([System.IO.Path]::GetFileName($File)) at byte $Offset."
            $CurlArgs += @('--continue-at', '-')
        }
        & 'curl.exe' @CurlArgs $Address
        $Status = $LASTEXITCODE
        if ($Status -eq 0) {
            $Verified = (Get-ArchiveHash $Staged $HashAlgorithm) -ieq $Expected
            if (-not $Verified) {
                if ($Offset -eq 0) { throw "The downloaded file did not match its published checksum: $File." }
                Remove-Item -LiteralPath $Staged
            }
        } elseif ($Offset -gt 0 -and $Status -in @(33, 36)) {
            Remove-Item -LiteralPath $Staged
        }
        if (-not $Verified -and $Attempt -lt 5) { Start-Sleep -Seconds ([Math]::Min(2 * ($Attempt + 1), 8)) }
    }
    if (-not $Verified) {
        throw "The download could not be completed and verified: $File. Run install.bat again to resume."
    }
    Move-Item -LiteralPath $Staged -Destination $File -Force
}

if (-not [Environment]::Is64BitOperatingSystem -or $env:PROCESSOR_ARCHITECTURE -notin @('AMD64', 'x86')) {
    throw 'Festival Voice Builder requires Windows x64.'
}
if ([Environment]::OSVersion.Version.Build -lt 19041) {
    throw 'Festival Voice Builder requires Windows 10 version 2004 or later, or Windows 11.'
}
if ($PSScriptRoot -notmatch '^[A-Za-z]:\\') {
    throw 'Unpack the ZIP into a folder on a local Windows drive.'
}
New-Item -ItemType Directory -Force -Path $fvbRuntime | Out-Null
$fvbDrive = [System.IO.DriveInfo]::new([System.IO.Path]::GetPathRoot($PSScriptRoot))
$fvbVm = Join-Path $fvbRuntime 'vm'
$fvbDownloads = Join-Path $fvbRuntime 'portable-downloads'
$fvbTemp = Join-Path $fvbRuntime 'tmp'
New-Item -ItemType Directory -Force -Path $fvbVm,$fvbDownloads,$fvbTemp | Out-Null
if (-not (Test-Path -LiteralPath (Join-Path $fvbVm 'ready')) -and $fvbDrive.AvailableFreeSpace -lt 12GB) {
    throw 'Free at least 12 GiB on the installation drive before preparing a new installation.'
}
$env:TEMP = $fvbTemp
$env:TMP = $fvbTemp
$env:PYTHONNOUSERSITE = '1'
$env:PYTHONDONTWRITEBYTECODE = '1'
$env:FVB_DATA = Join-Path $PSScriptRoot 'data'
$env:HF_HOME = Join-Path $fvbRuntime 'huggingface'
$env:TORCH_HOME = Join-Path $fvbRuntime 'torch-cache'
$env:CUDA_CACHE_PATH = Join-Path $fvbRuntime 'cuda-cache'

Write-Host 'Preparing the portable archive tools'
$fvbSeven = Join-Path $fvbRuntime 'archive-tools'
$Seven = Join-Path $fvbSeven '7z.exe'
if (-not (Test-Path -LiteralPath $Seven)) {
    $archive = Join-Path $fvbDownloads '7z2606-x64.exe'
    Get-VerifiedDownload 'https://github.com/ip7z/7zip/releases/download/26.06/7z2606-x64.exe' $archive '9b697f65ecc2d9b0152f5ee96d72dde522a7827690349d9307935dacf40f42ec'
    New-Item -ItemType Directory -Force -Path $fvbSeven | Out-Null
    Invoke-Checked 'tar.exe' @('-xf', $archive, '-C', $fvbSeven, '7z.exe', '7z.dll', 'License.txt')
}

Write-Host 'Preparing the portable Linux engine'
$fvbQemu = Join-Path $fvbVm 'qemu'
if (-not (Test-Path -LiteralPath (Join-Path $fvbQemu 'qemu-system-x86_64.exe')) -or
    -not (Test-Path -LiteralPath (Join-Path $fvbQemu 'qemu-img.exe')) -or
    -not (Test-Path -LiteralPath (Join-Path $fvbQemu 'share\edk2-x86_64-code.fd')) -or
    -not (Test-Path -LiteralPath (Join-Path $fvbQemu 'share\edk2-i386-vars.fd'))) {
    $archive = Join-Path $fvbDownloads 'qemu-w64-setup-20260811.exe'
    Get-VerifiedDownload 'https://qemu.weilnetz.de/w64/2026/qemu-w64-setup-20260811.exe' $archive '5bcf9eed634e8575a37b74f445af41a2fe4106da512d0c30c368301d4c105037fdfab40a5287367a28a957624cddebbc8c07e16c88ab6634f554cdf3d16bf543' 'SHA512'
    New-Item -ItemType Directory -Force -Path $fvbQemu | Out-Null
    Invoke-Checked $Seven @('x', '-y', "-o$fvbQemu", $archive, 'qemu-system-x86_64.exe', 'qemu-img.exe', '*.dll',
        'COPYING*', 'share\edk2-x86_64-code.fd', 'share\edk2-i386-vars.fd', 'share\edk2-licenses.txt',
        'share\*.rom', 'share\*.bin', '-bso0', '-bsp0')
}
$UbuntuImage = 'ubuntu-24.04-minimal-cloudimg-amd64.img'
$UbuntuOrigin = 'https://cloud-images.ubuntu.com/minimal/releases/noble/release'
$base = Join-Path $fvbVm 'base.img'
$baseChecksum = Join-Path $fvbVm 'base.sha256'
if (Test-Path -LiteralPath $baseChecksum) {
    $UbuntuHash = (Get-Content -LiteralPath $baseChecksum -Raw).Trim()
    if ($UbuntuHash -notmatch '^[a-f0-9]{64}$' -or
        -not (Test-Path -LiteralPath $base) -or (Get-ArchiveHash $base) -ine $UbuntuHash) {
        throw 'The verified Ubuntu base image changed. Restore it from a backup before using its voice disk.'
    }
} else {
    $checksums = Join-Path $fvbDownloads 'noble-minimal-SHA256SUMS'
    Invoke-Checked 'curl.exe' @('--fail', '--silent', '--show-error', '--location', '--retry', '3',
        '--output', $checksums, "$UbuntuOrigin/SHA256SUMS")
    $pattern = '^([a-f0-9]{64})\s+\*?' + [regex]::Escape($UbuntuImage) + '$'
    $verified = Select-String -LiteralPath $checksums -Pattern $pattern | Select-Object -First 1
    if ($null -eq $verified) { throw 'The official Ubuntu image checksum could not be found.' }
    $UbuntuHash = $verified.Matches[0].Groups[1].Value
    if (Test-Path -LiteralPath (Join-Path $fvbVm 'disk.qcow2')) {
        if (-not (Test-Path -LiteralPath $base) -or
            (Get-ArchiveHash $base) -ine $UbuntuHash) {
            throw 'The Ubuntu backing image for the existing voice disk could not be verified.'
        }
    } else {
        Get-VerifiedDownload "$UbuntuOrigin/$UbuntuImage" $base $UbuntuHash
    }
    Set-Content -LiteralPath $baseChecksum -Value $UbuntuHash -Encoding ascii
}

# A moved installation can retain an access list from its former folder.
# Re-inherit permissions only on the backing image whose contents we verified.
$baseEntry = Get-Item -LiteralPath $base
if (-not $baseEntry.Attributes.HasFlag([System.IO.FileAttributes]::ReparsePoint)) {
    $access = [System.Security.AccessControl.AccessControlSections]::Access
    $imageAccess = [System.IO.File]::GetAccessControl($base, $access).GetSecurityDescriptorSddlForm($access)
    $localAccess = [System.IO.File]::GetAccessControl($baseChecksum, $access).GetSecurityDescriptorSddlForm($access)
    if ($imageAccess -ne $localAccess) {
        Write-Host 'Restoring inherited permissions on the verified Ubuntu image'
        Invoke-Checked 'icacls.exe' @($base, '/reset', '/Q')
    }
}

Write-Host 'Preparing private Python tools'
$UvHome = Join-Path $fvbRuntime 'uv'
$Uv = Join-Path $UvHome 'uv.exe'
if (-not (Test-Path -LiteralPath $Uv)) {
    $UvZip = Join-Path $fvbRuntime 'uv-x64.zip'
    Get-VerifiedDownload "https://github.com/astral-sh/uv/releases/download/$UvVersion/uv-x86_64-pc-windows-msvc.zip" $UvZip $UvHash
    Add-Type -AssemblyName System.IO.Compression.FileSystem
    New-Item -ItemType Directory -Force -Path $UvHome | Out-Null
    $Archive = [System.IO.Compression.ZipFile]::OpenRead($UvZip)
    try {
        $Entry = $Archive.Entries | Where-Object { $_.Name -eq 'uv.exe' } | Select-Object -First 1
        if (-not $Entry) { throw 'The verified uv ZIP did not contain uv.exe.' }
        [System.IO.Compression.ZipFileExtensions]::ExtractToFile($Entry, $Uv, $true)
    } finally { $Archive.Dispose() }
}
if (-not (Test-Path -LiteralPath $Uv)) { throw 'The verified uv ZIP did not contain uv.exe.' }
$env:UV_CACHE_DIR = Join-Path $fvbRuntime 'uv-cache'
$env:UV_PYTHON_INSTALL_DIR = Join-Path $fvbRuntime 'python'
$env:UV_PYTHON_BIN_DIR = Join-Path $fvbRuntime 'python-bin'
$env:UV_PYTHON_PREFERENCE = 'only-managed'
$env:UV_PYTHON_INSTALL_BIN = '0'
$env:UV_NO_CONFIG = '1'
foreach ($key in @('UV_INDEX','UV_DEFAULT_INDEX','UV_INDEX_URL','UV_EXTRA_INDEX_URL','UV_FIND_LINKS','UV_TORCH_BACKEND','VIRTUAL_ENV')) {
    Remove-Item -LiteralPath "Env:$key" -ErrorAction SilentlyContinue
}
$PythonHome = Join-Path $env:UV_PYTHON_INSTALL_DIR "cpython-$PythonVersion-windows-x86_64-none"
$Python = Join-Path $PythonHome 'python.exe'
if (-not (Test-Path -LiteralPath $Python -PathType Leaf) -or
    -not (Test-Path -LiteralPath (Join-Path $PythonHome 'python311.dll') -PathType Leaf) -or
    -not (Test-Path -LiteralPath (Join-Path $PythonHome 'Lib\encodings\__init__.py') -PathType Leaf)) {
    Invoke-Checked $Uv @('python', 'install', $PythonVersion, '--no-bin', '--reinstall')
}
$Packages = Join-Path $fvbRuntime 'python-packages'
$env:PYTHONPATH = $Packages

$Backend = 'cpu'
if (Get-Command nvidia-smi.exe -ErrorAction SilentlyContinue) {
    $Driver = & nvidia-smi.exe --query-gpu=driver_version --format=csv,noheader,nounits 2>$null | Select-Object -First 1
    if ($Driver -match '^\s*(\d+\.\d+)\s*$' -and [version]$Matches[1] -ge [version]'570.65') { $Backend = 'cu128' }
}
Write-Host "Installing the local transcription runtime ($Backend)"
$env:UV_HTTP_TIMEOUT = '180'
$PackageArgs = @('pip', 'install', '--python', $Python, '--target', $Packages, '--torch-backend', $Backend, '--link-mode', 'hardlink',
    '--default-index', 'https://pypi.org/simple', '--requirements', (Join-Path $PSScriptRoot 'requirements.txt'))
if ($Backend -eq 'cu128') {
    foreach ($Package in @('torch', 'torchaudio')) {
        $VersionFile = Join-Path $Packages "$Package/version.py"
        if ((Test-Path -LiteralPath $VersionFile) -and (Get-Content -LiteralPath $VersionFile -Raw) -notmatch '\+cu128\b') {
            $PackageArgs += @('--reinstall-package', $Package)
        }
    }
}
Invoke-Checked $Uv $PackageArgs

$ModelArgs = @('-m', 'fvoice.install_model', (Join-Path $fvbRuntime 'pianissimo-sv'))
if ($Backend -eq 'cu128') {
    Invoke-Checked $Uv @('pip', 'install', '--python', $Python, '--target', (Join-Path $fvbRuntime 'onnx-cuda'),
        '--link-mode', 'hardlink', '--no-deps', '--default-index', 'https://pypi.org/simple', 'onnxruntime-gpu==1.26.0')
    $ModelArgs += '--cuda'
}
Write-Host 'Verifying the official Klang Pianissimo model'
Invoke-Checked $Python $ModelArgs

Invoke-Checked $Python @('-m', 'fvoice.launcher', '--prepare-guest')

Write-Host 'Preparing the separate portable NVDA copy'
$fvbNvda = Join-Path $fvbRuntime 'nvda'
$nvdaBin = Join-Path $fvbNvda 'bin'
if (-not (Test-Path -LiteralPath (Join-Path $nvdaBin 'nvda_noUIAccess.exe') -PathType Leaf) -or
    -not (Test-Path -LiteralPath (Join-Path $nvdaBin 'library.zip') -PathType Leaf)) {
    $archive = Join-Path $fvbDownloads 'nvda_2026.3.2.exe'
    Get-VerifiedDownload 'https://download.nvaccess.org/releases/2026.3.2/nvda_2026.3.2.exe' $archive 'daf2abfe6f94ba4cb842d39f1a65224a6c6954ad1cb965332d554b70169bd13e'
    $stage = Join-Path $fvbNvda 'extract'
    New-Item -ItemType Directory -Force -Path $stage | Out-Null
    Invoke-Checked $Seven @('x', '-y', "-o$stage", $archive, '$PLUGINSDIR\app\*', '-bso0', '-bsp0')
    $payload = (Resolve-Path -LiteralPath (Join-Path $stage '$PLUGINSDIR\app')).Path
    if (-not ($payload.StartsWith($fvbNvda + '\', [StringComparison]::OrdinalIgnoreCase) -and
        $nvdaBin.StartsWith($fvbNvda + '\', [StringComparison]::OrdinalIgnoreCase))) {
        throw 'Unexpected portable NVDA installation path.'
    }
    if (Test-Path -LiteralPath $nvdaBin -PathType Container) {
        Get-ChildItem -LiteralPath $payload -Force | ForEach-Object {
            Copy-Item -LiteralPath $_.FullName -Destination $nvdaBin -Recurse -Force
        }
    } else {
        Move-Item -LiteralPath $payload -Destination $nvdaBin
    }
}

Invoke-Checked $Python @('-m', 'fvoice.build_addon')
Invoke-Checked $Python @('-m', 'fvoice.launcher', '--register-only')
Invoke-Checked $Python @('-m', 'fvoice.launcher', '--check-install')
Write-Host 'Installation finished. Use run.bat to open Festival Voice Builder.'
