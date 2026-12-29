param(
    # Your own address can live in the X500_PI variable, such as pi@raspberrypi.local.
    [string]$PiTarget = $(if ($env:X500_PI) { $env:X500_PI } else { "pi@raspberrypi.local" })
)

# Run on Windows. Only opens an SSH terminal; no aircraft commands.
$piKeyPath = if ($env:X500_PI_KEY) { $env:X500_PI_KEY } else { Join-Path $env:USERPROFILE ".ssh\x500_pi" }
$sshArguments = @("-o", "ConnectTimeout=10")
if (Test-Path -LiteralPath $piKeyPath) {
    $sshArguments += @("-i", $piKeyPath, "-o", "IdentitiesOnly=yes")
}
$sshArguments += $PiTarget
& ssh @sshArguments
exit $LASTEXITCODE
