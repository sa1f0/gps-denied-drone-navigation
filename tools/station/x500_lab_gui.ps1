param(
    [ValidateSet('', '1', '2', '3', '4', '5', '6', '7', '8', '9', '10', '11', '12', '13', '14', 'update')]
    [string]$PiAction = '',
    [string]$PiAddress = 'raspberrypi.local',
    [string]$PiUser = $(if ($env:X500_PI_USER) { $env:X500_PI_USER } else { 'pi' }),
    [switch]$Upload,
    [int]$Duration = 120,
    [string]$Focus = '',
    [string]$Altitude = '1.5',
    [string]$Distance = '2.0',
    [switch]$RecordCamera
)

function Test-HostName($Value) {
    return $Value -match '^[A-Za-z0-9][A-Za-z0-9.-]*$'
}

function Invoke-PiSession {
    if (!(Test-HostName $PiAddress) -or $Duration -lt 5 -or $Duration -gt 900 -or
        ($Focus -and $Focus -notmatch '^[0-9]+(\.[0-9]+)?$') -or
        $Altitude -notmatch '^[0-9]+(\.[0-9]+)?$' -or $Distance -notmatch '^[0-9]+(\.[0-9]+)?$') {
        throw 'Check the Pi address and numeric fields.'
    }
    $identity = @()
    $key = if ($env:X500_PI_KEY) { $env:X500_PI_KEY } else { Join-Path $env:USERPROFILE '.ssh\x500_pi' }
    if (Test-Path -LiteralPath $key) { $identity = @('-i', $key, '-o', 'IdentitiesOnly=yes') }
    $connection = @('-o', 'ConnectTimeout=10') + $identity
    $target = $PiUser + '@' + $PiAddress
    $remote = 'cd ~/geolocalization-dev && '
    if ($Upload -or $PiAction -eq 'update') {
        $bundle = Join-Path $PSScriptRoot 'PI_TOOLS.zip'
        if (!(Test-Path -LiteralPath $bundle)) { throw 'Extract the complete X500 lab kit first.' }
        $uploadName = '.x500-gui-' + [Guid]::NewGuid().ToString('N') + '.zip'
        Write-Host 'Copying the X500 lab tools to the Pi.'
        & scp @connection $bundle "${target}:geolocalization-dev/$uploadName" | Out-Host
        if ($LASTEXITCODE -ne 0) { throw 'Pi upload failed. Check the Wi-Fi address and SSH login.' }
        $remote += ".venv/bin/python -m zipfile -e $uploadName . && rm -- $uploadName && "
    }
    if ($PiAction -eq 'update') {
        $remote += '.venv/bin/python tools/x500_gui_menu.py --help'
    } else {
        $remote += ".venv/bin/python tools/x500_gui_menu.py --action $PiAction --seconds $Duration --planned-altitude $Altitude"
        if ($PiAction -in @('13', '14')) { $remote += " --distance $Distance" }
        if ($RecordCamera -and $PiAction -in @('13', '14')) { $remote += ' --record-camera' }
        if ($Focus) { $remote += " --focus $Focus" }
    }
    if ($PiAction -in @('7', '8', '9')) {
        $connection += @('-L', '127.0.0.1:8788:127.0.0.1:8788', '-o', 'ExitOnForwardFailure=yes')
    }
    & ssh @connection '-t' $target $remote | Out-Host
    return $LASTEXITCODE
}

if ($PiAction) {
    try {
        $status = Invoke-PiSession
    } catch {
        Write-Host $_.Exception.Message -ForegroundColor Red
        $status = 1
    }
    if ($status -eq 2 -and $PiAction -in @('10', '11', '12')) {
        Write-Host 'Some preflight observations need attention. See the report above.' -ForegroundColor Yellow
    } elseif ($status -ne 0) {
        Write-Host "Session ended with status $status." -ForegroundColor Yellow
    }
    [void](Read-Host 'Press Enter to close this session')
    exit $status
}

Add-Type -AssemblyName System.Windows.Forms
Add-Type -AssemblyName System.Drawing
[System.Windows.Forms.Application]::EnableVisualStyles()

$form = New-Object Windows.Forms.Form
$form.Text = 'X500 Lab'
$form.FormBorderStyle = 'FixedSingle'
$form.MaximizeBox = $false
$form.ClientSize = [Drawing.Size]::new(900, 650)
$form.MinimumSize = [Drawing.Size]::new(916, 689)
$form.StartPosition = 'CenterScreen'
$form.Font = [Drawing.Font]::new('Segoe UI', 10)
$form.BackColor = [Drawing.Color]::FromArgb(238, 244, 248)

function Add-Label($Parent, $Text, $X, $Y, $Width, $Height = 25) {
    $label = New-Object Windows.Forms.Label
    $label.Text = $Text
    $label.SetBounds($X, $Y, $Width, $Height)
    $Parent.Controls.Add($label)
    return $label
}

function Add-Button($Parent, $Text, $X, $Y, $Width, $Handler) {
    $button = New-Object Windows.Forms.Button
    $button.Text = $Text
    $button.SetBounds($X, $Y, $Width, 38)
    $button.Add_Click($Handler)
    $Parent.Controls.Add($button)
    return $button
}

function Add-Number($Parent, $X, $Y, $Min, $Max, $Default, $Digits = 0) {
    $number = New-Object Windows.Forms.NumericUpDown
    $number.Minimum = $Min
    $number.Maximum = $Max
    $number.DecimalPlaces = $Digits
    $number.Increment = if ($Digits) { 0.1 } else { 1 }
    $number.Value = $Default
    $number.SetBounds($X, $Y, 110, 27)
    $Parent.Controls.Add($number)
    return $number
}

function Add-Entry($Parent, $X, $Y, $Width, $Value = '') {
    $entry = New-Object Windows.Forms.TextBox
    $entry.Text = $Value
    $entry.SetBounds($X, $Y, $Width, 27)
    $Parent.Controls.Add($entry)
    return $entry
}

function Open-KitFile($Name) {
    $path = Join-Path $PSScriptRoot $Name
    if (Test-Path -LiteralPath $path) { Invoke-Item -LiteralPath $path }
    else { [void][Windows.Forms.MessageBox]::Show("Extract the complete lab kit to open $Name.", 'X500 Lab') }
}

$title = Add-Label $form 'X500 Lab' 20 12 400 42
$title.Font = [Drawing.Font]::new('Segoe UI Semibold', 22)
$title.ForeColor = [Drawing.Color]::FromArgb(15, 54, 77)
$status = Add-Label $form 'Ready' 20 607 850 25
$status.Anchor = 'Bottom,Left,Right'

$tabs = New-Object Windows.Forms.TabControl
$tabs.SetBounds(18, 62, 864, 532)
$tabs.Anchor = 'Top,Bottom,Left,Right'
$form.Controls.Add($tabs)
$piTab = New-Object Windows.Forms.TabPage('Pi and Pixhawk')
$flightTab = New-Object Windows.Forms.TabPage('Campus flight')
$simTab = New-Object Windows.Forms.TabPage('VirtualBox SITL')
$reviewTab = New-Object Windows.Forms.TabPage('Review')
$tabs.TabPages.AddRange(@($piTab, $flightTab, $simTab, $reviewTab))
foreach ($page in $tabs.TabPages) { $page.BackColor = [Drawing.Color]::White }

$culture = [Globalization.CultureInfo]::InvariantCulture
$launcherScript = $PSCommandPath
[void](Add-Label $piTab 'Pi hostname or IPv4' 20 16 190)
$addressEntry = Add-Entry $piTab 20 42 220 $PiAddress
[void](Add-Label $piTab 'Fixed focus (optional)' 259 16 175)
$focusEntry = Add-Entry $piTab 259 42 145
[void](Add-Label $piTab 'Recording duration (s)' 427 16 190)
$durationEntry = Add-Number $piTab 427 42 5 900 120
[void](Add-Label $piTab 'Planned height (m)' 628 16 180)
$plannedEntry = Add-Number $piTab 628 42 0.1 10 1.5 1

$script:piProcess = $null
$script:deployedHost = $null
$script:pendingPiHost = $null
$script:pendingPiAction = $null

function Start-PiAction($SelectedAction) {
    if ($script:piProcess -and !$script:piProcess.HasExited) {
        $status.Text = 'Finish the open Pi session before starting another.'
        return
    }
    $ip = $addressEntry.Text.Trim()
    $lens = $focusEntry.Text.Trim()
    if (!(Test-HostName $ip) -or ($lens -and $lens -notmatch '^[0-9]+(\.[0-9]+)?$')) {
        $status.Text = 'Enter a hostname or IPv4 address. Use a decimal point for fixed focus.'
        return
    }
    $seconds = $durationEntry.Value.ToString($culture)
    $isFlight = $SelectedAction -in @('13', '14')
    $height = if ($isFlight) { $flightHeight.Value.ToString($culture) } else { $plannedEntry.Value.ToString($culture) }
    $arguments = '-NoProfile -ExecutionPolicy RemoteSigned -File "{0}" -PiAction {1} -PiAddress {2} -Duration {3} -Altitude {4}' -f
        $launcherScript, $SelectedAction, $ip, $seconds, $height
    if ($isFlight) {
        $arguments += " -Distance $($flightDistance.Value.ToString($culture))"
        if ($flightCamera.Checked) { $arguments += ' -RecordCamera' }
    }
    if ($lens) { $arguments += " -Focus $lens" }
    if ($script:deployedHost -ne $ip -or $SelectedAction -eq 'update') { $arguments += ' -Upload' }
    $script:pendingPiHost = $ip
    $script:pendingPiAction = $SelectedAction
    try {
        $script:piProcess = Start-Process -FilePath 'powershell.exe' -ArgumentList $arguments -PassThru -WindowStyle Normal
        $status.Text = 'Pi session opened. SSH prompts and the report appear in its terminal.'
    } catch {
        $status.Text = $_.Exception.Message
    }
}

$choices = @(
    @('10', 'Bench preflight / link timing'), @('8', 'Camera + FC recording'), @('7', 'FC telemetry recording'),
    @('6', 'Focus and exposure'), @('9', 'Camera-only recording'), @('2', 'Five-second camera clip'),
    @('1', 'Camera photo'), @('3', 'FC diagnostic report'), @('4', 'Stationary barometer'),
    @('5', 'Pi network address'), @('update', 'Update Pi tools'),
    @('11', 'Pre-arm with GPS lock'), @('12', 'Pre-arm without GPS lock')
)
for ($i = 0; $i -lt $choices.Count; $i++) {
    $x = 20 + ($i % 3) * 266
    $y = 99 + [Math]::Floor($i / 3) * 50
    $button = Add-Button $piTab $choices[$i][1] $x $y 248 { param($sender, $event) Start-PiAction $sender.Tag }
    $button.Tag = $choices[$i][0]
}
[void](Add-Label $piTab 'Pre-arm and link checks use a stationary, disarmed X500 with props removed.' 289 308 520 30)
[void](Add-Label $piTab 'Start a recording, then open Live view while its SSH window is active.' 20 353 810 25)
[void](Add-Button $piTab 'Live view' 20 389 166 { Start-Process 'http://127.0.0.1:8788/' })
[void](Add-Button $piTab 'Copy selected sessions' 202 389 212 { Open-KitFile 'COPY_RESULTS_TO_LAPTOP.cmd' })
[void](Add-Button $piTab 'Review recordings' 430 389 182 { Open-KitFile 'REVIEW_RECORDING.html' })
[void](Add-Button $piTab 'Open field plan' 628 389 166 { Open-KitFile 'START_HERE.html' })

[void](Add-Label $flightTab 'Live X500 routes over the Pi USB connection' 20 20 770 30)
[void](Add-Label $flightTab 'Height above launch (m)' 20 72 200)
$flightHeight = Add-Number $flightTab 20 99 1.5 5 2.0 1
[void](Add-Label $flightTab 'Out-and-back distance per leg (m)' 246 72 360)
$flightDistance = Add-Number $flightTab 246 99 1 8 2.0 1
$flightCamera = New-Object Windows.Forms.CheckBox
$flightCamera.Text = 'Record onboard video and HUD'
$flightCamera.SetBounds(20, 135, 410, 25)
$flightTab.Controls.Add($flightCamera)
[void](Add-Button $flightTab 'GUIDED square (2 x 2 m)' 20 175 218 { Start-PiAction '13' })
[void](Add-Button $flightTab 'GUIDED out and back' 246 175 218 { Start-PiAction '14' })
[void](Add-Label $flightTab 'Set the Pi address and optional fixed focus in Pi and Pixhawk. Select GUIDED while disarmed and review the terminal preflight.' 20 233 790 52)
[void](Add-Label $flightTab 'The transmitter mode switch gives the pilot control. Open drift.html after copying, then choose Onboard video and HUD.' 20 293 790 44)
[void](Add-Button $flightTab 'Copy selected sessions' 20 350 218 { Open-KitFile 'COPY_RESULTS_TO_LAPTOP.cmd' })
[void](Add-Button $flightTab 'Open field plan' 246 350 218 { Open-KitFile 'START_HERE.html' })

$initialRepo = ''
$repoHint = Join-Path $PSScriptRoot 'SITL_PROJECT.txt'
if (Test-Path -LiteralPath $repoHint) { $initialRepo = (Get-Content -LiteralPath $repoHint -Raw).Trim() }
[void](Add-Label $simTab 'Windows folder shared with the Ubuntu VM' 20 16 500)
$repoEntry = Add-Entry $simTab 20 42 620 $initialRepo
[void](Add-Button $simTab 'Browse' 652 36 122 {
    $dialog = New-Object Windows.Forms.FolderBrowserDialog
    if ($dialog.ShowDialog() -eq 'OK') { $repoEntry.Text = $dialog.SelectedPath }
    $dialog.Dispose()
})
[void](Add-Label $simTab 'Simulator height (m)' 20 80 205)
$simHeight = Add-Number $simTab 20 105 1.5 5 2.0 1
[void](Add-Label $simTab 'Physics' 163 80 235)
$physics = New-Object Windows.Forms.ComboBox
$physics.DropDownStyle = 'DropDownList'
$physics.Items.AddRange(@('Gazebo lab grid', 'Built-in Quad X'))
$physics.SelectedIndex = 0
$physics.SetBounds(163, 105, 220, 27)
$simTab.Controls.Add($physics)

$script:simRequest = $null
$script:simResultFolder = $null
$logBox = New-Object Windows.Forms.TextBox
$logBox.Multiline = $true
$logBox.ReadOnly = $true
$logBox.ScrollBars = 'Vertical'
$logBox.Font = [Drawing.Font]::new('Consolas', 9)
$logBox.BackColor = [Drawing.Color]::FromArgb(246, 249, 251)
$logBox.SetBounds(20, 306, 807, 169)
$simTab.Controls.Add($logBox)

function Submit-Simulation($case) {
    if ($script:simRequest) { return }
    $repo = $repoEntry.Text.Trim()
    if (!$repo -or !(Test-Path -LiteralPath (Join-Path $repo 'scripts\run_x500_sitl.py'))) {
        $logBox.Text = 'Select the geolocalization project folder on the Windows PC running VirtualBox.'
        return
    }
    $queue = Join-Path $repo 'output\vm_bridge'
    if (!(Test-Path -LiteralPath (Join-Path $queue 'ready.json'))) {
        $logBox.Text = 'Start the existing VM command bridge. See the field plan for its terminal command.'
        return
    }
    $engine = @('gazebo', 'native')[$physics.SelectedIndex]
    $height = $simHeight.Value.ToString($culture)
    $id = 'gui_' + [DateTime]::UtcNow.ToString('yyyyMMddTHHmmssfffZ')
    $base = Join-Path $queue $id
    $request = @{argv=@('python3', 'scripts/run_x500_sitl.py', '--case', $case, '--engine', $engine,
                       '--altitude', $height, '--run-id', $id); timeout=680} | ConvertTo-Json -Compress
    try {
        [IO.File]::WriteAllText("$base.tmp", $request, [Text.UTF8Encoding]::new($false))
        [IO.File]::Move("$base.tmp", "$base.request.json")
    } catch {
        $logBox.Text = $_.Exception.Message
        return
    }
    $script:simRequest = @{Base=$base; Queued=[DateTime]::UtcNow}
    $script:simResultFolder = Join-Path $repo "output\x500_sitl\$id"
    foreach ($button in $missionButtons) { $button.Enabled = $false }
    $logBox.Text = 'Waiting for the VM command bridge to pick up the test.'
    $status.Text = 'SITL test queued.'
}

$missionChoices = @(
    @('guided_takeoff', 'GUIDED takeoff and land'), @('guided_square', 'GUIDED square (2 x 2 m)'),
    @('all', 'Run all five tests'), @('auto_loiter', 'AUTO takeoff and Loiter'),
    @('guided_loiter', 'GUIDED move and Loiter'), @('camera_hold', 'Camera-only hold (0 GPS)')
)
$missionButtons = for ($i = 0; $i -lt $missionChoices.Count; $i++) {
    $x = 20 + ($i % 3) * 266
    $y = 147 + [Math]::Floor($i / 3) * 46
    $button = Add-Button $simTab $missionChoices[$i][1] $x $y 248 {
        param($sender, $event) Submit-Simulation $sender.Tag
    }
    $button.Tag = $missionChoices[$i][0]
    $button
}
[void](Add-Button $simTab 'Open latest report' 20 244 191 {
    $report = if ($script:simResultFolder) { Join-Path $script:simResultFolder 'performance.html' }
    if ($report -and (Test-Path -LiteralPath $report)) { Invoke-Item -LiteralPath $report }
    else { $status.Text = 'The report appears here when the simulator run finishes.' }
})
[void](Add-Button $simTab 'Open trace folder' 225 244 170 {
    if ($script:simResultFolder -and (Test-Path -LiteralPath $script:simResultFolder)) {
        Invoke-Item -LiteralPath $script:simResultFolder
    } else { $status.Text = 'Run a simulator test to create its result folder.' }
})
[void](Add-Button $simTab 'Open bundled results' 409 244 203 { Open-KitFile 'PERFORMANCE\performance.html' })
[void](Add-Label $simTab 'Flight buttons run in SITL. Camera-only hold uses its own virtual camera.' 20 285 807 20)

[void](Add-Button $reviewTab 'Open a saved image' 20 17 190 {
    $dialog = New-Object Windows.Forms.OpenFileDialog
    $dialog.Filter = 'Camera images|*.jpg;*.jpeg;*.png;*.jfif'
    if ($dialog.ShowDialog() -eq 'OK') {
        try {
            $source = [Drawing.Image]::FromFile($dialog.FileName)
            try { $image = [Drawing.Bitmap]::new($source) } finally { $source.Dispose() }
            if ($picture.Image) { $picture.Image.Dispose() }
            $picture.Image = $image
            $script:mark = $null
            $pixelLabel.Text = 'Click the center of the ground marker to measure its image offset.'
            $picture.Invalidate()
        } catch { $pixelLabel.Text = 'Could not open that image.' }
    }
    $dialog.Dispose()
})
[void](Add-Button $reviewTab 'Review recorded sessions' 224 17 220 { Open-KitFile 'REVIEW_RECORDING.html' })
[void](Add-Button $reviewTab 'Print calibration board' 458 17 200 { Open-KitFile 'PRINT_CALIBRATION_BOARD.html' })
$pixelLabel = Add-Label $reviewTab 'Open an image to measure a ground marker against the frame center.' 20 65 800
$picture = New-Object Windows.Forms.PictureBox
$picture.SizeMode = 'Zoom'
$picture.BackColor = [Drawing.Color]::FromArgb(24, 37, 48)
$picture.SetBounds(20, 102, 807, 371)
$reviewTab.Controls.Add($picture)
$script:mark = $null

function ImageRectangle {
    $image = $picture.Image
    $scale = [Math]::Min($picture.Width / $image.Width, $picture.Height / $image.Height)
    $width = $image.Width * $scale
    $height = $image.Height * $scale
    return [Drawing.RectangleF]::new(($picture.Width - $width) / 2, ($picture.Height - $height) / 2, $width, $height)
}

$picture.Add_MouseClick({
    param($sender, $event)
    if (!$picture.Image) { return }
    $area = ImageRectangle
    if (!$area.Contains($event.X, $event.Y)) { return }
    $u = ($event.X - $area.X) / $area.Width
    $v = ($event.Y - $area.Y) / $area.Height
    $script:mark = [Drawing.PointF]::new($u, $v)
    $dx = ($u - 0.5) * $picture.Image.Width
    $dy = ($v - 0.5) * $picture.Image.Height
    $radius = [Math]::Sqrt($dx * $dx + $dy * $dy)
    $pixelLabel.Text = 'Marker offset {0:+0.0;-0.0;0.0} px right, {1:+0.0;-0.0;0.0} px down. Distance {2:0.0} px.' -f $dx, $dy, $radius
    $picture.Invalidate()
})
$picture.Add_Paint({
    param($sender, $event)
    if (!$picture.Image) { return }
    $area = ImageRectangle
    $x = $area.X + $area.Width / 2
    $y = $area.Y + $area.Height / 2
    $pen = [Drawing.Pen]::new([Drawing.Color]::DeepSkyBlue, 2)
    try {
        $event.Graphics.DrawLine($pen, [single]($x-11), [single]$y, [single]($x+11), [single]$y)
        $event.Graphics.DrawLine($pen, [single]$x, [single]($y-11), [single]$x, [single]($y+11))
        if ($script:mark) {
            $pen.Color = [Drawing.Color]::Orange
            $mx = $area.X + $script:mark.X * $area.Width
            $my = $area.Y + $script:mark.Y * $area.Height
            $event.Graphics.DrawEllipse($pen, [single]($mx-6), [single]($my-6), [single]12, [single]12)
        }
    } finally { $pen.Dispose() }
})

$timer = New-Object Windows.Forms.Timer
$timer.Interval = 750
$timer.Add_Tick({
    if ($script:piProcess -and $script:piProcess.HasExited) {
        $exitCode = $script:piProcess.ExitCode
        if ($exitCode -eq 0 -or ($exitCode -eq 2 -and $script:pendingPiAction -in @('10', '11', '12'))) {
            $script:deployedHost = $script:pendingPiHost
        } else { $script:deployedHost = $null }
        $status.Text = if ($exitCode -eq 0) { 'Pi session finished.' } else { "Pi session ended with status $exitCode." }
        $script:piProcess.Dispose()
        $script:piProcess = $null
    }
    if (!$script:simRequest) { return }
    $job = $script:simRequest
    if (Test-Path -LiteralPath "$($job.Base).result.log") {
        try {
            $latest = (Get-Content -LiteralPath "$($job.Base).result.log" -Encoding UTF8 -Tail 80 -ErrorAction Stop) -join [Environment]::NewLine
            if ($latest -and $latest -ne $logBox.Text) {
                $logBox.Text = $latest
                $logBox.SelectionStart = $latest.Length
                $logBox.ScrollToCaret()
            }
        } catch { }
    } elseif (([DateTime]::UtcNow - $job.Queued).TotalSeconds -ge 15) {
        $logBox.Text = 'Still queued. Leave the Ubuntu VM and command bridge running so the request can start.'
    }
    if (Test-Path -LiteralPath "$($job.Base).result.json") {
        try {
            $result = Get-Content -LiteralPath "$($job.Base).result.json" -Raw -ErrorAction Stop | ConvertFrom-Json
            $status.Text = if ($result.returncode -eq 0) { 'SITL test passed.' } else { 'SITL test needs review. Open its logs.' }
            $script:simRequest = $null
            foreach ($button in $missionButtons) { $button.Enabled = $true }
        } catch { }
    }
})
$timer.Start()
try { [void]$form.ShowDialog() } finally {
    $timer.Dispose()
    if ($picture.Image) { $picture.Image.Dispose() }
    $form.Dispose()
}
