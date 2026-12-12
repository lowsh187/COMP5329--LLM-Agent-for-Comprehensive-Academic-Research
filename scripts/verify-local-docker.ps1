$ErrorActionPreference = 'Stop'

function Invoke-Docker {
    & docker @args
    if ($LASTEXITCODE -ne 0) {
        throw "Docker command failed with exit code $LASTEXITCODE."
    }
}

$root = Split-Path -Parent $PSScriptRoot
$reportDirectory = Join-Path $root 'tmp'
$report = Join-Path $reportDirectory 'verify-local-docker.log'
$backup = Join-Path $root 'backend/baselines/20261123-p0/backup/research-p0.dump'
$expectedHash = '897b70fc02058ba80db6082abce76e15ba897447e627bfa3bb042a544608953e'
if ((Get-FileHash -LiteralPath $backup -Algorithm SHA256).Hash -ne $expectedHash) {
    throw 'The source database backup does not match its recorded SHA-256.'
}

Invoke-Docker version --format 'Docker Engine {{.Server.Version}}'
New-Item -ItemType Directory -Path $reportDirectory -Force | Out-Null
$checkId = [Guid]::NewGuid().ToString('N')
$databaseContainer = "research-check-$checkId"
$testImage = "research-local-verify:$checkId"
$testPassword = [Guid]::NewGuid().ToString('N')
$dbImage = 'pgvector/pgvector:0.8.7-pg17-trixie'
$backupMount = "type=bind,source=$backup,target=/tmp/research-p0.dump,readonly"
$containerId = $null
$imageBuilt = $false
try {
    Invoke-Docker build --file (Join-Path $root 'backend/Dockerfile') --tag $testImage $root
    $imageBuilt = $true
    $containerId = Invoke-Docker run -d --name $databaseContainer --network none --tmpfs /var/lib/postgresql/data -e "POSTGRES_PASSWORD=$testPassword" --mount $backupMount $dbImage
    $ready = $false
    for ($attempt = 0; $attempt -lt 30; $attempt++) {
        docker exec $databaseContainer pg_isready -q -h 127.0.0.1 -U postgres -d postgres
        if ($LASTEXITCODE -eq 0) {
            $ready = $true
            break
        }
        Start-Sleep -Seconds 1
    }
    if (-not $ready) {
        Invoke-Docker logs --tail=35 $databaseContainer
        throw 'Isolated PostgreSQL did not become ready.'
    }

    Invoke-Docker exec $databaseContainer createdb -U postgres restore_check
    Invoke-Docker exec $databaseContainer pg_restore -U postgres --dbname=restore_check --exit-on-error --no-owner --no-privileges /tmp/research-p0.dump
    $sql = 'SELECT (SELECT count(*) FROM jobs), (SELECT count(*) FROM runs), (SELECT count(*) FROM papers), (SELECT count(*) FROM fulltext_documents);'
    $counts = Invoke-Docker exec $databaseContainer psql -U postgres -d restore_check -X -At -v ON_ERROR_STOP=1 -c $sql
    if ($counts -ne '10|5|156|4') {
        throw "Unexpected restore counts (jobs|runs|papers|fulltext_documents): $counts"
    }
    "RESTORE OK (jobs|runs|papers|fulltext_documents): $counts" | Tee-Object -FilePath $report

    Invoke-Docker exec $databaseContainer createdb -U postgres suite_check
    $testUrl = "postgresql://postgres:${testPassword}@127.0.0.1:5432/suite_check"
    $runArgs = @('run', '--rm', '--network', "container:$databaseContainer",
        '-e', "RESEARCH_TEST_DATABASE_URL=$testUrl", '-e', "DATABASE_URL=$testUrl")
    foreach ($relativePath in @('tests', 'experiments', 'docs/reliability_baseline.md', 'data/retrieval_snapshots')) {
        $source = Join-Path (Join-Path $root 'backend') $relativePath
        $runArgs += @('--mount', "type=bind,source=$source,target=/srv/research/$relativePath,readonly")
    }
    $runner = "import sys,runpy; sys.stderr=sys.stdout; runpy.run_module('unittest',run_name='__main__')"
    $runArgs += @($testImage, 'python', '-c', $runner, 'discover', '-s', 'tests', '-v')
    & docker @runArgs | Tee-Object -FilePath $report -Append
    $testExitCode = $LASTEXITCODE
    if ($testExitCode -ne 0) {
        throw "Linux backend tests exited with code $testExitCode. Full report: $report"
    }
    Write-Output 'LINUX BACKEND TEST SUITE COMPLETED'
}
finally {
    if ($containerId) {
        & docker rm -f $databaseContainer | Out-Null
        if ($LASTEXITCODE -ne 0) { Write-Warning "Could not remove $databaseContainer." }
    }
    if ($imageBuilt) {
        & docker image rm $testImage | Out-Null
        if ($LASTEXITCODE -ne 0) { Write-Warning "Could not remove $testImage." }
    }
}
