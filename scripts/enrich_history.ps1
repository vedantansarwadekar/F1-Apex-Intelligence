# Extend real data back to 1950, add official standings + circuit history, refresh 2014+ (driver URLs), portraits.
$py = Join-Path $PSScriptRoot "..\.venv\Scripts\python.exe"
& $py -m apex ingest history
& $py -m apex ingest jolpica --seasons 2014 2015 2016 2017 2018 2019 2020 2021 2022 2023 2024 2025 2026
& $py -m apex ingest media
