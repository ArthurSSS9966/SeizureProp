$ErrorActionPreference = 'Stop'
Set-Location 'D:\BlcRepo\LabCode\SeizureProp'
$env:PYTHONPATH = 'src;tools'
$env:CUBLAS_WORKSPACE_CONFIG = ':4096:8'
$env:PYTHONUNBUFFERED = '1'
& 'C:/Users/arthu/anaconda3/envs/seizure/python.exe' -u tools/supervise_onset_random_seed_controls.py
exit $LASTEXITCODE
