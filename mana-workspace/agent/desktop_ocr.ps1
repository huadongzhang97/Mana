$ErrorActionPreference = 'Stop'
[Console]::OutputEncoding = [Text.UTF8Encoding]::new($false)
Add-Type -AssemblyName System.Runtime.WindowsRuntime
$null = [Windows.Storage.StorageFile,Windows.Storage,ContentType=WindowsRuntime]
$null = [Windows.Graphics.Imaging.BitmapDecoder,Windows.Graphics.Imaging,ContentType=WindowsRuntime]
$null = [Windows.Media.Ocr.OcrEngine,Windows.Foundation,ContentType=WindowsRuntime]
$asTask = [System.WindowsRuntimeSystemExtensions].GetMethods() | Where-Object {
    $_.Name -eq 'AsTask' -and $_.GetParameters().Count -eq 1 -and
    $_.GetParameters()[0].ParameterType.Name -eq 'IAsyncOperation`1'
} | Select-Object -First 1
function Await($operation, [Type]$type) {
    $task = $asTask.MakeGenericMethod($type).Invoke($null, @($operation))
    $task.Wait()
    $task.Result
}
$request = [Console]::In.ReadLine() | ConvertFrom-Json
$engine = [Windows.Media.Ocr.OcrEngine]::TryCreateFromUserProfileLanguages()
$languagePattern = if ($request.chinese) { 'zh*' } else { 'en*' }
$lang = [Windows.Media.Ocr.OcrEngine]::AvailableRecognizerLanguages |
        Where-Object { $_.LanguageTag -like $languagePattern } | Select-Object -First 1
if ($lang) { $engine = [Windows.Media.Ocr.OcrEngine]::TryCreateFromLanguage($lang) }
if (!$engine) { throw 'No installed OCR language' }
$file = Await ([Windows.Storage.StorageFile]::GetFileFromPathAsync($request.path)) ([Windows.Storage.StorageFile])
$stream = Await ($file.OpenAsync([Windows.Storage.FileAccessMode]::Read)) ([Windows.Storage.Streams.IRandomAccessStream])
try {
    $decoder = Await ([Windows.Graphics.Imaging.BitmapDecoder]::CreateAsync($stream)) ([Windows.Graphics.Imaging.BitmapDecoder])
    $bitmap = Await ($decoder.GetSoftwareBitmapAsync()) ([Windows.Graphics.Imaging.SoftwareBitmap])
    try {
        $result = Await ($engine.RecognizeAsync($bitmap)) ([Windows.Media.Ocr.OcrResult])
        $lines = @($result.Lines | Select-Object -First 100 | ForEach-Object {
            $bounds = @($_.Words | ForEach-Object { $_.BoundingRect })
            if ($bounds.Count -gt 0) {
                $left = ($bounds | Measure-Object -Property X -Minimum).Minimum
                $top = ($bounds | Measure-Object -Property Y -Minimum).Minimum
                $right = ($bounds | Measure-Object -Property Right -Maximum).Maximum
                $bottom = ($bounds | Measure-Object -Property Bottom -Maximum).Maximum
                @{text=$_.Text; x=[int][Math]::Floor($left); y=[int][Math]::Floor($top);
                  width=[int][Math]::Ceiling($right - $left); height=[int][Math]::Ceiling($bottom - $top);
                  words=@($_.Words | ForEach-Object { @{text=$_.Text; x=$_.BoundingRect.X; right=$_.BoundingRect.Right} })}
            }
        })
        ConvertTo-Json -Depth 6 -Compress -InputObject @{lines=$lines; language=$engine.RecognizerLanguage.LanguageTag}
    } finally { $bitmap.Dispose() }
} finally { $stream.Dispose() }
