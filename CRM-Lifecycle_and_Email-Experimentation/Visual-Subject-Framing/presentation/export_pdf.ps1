param(
    [Parameter(Mandatory = $true)][string]$Pptx,
    [Parameter(Mandatory = $true)][string]$Pdf,
    [string]$PngDir = ""
)
# Export a deck to PDF (and optionally one PNG per slide) with the installed PowerPoint.
# PowerPoint is one shared COM instance (and each script quits it): serialise concurrent callers
$mutex = New-Object System.Threading.Mutex($false, 'Global\vsf_deck_powerpoint')
[void]$mutex.WaitOne()
$app = New-Object -ComObject PowerPoint.Application
try {
    $pres = $app.Presentations.Open($Pptx, $true, $false, $false)      # read-only, untitled, no window
    $pres.SaveAs($Pdf, 32)                                              # ppSaveAsPDF
    if ($PngDir -ne "") {
        New-Item -ItemType Directory -Force -Path $PngDir | Out-Null
        $pres.Export($PngDir, "PNG", 1600, 900)
    }
    $pres.Close()
}
finally {
    $app.Quit()
    $mutex.ReleaseMutex()
}
