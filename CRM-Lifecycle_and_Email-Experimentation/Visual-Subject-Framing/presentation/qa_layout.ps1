param(
    [Parameter(Mandatory = $true)][string]$Pptx,
    [Parameter(Mandatory = $true)][string]$Out
)
# Layout QA with the installed PowerPoint: tables are re-laid out by PowerPoint (row heights grow with their text), so Shape.Height of a table and
# TextFrame2.TextRange.BoundHeight of a text box are the REAL rendered sizes that python-pptx geometry cannot know.
#   table-overflow  a table ends below the content limit (7.0 in), i.e. it runs into the footer or off the slide
#   text-overflow   a text box's text is taller than its box by more than 3 pt (it spills over what is below it)
#   off-slide       text that starts on the slide but ends below the content limit
#   table-overlap   a table's real rectangle overlaps another non-background shape (callout, picture, chart, text) by more than ~30 pt^2
# Content limit = 504 pt; the footer and page number sit below 505 pt and are ignored.
$LIMIT = 504.0
# PowerPoint is one shared COM instance (and each script quits it): serialise concurrent callers
$mutex = New-Object System.Threading.Mutex($false, 'Global\vsf_deck_powerpoint')
[void]$mutex.WaitOne()
$app = New-Object -ComObject PowerPoint.Application
$lines = New-Object System.Collections.Generic.List[string]
$lines.Add("slide|issue|shape|detail")
try {
    $pres = $app.Presentations.Open($Pptx, $true, $false, $false)
    foreach ($sl in $pres.Slides) {
        $i = $sl.SlideIndex
        $tables = @(); $others = @()
        foreach ($sh in $sl.Shapes) {
            if ($sh.Top -ge 505) { continue }
            $big = ($sh.Width -gt 900 -and $sh.Height -gt 500)                 # full-slide background rectangles
            if ($sh.HasTable) {
                $tables += $sh
                $bottom = $sh.Top + $sh.Height
                if ($bottom -gt $LIMIT) { $lines.Add("$i|table-overflow|$($sh.Name)|ends at $([math]::Round($bottom / 72, 2)) in (limit 7.0), height $([math]::Round($sh.Height / 72, 2)) in") }
            }
            elseif ($sh.HasTextFrame -and $sh.TextFrame.HasText) {
                $tr = $sh.TextFrame2.TextRange
                $bh = $tr.BoundHeight
                if ($bh -gt $sh.Height + 3) { $lines.Add("$i|text-overflow|$($sh.Name)|text $([math]::Round($bh)) pt in a $([math]::Round($sh.Height)) pt box: '$($sh.TextFrame.TextRange.Text.Substring(0, [math]::Min(50, $sh.TextFrame.TextRange.Text.Length)).Replace("`r", ' '))'") }
                if (($sh.Top + $bh) -gt $LIMIT -and $sh.Top -lt $LIMIT) { $lines.Add("$i|off-slide|$($sh.Name)|text ends at $([math]::Round(($sh.Top + $bh) / 72, 2)) in") }
                if (-not $big) { $others += $sh }
            }
            elseif (-not $big) { $others += $sh }
        }
        foreach ($t in $tables) {
            foreach ($o in $others) {
                $ix = [math]::Min($t.Left + $t.Width, $o.Left + $o.Width) - [math]::Max($t.Left, $o.Left)
                $iy = [math]::Min($t.Top + $t.Height, $o.Top + $o.Height) - [math]::Max($t.Top, $o.Top)
                if ($ix -gt 5 -and $iy -gt 6 -and ($ix * $iy) -gt 30 -and ($o.Width * $o.Height) -lt (0.9 * $t.Width * $t.Height + 0.1 * 960 * 540 * 4)) {
                    $lines.Add("$i|table-overlap|$($o.Name)|overlaps the table by $([math]::Round($ix)) x $([math]::Round($iy)) pt")
                }
            }
        }
    }
    $pres.Close()
}
finally {
    $app.Quit()
    $mutex.ReleaseMutex()
}
[System.IO.File]::WriteAllLines($Out, $lines)
