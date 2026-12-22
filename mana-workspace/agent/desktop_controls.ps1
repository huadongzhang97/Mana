$ErrorActionPreference = 'Stop'
[Console]::OutputEncoding = [Text.UTF8Encoding]::new($false)
Add-Type -AssemblyName UIAutomationClient
Add-Type -AssemblyName UIAutomationTypes

$request = [Console]::In.ReadLine() | ConvertFrom-Json
$root = [Windows.Automation.AutomationElement]::FromHandle([IntPtr][long]$request.hwnd)
if ($root.Current.ProcessId -ne $request.pid) { throw 'Window owner changed' }
function Read-ManaDropDownOptions([IntPtr]$handle, [uint32]$owner) {
    if (-not ('ManaDropDowns' -as [type])) {
Add-Type -AssemblyName Accessibility
Add-Type -ReferencedAssemblies Accessibility -TypeDefinition @'
using System;
using System.Collections.Generic;
using System.Runtime.InteropServices;
using Accessibility;
public static class ManaDropDowns {
    [StructLayout(LayoutKind.Sequential)]
    struct ComboInfo {
        public int size, a,b,c,d, e,f,g,h, state;
        public IntPtr box,edit,list;
    }
    [DllImport("user32.dll")] static extern int GetWindowLongW(IntPtr h, int index);
    [DllImport("user32.dll")] static extern bool GetComboBoxInfo(IntPtr h, ref ComboInfo info);
    [DllImport("user32.dll")] static extern uint GetWindowThreadProcessId(IntPtr h, out uint pid);
    [DllImport("oleacc.dll")] static extern int AccessibleObjectFromWindow(IntPtr h, uint id, ref Guid iid, [MarshalAs(UnmanagedType.Interface)] out IAccessible acc);
    public static string[] Options(IntPtr handle, uint expected) {
        // CBS_DROPDOWNLIST only. Editable combo histories are private.
        if ((GetWindowLongW(handle,-16)&3)!=3) return null;
        ComboInfo info = new ComboInfo();
        info.size=Marshal.SizeOf(typeof(ComboInfo));
        if (!GetComboBoxInfo(handle,ref info) || info.box!=handle || info.list==IntPtr.Zero) return null;
        uint owner;
        if (GetWindowThreadProcessId(info.list,out owner)==0 || owner!=expected) return null;
        Guid iid=typeof(IAccessible).GUID;
        IAccessible list;
        if (AccessibleObjectFromWindow(info.list,0xFFFFFFFC,ref iid,out list)!=0 || list==null) return null;
        int count=list.accChildCount;
        if(count<2 || count>48 || (Convert.ToInt32(list.get_accState(0))&0x20000000)!=0) return null;
        var names=new List<string>();
        for(int i=1;i<=count;i++){
            int state=Convert.ToInt32(list.get_accState(i));
            if((state&0x20000000)!=0)return null;
            string label=list.get_accName(i);
            if(String.IsNullOrWhiteSpace(label) || label.Length>100)return null;
            names.Add(((state&2)!=0?"* ":"")+label);
        }
        return names.ToArray();
    }
}
'@
    }
    [ManaDropDowns]::Options($handle, $owner)
}
if ($request.taskbar_title) {
    $desktop = [Windows.Automation.AutomationElement]::RootElement
    $condition = [Windows.Automation.PropertyCondition]::new(
        [Windows.Automation.AutomationElement]::ClassNameProperty, 'Shell_TrayWnd')
    $bar = $desktop.FindFirst([Windows.Automation.TreeScope]::Children, $condition)
    if (!$bar -or $bar.Current.IsOffscreen) { throw 'Taskbar unavailable' }
    $prefix = '^' + [regex]::Escape([string]$request.taskbar_title) + '\s+[-\u2013\u2014]\s+1\s+\S'
    $buttonCondition = [Windows.Automation.PropertyCondition]::new(
        [Windows.Automation.AutomationElement]::ControlTypeProperty, [Windows.Automation.ControlType]::Button)
    $buttons = @($bar.FindAll([Windows.Automation.TreeScope]::Descendants, $buttonCondition) |
        Where-Object { !$_.Current.IsOffscreen -and $_.Current.Name -match $prefix -and
                       $_.Current.AutomationId -like 'Appid:*' })
    if ($buttons.Count -ne 1) { throw 'Taskbar window is missing or ambiguous' }
    $rect = $buttons[0].Current.BoundingRectangle
    if ($rect.Width -le 0 -or $rect.Height -le 0) { throw 'Taskbar button has no bounds' }
    [ordered]@{x=[int]($rect.Left+$rect.Width/2); y=[int]($rect.Top+$rect.Height/2);
               taskbar=[long]$bar.Current.NativeWindowHandle} | ConvertTo-Json -Compress
    exit
}
$walker = [Windows.Automation.TreeWalker]::ControlViewWalker
$queue = [Collections.Generic.Queue[object]]::new()
# The focused editor can be deeper than the bounded control-tree scan. Only
# prioritize it after verifying its ancestor chain belongs to this window.
if (!$request.query) {
    try {
        $focus = [Windows.Automation.AutomationElement]::FocusedElement
        $rootId = $root.GetRuntimeId() -join '.'
        $ancestor = $focus
        for ($i = 0; $ancestor -and $i -lt 40; $i++) {
            if ($ancestor.Current.IsPassword) { break }
            if (($ancestor.GetRuntimeId() -join '.') -eq $rootId) {
                if ($i -gt 0) { $queue.Enqueue(@{node=$focus; depth=0; group=$null; focusOnly=$true}) }
                break
            }
            $ancestor = $walker.GetParent($ancestor)
        }
    } catch {
        # Focus can move while the provider enumerates its parents.
    }
}
$queue.Enqueue(@{node=$root; depth=0; group=$null})
$controls = @()
$focusId = $null
$visited = 0
$maxNodes = 700
$scanTime = [Diagnostics.Stopwatch]::StartNew()
while ($queue.Count -and $visited -lt $maxNodes) {
    # Keep the ordinary window view responsive with slow accessibility providers.
    # A fast provider can expose the actual value editor below several panes.
    if (!$request.action -and !$request.query -and $visited -ge 200 -and $scanTime.ElapsedMilliseconds -gt 1800) { break }
    $pending = $queue.Dequeue()
    $element = $pending.node
    $visited++
    $entry = $element.Current
    if ($entry.IsPassword) { continue }
    $rect = $entry.BoundingRectangle
    $name = $entry.Name
    $role = $entry.ControlType.ProgrammaticName -replace '^ControlType\.', ''
    $matches = !$request.query -or (($name + ' ' + $role).IndexOf(
        [string]$request.query, [StringComparison]::OrdinalIgnoreCase) -ge 0)
    $visible = !$entry.IsOffscreen -and $rect.Width -gt 0 -and $rect.Height -gt 0
    # A settings row or grouped form often carries the human-readable name,
    # while the editable child exposes only its key or has no label.
    $inside = $pending.depth -gt 0 -and $role -in @('Edit','Spinner','Slider','ComboBox','CheckBox','RadioButton','Button','ListBox')
    # Text-input proxies in virtual editors can own real keyboard focus while
    # having no clickable rectangle. They are valid text observations only.
    $keyboardOnly = !$visible -and $pending.focusOnly -and $entry.HasKeyboardFocus -and $role -in @('Edit','Document')
    if (($matches -or $inside) -and $element -ne $root -and ($visible -or $keyboardOnly)) {
        $id = ($element.GetRuntimeId() -join '.')
        $label = [string]$name
        if ($label.Length -gt 2048) { $label = $label.Substring(0,1024) + ' [...] ' + $label.Substring($label.Length-1024) }
        $invoke = $null
        $value = $null
        $toggle = $null
        $selection = $null
        $expand = $null
        $state = $null
        $actions = @()
        if ($entry.IsEnabled -and $element.TryGetCurrentPattern([Windows.Automation.InvokePattern]::Pattern, [ref]$invoke)) { $actions += 'invoke' }
        if ($entry.IsEnabled -and $element.TryGetCurrentPattern([Windows.Automation.ValuePattern]::Pattern, [ref]$value) -and !$value.Current.IsReadOnly) { $actions += 'set_value' }
        if ($entry.IsEnabled -and $element.TryGetCurrentPattern([Windows.Automation.TogglePattern]::Pattern, [ref]$toggle)) {
            $state = [string]$toggle.Current.ToggleState
            $actions += @('check', 'uncheck')
        }
        if ($entry.IsEnabled -and $element.TryGetCurrentPattern([Windows.Automation.SelectionItemPattern]::Pattern, [ref]$selection)) {
            if (!$state) { $state = if ($selection.Current.IsSelected) { 'selected' } else { 'not selected' } }
            $actions += 'select'
        }
        if ($entry.IsEnabled -and $element.TryGetCurrentPattern([Windows.Automation.ExpandCollapsePattern]::Pattern, [ref]$expand) -and $expand.Current.ExpandCollapseState -ne 'LeafNode') {
            if (!$state) { $state = [string]$expand.Current.ExpandCollapseState }
            $actions += @('expand', 'collapse')
        }
        if ($request.action -and $request.control -eq $id) {
            if ($actions -notcontains $request.action -or $request.role -ne $role -or $request.label -cne $label) { throw 'Control changed since observation' }
            switch ($request.action) {
                'invoke'    { $invoke.Invoke() }
                'set_value' { $value.SetValue($request.text) }
                'select'    { if (!$selection.Current.IsSelected) { $selection.Select() } }
                'expand'    { if ($expand.Current.ExpandCollapseState -ne 'Expanded') { $expand.Expand() } }
                'collapse'  { if ($expand.Current.ExpandCollapseState -ne 'Collapsed') { $expand.Collapse() } }
                { $_ -in 'check','uncheck' } {
                    $target = if ($_ -eq 'check') { 'On' } else { 'Off' }
                    if ($toggle.Current.ToggleState -ne $target) { $toggle.Toggle() }
                    if ($toggle.Current.ToggleState -ne $target) { throw 'Toggle changed state; observe before retrying' }
                }
            }
            Write-Output '{"performed":true}'
            exit
        }
        $row = @{label=$label; role=$role; control=$id; actions=$actions}
        if (!$entry.IsEnabled) { $row.disabled = $true }
        # Some native drop-downs have a UIA pane proxy with no selection
        # pattern. Keep the original control identity for input validation.
        if (!$request.action -and $visible -and $entry.IsEnabled -and
            $entry.ClassName -in @('ComboBox','AppControlHost') -and $entry.NativeWindowHandle -and
            $entry.ProcessId -eq $request.pid -and $role -in @('Pane','ComboBox')) {
            try {
                $choices = @(Read-ManaDropDownOptions ([IntPtr]$entry.NativeWindowHandle) $request.pid)
                if ($choices.Count -gt 1) {
                    $row.choice_labels = @($choices | ForEach-Object { $_ -replace '^\* ','' })
                    $current = @($choices | Where-Object { $_.StartsWith('* ') })
                    if ($current.Count -eq 1) { $row.choice_selected = $current[0].Substring(2) }
                }
            } catch { } # Optional provider. A vanished list is not a valid observation.
        }
        if ($keyboardOnly) {
            $row.keyboard_only = $true
            $row.x = $row.y = $row.width = $row.height = 0
            $row.actions = @()
        } else {
            $row.x=[int]$rect.X; $row.y=[int]$rect.Y
            $row.width=[int]$rect.Width; $row.height=[int]$rect.Height
        }
        if ($role -in @('Edit','Spinner','Slider','ComboBox') -and $value -and $value.Current.Value.Length -le 128) { $row.value = [string]$value.Current.Value }
        elseif ($state) { $row.value = $state }
        if ($inside -and $pending.group -and ($request.query -or $role -in @('Edit','Spinner','Slider','ComboBox'))) { $row.group_label = $pending.group }
        if ($entry.HasKeyboardFocus) {
            $row.focused = $true
            if ($role -eq 'Edit' -and $value -and !$value.Current.IsReadOnly -and $name -match '\.jsonc?(?:\s|$)') {
                $buffer = [string]$value.Current.Value
                if ($buffer.Length -le 4096 -and $buffer.TrimStart().StartsWith('{') -and $buffer.TrimEnd().EndsWith('}')) {
                    $row.editor_value = $buffer
                }
            }
            if ($role -in @('Edit','Document') -and !$request.action) {
                try {
                    $pattern = $null
                    if ($element.TryGetCurrentPattern([Windows.Automation.TextPattern]::Pattern, [ref]$pattern)) {
                        $selectionRanges = @($pattern.GetSelection())
                        if ($selectionRanges.Count -eq 1) {
                            $selectionRange = $selectionRanges[0]
                            $left = $selectionRange.Clone()
                            $right = $selectionRange.Clone()
                            $left.MoveEndpointByRange('End', $selectionRange, 'Start')
                            $right.MoveEndpointByRange('Start', $selectionRange, 'End')
                            [void]$left.MoveEndpointByUnit('Start', 'Character', -48)
                            [void]$right.MoveEndpointByUnit('End', 'Character', 48)
                            $row.caret = @{before=$left.GetText(48); selected=$selectionRange.GetText(48); after=$right.GetText(48)}
                            if ($role -eq 'Edit' -and $name -match '\.jsonc?(?:[,\s]|$)') {
                                $selectedText = $selectionRange.GetText(4097)
                                if ($selectedText.Length -le 4096 -and $selectedText.TrimStart().StartsWith('{') -and
                                    $selectedText.TrimEnd().EndsWith('}')) { $row.selected_document = $selectedText }
                            }
                        }
                        # Retain exact visible syntax in a source editor. Do not read
                        # the document beyond the viewport or reconstruct it with OCR.
                        $ranges = @($pattern.GetVisibleRanges())
                        if ($ranges.Count -eq 1) {
                            $document = $pattern.DocumentRange
                            $range = $ranges[0]
                            $text = $range.GetText(2049)
                            if ($text.Length -le 2048 -and $text.TrimStart().StartsWith('{') -and
                                $range.CompareEndpoints('Start',$document,'Start') -eq 0 -and
                                $range.CompareEndpoints('End',$document,'End') -eq 0) {
                                $row.visible_document = $text
                            }
                        }
                    }
                } catch {
                    # Some text providers expose selections only in accessibility mode.
                }
            }
        }
        if (([string]$name).Length -gt 2048) { $row.label_truncated = $true }
        if ($id -ne $focusId) { $controls += $row }
        elseif ($row.group_label) { $controls[0].group_label = $row.group_label }
        if ($pending.focusOnly) { $focusId = $id }
    }
    if ($pending.focusOnly) { continue }
    $depth = [Math]::Max(0, $pending.depth - 1)
    $group = $pending.group
    if ($matches -and $visible -and $element -ne $root -and $name -and
        $role -in @('TreeItem','ListItem','DataItem','Group')) {
        $depth = 3
        $group = $name.Substring(0, [Math]::Min(256, $name.Length))
    }
    $child = $walker.GetFirstChild($element)
    while ($null -ne $child -and ($queue.Count + $visited) -lt $maxNodes) {
        $queue.Enqueue(@{node=$child; depth=$depth; group=$group})
        $child = $walker.GetNextSibling($child)
    }
}
if ($request.action) { throw 'Control no longer available' }
if ($focusId -and $controls.Count -and $controls[0].control -eq $focusId -and
        $controls[0].focused -and $controls[0].role -eq 'Edit' -and
        $controls[0].actions -contains 'set_value') {
    # The provider of an inactive embedded document may retain its own local
    # focus flag. Bind a positive OS focus observation to the same edit at
    # both ends of the tree walk. A query, password or race provides no proof.
    try {
        $currentFocus = [Windows.Automation.AutomationElement]::FocusedElement
        if ($null -ne $currentFocus -and !$currentFocus.Current.IsPassword -and
                $currentFocus.Current.IsEnabled -and $currentFocus.Current.HasKeyboardFocus -and
                ($currentFocus.GetRuntimeId() -join '.') -eq $focusId -and
                [Windows.Automation.Automation]::Compare($focus, $currentFocus)) {
            $controls[0].verified_keyboard_owner = $true
        }
    } catch {
        # A transient or unavailable provider cannot resolve conflicting flags.
    }
}
if ($controls.Count -gt 80) {
    $rank = {
        if ($_.focused) { 0 }
        elseif ($_.choice_labels -or ($_.role -in @('Edit','Spinner','Slider','ComboBox') -and $_.actions.Count)) { 1 }
        elseif ($_.label -and $_.actions.Count) { 2 }
        elseif ($_.label) { 3 }
        else { 4 }
    }
    $controls = @($controls | Sort-Object -Property $rank | Select-Object -First 80)
}
ConvertTo-Json -InputObject @($controls) -Depth 4 -Compress
