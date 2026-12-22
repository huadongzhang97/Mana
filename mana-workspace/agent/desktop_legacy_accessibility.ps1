$ErrorActionPreference = 'Stop'
[Console]::OutputEncoding = [Text.UTF8Encoding]::new($false)
Add-Type -AssemblyName Accessibility
Add-Type -ReferencedAssemblies Accessibility -TypeDefinition @'
using System;
using System.Collections.Generic;
using System.Runtime.InteropServices;
using Accessibility;

public static class ManaVisibleAccessibility {
    [DllImport("user32.dll")] static extern uint GetWindowThreadProcessId(IntPtr window, out uint pid);
    [DllImport("oleacc.dll")] static extern int AccessibleObjectFromWindow(IntPtr window, uint id,
        ref Guid iid, [MarshalAs(UnmanagedType.Interface)] out IAccessible root);
    [DllImport("oleacc.dll")] static extern int AccessibleChildren(IAccessible parent, int first, int count,
        [Out, MarshalAs(UnmanagedType.LPArray, SizeParamIndex=2)] object[] children, out int found);
    class Node {
        public IAccessible parent; public object child; public string path;
        public int[] clip;
        public Node(IAccessible p, object c, string k, int[] bounds=null) { parent=p; child=c; path=k; clip=bounds; }
    }
    static int[] ChildClip(Node node, string role) {
        // A scrollable content panel can extend below its viewport. The child
        // may still report a client coordinate and omit STATE_SYSTEM_OFFSCREEN.
        var clip=node.clip;
        if(role!="Accessible") return clip;
        try {
            int x,y,w,h;
            node.parent.accLocation(out x,out y,out w,out h,node.child);
            if(w<=0 || h<=0) return clip;
            if(clip==null) return new int[]{x,y,x+w,y+h};
            return new int[]{Math.Max(x,clip[0]),Math.Max(y,clip[1]),
                             Math.Min(x+w,clip[2]),Math.Min(y+h,clip[3])};
        } catch(COMException){} catch(NotImplementedException){}
        return clip;
    }
    static string Role(int role) {
        switch(role) {
            case 12:return "MenuItem"; case 15:return "Document"; case 20:return "Text";
            case 28:return "Row"; case 29:return "Cell"; case 30:return "Link"; case 33:return "List";
            case 34:return "ListItem"; case 36:return "TreeItem"; case 37:return "TabItem"; case 41:return "Text";
            case 42:return "Edit"; case 43:return "Button"; case 44:return "CheckBox";
            case 45:return "RadioButton"; case 46:return "ComboBox"; case 48:return "ProgressBar";
            case 51:return "Slider"; case 52:return "Spinner";
            default:return "Accessible";
        }
    }
    public static List<Dictionary<string,object>> Read(IntPtr window, uint expected, string query,
          string target,string expectedRole,string expectedLabel,string action,string text,int[] client,int[] box) {
        var rows=new List<Dictionary<string,object>>();
        uint pid; GetWindowThreadProcessId(window,out pid);
        if(pid!=expected) throw new InvalidOperationException("Window owner changed");
        Guid iid=typeof(IAccessible).GUID; IAccessible root;
        if(AccessibleObjectFromWindow(window,0xfffffffc,ref iid,out root)<0 || root==null) return rows;
        var queue=new Queue<Node>(); queue.Enqueue(new Node(root,0,"root"));
        int limit=String.IsNullOrEmpty(query) && String.IsNullOrEmpty(action)?320:700;
        for(int visited=0;queue.Count>0 && visited<limit;visited++) {
            var node=queue.Dequeue(); var parent=node.parent; var child=node.child;
            try {
                int state=Convert.ToInt32(parent.get_accState(child));
                if((state&0x20000000)!=0) continue; // protected fields and descendants
                int rawRole=Convert.ToInt32(parent.get_accRole(child));
                string role=Role(rawRole), label=parent.get_accName(child) ?? "";
                bool numeric = role=="Slider" || role=="Spinner";
                if((state & 0x18000)==0 && (label.Length!=0 || role=="Edit" || numeric) &&
                    (String.IsNullOrEmpty(query) || (label+" "+role).IndexOf(query,StringComparison.OrdinalIgnoreCase)>=0)){
                    int x,y,w,h; parent.accLocation(out x,out y,out w,out h,child);
                    if(w>0 && h>0) {
                        var row=new Dictionary<string,object>();
                        row["label"]=label.Length<=2048?label:label.Substring(0,2048);
                        var actions=new List<string>();
                        if((state&1)==0) {
                            if((role=="Edit" || role=="Spinner") && (state&64)==0)actions.Add("set_value");
                            if((role=="TabItem" || role=="ListItem" || role=="TreeItem") && (state&0x200000)!=0)actions.Add("select");
                            if(role=="Button" || role=="MenuItem" || role=="CheckBox" || role=="RadioButton" ||
                               role=="TabItem" || role=="ListItem" || role=="Link") {
                                try{if(!String.IsNullOrWhiteSpace(parent.get_accDefaultAction(child)))actions.Add("invoke");}
                                catch(COMException){} catch(NotImplementedException){}
                            }
                        }
                        row["role"]=role; row["control"]="msaa:"+node.path; row["actions"]=actions.ToArray();
                        if((state&1)!=0)row["disabled"]=true;
                        row["x"]=x;row["y"]=y;row["width"]=w;row["height"]=h;
                        if(node.clip!=null)row["viewport"]=node.clip;
                        if((state&4)!=0)row["focused"]=true;
                        if(role=="Edit" || role=="ComboBox" || numeric || role=="Cell"){
                            try{string val=parent.get_accValue(child); if(val!=null && val.Length<=128)row["value"]=val;}
                            catch(COMException){}
                        }
                        if(role=="CheckBox" || role=="RadioButton")row["value"]=(state&16)!=0?"On":"Off";
                        if(role=="TabItem" || role=="TreeItem")row["value"]=(state&2)!=0?"selected":"not selected";
                        if(role=="TreeItem" && (state&0x600)!=0)row["expanded"]=(state&0x200)!=0;
                        if(!String.IsNullOrEmpty(action) && (string)row["control"]==target){
                            GetWindowThreadProcessId(window,out pid);
                            if(pid!=expected || expectedRole!=role || (string)row["label"]!=expectedLabel ||
                               !actions.Contains(action) || client.Length!=4 || box.Length!=4)
                                throw new InvalidOperationException("Accessible control changed");
                            int l=Math.Max(x,client[0]),t=Math.Max(y,client[1]);
                            int r=Math.Min(x+w,client[2]),b=Math.Min(y+h,client[3]);
                            if(node.clip!=null) {
                                l=Math.Max(l,node.clip[0]); t=Math.Max(t,node.clip[1]);
                                r=Math.Min(r,node.clip[2]); b=Math.Min(b,node.clip[3]);
                            }
                            if(l>=r || t>=b || l!=box[0] || t!=box[1] || r-l!=box[2] || b-t!=box[3])
                                throw new InvalidOperationException("Accessible bounds changed");
                            if(action=="set_value")parent.set_accValue(child,text);
                            else if(action=="select")parent.accSelect(2,child);
                            else parent.accDoDefaultAction(child);
                            return new List<Dictionary<string,object>>{new Dictionary<string,object>{{"performed",true}}};
                        }
                        rows.Add(row);
                    }
                }
                if(!(child is int) || (int)child!=0)continue;
                // Hidden submenus often publish their entire command tree.
                // Reserve the traversal budget for the currently visible UI.
                const int invisible=0x8000, hasPopup=0x40000000, collapsed=0x400;
                const int activeMenu=0x2|0x4|0x8|0x80|0x200;
                if((state&invisible)!=0 || (rawRole==12 && (state&(hasPopup|collapsed))!=0 &&
                                           (state&activeMenu)==0))continue;
                int count=Math.Min(parent.accChildCount,Math.Min(96,limit-visited-queue.Count-1));
                if(count<=0)continue;
                var items=new object[count];int found;
                if(AccessibleChildren(parent,0,count,items,out found)<0)continue;
                var childClip=ChildClip(node,role);
                for(int i=0;i<found;i++){
                    var obj=items[i] as IAccessible;
                    string path=node.path+"."+i;
                    if(obj!=null)queue.Enqueue(new Node(obj,0,path,childClip));
                    else if(items[i] is int && (int)items[i]>0)queue.Enqueue(new Node(parent,items[i],path,childClip));
                }
            } catch(COMException){} catch(InvalidCastException){} catch(ArgumentException){}
        }
        GetWindowThreadProcessId(window,out pid);
        if(pid!=expected)throw new InvalidOperationException("Window owner changed");
        if(!String.IsNullOrEmpty(action))throw new InvalidOperationException("Accessible control not found");
        return rows;
    }
}
'@
$request = [Console]::In.ReadLine() | ConvertFrom-Json
$items = [ManaVisibleAccessibility]::Read([IntPtr][long]$request.hwnd, [uint32]$request.pid, [string]$request.query,
    [string]$request.control,[string]$request.role,[string]$request.label,[string]$request.action,[string]$request.text,
    [int[]]$request.client,[int[]]$request.box)
if ($request.action) {
    if ($items.Count -ne 1 -or !$items[0].performed) { throw 'Legacy action not confirmed' }
    Write-Output '{"performed":true}'
    exit
}
$rank = { if ($_.focused) { 0 } elseif ($_.role -in 'Edit','Spinner','Slider') { 1 }
          elseif ($_.role -in 'TabItem','Button','ComboBox','CheckBox','MenuItem') { 2 } else { 3 } }
$rows = @($items | Sort-Object -Property $rank | Select-Object -First 80)
ConvertTo-Json -InputObject $rows -Depth 4 -Compress
