const groups = [
  {
    "title": "Workspace files",
    "icon": "files",
    "tools": {
      "list_files": "List files",
      "read_file": "Read files",
      "search_files": "Search files",
      "create_file": "Create files",
      "replace_text": "Replace text",
      "delete_file": "Delete files",
      "export_file": "Export files",
      "preview_file": "Preview files",
      "read_artifact": "Read artifacts"
    }
  },
  {
    "title": "Commands & terminal",
    "icon": "terminal",
    "tools": {
      "exec_command": "Execute commands",
      "run_command": "Run configured commands",
      "terminal_start": "Start a terminal",
      "terminal_read": "Read terminal output",
      "terminal_write": "Send terminal input",
      "terminal_stop": "Stop a terminal"
    }
  },
  {
    "title": "Desktop control",
    "icon": "panel",
    "tools": {
      "desktop_windows": "List windows",
      "desktop_open_url": "Open in your default browser",
      "desktop_observe": "Inspect a window",
      "desktop_control": "Interact with controls",
      "desktop_focus": "Focus a window",
      "desktop_click": "Click",
      "desktop_drag": "Drag",
      "desktop_scroll": "Scroll",
      "desktop_type": "Type text",
      "desktop_press": "Press keys",
      "desktop_insert_json": "Insert properties in an open JSON document",
      "desktop_drag": "Drag"
    }
  },
  {
    "title": "Browser & web",
    "icon": "globe",
    "tools": {
      "browser_navigate": "Navigate to a page",
      "browser_snapshot": "Inspect a page",
      "browser_screenshot": "Capture a screenshot",
      "browser_click": "Click an element",
      "browser_fill": "Fill a field",
      "browser_press": "Send keystrokes",
      "browser_new_tab": "Open a tab",
      "browser_select_tab": "Switch tabs",
      "browser_close_tab": "Close a tab",
      "browser_tabs": "List tabs",
      "browser_scroll": "Scroll a page",
      "browser_upload": "Upload files",
      "browser_download": "Download files",
      "read_webpage": "Read a webpage",
      "fetch_url": "Fetch a URL",
      "web_search": "Search the web"
    }
  },
  {
    "title": "Documents & media",
    "icon": "book",
    "tools": {
      "create_document": "Create documents",
      "read_document": "Read documents",
      "inspect_document": "Inspect documents",
      "edit_document": "Edit documents",
      "search_documents": "Search documents",
      "ocr_document": "Recognize text",
      "edit_image": "Edit images",
      "generate_image": "Generate images",
      "understand_image": "Analyze images",
      "create_svg": "Create SVGs",
      "preview_svg": "Preview SVGs"
    }
  },
  {
    "title": "Agents & context",
    "icon": "agent",
    "tools": {
      "ask_user": "Ask the user",
      "update_plan": "Update plans",
      "remember": "Save to memory",
      "read_history": "Read history",
      "search_history": "Search history",
      "pin_context": "Pin context",
      "spawn_agent": "Start an agent",
      "list_agents": "List agents",
      "wait_agents": "Wait for agents",
      "message_agent": "Message an agent",
      "cancel_agent": "Cancel an agent",
      "search_tools": "Find tools",
      "semantic_search": "Semantic search"
    }
  },
  {
    "title": "Integrations",
    "icon": "flow",
    "tools": {
      "mcp_call": "Call an MCP tool",
      "mcp_list_tools": "List MCP tools"
    }
  }
];

const $ = id => document.getElementById(id);
const t = ManaUI.t;

export function createToolPermissions({api, icon}) {
  let names = [], saved = new Set(), edits = new Map();
  let loading = false, saving = false, loaded = false;

  function enabled(name) {
    return edits.has(name) ? edits.get(name) : !saved.has(name);
  }
  function feedback(message = "") {
    $("tool-feedback").textContent = message;
    $("save-tools").disabled = saving || !edits.size;
    $("tool-count").textContent = loaded ? t("{0} of {1} enabled", names.filter(enabled).length, names.length) : "";
  }
  function render() {
    const term = $("tool-search").value.trim().toLowerCase();
    const known = new Set(groups.flatMap(g => Object.keys(g.tools)));
    const other = Object.fromEntries(names.filter(n => !known.has(n)).map(n => [n, n.replaceAll("_"," ")]));
    const list = $("tools");
    list.replaceChildren();
    for (const group of [...groups,{title:"Other tools",icon:"settings",tools:other}]) {
      const members = Object.keys(group.tools).filter(n => names.includes(n));
      const visible = members.filter(n => [n, t(group.tools[n]), t(group.title)].some(v => v.toLowerCase().includes(term)));
      if (!visible.length) continue;
      const section=document.createElement("section"), head=document.createElement("header"), title=document.createElement("h3"), count=document.createElement("span"), grid=document.createElement("div");
      section.className="tool-group";grid.className="permission-grid";
      title.textContent=t(group.title);
      const updateCount=()=>{count.textContent=members.filter(enabled).length+" / "+members.length;};
      updateCount(); head.append(icon(group.icon),title,count);section.append(head,grid);
      for(const name of visible) {
        const row=document.createElement("label"), text=document.createElement("span"), caption=document.createElement("strong"), code=document.createElement("code"), input=document.createElement("input");
        row.className="permission-row"; text.className="permission-name";
        caption.textContent=t(group.tools[name]);code.textContent=name;text.append(caption,code);
        input.type="checkbox";input.className="switch";input.setAttribute("role","switch");
        input.checked=enabled(name);input.disabled=saving;input.setAttribute("aria-label",caption.textContent+" · "+name);
        input.onchange=()=>{
          if (input.checked===!saved.has(name)) edits.delete(name); else edits.set(name,input.checked);
          updateCount();feedback(edits.size?t("Unsaved changes: {0}",edits.size):"");
        };
        row.append(text,input);grid.append(row);
      }
      list.append(section);
    }
    $("tool-empty").textContent=t(names.length?"No matching tools":"No tools available");
    $("tool-empty").hidden=!!list.childElementCount || !loaded;
  }
  async function load() {
    if(loading || saving || edits.size)return;
    loading=true;$("retry-tools").hidden=true;
    if(!loaded) feedback(t("Loading tools…"));
    try {
      const data=await api("/api/admin/tools");
      names=data.tools;saved=new Set(data.disabled);loaded=true;render();feedback();
    } catch(err) {
      feedback(ManaUI.systemMessage(err.message));$("retry-tools").hidden=false;
    } finally {loading=false;}
  }
  $("tool-search").oninput=render;
  $("retry-tools").onclick=load;
  $("save-tools").onclick=async()=>{
    if(!edits.size || saving)return;
    saving=true;render();feedback();
    try {
      const current=await api("/api/admin/tools");
      const off=new Set(current.disabled);
      for(const [n,on] of edits) if(on)off.delete(n);else off.add(n);
      const response=await api("/api/admin/tools","PUT",{disabled:[...off]});
      names=response.tools;saved=new Set(response.disabled);edits.clear();feedback(t("Permissions saved"));
    } catch(err){feedback(ManaUI.systemMessage(err.message));}
    finally {saving=false;render();$("save-tools").disabled=!edits.size;}
  };
  return {load};
}
