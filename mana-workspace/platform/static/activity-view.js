// Describe confirmed task events and model protocol phases in the current UI language.
const actions = {
  desktop_windows: "Find desktop windows",
  desktop_observe: "Inspect window",
  desktop_open_url: "Open website",
  desktop_click: "Click in window",
  desktop_drag: "Drag in window",
  desktop_type: "Type into window",
  desktop_control: "Operate window control",
  desktop_focus: "Focus window",
  desktop_scroll: "Scroll window",
  desktop_press: "Press key in window",
  browser_click: "Click page element",
  browser_navigate: "Open browser page",
  browser_snapshot: "Read browser page",
  browser_screenshot: "Capture browser page",
  browser_fill: "Fill web form",
  browser_press: "Press key on page",
  browser_scroll: "Scroll page",
  browser_tabs: "List browser tabs",
  browser_new_tab: "Open browser tab",
  browser_select_tab: "Switch browser tab",
  browser_close_tab: "Close browser tab",
  browser_upload: "Upload file",
  browser_download: "Download file",
  web_search: "Search the web",
  fetch_url: "Read web content",
  read_webpage: "Read web content",
  list_files: "List directory",
  read_file: "Read file",
  search_files: "Search files",
  replace_text: "Edit file",
  create_file: "Create file",
  delete_file: "Delete file",
  preview_file: "Preview file",
  read_artifact: "Read task artifact",
  view_image: "View approved image",
  export_file: "Export file",
  inspect_document: "Read document",
  read_document: "Read document",
  search_documents: "Search documents",
  create_document: "Create document",
  edit_document: "Edit document",
  ocr_document: "Recognize document text",
  generate_image: "Generate image",
  edit_image: "Edit image",
  understand_image: "Inspect image",
  create_svg: "Draw SVG",
  preview_svg: "Render SVG preview",
  run_command: "Run command",
  exec_command: "Run command",
  terminal_start: "Start terminal session",
  terminal_read: "Read terminal output",
  terminal_write: "Send terminal input",
  terminal_stop: "Stop terminal session",
  search_tools: "Find available tools",
  mcp_call: "Call MCP tool",
  mcp_list_tools: "List MCP tools",
  semantic_search: "Search indexed content",
  update_plan: "Update task plan",
  ask_user: "Ask for clarification",
  remember: "Save task context",
  pin_context: "Save task context",
  read_history: "Read task history",
  search_history: "Search task history",
  spawn_agent: "Start subagent",
  list_agents: "List subagents",
  message_agent: "Message subagent",
  cancel_agent: "Stop subagent",
  wait_agents: "Wait for subagents",
  use_workspace_tools: "Start workspace task",
};

function actionLabel(a) {
  const name=a.read_text && a.tool==="desktop_observe" ? "Read window text" : actions[a.tool];
  const label=name ? ManaUI.t(name) : a.tool;
  return [label,a.target].filter(Boolean).join(" · ");
}

function outcome(a) {
  const t=ManaUI.t, parts=[t(a.ok===false ? "Failed · {0}" : "Completed · {0}",actionLabel(a))];
  if (a.running) return t("Running · {0}",actionLabel(a));
  if (a.needs_observation) parts.push(t("Window needs inspection"));
  if (a.refreshed) parts.push(t(a.changed ? "Window changed" : "Window unchanged"));
  if (Number.isInteger(a.windows)) parts.push(t("{0} windows found",a.windows));
  if (a.text_status==="minimized") return t("Window minimized · text could not be read");
  if (a.text_status==="unreadable") return t("No readable text in the window");
  if (Number.isInteger(a.lines)) parts.push(t("{0} lines read",a.lines));
  return parts.join(" · ");
}

export function modelStatus(phase,tool,previous) {
  const t=ManaUI.t;
  if (phase==="starting_task") return t("Starting desktop task…");
  if (phase==="preparing_context") return t("Preparing conversation context…");
  if (phase==="waiting_for_model") return t("Waiting for the model to respond…");
  if (phase==="tool_request" || phase==="selecting_tool")
    return tool ? t("Preparing tool call · {0}",actionLabel({tool})) : t("Preparing a tool call…");
  if (phase==="composing") return t("Writing the response…");
  if (phase==="reasoning" && previous)
    return t(previous.ok===false ? "Checking the tool failure…" : "Reviewing the tool result…");
  return t(phase==="reasoning" ? "Model is reasoning…" : "Generating a response…");
}

export function taskStatus(job) {
  const t=ManaUI.t, a=job.activity || {};
  const pending=(job.interactions || [job.interaction]).filter(q=>q?.status==="pending");
  if (pending.some(q=>q.kind==="question")) return t("Waiting for your reply");
  if (pending.length) {
    const request=pending[0].payload || {};
    return [t("Waiting for your approval"),actionLabel({tool:request.tool || a.tool,
      target:request.target_window || request.grant_target || a.target}),t("Execution timer paused")].filter(Boolean).join(" · ");
  }
  if (job.result?.tool_notice) return ManaUI.systemMessage(job.result.tool_notice);
  let main;
  const elapsed=Number.isFinite(a.started_at) ? Math.max(0,Math.floor(Date.now()/1000-a.started_at)) : null;
  switch(a.stage) {
    case "tool_start": return t("Executing · {0}",actionLabel(a));
    case "tool_result": return outcome(a);
    case "model_start": main=t("Waiting for the model to respond…"); break;
    case "model_progress":
      main=["prefill","target-prefill"].includes(a.phase) && Number.isInteger(a.completed_tokens) ?
        t(a.phase==="target-prefill" ? "Target model prefill · {0}/{1} tokens" :
          "Processing input · {0}/{1} tokens",a.completed_tokens,a.input_tokens) : modelStatus(a.phase,a.tool,a.previous);
      break;
    case "context_summary_start": case "context_summary_result": main=t("Compacting task history…"); break;
    case "context_usage": main=t("Checking context usage…"); break;
    case "verification_start": return a.target ? t("Verifying · {0}",a.target) : t("Verifying the result…");
    case "output_retry": main=t(a.reason==="reasoning_only" ? "Retrying with less reasoning…" : "Retrying with more output space…"); break;
    case "protocol_error": main=t("Preparing the next model call…"); break;
    default: main=t(job.status==="queued" ? "Queued" : "Preparing task…");
  }
  if (elapsed!==null) main+=" · "+t("{0}s elapsed",elapsed);
  if (a.plan_step) main+=" · "+t("Current plan · {0}",a.plan_step);
  if (a.previous) main+=" · "+t("Last action · {0}",outcome(a.previous));
  return main;
}
