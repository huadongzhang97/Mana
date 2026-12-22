import {workspaceSetup} from "./setup.js";
import {externalEditor} from "./external-api.js";
import {createToolPermissions} from "./tool-permissions.js";
import {personalSettings} from "./personal-settings.js";
import {workspaceTools} from "./library.js";
import {createChatView, createId, icon, workspaceShell} from "./chat-view.js";

const uiText = ManaUI.t;
const pendingWrites = new Set();
ManaUI.init(null, async () => {
  if (pendingWrites.size) $("status").textContent = uiText("Finishing the current request before switching languages…");
  while (pendingWrites.size) await Promise.allSettled([...pendingWrites]);
});
const $ = (id) => document.getElementById(id);
const el = (tag, text) =>
  Object.assign(document.createElement(tag), { textContent: text ?? "" });
function action(label, fn) {
  const b = el("button", label);
  b.onclick = () => run(fn);
  return b;
}
async function run(fn) {
  $("status").textContent = "";
  const activeDialog = () => document.activeElement?.closest("dialog[open]") ||
    document.querySelector("#setup-dialog[open]") || [...document.querySelectorAll("dialog[open]")].at(-1);
  activeDialog()?.querySelector(".dialog-error")?.remove();
  try {
    return await fn();
  } catch (e) {
    const message = ManaUI.systemMessage(e.message);
    const modal = activeDialog();
    if (modal) {
      const note = el("p", message);
      note.className = "dialog-error"; note.setAttribute("role","alert");
      modal.querySelector(".dialog-error")?.remove();
      const header = modal.querySelector(".dialog-head");
      if (header) header.after(note); else modal.prepend(note);
    } else $("status").textContent = message;
  }
}
function api(path, method = "GET", ...args) {
  const result = request(path, method, ...args);
  return method === "GET" ? result : keepUntilReload(result);
}
function keepUntilReload(result) {
  pendingWrites.add(result);
  const settled = () => pendingWrites.delete(result);
  result.then(settled, settled);
  return result;
}
async function request(path, method, data, headers = {}, onDelta, onState) {
  const init = { method, headers };
  if (data instanceof FormData) init.body = data;
  else if (data !== undefined) {
    init.headers = { "Content-Type": "application/json", ...headers };
    init.body = JSON.stringify(data);
  }
  const r = await fetch(path, init);
  if (!r.ok) {
    let msg = await r.text();
    try {
      const body = JSON.parse(msg);
      const detail = body.detail || body.error?.message || body.error;
      if (typeof detail === "string") {
        msg = ManaUI.systemMessage(detail);
        if (detail.startsWith("Model worker: ")) {
          const worker = JSON.parse(detail.slice("Model worker: ".length));
          msg = ManaUI.systemMessage(worker.error?.message || worker.error || detail);
        }
      }
    } catch {}
    throw Error(r.status + " " + msg.slice(0, 500));
  }
  if (!onDelta || !r.headers.get("content-type")?.startsWith("text/event-stream")) return r.json();
  const reader = r.body.getReader(), decoder = new TextDecoder();
  let buffer = "", result;
  try {
    while (true) {
      const {done, value} = await reader.read();
      buffer += decoder.decode(value, {stream:!done});
      const events = buffer.split("\n\n");
      buffer = events.pop();
      for (const event of events) {
        if (!event.startsWith("data: ")) continue;
        const packet = JSON.parse(event.slice(6));
        if (packet.error) throw Error(ManaUI.systemMessage(packet.error));
        if (packet.active || packet.reset || packet.stage) onState?.(packet);
        if (packet.delta) onDelta(packet.delta);
        if (packet.chat) result = packet.chat;
      }
      if (done) break;
    }
  } finally { reader.releaseLock(); }
  if (!result) throw Error(uiText("The reply ended before completion."));
  return result;
}
const on = (id, fn) => ($(id).onclick = () => run(fn));
const effort = ManaEffort($("reasoning-effort"));
let ggufModels = new Set();
const gpuModes = new Map();
const speculativeChoices = new Map();
function selectedGpuMode(id) {
  if (!ggufModels.has(id)) return "single";
  return gpuModes.get(id) || (runtime.model?.id === id && runtime.model.settings?.gpu_mode) || "single";
}
function preferredSpeculative(id) {
  const entry = localEntries.get(id);
  if (!entry?.speculative) return false;
  return speculativeChoices.get(id) ?? entry.preferred_speculative ??
    (runtime.model?.id === id && !!runtime.model.settings?.speculative);
}
function selectedSpeculative(id) {
  return selectedGpuMode(id) === "single" && preferredSpeculative(id);
}
async function loadLocalModel(id) {
  const result=await api("/api/models/load", "POST", {id, settings:{gpu_mode:selectedGpuMode(id), speculative:selectedSpeculative(id)}});
  if(activeApiId()) await changeConnection("PUT",{source:"local"});
  return result;
}
let external = new Set(), externalEfforts = {}, externalContexts = {}, runtime = {}, pollTimer;
let localEntries = new Map();
let connection = {}, apiAgentAvailable = false, providerPresets = {};
const activeApiId = () => connection.source === "external" ? connection.id : null;
function showSource(source) {
  const editing = source === "external";
  $("external-form").hidden = !editing;
  $("model-settings-form").hidden = editing;
}
const connectionPath = "/api/settings/model-connection";
const editor = externalEditor({api,run,connectionPath,changeConnection});
function showConnection() {
  $("model-source-field").hidden = !connection.source;
  $("model-source").value = connection.source || "local";
  showSource($("model-source").value);
  editor.show(connection,providerPresets,apiAgentAvailable);
}
async function changeConnection(method, body, suffix="") {
  $("external-fields").disabled = $("model-source").disabled = true;
  try {
    await api(connectionPath+suffix,method,body);
    await loadModels();
    showConnection();
  } catch (error) {
    if (method === "DELETE" || body?.source === "local") showConnection();
    throw error;
  } finally {
    $("external-fields").disabled = $("model-source").disabled = false;
  }
}
$("model-source").onchange = () => {
  if ($("model-source").value === "local" && activeApiId()) run(() => changeConnection("PUT",{source:"local"}));
  else showSource($("model-source").value);
};
function updateEffort(agent) {
  const model = runtime.state === "ready" ? runtime.model : null;
  const id = agent ? model?.id : $("model").value;
  effort.update(id, model?.id === id ? model?.reasoning_efforts : agent ? [] : externalEfforts[id]);
}
function updateModel() {
  const select = $("model"), id = select.value;
  updateEffort(false);
  const live = runtime.state === "ready" && runtime.model?.id === id;
  $("gpu-mode-field").hidden = !ggufModels.has(id);
  $("gpu-mode").value = selectedGpuMode(id);
  const entry = localEntries.get(id), dspark = entry?.family === "deepseek41";
  const capability = entry?.speculative === true, layered = selectedGpuMode(id) === "layer";
  const draft = entry?.auxiliary;
  $("speculative-options").hidden = !account?.admin || (!capability && !draft?.kind);
  $("speculative-label").textContent = uiText("Enable {0}",draft?.kind || (dspark ? "DSpark" : "MTP"));
  $("speculative-decoding").disabled = !capability || layered;
  $("speculative-decoding").checked = selectedSpeculative(id);
  $("speculative-help").textContent = !capability ? (draft?.kind ? uiText(
    draft.missing_dependencies?.length ? "Install dependencies to enable {0}." :
    draft.state==="pending" ? "Prepare the main model to check {0}." :
    draft.repo ? "Install a compatible {0} in the model library." : "Add a compatible local {0} and refresh the library.",draft.kind) : "") : uiText(
    layered ? "Speculative decoding requires single GPU placement."
    : live && runtime.model.settings?.speculative ? "{0} is active."
    : "The draft is available. Load or reload the model to apply the setting.",draft?.kind || (dspark ? "DSpark" : "MTP"));
  if (draft?.context_limit && capability && !layered)
    $("speculative-help").textContent+=" "+uiText("DFlash uses up to 2,048 tokens including output. Prefix reuse is off.");
  const placement = live && runtime.model.capacity_plan?.gpu_devices;
  $("gpu-placement-summary").hidden = !placement?.length;
  $("gpu-placement-summary").textContent = placement ? placement.map(g => uiText("{0} · {1} layers", g.name, g.layers)).join(" / ") : "";
  const stateLabel={ready:"Ready",loading:"Loading",idle:"No model loaded",error:"Failed"};
  const status=uiText(runtime.stopping ? "Stopping request · model loaded" : stateLabel[runtime.state] || "No model loaded");
  $("runtime").textContent = runtime.error ? ManaUI.systemMessage(runtime.error) :
    external.has(id) ? uiText("Remote model") : runtime.model?.name ? runtime.model.name+" · "+status : status;
  platformTools.runtimeChanged();
  bookActions();
  flowActions();
  chatView.updateContext();
  $("model-empty").hidden = !!select.options.length;
  updateModelActions();
  $("setup-model").hidden = !!id && (external.has(id) || live);
  $("setup-start").hidden = !account?.can_setup || !!id || !!localEntries.size;
  if (!$("setup-start").hidden) $("setup-model").hidden=true;
}
async function updateRuntime() {
  clearTimeout(pollTimer);
  runtime = await api("/api/status");
  updateModel();
  if ($("settings-dialog").open) showContextCapacity();
  if (runtime.state === "loading" || runtime.stopping || ($("settings-dialog").open && (runtime.busy || runtime.agent_owner)))
    pollTimer = setTimeout(() => run(updateRuntime), 1500);
}
async function loadModels() {
  const data = await api("/api/models");
  localEntries = new Map(data.data.filter(m=>m.available!==false).map(m=>[m.id,m]));
  ggufModels = new Set(data.data.filter(m=>m.format==="gguf").map(m=>m.id));
  platformTools.models(data);
  const select = $("model"), prior = select.value;
  $("model-folders").hidden = !data.can_edit_folders;
  select.replaceChildren();
  for (const item of data.data) if (item.available !== false) opt(select, item.id, item.name);
  external = new Set(data.external || []);
  externalEfforts = data.external_efforts || {};
  externalContexts = data.external_contexts || {};
  for (const id of external) opt(select, id, id);
  connection = data.api_connection || {};
  providerPresets = data.api_presets || {};
  editor.quick(connection);
  apiAgentAvailable = !!data.api_agent_available;
  const remoteId = activeApiId();
  if (remoteId) {
    opt(select, remoteId, connection.model);
    external.add(remoteId);
    externalContexts[remoteId] = connection.context;
    externalEfforts[remoteId] = connection.reasoning_efforts || [];
  }
  const preferred = remoteId || (prior && [...select.options].some(o => o.value===prior) ? prior : runtime.model?.id);
  if ([...select.options].some(o => o.value === preferred)) select.value = preferred;
  await updateRuntime();
  if (!remoteId && !prior && runtime.model?.id && [...select.options].some(o => o.value === runtime.model.id)) select.value = runtime.model.id;
  selectContextModel();
  updateModel();
}
function openModels() {
  return openSettings(true);
}
$("model").onchange = () => {selectContextModel();updateModel();};
$("gpu-mode").onchange = () => {gpuModes.set($("model").value, $("gpu-mode").value);updateDraftContext();updateModel();};
$("speculative-decoding").onchange = () => {
  speculativeChoices.set($("model").value, $("speculative-decoding").checked);
  updateDraftContext();updateModel();
};
on("setup-model", openModels);
on("kb-select-model", openModels);
on("flow-select-model", openModels);
on("models", async () => {
  if (!$("model-folders").hidden) await api("/api/models/refresh","POST",{});
  await loadModels();
});
on("model-folders", () => chooseModelFolders(api, loadModels));
on("loadmodel", () => applyModelSettings(true));
on("unloadmodel", async () => {
  await api("/api/models/unload", "POST", {});
  await updateRuntime();
});
const opt = (sel, id, name) => sel.add(new Option(name, id));
for (const input of document.querySelectorAll(".file-pick input")) {
  input.onchange = () => { input.previousElementSibling.textContent = input.files[0]?.name || uiText("Choose a file"); };
}
function dump(where, obj) {
  where.append(
    el("pre", typeof obj === "string" ? obj : JSON.stringify(obj, null, 2)),
  );
}
function formFile(id) {
  const file = $(id).files[0];
  if (!file) throw Error(uiText("Select a file"));
  const body = new FormData();
  body.append("file", file);
  return body;
}
function detail(title, obj) {
  const d = el("details");
  d.append(el("summary", title));
  dump(d, obj);
  return d;
}
const dismissDrawer = workspaceShell();
const modelForm = $("model-settings-form");
let savedLimits=null;
const memoryPath = "/api/settings/memory-limits";
const memorySliders = ManaMemory($("ram-limit"), $("vram-limit"));
let windowStops = [128];
function showContextCapacity() {
  const entry=localEntries.get($("model").value), automatic=$("context-auto").checked;
  const model=entry && runtime.model?.id===entry.id ? runtime.model : null;
  const current=model?.active_context ?? model?.settings?.context;
  const fmt=n=>Number(n).toLocaleString(document.documentElement.lang);
  const low=windowStops[$("context-minimum").valueAsNumber], high=windowStops[$("context-tokens").valueAsNumber];
  $("context-low-row").hidden=$("context-growth-help").hidden=!automatic;
  for (const [field,output,n] of [["context-minimum","context-low-value",low],["context-tokens","context-high-value",high]]) {
    const label=fmt(n)+" tokens";
    $(output).textContent=label;$(field).setAttribute("aria-valuetext",label);
  }
  const parts=[];
  if (entry) {
    parts.push(entry.context_limit ? uiText("Model maximum: {0} tokens",fmt(entry.context_limit)) : uiText("Model maximum unknown"));
    if (entry.context_ceiling!==entry.context_limit) parts.push(uiText("Runtime maximum: {0} tokens",fmt(entry.context_ceiling)));
    if (current) parts.push(uiText("Loaded window: {0} tokens",fmt(current)));
    if (model?.context_growth && model.available_context < model.context_growth.maximum)
      parts.push(uiText("Available after allocation: {0} tokens",fmt(model.available_context)));
  }
  $("context-capacity").textContent=parts.join(" · ");
  updateModelActions();
}
function updateDraftContext() {
  if(localEntries.get($("model").value)?.auxiliary?.context_limit) selectContextModel();
}
function selectContextModel() {
  const m=localEntries.get($("model").value);
  const cap=m && selectedSpeculative(m.id) && m.auxiliary?.context_limit;
  const ceiling=Math.min(m?.context_ceiling ?? 8192, cap || Infinity);
  const high=Math.min(m?.preferred_context ?? ceiling,ceiling), low=Math.min(m?.minimum_context ?? 4096,high);
  // Give small windows the same track space per doubling as large ones.
  const values=new Set([ceiling,low,high]);
  for (let base=128;base<=ceiling;base*=2) {
    for(let quarter=0;quarter<4;quarter++) values.add(Math.min(ceiling,base+quarter*base/4));
  }
  windowStops=[...values].sort((a,b)=>a-b);
  for (const [id,n] of [["context-tokens",high],["context-minimum",low]]) {
    $(id).max=windowStops.length-1;$(id).value=windowStops.indexOf(n);
  }
  $("context-auto").checked=!!m?.auto_context;
  $("model-context-options").hidden=!account?.admin || !m;
  $("model-settings-status").textContent="";
  showContextCapacity();
}
function windowChoice() {
  return {tokens:windowStops[$("context-tokens").valueAsNumber], automatic:$("context-auto").checked,
    minimum:windowStops[$("context-minimum").valueAsNumber]};
}
function windowChanged(entry, choice) {
  return entry && (choice.tokens!==entry.preferred_context || choice.automatic!==!!entry.auto_context ||
    (choice.automatic && choice.minimum!==entry.minimum_context));
}
function speculativeChanged(entry) {
  return !!entry?.speculative && preferredSpeculative(entry.id) !== !!entry.preferred_speculative;
}
function memoryChanged(previous, limits) {
  return previous && Object.keys(limits).some(key=>(previous[key] ?? null)!==limits[key]);
}
function updateModelActions() {
  const id=$("model").value, entry=localEntries.get(id), model=runtime.model;
  const current=model?.id===id && !!entry, choice=windowChoice(), limits=memorySliders.read();
  const sameWindow=choice.automatic
    ? model?.context_growth?.minimum===choice.minimum && model?.context_growth?.maximum===choice.tokens
    : !model?.context_growth && model?.settings?.context===choice.tokens;
  const sameSettings=current && sameWindow && selectedGpuMode(id)===(model.settings?.gpu_mode || "single") &&
    selectedSpeculative(id)===!!model.settings?.speculative &&
    !(savedLimits && memoryChanged(model.settings,limits));
  $("save-model-settings").hidden=!account?.admin;
  $("save-model-settings").disabled=!windowChanged(entry,choice) && !speculativeChanged(entry) && !memoryChanged(savedLimits,limits);
  $("loadmodel").hidden=!account?.admin || !entry;
  $("loadmodel").textContent=uiText(current && runtime.state==="ready" ? "Reload model" : "Load model");
  $("loadmodel").disabled=runtime.state==="loading" || runtime.busy || !!runtime.agent_owner || (runtime.state==="ready" && sameSettings);
  $("unloadmodel").hidden=!account?.admin || !current;
}
modelForm.oninput=()=>{
  const low=$("context-minimum"), high=$("context-tokens");
  if(low.valueAsNumber>high.valueAsNumber) low.value=high.value;
  $("model-settings-status").textContent="";showContextCapacity();
};
async function applyModelSettings(load) {
  const id=$("model").value, entry=localEntries.get(id), choice=windowChoice(), limits=memorySliders.read();
  const group=$("model-settings");
  if(group.disabled || !account.admin || (load && !entry)) return;
  group.disabled=true;
  try {
    if(windowChanged(entry,choice) || speculativeChanged(entry)) {
      const {tokens,automatic,minimum}=choice;
      const settings=automatic ? {...choice} : {tokens,automatic};
      if (entry.speculative) settings.speculative=preferredSpeculative(id);
      const saved=await api("/api/settings/model-context/"+encodeURIComponent(id),"PUT",settings);
      Object.assign(entry,{preferred_context:tokens,auto_context:automatic,minimum_context:automatic?minimum:Math.min(tokens,4096)});
      if ("speculative" in saved) entry.preferred_speculative=saved.speculative;
      speculativeChoices.delete(id);
    }
    if(memoryChanged(savedLimits,limits)) savedLimits=await api(memoryPath,"PUT",limits);
    if(load) {
      const active=runtime.model;
      const settings=active?.id===id ? {...active.settings} : {};
      delete settings.context;
      delete settings.ram_gib;
      delete settings.gpu_gib;
      settings.gpu_mode=selectedGpuMode(id);
      settings.speculative=selectedSpeculative(id);
      if (entry.auxiliary?.context_limit) delete settings.prefix_cache;
      await api("/api/models/load","POST",{id,settings});
      $("model-settings-status").textContent="";
      await updateRuntime();
    } else {
      $("model-settings-status").textContent=uiText("Saved for the next model load.");
    }
  } finally {
    group.disabled=false;updateModelActions();
  }
}
modelForm.onsubmit=e=>{e.preventDefault();run(()=>applyModelSettings(false));};
const accessBox = $("access-settings");
const accessPath = "/api/settings/access";
let accessState;
const lanKeyForm = $("lan-key-form");
function editLanKey(open) {
  lanKeyForm.hidden = !open;
  $("edit-lan-key").setAttribute("aria-expanded", String(open));
  if (open) $("custom-lan-key").focus();
  else lanKeyForm.reset();
}
async function replaceAccessKey(type, customKey) {
  accessBox.disabled = true;
  $("access-status").textContent = "";
  try {
    const state = customKey === undefined
      ? await api(accessPath + "/" + type + "/regenerate", "POST")
      : await api(accessPath + "/lan/key", "PUT", {key:customKey});
    showAccess(state);
    if (type === "lan") editLanKey(false);
    $("access-status").textContent = uiText(type === "lan"
      ? "LAN key changed. Sign in again on your other devices."
      : "API key changed. Update your API clients.");
  } finally { accessBox.disabled = false; }
}
on("edit-lan-key", () => editLanKey(lanKeyForm.hidden));
on("cancel-lan-key", () => editLanKey(false));
lanKeyForm.onsubmit = event => {
  event.preventDefault();
  run(() => replaceAccessKey("lan", $("custom-lan-key").value));
};
function showAccess(state) {
  if (!state.lan) editLanKey(false);
  accessState = state;
  for (const type of ["lan", "api"]) {
    $("share-" + type).checked = state[type];
    $(type + "-details").hidden = !state[type];
    const urls = $(type + "-urls");
    urls.value = state[type + "_urls"].join("\n");
    urls.rows = Math.max(1, state[type + "_urls"].length);
    const key = $(type + "-key");
    key.type = "password";
    key.value = state[type + "_key"];
    $("show-" + type + "-key").textContent = uiText("Show key");
  }
}
for (const type of ["lan", "api"]) {
  $("share-" + type).onchange = () => run(async () => {
    accessBox.disabled = true;
    $("access-status").textContent = "";
    try {
      const state = await api(accessPath, "PUT", {lan:$("share-lan").checked, api:$("share-api").checked});
      showAccess(state);
      $("access-status").textContent = uiText("Access settings saved");
    } catch (error) {
      if (accessState) showAccess(accessState);
      throw error;
    } finally { accessBox.disabled = false; }
  });
  on("regenerate-" + type + "-key", () => replaceAccessKey(type));
  on("show-" + type + "-key", () => {
    const key = $(type + "-key");
    key.type = key.type === "password" ? "text" : "password";
    $("show-" + type + "-key").textContent = uiText(key.type === "password" ? "Show key" : "Hide key");
    if (key.type === "text") key.select();
  });
}
const personalOptions = personalSettings({api,run,el,action,t:uiText});
async function openSettings(focusModel=false) {
  dismissDrawer();
  editLanKey(false);
  $("memory-fields").hidden = !account.admin;
  accessBox.hidden = !account.can_manage_access;
  accessBox.disabled = true;
  $("access-status").textContent = "";
  for (const type of ["lan", "api"]) {
    $(type + "-details").hidden = true;
    $(type + "-key").type = "password";
    $(type + "-key").value = "";
  }
  $("memory-fields").disabled = true;
  const dialog=$("settings-dialog"), group=$("model-settings");
  group.disabled=true;
  savedLimits=null;
  if (!dialog.open) dialog.showModal();
  run(() => personalOptions.load(account.admin));
  dialog.querySelector(".settings-body").scrollTop=0;
  if (account.can_manage_access) {
    run(async () => {
      showAccess(await api(accessPath));
      accessBox.disabled = false;
    });
  }
  try {
    const readMemory=account.admin ? Promise.all([api(memoryPath),memorySliders.detect(api)]) : Promise.resolve([]);
    const [, [limits]]=await Promise.all([loadModels(),readMemory]);
    if (limits) {
      savedLimits=limits;memorySliders.set(limits);$("memory-fields").disabled=false;
    }
  } finally {
    group.disabled=false;updateModelActions();
    showConnection();
    if(focusModel && dialog.open) $(activeApiId() ? "external-id" : "model").focus();
  }
}
on("preferences", () => openSettings());
function selectTab(name,skipLibrary=false) {
  const reopenChat = name === "Chat" && $("chat-view").hidden;
  dismissDrawer();
  for (const s of document.querySelectorAll("[data-name]"))
    s.hidden = s.dataset.name !== name;
  if (reopenChat) chatView.toLatest();
  platformTools.open(name,skipLibrary);
  if (name === "Knowledge bases" || name === "Workflows") run(updateRuntime);
  if(name === "Workflows") run(() => runList());
  if(name==="Administration") selectAdmin(adminTab);
  for (const b of $("tabs").children) {
    const selected=b.dataset.tab===name;
    b.classList.toggle("active",selected);
    if(selected)b.setAttribute("aria-current","page");else b.removeAttribute("aria-current");
  }
}
let account,
  flows = [],
  nodes = [],
  selected = null,
  flowId = "";
const languageControl = $("ui-language").parentElement;
const chatView = createChatView({api, run, selectTab, openModels,
  destination: id => external.has(id) ? (id===activeApiId() ? connection.model+" · "+connection.base_url : id) : null,
  canUseTools: id => (id===activeApiId() && apiAgentAvailable && connection.tools) || (runtime.model?.id===id && runtime.model.capabilities?.agent_tools && !external.has(id)),
  effort, updateEffort, contextLimit: () => runtime.model?.id === $("model").value ? runtime.model?.active_context ?? runtime.model?.settings?.context : externalContexts[$("model").value],
  refreshContext: () => runtime.model?.context_growth ? run(updateRuntime) : undefined,
  modelReady: (isAgent, id = isAgent ? runtime.model?.id : $("model").value) =>
    (!isAgent && external.has(id)) || (runtime.state === "ready" && runtime.model?.id === id)
});
const platformTools = workspaceTools({api,run,loadModels,loadLocalModel,updateRuntime,openModels,openActivityChat:chatView.openActivityChat,state:()=>runtime,identity:()=>account});
function showPermission() {
  const field=$("permission-mode");
  field.value=account.agent_permission || "ask";
  field.querySelector('[value="full"]').disabled=!account.admin;
  $("permission-hint").textContent=uiText({ask:"Ask before tools change files or control other apps.",
    auto:"Approve routine workspace actions automatically. Sensitive tools still ask.",
    full:"Allow enabled tools to run without approval prompts under your OS account."}[field.value]);
}
$("permission-mode").onchange=()=>run(async()=>{
  const field=$("permission-mode");field.disabled=true;
  try{account.agent_permission=(await api("/api/settings/agent-permission","PUT",{mode:field.value})).mode;}
  finally{showPermission();field.disabled=false;}
});
$("delivery-default").onchange = () => run(async () => {
  const field = $("delivery-default");
  field.disabled = true;
  try {
    const saved = await api("/api/settings/message-delivery", "PUT", {mode:field.value});
    account.message_delivery = saved.mode;
    chatView.setDefault(saved.mode);
  } finally {
    field.value = account.message_delivery || "queue";
    field.disabled = false;
  }
});
const setup = workspaceSetup({api, run, openSettings, selectTab, platformTools, showSource});
async function ready() {
  account = await api("/api/me");
  setup.enable(account.can_setup);
  showPermission();
  $("delivery-default").value = account.message_delivery || "queue";
  chatView.setDefault($("delivery-default").value);
  document.querySelector(".top-end").append(languageControl);
  $("login").hidden = true;
  $("logout").hidden = !account.login_required;
  $("tabs").replaceChildren();
  for (const s of document.querySelectorAll("[data-name]")) {
    if (!s.hasAttribute("data-admin") || account.admin) {
      const tab = action(uiText(s.dataset.name), () => selectTab(s.dataset.name));
      const glyph = {Chat:"chat", "Performance":"pulse","Model library":"model","Knowledge bases":"book", Workflows:"flow", Administration:"shield"};
      tab.className = "nav-item"; tab.prepend(icon(glyph[s.dataset.name])); tab.dataset.tab = s.dataset.name;
      $("tabs").append(tab);
    }
  }
  $("profile").replaceChildren();
  for (const p of account.embedding_profiles) opt($("profile"), p, p);
  const saved = history.state?.manaWorkspace;
  const mine = saved && saved.tenant === account.tenant && saved.user === account.user;
  await Promise.all([chatView.init(mine ? saved.chat : null, [account.tenant, account.user]), run(loadModels)]);
  if (saved) {
    const {manaWorkspace, ...rest} = history.state;
    history.replaceState(rest, "");
    if (saved.tenant === account.tenant && saved.user === account.user) {
      for (const [id, value] of Object.entries(saved.fields)) $(id).value = value;
      // An edited built-in flow remains a draft when its other-language template is selected.
      flowId = saved.editedSample ? "" : saved.flowId;
      nodes = editorNodes(saved.nodes || []);
      draw();
    }
  }
  await Promise.all([loadKB(mine ? saved.book?.id : undefined, mine && saved.book?.example, mine && saved.book?.history),
    loadFlows(!mine || !saved.flowId && !saved.nodes?.length)]);
  if (mine) {
    $("query").value = saved.fields.query || "";
    restoredRuns = saved.openRuns || [];
    if ([...$("tabs").children].some(tab => tab.dataset.tab === saved.tab)) selectTab(saved.tab);
  }
  $("workspace").hidden = false;
}
$("keyform").onsubmit = (e) => {
  e.preventDefault();
  run(async () => {
    await api("/auth/token", "POST", undefined, {
      Authorization: "Bearer " + $("token").value,
    });
    $("token").value = "";
    await ready();
  });
};
on("logout", async () => {
  await api("/auth/logout", "POST", {});
  location.reload();
});
async function providers() {
  const m = await api("/auth/methods");
  for (const [v, url] of [
    ["oidc", "/auth/login"],
    ["saml", "/auth/saml"],
  ])
    if (m[v]) {
      const a = el("a", v.toUpperCase() + uiText(" sign-in "));
      a.href = url;
      $("providers").append(a);
    }
  if (m.ldap) {
    const u = el("input"),
      p = el("input");
    u.placeholder = uiText("Directory username");
    p.type = "password";
    $("providers").append(
      u,
      p,
      action(uiText("LDAP sign-in"), async () => {
        const r = await fetch("/auth/ldap", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ username: u.value, password: p.value }),
        });
        p.value = "";
        if (!r.ok) throw Error(uiText("Sign-in failed"));
        await ready();
      }),
    );
  }
}
const listLanguage = () => "?language=" + encodeURIComponent(document.documentElement.lang);
let books = [], documents = [], searchVersion = 0, bookBusy = false;
function workspaceModelReady() { return !!activeApiId() || (runtime.state === "ready" && !!runtime.model?.id); }
function bookActions() {
  const selected = !!$("kb").value, ready = workspaceModelReady();
  $("kb-ask").disabled = $("kb-example").disabled = !selected || !ready || bookBusy;
  $("search").disabled = !selected || bookBusy;
  $("kb-model-notice").hidden = !selected || ready;
}
function sampleName(row) {
  return row.sample_locale ? uiText("Example · {0}", row.name) : row.name;
}
async function loadKB(preferred = $("kb").value, preferExample = false, restoreHistory = null) {
  books = await api("/api/knowledge" + listLanguage());
  const box = $("kb");
  box.replaceChildren(...books.map(row => new Option(sampleName(row), row.id)));
  box.value = books.find(row => row.id === preferred)?.id || books.find(row => !!row.sample_locale === preferExample)?.id || books[0]?.id || "";
  await selectBook(restoreHistory);
}
async function showDocuments(key) {
  if (!key) return;
  const rows = await api("/api/knowledge/" + key + "/documents");
  if ($("kb").value !== key) return;
  documents = rows;
  const list = $("kb-documents");
  list.replaceChildren();
  for (const doc of rows) {
    const item = el("li");
    item.append(icon("files"), el("span", doc.name));
    list.append(item);
  }
  if (!rows.length) list.append(el("li", uiText("No documents yet.")));
}
async function selectBook(restoreHistory = null) {
  ++searchVersion;
  bookBusy = false;
  const book = books.find(row => row.id === $("kb").value);
  documents = [];
  for (const id of ["hits","kb-documents","binding-feedback","import-feedback"]) $(id).replaceChildren();
  $("query").value = "";
  $("kb-example").hidden = !book?.example_query;
  if (book?.example_query) $("kb-example").textContent = uiText("Try: {0}", book.example_query);
  for (const id of ["query","search","doc","import","bindchat","bindapp"]) $(id).disabled = !book;
  bookActions();
  if (book) await Promise.all([showDocuments(book.id), loadBookHistory(book.id, searchVersion, null, restoreHistory)]);
}
$("kb").onchange = () => run(selectBook);
on("createkb", async () => {
  if (!$("kbname").reportValidity()) return;
  const name = $("kbname").value.trim();
  if (!name) return;
  const book = await api("/api/knowledge","POST",{name,profile:$("profile").value});
  $("kbname").value = "";
  await loadKB(book.id);
});
on("import", async () => {
  const key = $("kb").value, form = formFile("doc");
  $("import").disabled = true;
  try {
    const doc = await api("/api/knowledge/" + key + "/documents", "POST", form);
    if (key === $("kb").value) {
      $("import-feedback").textContent = uiText("Indexed {0}",doc.name);
      $("doc").value = ""; $("doc").dispatchEvent(new Event("change"));
      await showDocuments(key);
    }
  } finally { $("import").disabled = !$("kb").value; }
});
function passage(hit, name) {
  const card = el("div"); card.className = "passage";
  if (hit.name || name) card.append(el("strong",hit.name || name));
  card.append(el("p",hit.text));
  return card;
}
async function queryBook(generate) {
  const query = $("query").value.trim();
  if (!query || !$("kb").value || bookBusy || (generate && !workspaceModelReady())) return;
  const version = ++searchVersion;
  const box = $("hits");
  bookBusy = true; bookActions();
  const progress = el("p",uiText(generate ? "Generating an answer…" : "Searching…"));
  box.prepend(progress);
  try {
    const key = $("kb").value;
    await api("/api/knowledge/" + key + (generate ? "/answer" : "/search"),"POST",{query,...(generate && activeApiId() ? {model:activeApiId()} : {})});
    if (version !== searchVersion) return;
    await loadBookHistory(key, version);
  } catch (err) {
    if (version === searchVersion) {
      if (generate) await updateRuntime();
      throw err;
    }
  } finally {
    progress.remove();
    if (version === searchVersion) {bookBusy = false; bookActions();}
  }
}

async function loadBookHistory(key, version, before, restore) {
  const page = await api("/api/knowledge/" + key + "/history" + (before ? "?before=" + before : ""));
  if (version !== searchVersion || $("kb").value !== key) return;
  const box = $("hits");
  if (!before) box.replaceChildren();
  else $("kb-earlier")?.remove();
  for (const entry of page.items) {
    const card = el("details"); card.className = "run-card";
    card.dataset.entryId = entry.id;
    const when = new Date(entry.created * 1000).toLocaleString(document.documentElement.lang);
    card.append(el("summary",entry.query + " · " + when));
    const render = () => {
      if (!card.open || card.children.length > 1) return;
      if (entry.kind === "answer") {
        const answer = el("p",entry.answer); answer.className = "model-answer";
        card.append(el("strong",uiText("Answer from {0}",entry.model)),answer,el("strong",uiText("Retrieved passages")));
      }
      for (const row of entry.sources) card.append(passage(row));
      if (!entry.sources.length) card.append(el("p",uiText("No passages found.")));
    };
    card.ontoggle = render;
    card.open = restore?.oldest ? restore.open.includes(entry.id) : !box.childElementCount;
    box.append(card); render();
  }
  if (page.next_before) {
    if (restore?.oldest && page.next_before > restore.oldest)
      return loadBookHistory(key,version,page.next_before,restore);
    const more = action(uiText("Earlier entries"), async () => {
      more.disabled = true;
      try { if (!bookBusy) await loadBookHistory(key,searchVersion,page.next_before); } finally { more.disabled = false; }
    });
    more.id = "kb-earlier"; box.append(more);
  }
}
$("kb-search-form").onsubmit = event => {event.preventDefault();run(() => keepUntilReload(queryBook(true)));};
on("search", () => {if ($("query").reportValidity()) return keepUntilReload(queryBook(false));});
on("kb-example", () => {
  $("query").value = books.find(row => row.id === $("kb").value).example_query;
  return keepUntilReload(queryBook(true));
});
for (const [button, kind, id] of [
  ["bindchat", "conversation", "conversation"], ["bindapp", "app", "appname"],
]) on(button, async () => {
  const key = $("kb").value;
  const path = "/api/bindings/" + kind + "/" + encodeURIComponent($(id).value);
  const binding = await api(path);
  await api(path,"PUT",{knowledge:[...new Set([...binding.knowledge,key])]});
  if (key === $("kb").value) $("binding-feedback").textContent = uiText(kind === "app" ? "Linked to this application" : "Linked to this conversation");
});
$("file-storage").addEventListener("toggle", () => {
  if ($("file-storage").open) run(fileList);
});
async function fileList() {
  const rows = await api("/api/files");
  $("files").replaceChildren();
  if (!rows.length) $("files").append(el("p", uiText("No stored files")));
  for (const r of rows) {
    const line = el("div");
    line.className = "file-entry";
    const a = el("a", r.name);
    a.href = "/api/files/" + r.id;
    line.append(
      a,
      el("small", r.mime + " · " + r.size + " B"),
      action(uiText("Delete"), async () => {
        await api(a.pathname, "DELETE");
        await fileList();
      }),
    );
    $("files").append(line);
  }
}
on("upload", async () => {
  await api("/api/files", "POST", formFile("media"));
  $("media").value = "";
  $("media").previousElementSibling.textContent = uiText("Choose a file");
  await fileList();
});
function currentFlow() { return flows.find(row => row.id === flowId); }
function editorNodes(plan) {
  return plan.map((n,i) => ({...n, after:n.after || [], text:n.text || "",
    x:n.x ?? 20+Math.floor(i/3)*172, y:n.y ?? 20+(i%3)*70}));
}
function flowActions() {
  const flow = currentFlow();
  const unchanged = !!flow && flow.name === $("flowname").value && JSON.stringify(nodes) === JSON.stringify(flow.nodes);
  const needsModel = nodes.some(n => ["chat","agent"].includes(n.kind) && !n.when) && !workspaceModelReady();
  $("flow-model-notice").hidden = !needsModel;
  $("runflow").disabled = !unchanged || needsModel;
  $("schedule").disabled = !unchanged;
  $("saveflow").disabled = !nodes.length || !$("flowname").value.trim() || (unchanged && !flow?.sample_locale);
  $("saveflow").textContent = uiText(flow?.sample_locale ? "Save a copy" : "Save");
  $("flow-feedback").textContent = nodes.length && !unchanged ? uiText("Save changes to run this workflow.") : "";
}
function selectFlow(f) {
  flowId = f?.id || ""; nodes = structuredClone(f?.nodes || []);
  $("flows").value = flowId;
  $("flowname").value = f?.name || uiText("New workflow");
  selected = null; draw();
  canvas.scrollLeft=0;
}
async function loadFlows(selectDefault = false) {
  flows = await api("/api/workflows" + listLanguage());
  for (const flow of flows) flow.nodes = editorNodes(flow.nodes);
  $("flows").replaceChildren(new Option(uiText("Select a workflow"),""),
    ...flows.map(f => new Option(sampleName(f),f.id)));
  if (selectDefault || (flowId && !currentFlow())) selectFlow(flows.find(f => f.sample_locale) || flows[0]);
  else { $("flows").value = flowId; flowActions(); }
}
$("flows").onchange = () => selectFlow(flows.find(f => f.id === $("flows").value));
$("flowname").oninput = flowActions;
on("newflow", () => {selectFlow(null);$("flowname").focus();$("flowname").select();});
function add(kind, x = 20 + Math.floor(nodes.length / 3) * 172, y = 20 + (nodes.length % 3) * 70) {
  const n = {
    id: "n" + createId().slice(0, 8),
    kind,
    text: "",
    after: [],
    x,
    y,
  };
  nodes.push(n);
  selected = n;
  draw();
  $("board").querySelector(".selected").scrollIntoView({block:"nearest",inline:"nearest"});
}
for (const kind of ["text", "search", "chat", "agent", "condition"]) {
  const b = action(uiText(kind[0].toUpperCase() + kind.slice(1)), () => add(kind));
  b.prepend(icon({text:"logs", search:"search", chat:"chat", agent:"agent", condition:"flow"}[kind]));
  b.draggable = true;
  b.ondragstart = (e) => e.dataTransfer.setData("text/plain", kind);
  $("palette").append(b);
}
$("board").ondragover = (e) => e.preventDefault();
$("board").ondrop = (e) => {
  e.preventDefault();
  const k = e.dataTransfer.getData("text/plain");
  if (["text", "search", "chat", "agent", "condition"].includes(k)) {
    const rect = $("board").getBoundingClientRect();
    add(k, Math.round((e.clientX - rect.left) / canvasScale), Math.round(e.clientY - rect.top));
  }
};
const canvas=$("board").parentElement;
let canvasScale=1;
function updateCanvasNav() {
  const end=canvas.scrollWidth-canvas.clientWidth;
  $("canvas-nav").hidden=end<=1;
  $("canvas-left").disabled=canvas.scrollLeft<=1;
  $("canvas-right").disabled=canvas.scrollLeft>=end-1;
}
canvas.addEventListener("scroll",updateCanvasNav);
for(const [direction,sign] of [["left",-1],["right",1]]) {
  $("canvas-"+direction).onclick=()=>canvas.scrollBy({left:sign*Math.max(100,canvas.clientWidth-136)});
}
// Fit sparse diagrams by shortening horizontal gaps. Keep saved coordinates,
// node text size and pointer hit targets independent of the viewport.
function layoutCanvas() {
  const board=$("board");
  const extent=Math.max(0,...nodes.map(n=>n.x));
  const fit=Math.min(1,(canvas.clientWidth-146)/Math.max(1,extent));
  canvasScale=fit>=.5 && fit<1 && !nodes.some((n,i)=>nodes.some((m,j)=>
    i<j && Math.abs(n.y-m.y)<54 && Math.abs(n.x-m.x)*fit<144)) ? fit : 1;
  board.style.minWidth=nodes.length ? Math.round(extent*canvasScale+146)+"px" : "0";
  board.querySelectorAll(".step").forEach((b,i)=>b.style.left=nodes[i].x*canvasScale+"px");
  edges();
  updateCanvasNav();
}
new ResizeObserver(layoutCanvas).observe(canvas);
function draw() {
  const board = $("board"),
    svg = $("edges");
  flowActions();
  board.style.minHeight = Math.max(195, ...nodes.map(n => n.y + 56)) + "px";
  board.replaceChildren(svg);
  if (!nodes.length) {
    const hint=el("p",uiText("Add a step to get started."));
    hint.className="canvas-empty";
    board.append(hint);
  }
  drawNodes(board);
  layoutCanvas();
}
function edges() {
  const svg=$("edges");
  const ns = "http://www.w3.org/2000/svg";
  svg.replaceChildren();
  const marker = document.createElementNS(ns,"marker"), arrow = document.createElementNS(ns,"path");
  marker.id="flow-arrow";
  for (const [attr,value] of Object.entries({viewBox:"0 0 8 8",refX:7,refY:4,markerWidth:6,markerHeight:6,orient:"auto"})) marker.setAttribute(attr,value);
  arrow.setAttribute("d","M0 0L8 4L0 8z"); arrow.setAttribute("fill","var(--accent)");
  marker.append(arrow);svg.append(marker);
  const byId=new Map(nodes.map(node=>[node.id,node]));
  for (const n of nodes) for (const key of n.after) {
    const src=byId.get(key);
    if (!src) continue;
    const x=src.x*canvasScale, y=src.y;
    const dx=n.x*canvasScale-x, dy=n.y-y;
    const scale=Math.max(Math.abs(dx)/68,Math.abs(dy)/23);
    if(scale<=2) continue;
    // A direct dependency can skip a middle step. Detour around that
    // step when the left and bottom legs of the route are both clear.
    let path=`M${x+68+dx/scale} ${y+23+dy/scale} L${x+dx+68-dx/scale} ${n.y+23-dy/scale}`;
    if (dx>60 && dy>100 && nodes.some(m=>m.y>y && m.y<n.y &&
        Math.abs((m.x-src.x)*canvasScale-dx*(m.y-y)/dy)<68)) {
      const left=x+24, bottom=n.y+23;
      const blocked=nodes.some(m=>m!==src && m!==n && m.y<bottom+6 && m.y+52>y+46 &&
        m.x*canvasScale+142>left && m.x*canvasScale<(m.y+52>bottom?x+dx:left)+6);
      if(!blocked) path=`M${left} ${y+46} V${bottom-10} q0 10 10 10 H${x+dx-3}`;
    }
    const line=document.createElementNS(ns,"path");
    for(const [k,v] of Object.entries({d:path,fill:"none",stroke:"var(--accent)","stroke-width":1.6,"marker-end":"url(#flow-arrow)"})) line.setAttribute(k,v);
    svg.append(line);
  }
}
function drawNodes(board) {
  for (const n of nodes) {
    const b = el("button");
    b.setAttribute("aria-pressed", String(n === selected));
    b.append(el("strong",uiText(n.kind[0].toUpperCase()+n.kind.slice(1))),el("small",n.text || n.id));
    b.onclick = event => { if (!event.detail) { selected=n; draw(); $("edit").querySelector("input")?.focus(); } };
    b.className = "step" + (n === selected ? " selected" : "");
    b.style.left = n.x + "px";
    b.style.top = n.y + "px";
    board.append(b);
    b.onpointerdown = (e) => {
      selected = n;
      const startX = e.clientX,
        startY = e.clientY,
        ox = n.x,
        oy = n.y;
      b.setPointerCapture(e.pointerId);
      b.onpointermove = (m) => {
        n.x = Math.max(
          0,
          Math.floor(Math.min((board.clientWidth - b.offsetWidth)/canvasScale, ox + (m.clientX - startX)/canvasScale)),
        );
        n.y = Math.max(
          0,
          Math.min(board.clientHeight - b.offsetHeight, oy + m.clientY - startY),
        );
        b.style.left = n.x*canvasScale + "px";
        b.style.top = n.y + "px";
        edges();
      };
      b.onpointercancel = b.onpointerup = () => {
        b.onpointermove = null;
        draw();
      };
    };
  }
  const editor = $("edit");
  editor.replaceChildren();
  if (!selected) { editor.append(el("p",uiText("Select a step on the canvas to edit it."))); return; }
  const n = selected,
    input = el("input");
  input.value = n.text;
  input.placeholder =
    n.kind === "condition" ? uiText("Text to match in upstream output") : uiText("Node input");
  const field = el("label", uiText(n.kind === "condition" ? "Text to match in upstream output" : "Node input"));
  input.oninput = () => {
    n.text = input.value;
    board.querySelector(".step.selected small").textContent = n.text || n.id;
    flowActions();
  };
  field.append(input); editor.append(field);
  if (n.kind === "search") {
    const box = $("kb").cloneNode(true);
    box.removeAttribute("id");
    if (n.kb && ![...box.options].some(o => o.value === n.kb)) opt(box,n.kb,n.kb);
    box.value = n.kb || $("kb").value;
    n.kb = box.value;
    box.onchange = () => {n.kb = box.value; flowActions();};
    const field = el("label",uiText("Knowledge bases")); field.append(box);editor.append(field);
    flowActions();
  }
  for (const src of nodes.filter((v) => v !== n)) {
    const check = el("input");
    check.type = "checkbox";
    check.checked = n.after.includes(src.id);
    check.onchange = () => {
      n.after = n.after.filter((k) => k !== src.id);
      if (check.checked) n.after.push(src.id);
      else if (n.when?.node === src.id) delete n.when;
      draw();
    };
    const label = el("label");
    label.className = "dependency";
    label.append(check,el("span",uiText("Depends on ") + uiText(src.kind[0].toUpperCase() + src.kind.slice(1)) + " · " + (src.text || src.id)));
    editor.append(label);
    if (src.kind === "condition" && check.checked) {
      const gate = el("select");
      for (const [v, t] of [
        ["", uiText("Always")],
        ["true", uiText("If true")],
        ["false", uiText("If false")],
      ])
        opt(gate, v, t);
      gate.value = n.when?.node === src.id ? String(n.when.equals) : "";
      gate.onchange = () => {
        if (!gate.value) delete n.when;
        else n.when = { node: src.id, equals: gate.value === "true" };
        flowActions();
      };
      editor.append(gate);
    }
  }
  editor.append(
    action(uiText("Remove node"), () => {
      nodes = nodes.filter((v) => v !== n);
      for (const v of nodes) {
        v.after = v.after.filter((k) => k !== n.id);
        if (v.when?.node === n.id) delete v.when;
      }
      selected = null;
      draw();
    }),
  );
}
on("saveflow", async () => {
  const copy = !!currentFlow()?.sample_locale, original = currentFlow();
  const name = copy && $("flowname").value === original.name ? uiText("{0} (copy)",original.name) : $("flowname").value.trim();
  const editing = flowId && !copy;
  const f = await api("/api/workflows" + (editing ? "/" + flowId : ""),editing ? "PUT" : "POST",{name,nodes});
  flowId = f.id; $("flowname").value = f.name;
  await loadFlows(); $("flow-feedback").textContent = uiText("Saved");
});
const statusName = status => uiText(status.charAt(0).toUpperCase()+status.slice(1));
function runCard(record, open = false) {
  const out = el("details");out.className="run-card";out.open=open;
  out.dataset.runId = record.id;
  const plan = flows.find(f => f.id === record.workflow);
  const title=el("summary", [plan?.name || record.workflow_name || uiText("Workflow"),statusName(record.status),
    new Date(record.created*1000).toLocaleString(document.documentElement.lang)].join(" · "));
  out.append(title);
  if (record.delivery_status) out.append(el("p",uiText("Message delivery")+" · "+uiText(record.delivery_status)));
  if (record.error) out.append(el("p",ManaUI.systemMessage(record.error)));
  for (const node of record.nodes || []) {
    const result=record.results?.[node.id]; if(!result) continue;
    const group=el("div"); group.className="step-result";
    group.append(el("strong",uiText(node.kind[0].toUpperCase()+node.kind.slice(1))+" · "+statusName(result.status)));
    if (node.kind==="search" && Array.isArray(result.value)) {
      for(const hit of result.value) group.append(passage(hit,documents.find(doc=>doc.digest===hit.file)?.name));
      if(!result.value.length)group.append(el("p",uiText("No passages found.")));
    } else if(result.value!=null) group.append(el("p", typeof result.value==="string" ? result.value : JSON.stringify(result.value)));
    out.append(group);
  }
  return out;
}
let restoredRuns=[], runVersion=0, runTimer;
function openRunIds() {
  return [...$("jobs").querySelectorAll("details[open]")].map(card => card.dataset.runId);
}
const awaitingRun = r => ["queued","running"].includes(r.status) || r.delivery_status === "queued";
function pollRuns(ids, version) {
  if (!ids.length || version !== runVersion || $("workflow-view").hidden) return;
  runTimer=setTimeout(() => run(async () => {
    const records=await Promise.all(ids.map(id => api("/api/runs/"+id)));
    if (version !== runVersion || $("workflow-view").hidden) return;
    for (const record of records) {
      const prior=$("jobs").querySelector('[data-run-id="'+CSS.escape(record.id)+'"]');
      if (prior) prior.replaceWith(runCard(record,prior.open));
    }
    pollRuns(records.filter(awaitingRun).map(r=>r.id),version);
  }),800);
}
on("runflow", () => keepUntilReload(submitFlow()));
async function submitFlow() {
  const result=await api("/api/workflows/"+flowId+"/run","POST",{model:activeApiId()});
  await runList(result.id);
  if (!$("workflow-view").hidden) $("jobs").scrollIntoView({block:"nearest"});
}
on("schedule", async () => {
  if(!$("interval").reportValidity())return;
  await api("/api/schedules","POST",{workflow:flowId,interval_seconds:Number($("interval").value),model:activeApiId(),notify_channel:$("schedule-channel").value || null});
  await runList();
});
async function runList(focusId) {
  clearTimeout(runTimer);
  const version = ++runVersion;
  const [schedules,runs,channels]=await Promise.all([api("/api/schedules"),api("/api/runs"),api("/api/bot-channels")]);
  if (version !== runVersion) return;
  personalOptions.destinations(channels);
  const open = new Set([...restoredRuns,...openRunIds(),focusId]); restoredRuns=[];
  const jobs=$("jobs");jobs.replaceChildren();
  for (const s of schedules) {
    const row=el("div");row.className="schedule-item";
    const profile=(connection.profiles||[]).find(c=>c.id===s.model);
    const model=!s.model ? uiText("Local model") : profile ? profile.model+" · "+profile.provider : uiText("Connection missing");
    const last=runs.filter(r=>r.schedule===s.id).sort((a,b)=>b.created-a.created)[0];
    const info=el("div");
    info.append(el("strong",(flows.find(f=>f.id===s.workflow)?.name || s.workflow)+" · "+s.interval+" s"),
      el("div",model),el("small",uiText("Next run")+" "+new Date(s.due*1000).toLocaleString()+" · "+
        uiText("Last run")+" "+(last ? uiText(last.status) : "—")));
    if(s.model && !profile)info.classList.add("error");
    row.append(info,
      action(uiText("Cancel schedule"),async()=>{await api("/api/schedules/"+s.id,"DELETE");await runList();}));
    jobs.append(row);
  }
  for(const record of runs) jobs.append(runCard(record,open.has(record.id)));
  if(!jobs.childElementCount)jobs.append(el("p",uiText("No runs or schedules yet.")));
  pollRuns(runs.filter(awaitingRun).map(r=>r.id),version);
}
on("runlist",runList);
function table(parent, headers, rows) {
  const t = el("table"),
    h = el("tr");
  headers.forEach((k) => h.append(el("th", k)));
  t.append(h);
  for (const row of rows) {
    const tr = el("tr");
    row.forEach((v) => tr.append(el("td", v)));
    t.append(tr);
  }
  const scroll=el("div");
  scroll.className="table-scroll";scroll.append(t);parent.append(scroll);
}
async function metrics() {
  const data = await api("/api/admin/metrics?hours=" + $("hours").value);
  const key = $("filter").value.toLowerCase(),
    rows = data.usage.filter((r) =>
      [r.app, r.user, r.model, r.provider]
        .join(" ")
        .toLowerCase()
        .includes(key),
    );
  $("usage").replaceChildren();
  if (rows.length) table(
    $("usage"),
    [
      uiText("Application"),
      uiText("User"),
      uiText("Provider / model"),
      uiText("Input"),
      uiText("Output"),
      uiText("Known cost (USD)"),
      uiText("Unpriced requests"),
    ],
    rows.map((r) => [
      r.app,
      r.user,
      r.provider + " / " + r.model,
      r.input,
      r.output,
      r.known_cost?.toFixed(6) ?? "—",
      r.unpriced,
    ]),
  );
  else $("usage").append(el("p",uiText("No model usage for this period.")));
  const hours = new Map(),
    ops = new Map();
  for (const r of data.activity) {
    const old = hours.get(r.hour) || [0, 0];
    hours.set(r.hour, [old[0] + r.calls, old[1] + r.errors]);
    const k = r.method + " " + r.path;
    ops.set(k, (ops.get(k) || 0) + r.calls);
  }
  const a = $("activity");
  a.replaceChildren(el("h2", uiText("Requests and errors per hour")));
  const max = Math.max(1, ...[...hours.values()].map((v) => v[0]));
  for (const [h, [calls, err]] of hours) {
    const s = action(h.slice(-2), () => {
      $("status").textContent =
        h + " UTC · " + calls + uiText(" requests · ") + err + uiText(" errors");
    });
    s.title = h + " UTC, " + calls + uiText(" requests / ") + err + uiText(" errors");
    s.style.backgroundColor = err
      ? "var(--error-surface)"
      : `rgb(var(--chart-rgb) / ${0.1 + (0.55 * calls) / max})`;
    a.append(s);
  }
  table(a, [uiText("Operation"), uiText("Count")], [...ops].sort((a, b) => b[1] - a[1]).slice(0, 15));
  const sums = new Map();
  for (const r of data.usage_by_hour.filter((r) =>
    [r.app, r.user, r.model, r.provider].join(" ").toLowerCase().includes(key),
  ))
    sums.set(r.hour, (sums.get(r.hour) || 0) + r.tokens);
  const maxTokens = Math.max(1, ...sums.values());
  if(sums.size) $("usage").append(el("h2", uiText("Token usage by hour (UTC)")));
  for (const [hour, tokens] of sums) {
    const cell = action(hour.slice(-2), () => {
      $("status").textContent = hour + " UTC · " + tokens + " tokens";
    });
    cell.title = hour + " UTC · " + tokens + " tokens";
    cell.style.backgroundColor =
      `rgb(var(--chart-rgb) / ${0.1 + (0.55 * tokens) / maxTokens})`;
    $("usage").append(cell);
  }
  const counts = data.activity.reduce(
    (v, r) => [v[0] + r.calls, v[1] + r.errors],
    [0, 0],
  );
  const totals=$("metric-summary");
  totals.replaceChildren();
  const fmt=new Intl.NumberFormat(document.documentElement.lang);
  const tokens=[...sums.values()].reduce((sum,n)=>sum+n,0);
  for(const [label,value] of [["HTTP requests",fmt.format(counts[0])],["Success rate",counts[0]?(100*(1-counts[1]/counts[0])).toFixed(1)+"%":"\u2014"],["Tokens used",fmt.format(tokens)]]) {
    const metric=el("div");metric.append(el("span",uiText(label)),el("strong",value));totals.append(metric);
  }
}
setInterval(() => {
  if (
    account?.admin &&
    !document.hidden &&
    adminTab==="admin-overview" && !document.querySelector("[data-name=\"Administration\"]").hidden
  )
    run(metrics);
}, 15000);
on("refresh", metrics);
$("hours").onchange = () => run(metrics);
$("filter").onchange = () => run(metrics);
const permissions=createToolPermissions({api,icon});
const adminTabs=[...document.querySelectorAll(".admin-tabs [role=tab]")];
let adminTab="admin-overview";
function selectAdmin(id) {
  adminTab=id;
  for(const tab of adminTabs) {
    const selected=tab.id===id;
    tab.tabIndex=selected?0:-1;
    tab.setAttribute("aria-selected",String(selected));
    $(tab.getAttribute("aria-controls")).hidden=!selected;
  }
  if(id==="loadtools") permissions.load();
  else if(id==="admin-overview") run(metrics);
  else $("logs").click();
}
for(const [i,tab] of adminTabs.entries()) {
  tab.onclick=()=>selectAdmin(tab.id);
  tab.onkeydown=event=>{
    const target={ArrowRight:(i+1)%adminTabs.length,ArrowLeft:(i+adminTabs.length-1)%adminTabs.length,Home:0,End:adminTabs.length-1}[event.key];
    if(target===undefined)return;
    event.preventDefault();adminTabs[target].focus();selectAdmin(adminTabs[target].id);
  };
}
on("logs", async () => {
  const rows = await api(
    "/api/admin/logs?" +
      new URLSearchParams({
        path: $("path").value,
        status: $("code").value || "0",
      }),
  );
  $("loglist").replaceChildren();
  for (const r of rows) {
    for (const k of ["request", "response"])
      try {
        r[k] = JSON.parse(r[k]);
      } catch {}
    $("loglist").append(
      detail(
        r.status +
          " · " +
          r.method +
          " " +
          r.path +
          " · " +
          r.ms.toFixed(0) +
          " ms",
        r,
      ),
    );
  }
});
window.addEventListener("mana:before-language-change", () => {
  if (!account) return;
  const fields = Object.fromEntries(["prompt", "appname", "conversation", "flowname", "kbname", "query"]
    .filter(id => id !== "flowname" || flowId || $(id).value !== $(id).defaultValue)
    .map(id => [id, $(id).value]));
  const entries = [...$("hits").querySelectorAll("details[data-entry-id]")];
  const flow = currentFlow();
  history.replaceState({...history.state, manaWorkspace: {
    tenant: account.tenant, user: account.user, fields, flowId, nodes,
    editedSample: !!flow?.sample_locale && (flow.name !== $("flowname").value || JSON.stringify(flow.nodes) !== JSON.stringify(nodes)),
    book: {id:$("kb").value, example:!!books.find(b => b.id === $("kb").value)?.sample_locale,
      history: {oldest:Number(entries.at(-1)?.dataset.entryId),open:entries.filter(e=>e.open).map(e=>Number(e.dataset.entryId))}},
    openRuns: openRunIds(),
    chat: chatView.snapshot(), tab: $("tabs").querySelector(".active")?.dataset.tab
  }}, "");
});
try {
  await ready();
} catch (e) {
  if (String(e.message).startsWith("401")) {
    document.querySelector(".login-card").prepend(languageControl);
    $("login").hidden = false;
    await run(providers);
  } else {
    $("status").textContent = ManaUI.systemMessage(e.message);
  }
}
