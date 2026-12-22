const $ = id=>document.getElementById(id);
const t = ManaUI.t;
const labels = {none:"None", off:"Off", on:"On", minimal:"Minimal", low:"Low", medium:"Medium",
  high:"High", xhigh:"Extra high", max:"Maximum"};
const brands = {
  "api.openai.com":["OpenAI","openai"],
  "api.anthropic.com":["Anthropic","claude"],
  "generativelanguage.googleapis.com":["Google","gemini"],
  "api.deepseek.com":["DeepSeek","deepseek"],
  "openrouter.ai":["OpenRouter","router"],
  "dashscope-intl.aliyuncs.com":["Qwen Intl","qwen"],
  "dashscope.aliyuncs.com":["Qwen CN","qwen"],
};
function profileName(row) {
  const {host,hostname,port}=new URL(row.base_url);
  const loopback=["localhost","127.0.0.1","[::1]"].includes(hostname);
  const brand=loopback && port==="11434" ? ["Ollama","ollama"] :
    loopback && port==="1234" ? ["LM Studio","studio"] : Object.hasOwn(brands,host) ? brands[host] : null;
  const provider=brand ? t(brand[0]) : host;
  let name=row.model;
  if(brand) {
    name=name.replace(/^gpt-(?=\d)/,"GPT-")
      .replace(/^claude-(sonnet|haiku|opus)-(\d+)-(\d+)(?=-|$)/,
        (_,family,major,minor)=>"Claude "+family[0].toUpperCase()+family.slice(1)+" "+major+"."+minor)
      .replace(/^gemini-([\d.]+)-(flash|pro)(-preview)?$/,
        (_,v,f,p)=>"Gemini "+v+" "+(f==="pro"?"Pro":"Flash")+(p?" Preview":""))
      .replace(/^deepseek-v(\d+)-(flash|pro)$/i,(_,v,f)=>"V"+v+" "+(f.toLowerCase()==="pro"?"Pro":"Flash"));
  }
  return {name,icon:brand ? "provider-"+brand[1] : "globe",text:provider+" · "+name};
}
function profileOptions(items) {
  const rows=items.map(profileName);
  return rows.map((info,i)=>{
    const row=items[i];
    const detail=row.model+" · "+row.base_url+" · "+row.protocol;
    const duplicate=rows.some((r,k)=>k!==i && r.text===info.text);
    const option=new Option(duplicate ? detail : info.text,row.id);
    option.title=detail;
    option.dataset.short=duplicate || info.icon==="globe" ? option.text : info.name;
    option.dataset.icon=info.icon;
    return option;
  });
}
const base = url=>url.trim().replace(/\/+$/,"").replace(/\/(chat\/completions|messages)$/,"");

export function externalEditor({api,run,connectionPath,changeConnection}) {
  let conn={}, presets={}, editing=null, agent=false, catalog=[], epoch=0, timer;
  let customContext=false, modified=false;
  const url=$("external-url"), model=$("external-id"), key=$("external-key"), protocol=$("external-protocol"),
    preset=$("external-preset"), saved=$("saved-connection"), result=$("external-models"),
    tools=$("external-tools"), images=$("external-images"), context=$("external-context"),
    picker=$("chat-connection"), fields=$("external-fields");
  function status(text="",state="") {
    const output=$("external-status");
    output.textContent=text; output.dataset.state=state;
  }
  function body(includeLevels=false) {
    return {source:"external",url:url.value.trim(),protocol:protocol.value,model:model.value.trim(),
      context:context.valueAsNumber || 32768,tools:tools.checked,image_inputs:tools.checked && images.checked,
      stream:$("external-stream").checked,...(key.value?{api_key:key.value}:{}),
      ...(includeLevels ? {reasoning_efforts:[...$("external-efforts").querySelectorAll(":checked")].map(e=>e.value)} : {})};
  }
  function renderLevels(available,selected) {
    $("external-efforts").replaceChildren(...available.map(value=>{
      const item=document.createElement("label"), input=document.createElement("input");
      input.type="checkbox";input.value=value;input.checked=selected.includes(value);
      item.append(input,t(labels[value]));return item;
    }));
  }
  $("external-efforts").onchange=()=>{modified=true;};
  context.oninput=()=>{customContext=true;};
  function permission() {
    images.disabled=!tools.checked;
    if(images.disabled) images.checked=false;
  }
  tools.onchange=permission;
  function apply(data) {
    const known=(conn.profiles||[]).find(row=>row.base_url===base(url.value) &&
      row.protocol===data.protocol && row.model===model.value.trim());
    const hint=catalog.find(row=>row.id===model.value.trim()) || known?.catalog_hint || data.model;
    const choices=known?.reasoning_efforts ?? hint.efforts;
    const knownLevels=hint.efforts_known || hint.efforts.length>0;
    const available=knownLevels ? hint.efforts : data.levels;
    const section=$("external-levels");
    section.hidden=!hint.id || !available.length;
    if(!knownLevels && !modified && !choices.length)section.open=false;
    $("external-level-label").textContent=t(knownLevels?"Reasoning levels":"Set reasoning levels manually");
    $("external-level-hint").textContent=t(knownLevels?"Leave all unchecked to use the model default.":
      "No levels detected. Only enable values supported by this endpoint.");
    const selected=modified ? body(true).reasoning_efforts : choices;
    renderLevels(section.hidden ? [] : available,selected);
    if(!customContext) context.value=known?.context || Math.max(4096,Math.min(2097152,hint.context||32768));
    key.placeholder=data.has_key?t("Saved key for this endpoint"):"";
    $("external-key-note").hidden=!data.has_key;
    const details=[];
    const flag=v=>t(v==null?"Unknown":v?"Supported":"Unsupported");
    if(hint.id) {
      details.push(t("Context {0} · Tools {1} · Images {2}",hint.context||t("Unknown"),flag(hint.tools),flag(hint.vision)));
      if(knownLevels && !available.length)details.push(t("Model default"));
    }
    $("external-info").textContent=details.join("\n");
  }
  async function inspect(action="capabilities") {
    const seq=++epoch;
    clearTimeout(timer);
    if(!url.value.trim() || !url.checkValidity()) return;
    const explicit=action!=="capabilities";
    if(explicit) {
      fields.disabled=true;
      status(t(action==="models"?"Fetching models…":"Testing connection…"));
    }
    try {
      const payload=body();
      if(!explicit)delete payload.api_key;
      const data=await api(connectionPath+"/"+action,"POST",payload);
      if(seq!==epoch)return;
      if(action==="models") {
        catalog=data.models;
        result.replaceChildren(new Option(t("Choose a model"),""),...catalog.map(m=>new Option(m.id,m.id)));
        result.value=catalog.some(row=>row.id===model.value.trim()) ? model.value : "";
        $("external-results").hidden=!catalog.length;
        status(catalog.length?t("{0} models available.",catalog.length):t("No models listed. Enter a model ID manually."));
      }
      if(action==="test") status(t("Connection test passed."),"ok");
      apply(data);
    } catch(e) {
      if(seq!==epoch)return;
      status(ManaUI.systemMessage(e.message)+(action==="models"?" "+t("You can enter a model ID manually."):""),"error");
      if(explicit)$("external-status").scrollIntoView({block:"nearest"});
    } finally {
      if(explicit)fields.disabled=false;
    }
  }
  function schedule() {
    epoch++;clearTimeout(timer);
    $("external-info").textContent="";
    $("external-efforts").replaceChildren();
    $("external-levels").hidden=true;
    modified=false;
    timer=setTimeout(()=>inspect(),220);
  }
  function resetList(){
    catalog=[];result.replaceChildren();$("external-results").hidden=true;
    key.value="";key.placeholder="";$("external-key-note").hidden=true;
    status();
  }
  function clearConsent(){
    tools.checked=images.checked=false;permission();
  }
  function load(row) {
    editing=row||null;
    resetList();
    saved.value=row?.id||"";
    url.value=row?.base_url||"";
    protocol.value=row?.protocol||"auto";
    preset.value=Object.keys(presets).find(k=>presets[k][0]===url.value && presets[k][1]===protocol.value)||"";
    model.value=row?.model||"";
    context.value=row?.context||32768;
    customContext=false;
    tools.disabled=!agent;tools.checked=!!row?.tools && agent;
    tools.title=agent?"":t("Tool use requires the built-in workspace worker.");
    images.checked=!!row?.image_inputs && tools.checked;
    permission();
    $("external-stream").checked=row?.stream!==false;
    $("external-forget").hidden=!row;
    schedule();
    if(row?.has_key) key.placeholder=t("Saved key for this endpoint");
    if(row && conn.source==="external" && conn.id===row.id)status(t("External model selected")+" · "+row.model,"ok");
  }
  function changeModel() {
    status();
    const id=model.value.trim();
    result.value=catalog.some(m=>m.id===id)?id:"";
    clearConsent();
    context.value=32768;customContext=false;
    schedule();
  }
  model.oninput=changeModel;
  result.onchange=()=>{if(result.value){model.value=result.value;changeModel();inspect();}};
  url.oninput=()=>{
    resetList();preset.value="";clearConsent();
    customContext=false;schedule();
  };
  protocol.onchange=()=>{resetList();clearConsent();customContext=false;schedule();};
  preset.onchange=()=>{
    const name=preset.value;
    load(null);
    preset.value=name;
    if(name) {
      [url.value,protocol.value]=presets[name];
      inspect();
    }
  };
  saved.onchange=()=>load(conn.profiles?.find(p=>p.id===saved.value));
  $("external-list").onclick=()=>{if(url.reportValidity()) inspect("models");};
  $("external-test").onclick=()=>{if($("external-form").reportValidity())inspect("test");};
  $("external-form").onsubmit=e=>{
    e.preventDefault();
    clearTimeout(timer);epoch++;
    const payload=body(modified || !!$("external-efforts").children.length || !!$("external-info").textContent);
    payload.catalog_hint=catalog.find(m=>m.id===payload.model) ||
      (editing?.model===payload.model && editing.base_url===base(payload.url) &&
       editing.protocol===payload.protocol ? editing.catalog_hint : undefined);
    if(!payload.reasoning_efforts && editing?.model===payload.model && editing.base_url===base(payload.url))
      payload.reasoning_efforts=editing.reasoning_efforts;
    return run(()=>changeConnection("PUT",payload));
  };
  $("external-forget").onclick=()=>{
    if(!editing)return;
    const id=editing.id, name=saved.selectedOptions[0].text;
    return run(async()=>{
      const schedules=await api("/api/schedules");
      const count=schedules.filter(row=>row.model===id).length;
      if(confirm(t("Remove {0} from saved connections?",name)+(count?"\n"+t("{0} scheduled workflows use this connection and will stop working.",count):"")))
        await changeConnection("DELETE",undefined,"?profile="+encodeURIComponent(id));
    });
  };
  function displayPicker(){
    const option=picker.selectedOptions[0];
    if(!option)return;
    const icon=option.dataset.icon || "model";
    $("connection-icon").dataset.icon=icon;
    $("connection-icon").querySelector("use").setAttribute("href","/assets/icons.svg#"+icon);
    $("connection-label").textContent=option.text;
    $("connection-short").textContent=option.dataset.short || option.text;
    picker.title=option.title || option.text;
  }
  picker.onchange=()=>run(async()=>{
    const id=picker.value;
    picker.disabled=true;
    try {
      if(id)await changeConnection("POST",{},"/select/"+encodeURIComponent(id));
      else await changeConnection("PUT",{source:"local"});
    } finally {
      picker.disabled=false;
      picker.value=conn.source==="external"?conn.id:"";
      displayPicker();
    }
  });
  return {
    quick(data) {
      conn=data;
      const items=data.profiles||[];
      $("connection-bar").hidden=!items.length;
      picker.replaceChildren(new Option(t("Local model"),""),...profileOptions(items));
      if(CSS.supports("appearance","base-select")) {
        for(const option of picker.options) {
          const icon=$("connection-icon").cloneNode(true);
          icon.removeAttribute("id");
          icon.dataset.icon=option.dataset.icon || "model";
          icon.querySelector("use").setAttribute("href","/assets/icons.svg#"+icon.dataset.icon);
          option.prepend(icon);
        }
      }
      picker.value=data.source==="external"?data.id:"";
      displayPicker();
    },
    show(data,providers,canUseTools) {
      conn=data;presets=providers;agent=canUseTools;
      const items=data.profiles||[];
      $("saved-connection-row").hidden=!items.length;
      saved.replaceChildren(new Option(t("New connection"),""),...profileOptions(items));
      preset.replaceChildren(new Option(t("Custom endpoint"),""),...Object.keys(presets).map(k=>new Option(t(k),k)));
      load(items.find(p=>p.id===data.id));
    }
  };
}
