const $ = id => document.getElementById(id);
const t = ManaUI.t;
const bytes = n => n >= 2**30 ? (n / 2**30).toFixed(2)+" GiB" : (n / 2**20).toFixed(1)+" MiB";
const el = (tag,text) => Object.assign(document.createElement(tag),{textContent:text ?? ""});

const publishers = new Map([
  ["deepseek", {mark: "deepseek", label: "DeepSeek"}],
  ["qwen", {mark: "qwen", label: "Alibaba"}],
  ["gpt-oss", {mark: "openai", label: "OpenAI"}],
  ["minimax", {mark: "minimax", label: "MiniMax"}],
  ["mimo", {mark: "mimo", label: "Xiaomi"}],
  ["glm", {mark: "zai", label: "Z.ai"}],
]);

function publisherFor(name, family) {
  if (family) return publishers.get(family === "deepseek41" ? "deepseek" : family);
  // Catalog names identify the base model even when another team publishes its quantization.
  const prefix = name.toLowerCase().match(/^(deepseek|qwen|gpt-oss|minimax|mimo|glm)(?=$|[-\d.])/);
  return prefix && publishers.get(prefix[1]);
}

function publisherMark(publisher) {
  const ns = "http://www.w3.org/2000/svg";
  const mark = el("span");
  mark.className = "publisher-mark";
  mark.setAttribute("aria-hidden", "true");
  const svg = document.createElementNS(ns, "svg");
  const use = document.createElementNS(ns, "use");
  if (!publisher) svg.classList.add("ico");
  use.setAttribute("href", publisher ? "/assets/model-brands.svg#" + publisher.mark : "/assets/icons.svg#model");
  svg.append(use);
  mark.append(svg);
  return mark;
}

export function workspaceTools({api,run,loadModels,loadLocalModel,updateRuntime,openModels,openActivityChat,state,identity}) {
  let installed=[], canManage=false, catalog=[], timer, testing=false, polling=false;
  let jobs=[], queueEpoch=0, submitting=false;
  let dependencyJob={state:"idle"}, dependencyTimer;
  async function checkDependencies() {
    clearTimeout(dependencyTimer);
    if(!canManage || $("library-view").hidden) return;
    const previous=dependencyJob.state;
    dependencyJob=await api("/api/library/dependencies");
    if(dependencyJob.state==="running") {
      dependencyTimer=setTimeout(()=>run(checkDependencies),1800);
    } else if(previous==="running") {
      await loadModels();
    }
    showInstalled();
  }
  async function install(m) {
    if(!confirm(t("Install the dependencies for {0}? This may download several GB and compile local components. Model weights will not change.",m.name))) return;
    dependencyJob=await api("/api/library/dependencies","POST",{id:m.id});
    await checkDependencies();
  }
  function button(label, handler, disabled=false) {
    const b=el("button",t(label)); b.type="button"; b.disabled=disabled; b.onclick=()=>run(handler); return b;
  }
  async function localAction(m,kind) {
    const prepare=kind==="prepare", aux=m.auxiliary;
    const preview=prepare ? await api("/api/library/prepare-preview","POST",{id:m.id}) : null;
    const dialog=$("library-action"), dest=$("action-root"), ref=$("action-reference");
    const confirm=$("action-confirm"), needRef=prepare && m.prepare_kind.startsWith("qwen");
    const plans=preview?.destinations || [...$("download-root").options].filter(o=>o.value).map(o=>({root:o.value}));
    $("action-title").textContent=prepare?t("Prepare"):t("Download {0}",aux.kind);
    $("action-model").textContent=m.name;
    $("action-note").textContent=prepare?t("Create a separate native copy. The original weights stay in place."):
      [aux.repo,bytes(aux.size),aux.kind==="DSpark" ? t("For {0} only.",aux.model) : t("Shared by compatible variants.")].join(" · ");
    dest.replaceChildren(...plans.map(p=>new Option(p.root,p.root)));
    if(prepare) dest.value=(plans.find(p=>p.free>=p.reserve)||plans[0]).root;
    else dest.value=$("download-root").value;
    $("reference-field").hidden=!needRef;
    ref.replaceChildren(...(preview?.references || []).map(r=>new Option(r.name,r.id)));
    if(needRef && !ref.length) ref.add(new Option(t("Download a matching GGUF variant first."),""));
    const update=()=>{
      const p=plans.find(o=>o.root===dest.value), low=prepare && p && p.free<p.reserve;
      const note=$("action-space");
      note.classList.toggle("insufficient",!!low);
      note.textContent=prepare && p ? [t("{0} free · {1} reserved estimate including temporary files",bytes(p.free),bytes(p.reserve)),
        low?t("Not enough free disk space."):"",p.output].filter(Boolean).join("\n") : "";
      confirm.disabled=!p || low || (needRef && !ref.value);
    };
    dest.onchange=ref.onchange=update;
    confirm.onclick=()=>run(async()=>{
      const body={id:m.id,root:dest.value};
      if(needRef) body.reference=ref.value;
      dialog.close();
      await changeQueue(kind,body);
    });
    update();
    dialog.showModal();
  }
  function modelActions(m,info,busy) {
    if(!canManage) return;
    const tools=el("div"), aux=m.auxiliary;
    tools.className="model-tools";
    const pending=kind=>jobs.find(j=>j.kind===kind && (kind==="prepare"?j.id===m.id:j.key===aux.model) &&
      (activeStates.has(j.state) || j.state==="queued"));
    if(m.prepared) tools.append(el("span",t("Prepared")));
    else if(m.prepare_kind) {
      const job=pending("prepare");
      if(job) {
        tools.append(el("span",progressText(job)));
        if(activeStates.has(job.state)) tools.append(progressBar(job));
      } else tools.append(button("Prepare",()=>localAction(m,"prepare"),busy));
    }
    if(aux?.kind) {
      const found=["ready","pending"].includes(aux.state), task=pending("auxiliary");
      if(found) tools.append(el("span",t(aux.state==="pending"?"{0} · check after Prepare":"{0} installed",aux.kind)));
      else if(task) tools.append(el("span",aux.kind+" · "+t(queueLabels[task.state])));
      else if(aux.repo) tools.append(button(t("Download {0}",aux.kind)+" · "+bytes(aux.size),()=>localAction(m,"auxiliary"),busy || !$("download-root").value));
      else tools.append(el("span",t("{0} · local file required",aux.kind)));
      if(aux.state==="invalid") tools.append(el("small",aux.kind==="DSpark"
        ? t("Use the DSpark file for {0}.",aux.model) : t("Incompatible or incomplete draft file.")));
      if(aux.context_limit) tools.append(el("small",t("DFlash uses up to 2,048 tokens including output. Prefix reuse is off.")));
      if(aux.missing_dependencies?.length) tools.append(el("small",t("Install dependencies to enable {0}.",aux.kind)));
    }
    if(tools.children.length) info.append(tools);
  }
  const stages={checking:"Checking files…",tools:"Preparing converter",source:"Checking shards",layout:"Building layout",
    packing:"Writing weights",converting:"Converting weights",verifying:"Verifying weights",ready:"Prepared"};
  function progressBar(job) {
    const bar=el("progress");
    bar.setAttribute("aria-label",t(job.kind==="prepare"?"Preparation progress":"Download progress"));
    if(job.total>0) {bar.max=job.total;bar.value=job.done;}
    return bar;
  }
  function progressText(job) {
    if(job.state==="queued") return t("Queued");
    let amount="";
    if(job.total>0) {
      const unit=job.stage==="source"?String:bytes;
      amount=Math.floor(100*job.done/job.total)+"% · "+unit(job.done)+" / "+unit(job.total);
    } else if(job.done) amount=bytes(job.done);
    return [job.kind==="prepare"?t(stages[job.stage] || "Checking files…"):"",amount,job.file].filter(Boolean).join(" · ");
  }
  function showInstalled() {
    const container=$("installed-models"), runtime=state();
    container.replaceChildren();
    if (!installed.length) container.append(el("p",t("No installed models in the selected folders.")));
    for (const m of installed) {
      const current=runtime.model?.id===m.id, info=el("div"), row=el("div");
      row.className="model-item"; info.className="model-info";
      const missing=m.missing_dependencies?.length;
      const active=dependencyJob.state==="running";
      const installing=dependencyJob.id===m.id;
      let note=m.available===false ? (ManaUI.systemMessage(m.note)||t("Preparation required")):"";
      if(missing) note=t("Missing dependencies: {0}",m.missing_dependencies.join(", "));
      if(installing && active) note=t("Installing dependencies · {0}",dependencyJob.stage);
      if(installing && dependencyJob.state==="failed" && missing) note=t("Installation failed: {0}",dependencyJob.error);
      info.append(el("strong",m.name),el("small",[m.format,bytes(m.bytes),current ? t(runtime.state==="ready"?"Ready":runtime.state==="error"?"Failed":"Loading") : "",note].filter(Boolean).join(" · ")));
      const publisher = m.compatibility && m.compatibility!=="catalog" ? null : publisherFor(m.name, m.family);
      if (m.compatibility) {
        const status=t({catalog:"Catalog download", compatible:"Compatible architecture",unsupported:"Unsupported or incomplete"}[m.compatibility]);
        const origin=m.source?.repo ? m.source.repo+" @ "+m.source.revision.slice(0,8) : "";
        const detail=el("small",[status,m.architecture,m.native_profile,origin].filter(Boolean).join(" · "));
        detail.className="compatibility";
        info.append(detail);
      }
      const identityBlock = el("div");
      identityBlock.className = "model-identity";
      identityBlock.append(publisherMark(publisher), info);
      if (publisher) info.querySelector("small").prepend(t(publisher.label) + " · ");
      row.append(identityBlock);
      // A queue mutation would invalidate the first response that supplies the folders.
      modelActions(m,info,active || !$("download-root").options.length);
      if (canManage && (missing || m.auxiliary?.missing_dependencies?.length) && !current) {
        const action=button(installing && active?"Installing…":"Install dependencies",()=>install(m),active || !!runtime.model);
        if(runtime.model) {
          action.title=t("Unload the current model before installing dependencies.");
          info.append(el("small",action.title));
        }
        row.append(action);
      }
      if (identity()?.admin && !(canManage && missing && !current)) {
        row.append(button(current?"Unload":"Load model",async()=>{
          if (!current) $("model").value=m.id;
          if(current) await api("/api/models/unload","POST",{});
          else {
            try {await loadLocalModel(m.id);}
            catch(error) {await loadModels();showInstalled();throw error;}
          }
          await updateRuntime();
        },active || runtime.state==="loading" || (!current && m.available===false)));
      }
      if (canManage) row.append(button("Delete",async()=>{
        const preview=await api("/api/library/delete-preview","POST",{id:m.id});
        if (!await confirmFiles(preview)) return;
        await api("/api/library/delete","POST",{id:m.id,confirmation:preview.confirmation});
        await loadModels();
      },current || (active && installing) || jobs.some(j=>j.kind && (j.state==="queued" || activeStates.has(j.state)))));
      container.append(row);
    }
  }
  function selectedDownloadModel() {
    return $("catalog-models").querySelector("input:checked")?.value;
  }
  function catalogChoices(previousModel) {
    const names = [...new Set(catalog.map(item => item.model))];
    const selected = names.includes(previousModel) ? previousModel : names[0];
    $("catalog-models").replaceChildren(...names.map(name => {
      const publisher = publisherFor(name);
      const label = el("label"), caption = el("span"), radio = el("input");
      label.className = "catalog-choice";
      caption.className = "catalog-caption";
      caption.append(el("strong", name));
      if (publisher) caption.append(el("small", t(publisher.label)));
      radio.type = "radio";
      radio.name = "download-model";
      radio.value = name;
      radio.checked = name === selected;
      label.append(publisherMark(publisher), caption, radio);
      return label;
    }));
  }
  function variants() {
    const rows=catalog.filter(x=>x.model===selectedDownloadModel());
    $("download-variant").replaceChildren(...rows.map(x=>new Option(
      x.weight_bytes ? x.variant+" · "+bytes(x.weight_bytes) : x.variant,x.id)));
    const row=rows[0];
    $("download-draft-note").textContent=row?.draft?.kind==="DSpark"
      ? t("Optional DSpark for {0} ({1}). Download it separately under Installed models.",row.model,bytes(row.draft.size))
      : t("Draft models are optional. Download them separately under Installed models.");
  }
  const activeStates=new Set(["preparing","downloading"]);
  const queueLabels={queued:"Queued",preparing:"Checking files…",downloading:"Downloading",
                     paused:"Paused",completed:"Downloaded",failed:"Download failed"};

  function updateAddButton() {
    const id=$("download-variant").value, root=$("download-root").value, add=$("download-start");
    const duplicate=jobs.some(j=>j.id===id && j.root===root && (activeStates.has(j.state) || j.state==="queued"));
    add.disabled=submitting || !id || !root || duplicate;
    add.textContent=t(duplicate?"Already in queue":"Add to queue");
  }
  function transferRow(job) {
    const row=el("li"), info=el("div"), status=el("span",t(job.kind==="prepare" && job.state!=="paused"?({preparing:"Preparing…",completed:"Prepared",failed:"Preparation failed"}[job.state] || "Queued"):queueLabels[job.state]));
    row.dataset.task=job.task_id;
    row.dataset.stop=job.stopping || "";
    row.dataset.state=job.state;
    info.className="transfer-info";
    info.append(el("strong",[job.model,job.variant].filter(Boolean).join(" · ") || job.name),el("small",job.root));
    if(job.kind==="verify") status.textContent=t(({downloading:"Verifying…",completed:"Verified",failed:"Verification failed"})[job.state]||queueLabels[job.state]);
    if(job.state==="failed" && job.id) row.append(button("Retry",()=>changeQueue("retry",{task_id:job.task_id})));
    if(job.error) info.append(el("small",ManaUI.systemMessage(job.error)));
    status.className="transfer-state";
    row.append(info,status);
    if(job.state==="paused" || (activeStates.has(job.state) && job.kind!=="prepare")) {
      const actions=el("div");
      actions.className="transfer-actions";
      const first=job.state==="paused"?"resume":"pause";
      for(const op of [first,"cancel"]) {
        const label={resume:"Resume",pause:"Pause",cancel:"Cancel"}[op];
        actions.append(button(label,()=>changeQueue(op,{task_id:job.task_id}),!!job.stopping));
      }
      if(job.stopping) status.textContent=t("Stopping…");
      row.append(actions);
    }
    if(activeStates.has(job.state)) {
      const progress=progressBar(job), detail=el("small");
      detail.className="transfer-detail";
      row.append(progress,detail);
    } else if(job.state==="queued") {
      row.append(button("Remove from queue",()=>changeQueue("cancel-queued",{task_id:job.task_id})));
    }
    return row;
  }
  function renderQueue(snapshot) {
    jobs=snapshot.jobs || [];
    const list=$("download-jobs"), rows=new Map([...list.children].map(row=>[row.dataset.task,row]));
    for(const [index,job] of jobs.entries()) {
      let row=rows.get(job.task_id);
      rows.delete(job.task_id);
      if(!row || row.dataset.state!==job.state || row.dataset.stop!==(job.stopping || "")) {
        const next=transferRow(job);
        if(row) row.replaceWith(next);
        row=next;
      }
      if(list.children[index]!==row) list.insertBefore(row,list.children[index] || null);
      if(activeStates.has(job.state)) {
        const bar=row.querySelector("progress");
        if(job.total>0) {bar.max=job.total;bar.value=job.done;}
        else bar.removeAttribute("value");
        row.querySelector(".transfer-detail").textContent=progressText(job);
      }
    }
    for(const row of rows.values()) row.remove();
    $("queue-empty").hidden=jobs.length>0;
    $("transfer-help").hidden=!jobs.some(j=>activeStates.has(j.state)||j.state==="paused");
    const waiting=jobs.filter(job=>job.state==="queued").length;
    const count=waiting?t("{0} waiting",waiting):"";
    if($("queue-count").textContent!==count) $("queue-count").textContent=count;
    updateAddButton();
    showInstalled();
  }
  function scheduleTransferPoll() {
    clearTimeout(timer);
    if(!canManage || $("library-view").hidden) return;
    const busy=jobs.some(job=>activeStates.has(job.state) || job.state==="queued");
    timer=setTimeout(()=>run(async()=>{
      const epoch=queueEpoch;
      try {
        const update=await api("/api/library/transfer");
        if(epoch===queueEpoch) await applyTransfer(update);
      } finally {if(epoch===queueEpoch) scheduleTransferPoll();}
    }),busy?1300:9000);
  }
  async function applyTransfer(snapshot) {
    const known=new Set(jobs.filter(j=>j.state==="completed").map(j=>j.task_id));
    renderQueue(snapshot);
    if(jobs.some(j=>j.state==="completed" && !known.has(j.task_id))) await loadModels();
  }
  async function changeQueue(action,body) {
    const epoch=++queueEpoch;
    clearTimeout(timer);
    try {
      const update=await api("/api/library/"+action,"POST",body);
      if(epoch===queueEpoch) await applyTransfer(update);
    } finally {if(epoch===queueEpoch) scheduleTransferPoll();}
  }
  let libraryEpoch=0;
  async function library(rescan=false) {
    const token=++libraryEpoch;
    const refresh=$("library-refresh");
    refresh.disabled=true;
    refresh.textContent=t("Refreshing…");
    $("library-view").setAttribute("aria-busy","true");
    try {
      if(rescan && canManage) await api("/api/models/refresh","POST",{});
      await refreshLibrary();
    } finally {
      if(token===libraryEpoch) {
        refresh.disabled=false;
        refresh.textContent=t("Refresh models");
        $("library-view").removeAttribute("aria-busy");
      }
    }
  }
  async function refreshLibrary() {
    await loadModels();
    if(!canManage) return;
    await checkDependencies();
    const epoch=++queueEpoch, data=await api("/api/library");
    if(epoch!==queueEpoch) return;
    catalog=data.catalog;
    const chosen=selectedDownloadModel(), quant=$("download-variant").value, root=$("download-root").value;
    catalogChoices(chosen);
    variants();
    if([...$("download-variant").options].some(o=>o.value===quant)) $("download-variant").value=quant;
    $("download-root").replaceChildren(...data.roots.map(x=>new Option(x,x)));
    if(data.roots.includes(root)) $("download-root").value=root;
    if(!data.roots.length) $("download-root").add(new Option(t("Choose a model folder first"),""));
    const hfRoot=$("hf-root"), saved=hfRoot.value;
    hfRoot.replaceChildren(...[...$("download-root").options].map(o=>new Option(o.text,o.value)));
    if(data.roots.includes(saved)) hfRoot.value=saved;
    updateCommunity();
    renderQueue(data.transfer);
    scheduleTransferPoll();
  }
  let community=null, search=0, adding=false;
  function updateCommunity() {
    $("hf-add").disabled=adding || !community || !$("hf-variant").value || !$("hf-root").value;
  }
  function resetCommunity() {
    search++;community=null;
    $("hf-options").hidden=true;
    $("hf-check").disabled=false;
    $("hf-info").textContent="";
    updateCommunity();
  }
  $("hf-local").onclick=()=>run(()=>chooseModelFolders(api,library));
  $("hf-repo").oninput=resetCommunity;
  $("hf-root").onchange=$("hf-variant").onchange=updateCommunity;
  $("hf-check").onclick=()=>run(async()=>{
    resetCommunity();
    const token=search, repo=$("hf-repo").value.trim();
    $("hf-check").disabled=true;
    $("hf-info").textContent=t("Checking files…");
    try {
      const result=await api("/api/library/repository","POST",{repo});
      if(token!==search)return;
      community=result;
      $("hf-variant").replaceChildren(...result.variants.map(v=>new Option(
        v.variant+" · "+bytes(v.total)+" · "+t("{0} files",v.count),v.id)));
      $("hf-info").textContent=t("Revision {0} · SHA256 and architecture checked after download.",result.revision.slice(0,12));
      $("hf-options").hidden=false;
      updateCommunity();
    } catch(e) {
      if(token===search) $("hf-info").textContent=ManaUI.systemMessage(e.message);
    } finally {
      if(token===search) $("hf-check").disabled=false;
    }
  });
  $("hf-add").onclick=()=>run(async()=>{
    if(!community || adding)return;
    const token=search;
    adding=true;updateCommunity();
    try {
      await changeQueue("import",{repo:community.repo,revision:community.revision,
        root:$("hf-root").value,id:$("hf-variant").value});
      if(token===search)$("hf-info").textContent=t("Queued");
    } finally {adding=false;updateCommunity();}
  });
  $("download-model").onchange=()=>{variants();updateAddButton();};
  $("download-variant").onchange=$("download-root").onchange=updateAddButton;
  $("download-start").onclick=()=>run(async()=>{
    submitting=true; updateAddButton();
    try {await changeQueue("download",{id:$("download-variant").value,root:$("download-root").value});}
    finally {submitting=false;updateAddButton();}
  });
  function confirmFiles(preview) {
    const dialog=$("delete-files");
    $("delete-size").textContent=t("{0} files · {1}",preview.files.length,bytes(preview.bytes));
    $("delete-folder").textContent=preview.folder;
    $("delete-list").replaceChildren(...preview.files.map(f=>el("li",f)));
    dialog.returnValue="cancel";
    const answer=new Promise(resolve=>dialog.addEventListener("close",()=>resolve(dialog.returnValue==="delete"),{once:true}));
    dialog.showModal();
    return answer;
  }
  async function storage() {
    const panel=$("storage-panel"), list=$("storage-items");
    const data=await api("/api/library/storage","POST",{});
    list.replaceChildren();
    const base=installed.map(m=>({kind:"Original weights",label:m.name,folder:m.path,bytes:m.bytes,model:m}));
    const rows=[...base,...data.items];
    $("storage-total").textContent=t("Managed files · {0}",bytes(rows.reduce((n,r)=>n+(r.bytes||0),0)));
    if(!rows.length) list.append(el("p",t("No installed models in the selected folders.")));
    for(const row of rows) {
      const section=el("section"), header=el("div"), details=el("details");
      header.append(el("strong",row.label),el("span",bytes(row.bytes||0)));
      details.append(el("summary",t(row.kind)),el("code",row.folder));
      if(row.files) details.append(...row.files.map(f=>el("small",f)));
      section.append(header,details);
      if(row.model) {
        if(row.model.format!=="native-pack")section.append(button("Verify SHA256",async()=>{
          panel.close();await changeQueue("verify",{id:row.model.id});
        }));
      } else {
        section.append(button("Clean up",async()=>{
          if(!await confirmFiles(row))return;
          panel.close();
          await api("/api/library/clean","POST",{id:row.id,confirmation:row.confirmation});
          await library(true);
          await storage();
        }));
      }
      list.append(section);
    }
    if(!panel.open)panel.showModal();
  }
  $("library-storage").onclick=()=>run(storage);
  $("library-folders").onclick=()=>run(()=>chooseModelFolders(api,library));
  $("library-refresh").onclick=()=>run(()=>library(true));
  async function results() {
    const rows=await api("/api/benchmarks"), box=$("bench-history");box.replaceChildren();
    if(!rows.length){box.append(el("p",t("No benchmark results yet.")));return;}
    const table=el("table"), head=table.createTHead().insertRow();
    for(const key of ["Model","Time","Total (s)","First token (ms)","Decode (tok/s)","Input tokens","Output tokens"])
      head.append(el("th",t(key)));
    const body=table.createTBody();
    for(const b of rows) {
      const row=body.insertRow();
      for(const v of [b.name,new Date(b.time*1000).toLocaleString(document.documentElement.lang),
        b.seconds.toFixed(2),b.ttft_ms?.toFixed(0),b.decode_tps?.toFixed(2),b.input_tokens,b.output_tokens])
        row.insertCell().textContent=v ?? "—";
    }
    box.append(table);
  }
  function runtimeChanged() {
    const r=state(), loaded=r.state==="ready";
    $("bench-model").textContent=loaded?r.model.name:t("Load a model to run a benchmark.");
    $("bench-start").disabled=testing || !loaded || r.busy || !!r.agent_owner;
    for(const box of document.querySelectorAll(".load-progress")) {
      box.hidden=r.state!=="loading";
      const stages={opening_model:"Opening weights and initializing the engine…",growing_context:"Growing the context window…",restoring_context:"Restoring the previous context window…"};
      box.firstElementChild.textContent=(r.model?.name||"")+" · "+t(stages[r.load_stage]||"Starting the model worker…");
    }
    if(!$("library-view").hidden)showInstalled();
  }
  $("bench-select").onclick=()=>run(openModels);
  $("bench-start").onclick=()=>run(async()=>{
    if(testing)return;
    const prompt=$("bench-prompt").value.trim(), limit=$("bench-limit");
    if(!prompt || !limit.reportValidity())return;
    testing=true;runtimeChanged();$("bench-status").textContent=t("Running benchmark…");
    try {
      await api("/api/benchmarks","POST",{model:state().model.id,prompt,max_tokens:Number(limit.value)});
      await results();$("bench-status").textContent=t("Benchmark complete.");
    } catch(e){$("bench-status").textContent=t("Benchmark failed.");throw e;}
    finally {testing=false;runtimeChanged();}
  });
  const alertKey="mana-device-notifications";
  const supportsAlerts=window.isSecureContext && "Notification" in window;
  const alerts=$("device-alerts");
  $("device-alert-setting").hidden=!supportsAlerts;
  try {alerts.checked=supportsAlerts && Notification.permission==="granted" && localStorage.getItem(alertKey)==="on";} catch {}
  alerts.onchange=()=>run(async()=>{
    if(alerts.checked) {
      try {alerts.checked=(await Notification.requestPermission())==="granted";}
      catch {alerts.checked=false;}
      if(!alerts.checked) $("status").textContent=t("Enable notifications in your browser to receive background alerts.");
    }
    try {localStorage.setItem(alertKey,alerts.checked?"on":"off");} catch {}
  });
  let lastAlert="",lastAlertAt=0;
  async function activity() {
    if(polling||(document.hidden && !alerts.checked)||$("workspace").hidden)return;
    polling=true;
    const banner=$("device-activity");
    try {
      const data=await api("/api/agent-activity"), a=data.items?.find(x=>x.active)||data.items?.[0];
      banner.hidden=!a;
      if(a) {
        banner.disabled = !data.chat_id;
        banner.onclick = data.chat_id ? () => run(() => openActivityChat(data.chat_id)) : null;
        const label=a.device==="desktop"?(a.active?"Agent is using the desktop":"Agent used the desktop"):(a.active?"Agent is using the browser":"Agent used the browser");
        const message=t(label)+" · "+a.tool;
        if(banner.textContent!==message)banner.textContent=message;
        if(alerts.checked && !document.hasFocus() && Notification.permission==="granted") {
          const key=data.id+":"+a.device;
          if(lastAlert!==key || Date.now()-lastAlertAt>30000) {
            lastAlert=key;lastAlertAt=Date.now();
            try {
              const notice=new Notification(t(label),{body:a.tool,tag:"mana-agent-device",icon:"/assets/icon.png"});
              notice.onclick=()=>{window.focus();if(data.chat_id) run(()=>openActivityChat(data.chat_id));notice.close();};
            } catch {}
          }
        }
      }
    }catch{banner.hidden=true;}finally{polling=false;}
  }
  async function nextActivity() {
    try {await activity();} finally {setTimeout(nextActivity,$("device-activity").hidden?3500:900);}
  }
  document.addEventListener("visibilitychange",activity);
  setTimeout(nextActivity,600);
  return {
    models(data){installed=data.data||[];canManage=!!data.can_edit_folders;$("library-storage").hidden=$("library-folders").hidden=$("library-catalog").hidden=!canManage;showInstalled();},
    async recommend(id){
      await library();
      const item=catalog.find(r=>r.id===id);
      if(!item) return;
      catalogChoices(item.model);
      variants();
      $("download-variant").value=id;
      updateAddButton();
      $("library-catalog").scrollIntoView({block:"start"});
    },
    runtimeChanged,
    open(name,skipLibrary){clearTimeout(timer);if(name==="Model library" && !skipLibrary)run(library);if(name==="Performance")run(async()=>{await updateRuntime();await results();});}
  };
}
