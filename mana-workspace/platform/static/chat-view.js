import {renderOutbox} from "./message-outbox.js";

import {modelStatus,taskStatus} from "./activity-view.js";

const $ = id => document.getElementById(id);
const t = ManaUI.t;

function taskEndLabel(status) {
  if (status === "incomplete") return t("Task incomplete");
  if (status === "verification_failed") return t("Verification did not pass");
  return t("Agent task ended") + " · " + ManaUI.systemMessage(status);
}

export function icon(name) {
  const ns = "http://www.w3.org/2000/svg";
  const svg = document.createElementNS(ns, "svg");
  svg.classList.add("ico");
  svg.setAttribute("aria-hidden", "true");
  const use = document.createElementNS(ns, "use");
  use.setAttribute("href", "/assets/icons.svg#" + name);
  svg.append(use);
  return svg;
}

export function workspaceShell() {
  const mobile = matchMedia("(max-width: 740px)");
  const workspace = $("workspace"), side = $("sidebar"), pane = $("main-pane");
  let collapsed = false, drawer = false;
  function layout() {
    workspace.classList.toggle("rail-closed", !mobile.matches && collapsed);
    workspace.classList.toggle("drawer", mobile.matches && drawer);
    $("scrim").hidden = !mobile.matches || !drawer;
    pane.inert = mobile.matches && drawer;
    $("open-side").setAttribute("aria-expanded", String(mobile.matches ? drawer : !collapsed));
  }
  function closeSide() {
    if (mobile.matches) drawer = false;
    else collapsed = true;
    layout();
    $("open-side").focus();
  }
  function dismissDrawer() {
    if (mobile.matches && drawer) closeSide();
  }
  $("open-side").onclick = () => {
    drawer = mobile.matches; collapsed = false; layout(); $("close-side").focus();
  };
  $("close-side").onclick = $("scrim").onclick = closeSide;
  side.onkeydown = e => {
    if (!mobile.matches || !drawer) return;
    if (e.key === "Escape") dismissDrawer();
    if (e.key !== "Tab") return;
    const buttons = [...side.querySelectorAll("button,input")].filter(x => x.offsetWidth && !x.disabled);
    const edge = e.shiftKey ? buttons[0] : buttons.at(-1);
    if (document.activeElement === edge) { e.preventDefault(); (e.shiftKey ? buttons.at(-1) : buttons[0]).focus(); }
  };
  mobile.addEventListener("change", () => { drawer = false; layout(); });
  for (const dialog of document.querySelectorAll(".sheet")) {
    dialog.querySelector("[data-close]").onclick = () => dialog.close();
    dialog.addEventListener("click", e => {
      if (e.target !== dialog) return;
      const r = dialog.getBoundingClientRect();
      if (e.clientX < r.left || e.clientX > r.right || e.clientY < r.top || e.clientY > r.bottom) dialog.close();
    });
  }
  layout();
  return dismissDrawer;
}

// HTTP LAN origins have getRandomValues but may lack the secure-context randomUUID API.
export function createId() {
  if (crypto.randomUUID) return crypto.randomUUID();
  const bytes = crypto.getRandomValues(new Uint8Array(16));
  bytes[6] = (bytes[6] & 15) | 64;
  bytes[8] = (bytes[8] & 63) | 128;
  const hex = Array.from(bytes, b => b.toString(16).padStart(2, "0")).join("");
  return [hex.slice(0,8), hex.slice(8,12), hex.slice(12,16), hex.slice(16,20), hex.slice(20)].join("-");
}

export function createChatView({api, run, selectTab, modelReady, openModels, effort, updateEffort, canUseTools, destination, contextLimit, refreshContext}) {
  const prompt = $("prompt");
  const scroller = $("thread-scroll"), jump = $("jump-latest");
  let following = true;
  function toLatest() {
    following = true;
    scroller.scrollTop = scroller.scrollHeight;
    jump.hidden = true;
  }
  scroller.addEventListener("scroll", () => {
    if (!scroller.clientHeight) return;
    following = scroller.scrollHeight - scroller.clientHeight - scroller.scrollTop <= 12;
    jump.hidden = following;
  }, {passive:true});
  jump.onclick = toLatest;
  const resize = new ResizeObserver(() => {
    if (!scroller.clientHeight) return;
    if (following || scroller.scrollHeight <= scroller.clientHeight) toLatest();
  });
  resize.observe(scroller);
  resize.observe($("messages"));
  const empty = () => ({id:createId(), turns:[]});
  let thread = empty(), index = [], busy = false, attachment = null, revision = 0;
  let agentNotes = [], pending = "", active = null, defaultMode = "queue";
  let outbox = [], paused = false, sendingGuidance = false, storageKey;
  let compacting=false;
  const delivery = $("delivery-override");
  const drafts = new Map();
  const node = (tag, text, cls) => {
    const n = document.createElement(tag);
    if (text !== undefined) n.textContent = text;
    if (cls) n.className = cls;
    return n;
  };
  function button(label, fn, cls, glyph) {
    const b = node("button", glyph ? undefined : label, cls);
    b.type = "button";
    if (glyph) { b.append(icon(glyph)); b.setAttribute("aria-label", label); b.title = label; }
    b.onclick = () => run(fn);
    return b;
  }
  function createInteraction(q, jobId) {
    const box = node("section");
    box.className = "task-interaction";
    const question = q.kind === "question", data = q.payload || {};
    box.append(node("strong", t(question ? "More information needed" : "Allow this action?")));
    if (q.agent_name) box.append(node("p", q.agent_name));
    async function answer(body) {
      const buttons = box.querySelectorAll("button");
      for (const button of buttons) button.disabled = true;
      try {
        await api("/api/agents/" + encodeURIComponent(jobId) + "/answer", "POST", {id:q.id, agent_id:q.agent_id, ...body});
        box.remove();
      } catch (err) {
        for (const button of buttons) button.disabled = false;
        throw err;
      }
    }
    if (question) {
      const input = node("textarea");
      const label = node("label", data.question || data.text || t("Your answer"));
      label.append(input);
      const send = button(t("Send answer"), () => answer({approved:true, text:input.value.trim()}));
      send.disabled = true;
      input.oninput = () => { send.disabled = !input.value.trim(); };
      box.append(label, send);
    } else {
      if (data.approval_mode) box.append(node("p", t(data.approval_mode==="auto" ? "Approval mode: Approve for me" : "Approval mode: Request approval")));
      if (data.tool) box.append(node("p", data.tool));
      if (data.target_window) box.append(node("p", data.target_window));
      if (data.file_dialog?.confirm_once) {
        box.append(node("p", t("Check the folder and file name in the dialog. Approval applies to this action only.")));
        if (data.file_dialog.filename) box.append(node("pre", String(data.file_dialog.filename)));
      }
      if (data.image_provider) box.append(node("p", t("Send this image to {0}",data.image_provider)));
      if (data.grant_target && !data.target_window) box.append(node("p",data.grant_target));
      box.append(node("pre", JSON.stringify(data.arguments || data, null, 2)));
      if (data.diff) box.append(node("pre", data.diff));
      box.append(button(t("Approve this action"), () => answer({approved:true})),
        button(t("Deny"), () => answer({approved:false})));
      if (["desktop","browser"].includes(data.grant_family)) {
        const label = data.grant_target
          ? t(data.grant_family==="desktop" ? "Allow this window for this task" : "Allow this site for this task")
          : t(data.grant_family==="desktop" ? "Allow desktop actions for this task" : "Allow browser actions for this task");
        box.append(button(label,
          () => answer({approved:true,grant_family:data.grant_family})));
      }
    }
    return box;
  }

  const copy = async text => {
    try {
      if (navigator.clipboard?.writeText) await navigator.clipboard.writeText(text);
      else {
        const previous=document.activeElement, field=node("textarea");
        field.value=text; field.style.position="fixed"; field.style.opacity="0";
        document.body.append(field);
        try {field.select(); if (!document.execCommand("copy")) throw Error();}
        finally {field.remove(); previous?.focus();}
      }
      $("status").textContent = t("Copied");
    }
    catch { $("status").textContent = t("Clipboard unavailable. Copy the text manually."); }
  };
  function userMessage(text) {
    const group=node("div",undefined,"user-entry"), bubble=node("article",text,"message user");
    bubble.setAttribute("aria-label",t("You"));
    group.append(bubble,button(t("Copy your message"),()=>copy(text),"icon-button copy-reply","copy"));
    return group;
  }
  function appendQuestions(list,questions) {
    for (const q of questions || []) list.append(node("article",q.question,"message assistant"),userMessage(q.answer));
  }
  const markdown = ManaMarkdown.create(node, button, t, copy);
  const output=$("reply-limit");
  const outputKey=id=>"mana.reply-limit."+id;
  output.onchange=()=>{
    try {localStorage.setItem(outputKey(output.dataset.model),output.value);} catch {}
  };
  async function shareHistory(id, allowNew) {
    const endpoint=destination(id);
    if(!endpoint || !thread.turns.length || thread.turns.at(-1).model===id) return "same";
    const dialog=$("share-history");
    if(dialog.open)return "cancel";
    $("share-destination").textContent=endpoint;
    $("share-new").hidden=!allowNew;
    // A queued close event can arrive after this dialog has already reopened.
    // Capture the decision on submit or Escape, while it belongs to this prompt.
    return new Promise(resolve=>{
      const listeners=new AbortController();
      function finish(event, choice) {
        event.preventDefault();
        listeners.abort();
        dialog.close();
        resolve(choice);
      }
      dialog.addEventListener("submit",event=>{
        const value=event.submitter?.value;
        finish(event,value==="share" || (allowNew && value==="new") ? value : "cancel");
      },{signal:listeners.signal});
      dialog.addEventListener("cancel",event=>finish(event,"cancel"),{signal:listeners.signal});
      dialog.showModal();
    });
  }
  function updateContext() {
    const model=$("model").value;
    if(output.dataset.model!==model) {
      output.dataset.model=model;
      try {output.value=localStorage.getItem(outputKey(model)) || "512";} catch {}
      if(!output.value) output.value="512";
    }
    const agent=!!active?.agent, note=active?.toolTurn ? active : agentNotes.at(-1), checkpoint=thread.context_summary;
    const recent=thread.turns.at(-1), actual=agent ? note?.usage?.input_tokens : recent?.usage?.total_tokens;
    const limit=agent ? note?.usage?.context_tokens || contextLimit() : contextLimit();
    const summarized=!agent && checkpoint && checkpoint.through===thread.turns.length;
    const measured=Number.isFinite(actual) && !summarized && (agent || !recent.model || recent.model===$("model").value);
    const history=agent ? "" : [checkpoint?.text || "",...thread.turns.slice(checkpoint?.through||0).flatMap(x=>[x.user,...(x.guidance||[]),x.answer?.content||""])].join("");
    const draft=prompt.value+(attachment?.text || "");
    const draftEstimate=Math.ceil([...draft].length/3);
    const used=(measured ? actual : Math.ceil([...history].length/3))+draftEstimate;
    const bar=$("context-meter"), fmt=n=>Number(n).toLocaleString(document.documentElement.lang);
    bar.max=limit || 1;bar.value=Math.min(bar.max,used);bar.hidden=!limit;
    $("context-value").textContent=(measured && !draft ? t("Last model call") : t("Estimated"))+" · "+fmt(used)+(limit?" / "+fmt(limit):"")+" tok";
    const compact=$("compact-context");
    compact.disabled=compacting || (agent ? !active.job || note?.pending : busy || !thread.turns.length || summarized || !modelReady(false));
    compact.textContent=t(compacting?"Compacting…":agent && note?.pending?"Queued for next agent step":"Compact context");
  }
  $("compact-context").onclick=()=>run(async()=>{
    if($("compact-context").disabled)return;
    compacting=true;controls();
    const id=thread.id;
    try {
      if(active?.agent) {
        const note=active.toolTurn ? active : agentNotes.at(-1);
        await api("/api/agents/"+active.job+"/compact","POST",{});if(note)note.pending=true;
      } else {
        const model=$("model").value, choice=await shareHistory(model,false);
        if(choice==="cancel" || thread.id!==id)return;
        const result=await api("/api/chats/"+id+"/compact","POST",{model,...(choice==="share"?{share_history_with:model}:{})});
        if(thread.id===id)thread=result;
      }
    } finally {compacting=false;controls();}
  });
  function controls() {
    updateContext();
    prompt.style.height = "auto";
    prompt.style.height = Math.min(prompt.scrollHeight + 1, 200) + "px";
    $("send").disabled = busy ? !!active?.stopping : compacting || !prompt.value.trim();
    delivery.hidden = !busy;
    const sendLabel = t(busy ? (active?.stopping ? "Stopping…" : active?.agent ? "Stop task" : "Stop reply") : "Send message");
    $("send").querySelector("use").setAttribute("href","/assets/icons.svg#" + (busy ? "stop" : "up"));
    $("send-followup").hidden = !busy || !prompt.value.trim();
    $("send-followup").disabled = !!active?.stopping;
    $("send-followup").textContent = t(delivery.value === "steer" ? "Steer" : "Queue");
    $("send").title = sendLabel;
    $("send").setAttribute("aria-label", sendLabel);
    $("attach").disabled = false;
    $("ui-language").disabled = busy;
    updateEffort(false);
    $("reasoning-effort").disabled = busy;
    $("chat-connection").disabled = busy || compacting;
    prompt.placeholder = t("Ask anything");
    $("attachment-chip").hidden = !attachment;
    $("attachment-chip").firstElementChild.textContent = attachment?.name || "";
    $("appname").readOnly = $("conversation").readOnly = busy || !!thread.turns.length;
  }
  function showRecent() {
    const filter = $("history-search").value.trim().toLowerCase();
    const items = index.filter(c => c.title.toLowerCase().includes(filter));
    $("recent-section").hidden = !items.length && !filter;
    $("no-matches").hidden = !!items.length || !filter;
    $("recent").replaceChildren(...items.map(c => {
      const row = node("div", undefined, "recent-row");
      row.classList.toggle("selected", thread.id === c.id);
      const link = button(c.title, () => openChat(c.id), "chat-link");
      link.title = c.title;
      if (thread.id === c.id) link.setAttribute("aria-current","page");
      const remove = button(t("Delete") + " · " + c.title, async () => {
        if (busy || outbox.length || !confirm(t("Delete this chat?"))) return;
        await api("/api/chats/" + c.id, "DELETE");
        index = index.filter(x => x.id !== c.id);
        drafts.delete(c.id);
        if (c.id === thread.id) start();
        showRecent();
      }, "icon-button", "trash");
      row.append(link, remove);
      return row;
    }));
  }
  function draw() {
    const list = $("messages");
    const previousTop = scroller.scrollTop;
    // Polling can add a second question while the user is answering the first.
    // Preserve input and in-flight button state only for the exact same prompt.
    const focused = document.activeElement;
    const existing = new Map(Array.from(list.querySelectorAll(".task-interaction"),
      element => [element.interactionKey, element]));
    function interaction(q, jobId) {
      const key = JSON.stringify([thread.id, jobId, q.agent_id, q.id, q.kind, q.payload]);
      const element = existing.get(key) || createInteraction(q, jobId);
      element.interactionKey = key;
      existing.delete(key);
      return element;
    }
    list.replaceChildren();
    for (const turn of thread.turns) {
      const user = userMessage(turn.user);
      const reply = node("article", undefined, "message assistant");
      reply.setAttribute("aria-label", "Mana");
      const content = node("div");
      const answer=turn.answer.content || "";
      markdown(content,["context_limit","incomplete"].includes(turn.tool_status) ? ManaUI.systemMessage(answer) : answer,turn.answer.reasoning_content);
      reply.append(content);
      if (turn.stopped) reply.append(node("p",t("Reply stopped"),"message waiting"));
      if(turn.finish_reason==="length") {
        const notice=node("div",t("Output limit reached"),"reply-cut");
        if(turn===thread.turns.at(-1) && !busy) {
          const more=node("button",t("Continue generating"));
          more.type="button";
          more.onclick=()=>run(async()=>{
            if(prompt.value.trim() || attachment || outbox.length)throw Error(t("Send or clear your draft first."));
            prompt.value=t("Continue from where you stopped, without repeating the previous text.");
            await submit();
          });
          notice.append(more);
        }
        reply.append(notice);
      }
      if (turn.sources?.length) {
        const d = node("details");
        d.append(node("summary",t("Cited passages")),node("pre", JSON.stringify(turn.sources,null,2))); reply.append(d);
      }
      if (turn.tool_session) {
        if (turn.tool_pending) reply.append(node("p",active?.stageLabel || t("Preparing task…"),"message waiting task-stage"));
        else if (turn.tool_status && !["completed","verified"].includes(turn.tool_status))
          reply.append(node("p",taskEndLabel(turn.tool_status)));
        for (const file of turn.attachments || []) {
          const link=node("a",undefined,"delivered-file");
          link.href="/api/agents/"+encodeURIComponent(turn.tool_session)+"/artifacts/"+
            encodeURIComponent(turn.tool_attempt)+"/"+encodeURIComponent(file.name);
          link.download=file.display_name;
          link.append(icon("files"),node("span",file.display_name),node("small",t("Download")));
          reply.append(link);
        }
        for (const q of active?.job===turn.tool_session ? active.interactions || [] : [])
          reply.append(interaction(q,turn.tool_session));
      }
      if (turn.answer.content) reply.append(button(t("Copy"), () => copy(turn.answer.content), "icon-button copy-reply","copy"));
      list.append(user);
      for (const note of turn.guidance || []) list.append(userMessage(note));
      appendQuestions(list,turn.questions);
      list.append(reply);
    }
    for (const n of agentNotes) {
      list.append(userMessage(n.task));
      for (const note of n.guidance || []) list.append(userMessage(note));
      appendQuestions(list,n.questions);
      if (n.answer) list.append(node("article", n.answer, "message assistant"));
      if (active?.job===n.id && active.stageLabel) list.append(node("p",active.stageLabel,"message waiting task-stage"));
      if (active?.job === n.id)
        for (const q of active.interactions || []) list.append(interaction(q,n.id));
    }
    if (pending) list.append(userMessage(pending),node("p",
      active?.partialReply || active?.stageLabel || t(active?.agent ? "Submitting task…" : "Preparing model input…"),
      active?.partialReply ? "message live-reply" : "message waiting"));
    $("chat-view").classList.toggle("has-thread", !!list.children.length);
    controls();
    if (focused && list.contains(focused)) focused.focus({preventScroll:true});
    if (following || !list.children.length) toLatest();
    else scroller.scrollTop = previousTop;
  }
  function saveDraft() {
    drafts.set(thread.id, {text:prompt.value, attachment, notes:agentNotes});
  }
  function enter(record, saved = {}) {
    thread = record;
    agentNotes = saved.notes || [];
    prompt.value = saved.text || "";
    attachment = saved.attachment || null;
    $("conversation").value = record.conversation || record.id;
    $("appname").value = record.app || "studio";
    history.replaceState(history.state, "", location.pathname + location.search + (record.turns.length ? "#chat/" + record.id : ""));
    selectTab("Chat");
    following = true;
    draw(); showRecent();
  }
  function start() {
    if (busy || outbox.length) return;
    ++revision;
    saveDraft();
    enter(empty());
    prompt.focus();
  }
  async function openChat(id) {
    if (busy || outbox.length) return;
    const seq = ++revision;
    const record = await api("/api/chats/" + id);
    if (seq !== revision || busy) return;
    saveDraft();
    enter(record,drafts.get(id));
    resumeToolTurn();
  }
  function remember() {
    if (!storageKey) return;
    try {
      if (active || outbox.length) {
        sessionStorage.setItem(storageKey, JSON.stringify({thread:thread.id, agentNotes, active, outbox, paused}));
      } else sessionStorage.removeItem(storageKey);
    } catch { /* Private browsing or a full storage quota still allows in-tab delivery. */ }
  }
  function remove(item) {
    outbox = outbox.filter(x => x !== item);
    if (!outbox.length && !active) paused = false;
    updateOutbox();
  }
  function updateOutbox() {
    remember();
    renderOutbox($("message-outbox"), outbox, {
      active, paused, onRemove:remove,
      onSteer(item) { item.kind = "steer"; item.target = active.id; item.failed = false; updateOutbox(); run(flushGuidance); },
      onQueue(item) { item.kind = "queue"; item.failed = false; updateOutbox(); if (!active) run(next); },
      onResume() { paused = false; run(next); }
    });
    controls();
  }
  async function flushGuidance() {
    if (sendingGuidance || !active?.ready || active.stopping) return;
    sendingGuidance = true;
    try {
      while (active?.ready && !active.stopping) {
        const target = active;
        const item = outbox.find(x => x.kind === "steer" && !x.failed && x.target === target.id);
        if (!item) break;
        item.sending = true;
        updateOutbox();
        try {
          if (target.agent) {
            await api("/api/agents/" + target.job + "/steer", "POST", {text:item.content, id:item.id, attempt:target.attempt});
            const note = agentNotes.find(n => n.attempt === target.id);
            if (note) (note.guidance ||= []).push(item.content);
            const turn = thread.turns.find(n => n.id===target.id);
            if (turn) (turn.guidance ||= []).push(item.content);
            draw();
          } else {
            await api("/api/chats/" + thread.id + "/turns/" + target.id + "/steer", "POST",
              {id:item.id, text:item.content});
            (target.guidance ||= []).push(item.content);
            if (active === target) $("status").textContent = t("Guidance received for this reply.");
          }
          remove(item);
        } catch (err) {
          item.failed = true;
          $("status").textContent = ManaUI.systemMessage(err.message);
        } finally {
          item.sending = false;
          updateOutbox();
        }
      }
    } finally { sendingGuidance = false; }
  }
  function pendingInteractions(job) {
    return (job.interactions || [job.interaction]).filter(q => q?.status === "pending");
  }
  // A stop clicked during startup follows the same turn through a tool handoff.
  let stopSentTo = "";
  async function deliverStop(item) {
    if (item !== active || !item.stopping) return;
    const path = item.agent ? (item.job && "/api/agents/"+encodeURIComponent(item.job)+"/cancel")
                            : (item.ready && "/api/chats/"+thread.id+"/turns/"+item.id+"/stop");
    if (!path || stopSentTo === path) return;
    stopSentTo = path;
    try {
      await api(path,"POST",{});
    } catch (err) {
      if (item !== active || stopSentTo !== path) return;
      item.stopping = false; stopSentTo = ""; updateOutbox();
      throw err;
    }
  }
  function stopActive() {
    if (!active || active.stopping) return;
    paused = true; active.stopping = true; updateOutbox();
    return deliverStop(active);
  }
  function changedInteractions(task, next) {
    const current = task.interactions || [];
    return next.length !== current.length || next.some((q,i) => q.id !== current[i].id || q.agent_id !== current[i].agent_id);
  }
  async function monitorAgent(task) {
    const note = agentNotes.find(n => n.attempt === task.id);
    for (;;) {
      let job;
      try {
        job = await api("/api/agents/" + task.job);
      } catch (err) {
        if (/^(401|403|404)\b/.test(err.message)) throw err;
        $("status").textContent = t("Reconnecting to the agent task…");
        await new Promise(resolve => setTimeout(resolve, 3000));
        continue;
      }
      if(note){note.usage=job.result?.context_usage || note.usage;note.pending=job.compaction_pending;updateContext();}
      const waiting = job.display_status === "waiting" || job.status === "waiting";
      if (note) {
        const questions=job.conversation?.find(x=>x.attempt===task.attempt)?.questions || [];
        const label=taskStatus(job);
        const interactions = pendingInteractions(job);
        const changed = changedInteractions(task, interactions);
        task.stageLabel = label;
        if (note.waiting!==waiting || changed || questions.length!==note.questions?.length) {
          note.waiting=waiting; note.questions=questions; task.interactions=interactions; draw();
        } else {
          const stage = $("messages").querySelector(".task-stage");
          if (stage) stage.textContent = label;
        }
      }
      if (!["running", "queued", "waiting"].includes(job.status)) {
        if (note) note.answer = job.result?.final_answer || job.result?.error || "";
        if (task.stopping && ["cancelled","interrupted"].includes(job.status)) {
          if (note && !note.answer) note.answer=taskEndLabel(job.status);
          return;
        }
        if (!["completed", "verified"].includes(job.status)) throw Error(taskEndLabel(job.status));
        return;
      }
      task.ready = true;
      run(flushGuidance);
      await new Promise(resolve => setTimeout(resolve, 1000));
    }
  }
  function resumeToolTurn() {
    const turn=thread.turns.at(-1);
    if (active || !turn?.tool_pending) return;
    run(()=>execute({id:turn.id,toolTurn:true,agent:true,job:turn.tool_session,
      attempt:turn.tool_attempt,model:turn.model},true));
  }
  async function monitorToolTurn(item) {
    for (;;) {
      let job;
      try { job=await api("/api/agents/"+item.job); }
      catch (err) {
        if (/^(401|403|404)\b/.test(err.message)) throw err;
        $("status").textContent=t("Reconnecting to the agent task…");
        await new Promise(resolve=>setTimeout(resolve,3000));continue;
      }
      if (!["running","queued","waiting"].includes(job.status)) {
        thread=await api("/api/chats/"+thread.id);
        if (item.stopping && ["cancelled","interrupted"].includes(job.status)) return;
        if (!["completed","verified"].includes(job.status)) throw Error(job.result?.error || t("Agent task ended"));
        return;
      }
      const interactions=pendingInteractions(job);
      const turn=thread.turns.find(t=>t.id===item.id);
      const questions=job.conversation?.find(x=>x.attempt===item.attempt)?.questions || [];
      const newAnswer=turn && questions.length!==(turn.questions || []).length;
      if (turn) turn.questions=questions;
      item.stageLabel=taskStatus(job);
      item.usage=job.result?.context_usage;
      item.pending=job.compaction_pending;
      updateContext();
      if (newAnswer || changedInteractions(item, interactions)) {
        item.interactions=interactions;draw();
      } else {
        const label=$("messages").querySelector(".task-stage");
        if (label && label.textContent!==item.stageLabel) label.textContent=item.stageLabel;
      }
      item.ready=true;run(flushGuidance);
      await new Promise(resolve=>setTimeout(resolve,1000));
    }
  }
  async function execute(item, reconnect = false) {
    ++revision;
    active = item; busy = true; item.ready = false;
    stopSentTo = "";
    if (!item.agent && item.guidance?.length) {
      item.content = [item.content, ...item.guidance].join("\n\n");
      item.guidance = [];
    }
    delivery.value = defaultMode;
    pending = reconnect ? "" : item.text;
    updateOutbox(); draw();
    try {
      if (item.stopping) run(()=>deliverStop(item));
      if (item.toolTurn) {
        await monitorToolTurn(item);
      } else if (item.agent) {
        if (!reconnect) {
          const job = item.session
            ? await api("/api/agents/" + item.session + "/continue", "POST", {task:item.content})
            : await api("/api/agents", "POST", {task:item.content, app:item.app, conversation:item.conversation,
                                                model:item.model, ...item.options});
          item.job = job.id || item.session;
          item.attempt = job.attempts?.at(-1);
          item.ready = true;
          agentNotes.push({id:item.job, model:item.model, attempt:item.id, task:item.text});
          pending = "";
          for (const q of outbox) if (q.agent && q.kind === "queue") q.session = item.job;
          remember(); draw(); run(()=>deliverStop(item)); run(flushGuidance);
        }
        await monitorAgent(item);
      } else {
        item.partialReply = "";
        item.stageLabel = "";
        const route = "/api/chats/" + thread.id + "/turns";
        thread = await api(route, "POST", {id:item.id, parent:item.parent, content:item.content, app:item.app,
          conversation:item.conversation, model:item.model, workspace_tools:!!canUseTools(item.model), ...item.options}, {Accept:"text/event-stream"}, delta => {
            item.partialReply += delta;
            const live = $("messages").lastElementChild;
            if (!live.classList.contains("live-reply")) { live.className = "message live-reply"; live.textContent = ""; }
            live.append(document.createTextNode(delta));
            if (following) toLatest();
          }, packet => {
            if (packet.active) { item.ready = true; run(()=>deliverStop(item)); run(flushGuidance); }
            const live = $("messages").lastElementChild;
            if (packet.reset) {
              item.partialReply = ""; item.stageLabel = t("Preparing model input…");
              live.className = "message waiting"; live.textContent = item.stageLabel;
            }
            if (packet.stage && !item.partialReply) {
              item.stageLabel = modelStatus(packet.stage,packet.tool);
              live.textContent = item.stageLabel;
            }
          });
        history.replaceState(history.state, "", "#chat/" + thread.id);
        index = [{id:thread.id,title:thread.title},...index.filter(c=>c.id!==thread.id)];
        showRecent();
        const turn=thread.turns.at(-1);
        if (turn?.tool_pending) {
          Object.assign(item,{agent:true,toolTurn:true,job:turn.tool_session,attempt:turn.tool_attempt,ready:true});
          pending="";remember();draw(); run(()=>deliverStop(item));
          await monitorToolTurn(item);
        }
      }
    } catch (err) {
      paused = true;
      if (!item.agent && !item.stopping) { item.failed = true; outbox.unshift(item); }
      else if (item.agent && !item.job && !prompt.value) prompt.value = item.content;
      throw err;
    } finally {
      for (const q of outbox) if (q.kind === "steer" && q.target === item.id && !q.sending) q.failed = true;
      active = null; pending = ""; busy = false; draw(); updateOutbox();
      if (refreshContext) await refreshContext();
      if (!paused) run(next);
    }
  }
  async function next() {
    if (active || paused) return;
    const item = outbox.find(q => q.kind === "queue");
    if (!item) return;
    // Capture the parent when dispatching, after the preceding turn has committed.
    if (!Object.hasOwn(item, "parent")) item.parent = thread.turns.at(-1)?.id || null;
    if (!modelReady(item.agent, item.model)) { paused = true; updateOutbox(); await openModels(); return; }
    if(!item.agent && !item.options?.share_history_with && destination(item.model) && thread.turns.length && thread.turns.at(-1).model!==item.model) {
      if(await shareHistory(item.model,false)!=="share"){paused=true;updateOutbox();return;}
      item.options={...item.options,share_history_with:item.model};
    }
    item.failed = false;
    remove(item);
    await execute(item);
  }
  async function submit() {
    const text = prompt.value.trim();
    if (!text || compacting || active?.stopping) return;
    if (!active && !outbox.length) paused = false;
    if (!active && !modelReady(false)) { await openModels(); return; }
    const model=$("model").value || null, options={...effort.fields(),max_tokens:Number(output.value)};
    if(!active && !outbox.length && destination(model) && thread.turns.length && thread.turns.at(-1).model!==model) {
      const before=thread.id, choice=await shareHistory(model,true);
      if(choice==="cancel" || thread.id!==before || model!==$("model").value)return;
      if(choice==="new") {
        const file=attachment;
        prompt.value="";attachment=null;start();prompt.value=text;attachment=file;
      } else options.share_history_with=model;
    }
    const content = text + (attachment ? "\n\n" + t("File: ") + attachment.name + "\n\n" + attachment.text : "");
    const kind = active ? delivery.value : "queue";
    if (outbox.length >= 32) throw Error(t("The message queue is full."));
    if (kind === "steer" && active?.agent && content.length > 8000) throw Error(t("Instructions must contain 1 to 8000 characters."));
    outbox.push({id:createId(), text, content, agent:false, kind, target:active?.id,
      model, options,
      app:$("appname").value.trim() || "studio", conversation:$("conversation").value.trim() || thread.id});
    prompt.value = ""; attachment = null; delivery.value = defaultMode;
    updateOutbox();
    if (kind === "steer") await flushGuidance();
    else await next();
  }
  delivery.onchange = controls;
  $("send-followup").onclick = () => run(submit);
  $("composer").onsubmit = e => { e.preventDefault(); run(active ? stopActive : submit); };
  prompt.oninput = controls;
  prompt.onkeydown = e => {
    if (e.key === "Enter" && !e.shiftKey && !e.isComposing && e.keyCode !== 229) {
      e.preventDefault(); run(submit);
    }
  };
  $("attach").onclick = () => $("text-file").click();
  $("text-file").onchange = () => run(async () => {
    const file = $("text-file").files[0]; $("text-file").value = "";
    if (!file) return;
    if (file.size > 256*1024) throw Error(t("Text attachments must be smaller than 256 KiB"));
    const id = thread.id, text = await file.text();
    if (id === thread.id) attachment = {name:file.name,text};
    controls(); prompt.focus();
  });
  $("remove-file").onclick = () => { attachment = null; controls(); prompt.focus(); };
  $("new-chat").onclick = start;
  $("search-chat").onclick = () => {
    const box = $("history-search");
    box.hidden = !box.hidden;
    $("search-chat").setAttribute("aria-expanded", String(!box.hidden));
    if (box.hidden) box.value = ""; else box.focus();
    showRecent();
  };
  $("history-search").oninput = showRecent;
  $("history-search").onkeydown = e => {
    if (e.key === "Escape") { e.stopPropagation(); $("search-chat").click(); $("search-chat").focus(); }
  };
  document.addEventListener("keydown", e => {
    if ($("workspace").hidden || document.querySelector("dialog[open]")) return;
    if ((e.ctrlKey || e.metaKey) && e.shiftKey && e.key.toLowerCase() === "o") { e.preventDefault(); start(); }
  });
  return {
    updateContext,
    toLatest,
    openActivityChat(id) {
      if (!id) return;
      if (id === thread.id) { selectTab("Chat"); toLatest(); }
      else if (busy || outbox.length) window.open("#chat/" + encodeURIComponent(id), "_blank", "noopener");
      else return openChat(id);
    },
    setDefault(mode) { defaultMode = mode === "steer" ? "steer" : "queue"; delivery.value = defaultMode; controls(); },
    async init(saved, identity) {
      storageKey = "mana-message-outbox:" + JSON.stringify(identity);
      let journal;
      try { journal = JSON.parse(sessionStorage.getItem(storageKey)); } catch {}
      index = await api("/api/chats");
      const id = journal?.thread || location.hash.match(/^#chat\/([\da-f-]+)$/i)?.[1] || saved?.thread || index[0]?.id;
      if (id && index.some(c=>c.id===id))
        enter(await api("/api/chats/" + id), saved?.thread === id ? saved : {});
      else enter(id && (journal || saved) ? {id, turns:[]} : empty(), saved || {});
      if (journal) {
        agentNotes = journal.agentNotes || [];
        outbox = journal.outbox || [];
        const task = journal.active;
        for (const item of outbox) {
          item.sending = false;
          if (item.kind === "steer") item.failed = true;
        }
        if (task && !task.agent && !task.stopping && !thread.turns.some(turn => turn.id === task.id))
          outbox.unshift({...task, kind:"queue", failed:true});
        paused = !!journal.paused || outbox.length > 0 && !(task?.agent && task.job);
        if (task?.agent && task.job) run(() => execute(task, true));
        else { draw(); updateOutbox(); }
      }
      resumeToolTurn();
    },
    snapshot() { return {thread:thread.id,text:prompt.value,attachment,notes:agentNotes}; },
    get busy() { return busy; }
  };
}
