// Account-scoped memories, playbooks and paired messaging accounts.
export function personalSettings({api, run, el, action, t}) {
  const $ = id => document.getElementById(id);
  const note = $("personal-note-form"), skill = $("personal-skill-form"), channel = $("channel-form");
  function list(id, rows, render, empty) {
    const target = $(id);
    target.replaceChildren(...rows.map(row => {
      const item = el("div");
      item.className = "personal-entry";
      render(item, row);
      return item;
    }));
    if (!rows.length) target.append(el("p",t(empty)));
  }
  async function refreshContext() {
    const state = await api("/api/personal-context");
    $("personal-enabled").checked = state.enabled;
    function controls(form, row, collection, populate) {
      const buttons = el("div");
      buttons.className = "button-row";
      buttons.append(action(t("Edit"), () => {
        form.dataset.edit = row.id;
        populate();
        form.querySelector("input").focus();
      }), action(t("Delete"), async () => {
        await api("/api/personal-context/"+collection+"/"+row.id,"DELETE");
        if (form.dataset.edit === row.id) form.reset();
        await refreshContext();
      }));
      return buttons;
    }
    list("personal-notes",state.memories,(item,row) => item.append(el("span",row.text),
      controls(note,row,"memories",() => { $("personal-note").value=row.text; })), "No saved preferences.");
    list("personal-skills",state.skills,(item,row) => {
      const detail=el("div");
      detail.append(el("strong",row.name),el("p",row.trigger+" · "+t(row.enabled?"Enabled":"Disabled")));
      item.append(detail,controls(skill,row,"skills",() => {
        $("skill-name").value=row.name;
        $("skill-trigger").value=row.trigger;
        $("skill-steps").value=row.instructions;
        $("skill-enabled").checked=row.enabled;
      }));
    },"No saved skills.");
  }
  $("personal-enabled").onchange = () => run(async () => {
    try { await api("/api/personal-context/settings","PUT",{enabled:$("personal-enabled").checked}); }
    finally { await refreshContext(); }
  });
  for (const [form,path,fields] of [[note,"memories",() => ({text:$("personal-note").value})],
    [skill,"skills",() => ({name:$("skill-name").value,trigger:$("skill-trigger").value,
      instructions:$("skill-steps").value,enabled:$("skill-enabled").checked})]]) {
    form.onreset = () => { delete form.dataset.edit; };
    form.onsubmit = e => {
      e.preventDefault();
      run(async () => {
        const id = form.dataset.edit;
        await api("/api/personal-context/"+path+(id?"/"+id:""),id?"PUT":"POST",fields());
        form.reset();
        await refreshContext();
      });
    };
  }
  function providerFields() {
    const lark=$("channel-provider").value!=="telegram";
    $("lark-fields").hidden=!lark;
    $("channel-app").required=$("channel-sender").required=lark;
    $("channel-recipient-label").textContent=t(lark?"Paired chat ID (oc_)":"Private chat ID");
    $("channel-secret-label").textContent=t(lark?"App secret":"Bot token");
  }
  $("channel-provider").onchange = providerFields;
  async function refreshChannels(isAdmin) {
    channel.hidden=!isAdmin;
    const rows=await api("/api/bot-channels");
    list("channel-list",rows,(item,row) => {
      const detail=el("div");
      detail.append(el("strong",row.name),el("p",row.provider+" · "+row.recipient+" · "+t(row.enabled?"Enabled":"Paused")));
      if(row.error) detail.append(el("p",t(row.error)));
      const buttons=el("div"); buttons.className="button-row";
      if(isAdmin) buttons.append(action(t(row.enabled?"Pause":"Resume"), async () => {
        await api("/api/bot-channels/"+row.id,"PUT",{enabled:!row.enabled});
        await refreshChannels(isAdmin);
      }),action(t("Disconnect"),async () => {
        if(!confirm(t("Disconnect this channel and cancel its pending deliveries?")))return;
        await api("/api/bot-channels/"+row.id,"DELETE");
        await refreshChannels(isAdmin);
      }));
      if(row.failed) buttons.append(action(t("Retry failed deliveries"),async () => {
        await api("/api/bot-channels/"+row.id+"/retry","POST");
        await refreshChannels(isAdmin);
      }));
      item.append(detail,buttons);
    },"No connected channels.");
    return rows;
  }
  channel.onsubmit=e => {
    e.preventDefault();
    run(async () => {
      await api("/api/bot-channels","POST",{provider:$("channel-provider").value,name:$("channel-name").value,
        recipient:$("channel-recipient").value.trim(),sender:$("channel-sender").value.trim(),app_id:$("channel-app").value.trim(),
        secret:$("channel-secret").value.trim(),tools:$("channel-tools").checked});
      channel.reset(); providerFields();
      await refreshChannels(true);
    });
  };
  return {
    async load(isAdmin) { await Promise.all([refreshContext(),refreshChannels(isAdmin)]); },
    destinations(rows) {
      const selector=$("schedule-channel"), current=selector.value;
      selector.replaceChildren(new Option(t("Workspace only"),""),...rows.filter(r=>r.enabled).map(r=>new Option(r.name,r.id)));
      if([...selector.options].some(o=>o.value===current))selector.value=current;
    }
  };
}

