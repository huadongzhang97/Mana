const $ = id => document.getElementById(id);
const t = ManaUI.t;
const gib = n => (n / 2**30).toFixed(1) + " GiB";
const tools = {
  embeddings: ["Knowledge model", "Multilingual local search · Hugging Face"],
  browser: ["Browser", "Microsoft Edge or Playwright Chromium"],
  ocr: ["OCR", "Text recognition · isolated CPU tools, several GB"],
  vision: ["Vision", "SmolVLM · includes the CPU tools if missing"],
};
const stages = {
  checking:"Checking files…", tools:"Installing CPU tools…", browser:"Installing Chromium…",
  embeddings:"Downloading the knowledge model…", vision:"Downloading the vision model…"
};

export function workspaceSetup({api,run,openSettings,selectTab,platformTools,showSource}) {
  const dialog=$("setup-dialog");
  let timer, epoch=0, choice;
  async function refresh(force=false) {
    const token=++epoch;
    clearTimeout(timer);
    dialog.setAttribute("aria-busy","true");
    $("setup-refresh").disabled=true;
    let snapshot;
    try {
      snapshot=await api("/api/setup"+(force?"?refresh=true":""));
    } catch(error) {
      if(!dialog.open || token!==epoch) return;
      $("setup-device").textContent=t("Could not check this PC. Try again.");
      throw error;
    } finally {
      if(token===epoch) {
        dialog.removeAttribute("aria-busy");
        $("setup-refresh").disabled=false;
      }
    }
    const {device:d,ready,job}=snapshot;
    if(!dialog.open || token!==epoch) return;
    const busy=job.state==="running";
    choice=d.recommendation;
    $("setup-device").textContent=[d.os,d.cpu.toUpperCase(),t("{0} RAM",gib(d.ram)),
      d.gpu ? d.gpu+" · "+gib(d.vram) : t("No NVIDIA GPU detected")].join(" · ");
    const compiler=d.os==="Windows"?"MSVC":"GCC / G++";
    $("setup-checks").textContent=[["CUDA Toolkit",d.cuda],[compiler,d.compiler]]
      .map(([name,ok])=>name+" · "+t(ok?"Detected":"Missing")).join("     ");
    $("setup-hint").textContent=(!d.cuda || !d.compiler)
      ? t(d.os==="Windows"?"For local builds install CUDA Toolkit and Visual Studio 2022 C++ Build Tools.":
          "For local builds install CUDA Toolkit and a compatible GCC and G++.")
      : "";
    $("setup-choice").textContent=choice ? t("Suggested starting point based on RAM and VRAM: {0}",choice.name)
      : t("Try an external API or review local model requirements in the library.");
    $("setup-progress").hidden=!busy;
    $("setup-status").dataset.state=job.state;
    $("setup-status").textContent=busy?t(stages[job.stage]):
      job.state==="failed"?t("Setup failed. Check setup/install.log in your Mana data folder and retry.")+
      (job.component==="browser" && d.os==="Linux"?" "+t("Chromium may also need Linux system libraries."):""):
      job.state==="completed"?t("{0} is ready.",t(tools[job.component][0])):"";
    const rows=[];
    for(const [id,[name,help]] of Object.entries(tools)) {
      const row=document.createElement("div"), info=document.createElement("div"),
        title=document.createElement("strong"), text=document.createElement("small"),
        button=document.createElement("button");
      row.className="setup-item";
      title.textContent=t(name);
      text.textContent=t(help);
      info.append(title,text);
      const ok=ready[id] && !(job.component===id && (busy || job.state==="failed"));
      button.textContent=t(ok?"Ready":busy && job.component===id?"Installing…":"Install");
      button.disabled=!!ok || busy;
      button.id="setup-"+id;
      button.onclick=()=>run(async()=>{
        button.disabled=true;
        try {await api("/api/setup/"+id,"POST",{});}
        finally {await refresh();}
      });
      row.append(info,button);
      rows.push(row);
    }
    $("setup-tools").replaceChildren(...rows);
    if(busy) timer=setTimeout(()=>run(refresh),1600);
  }
  dialog.onclose=()=>{
    epoch++;
    clearTimeout(timer);
    dialog.querySelector(".dialog-error")?.remove();
  };
  $("setup-close").onclick=()=>dialog.close();
  $("setup-refresh").onclick=()=>run(()=>refresh(true));
  $("setup-local").onclick=()=>run(async()=>{
    dialog.close();
    $("settings-dialog").close();
    selectTab("Model library",!!choice);
    if(choice) await platformTools.recommend(choice.id);
  });
  $("setup-api").onclick=()=>run(async()=>{
    dialog.close();
    await openSettings();
    $("model-source").value="external";
    showSource("external");
    $("external-url").focus();
  });
  return {enable(enabled){
    for(const id of ["setup-settings","setup-knowledge","setup-start"]) {
      const button=$(id);
      button.hidden=!enabled;
      button.onclick=()=>run(async()=>{
        dialog.showModal();
        $("setup-device").textContent=t("Checking files…");
        await refresh();
        const body=dialog.querySelector(".setup-body");
        body.scrollTop=id==="setup-knowledge"?body.scrollHeight:0;
      });
    }
  }};
}
