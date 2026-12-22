// The loaded adapter is the source of truth for dialect and supported levels.
function ManaEffort(select) {
  const labels = {none:"None", off:"Off", on:"On", minimal:"Minimal", low:"Low", medium:"Medium", high:"High", xhigh:"Extra high", max:"Maximum"};
  let model = null, signature = null;
  const bar=document.getElementById("effort-bar"), label=document.getElementById("effort-label");
  function display() {
    const value=select.value;
    const text=ManaUI.t(value ? labels[value] : "Model default");
    label.textContent=text;
    document.getElementById("effort-short").textContent=value ? text : ManaUI.t("Default");
    select.title=ManaUI.t("Reasoning effort")+" · "+text;
    bar.hidden=select.hidden;
  }
  select.addEventListener("change",display);
  return {
    update(id, levels) {
      const choices = Array.isArray(levels) ? levels.filter(v => Object.hasOwn(labels, v)) : [];
      const next = JSON.stringify([id, choices, document.documentElement.lang]);
      if (signature === next) return;
      const previous = model === id ? select.value : "";
      signature = next;
      model = id;
      select.replaceChildren(...["", ...choices].map(value => {
        const label = value ? ManaUI.t(labels[value]) : ManaUI.t("Model default");
        return new Option(label, value);
      }));
      select.value = choices.includes(previous) ? previous : "";
      select.hidden = !choices.length;
      display();
    },
    get value() { return select.hidden ? "" : select.value; },
    fields() { return this.value ? {reasoning_effort:this.value} : {}; }
  };
}
