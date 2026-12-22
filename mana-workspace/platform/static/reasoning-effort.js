// The loaded adapter is the source of truth for dialect and supported levels.
function ManaEffort(select) {
  const labels = {off:"Off", on:"On", low:"Low", medium:"Medium", high:"High", xhigh:"Extra high", max:"Maximum"};
  let model = null, signature = null;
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
        return new Option(ManaUI.t("Reasoning effort") + " · " + label, value);
      }));
      select.value = choices.includes(previous) ? previous : "";
      select.hidden = !choices.length;
    },
    get value() { return select.hidden ? "" : select.value; },
    fields() { return this.value ? {reasoning_effort:this.value} : {}; }
  };
}
