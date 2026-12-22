/* Memory capacity comes from the inference worker, including for remote browsers. */
window.ManaMemory = (ram, gpu) => {
  const t = ManaUI.t;
  const format = new Intl.NumberFormat(document.documentElement.lang, {maximumFractionDigits: 3});
  function slider(input) {
    let budget = null, capacity = 0;
    const label = input.parentElement;
    label.classList.add("memory-slider");
    const name = label.querySelector("span");
    name.id = input.id + "-name";
    input.setAttribute("aria-labelledby", name.id);
    const value = document.createElement("output");
    value.htmlFor = input.id;
    name.after(value);
    const scale = document.createElement("span");
    scale.id = input.id + "-scale";
    scale.className = "memory-scale";
    label.append(scale);
    input.setAttribute("aria-describedby", scale.id);
    const reset = document.createElement("button");
    reset.type = "button";
    reset.className = "memory-reset";
    reset.textContent = t("Use automatic allocation");
    label.after(reset);
    function render() {
      input.disabled = !capacity;
      // Keep the track endpoint representable by Chromium's range-value serializer.
      // Saving at the endpoint still uses the full byte-accurate device capacity.
      input.max = String(Number(capacity.toPrecision(14)));
      input.value = String(Math.min(budget ?? 0, Number(input.max)));
      input.style.setProperty("--fill", (capacity ? 100 * Number(input.value) / capacity : 0) + "%");
      const current = budget === null ? t("Automatic") : format.format(budget) + " GiB";
      value.textContent = current;
      input.setAttribute("aria-valuetext", current);
      scale.textContent = capacity ? t("Device capacity: {0} GiB", format.format(capacity)) : t("Capacity unavailable");
      if (capacity && budget > capacity) scale.textContent += " · " + t("Saved limit exceeds capacity");
      reset.hidden = budget === null || (capacity > 0 && budget <= capacity);
    }
    function select(raw) {
      // Browsers can round the range value when serializing a fractional hardware maximum.
      budget = raw <= 0 ? null : raw >= capacity * (1 - 1e-12) ? capacity :
        Math.min(capacity, Math.max(.25, Math.round(raw * 4) / 4));
      render();
    }
    input.addEventListener("input", () => select(input.valueAsNumber));
    input.addEventListener("keydown", event => {
      const position = input.valueAsNumber;
      const positions = {Home: 0, End: capacity, ArrowRight: position + .25, ArrowUp: position + .25,
        ArrowLeft: position - .25, ArrowDown: position - .25, PageUp: position + 1, PageDown: position - 1};
      if (!Object.hasOwn(positions, event.key)) return;
      event.preventDefault();
      input.value = String(positions[event.key]);
      input.dispatchEvent(new Event("input", {bubbles:true}));
    });
    reset.onclick = () => {
      input.value = "0";
      input.dispatchEvent(new Event("input", {bubbles:true}));
    };
    render();
    return {
      get value() { return budget; },
      set(value) { budget = value ?? null; render(); },
      capacity(bytes) { capacity = Number.isFinite(bytes) && bytes > 0 ? bytes / 2**30 : 0; render(); }
    };
  }
  const host = slider(ram), device = slider(gpu);
  return {
    read: () => ({ram_gib: host.value, gpu_gib: device.value}),
    set(values) { host.set(values.ram_gib); device.set(values.gpu_gib); },
    async detect(api) {
      let system;
      try { system = await api("/api/system"); } catch { /* Keep saved values when the probe is offline. */ }
      host.capacity(system?.memory?.total_bytes);
      device.capacity(system?.gpu?.total_bytes);
    }
  };
};
