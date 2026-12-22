// Model directory picker for the personal workspace.
async function chooseModelFolders(api, refresh) {
  const endpoint = "/api/model-folders";
  const settings = await api(endpoint);
  const dialog = document.createElement("dialog");
  dialog.setAttribute("aria-label", ManaUI.t("Model folders"));
  dialog.innerHTML = `
    <h2>Model folders</h2>
    <ul data-roots aria-label="Selected folders"></ul>
    <label>Local folder path <input data-path type="text" autocomplete="off"></label>
    <div><button data-open>Open</button> <button data-home>Locations</button> <button data-up>Parent folder</button></div>
    <select data-list size="6" aria-label="Available folders"></select>
    <div><button data-enter>Open selected folder</button> <button data-add>Add current path</button></div>
    <p role="status" aria-live="polite"></p>
    <div><button data-cancel>Cancel</button> <button data-save>Save and refresh</button></div>`;
  dialog.className = "model-folders";
  ManaUI.translateMarkup(dialog);
  document.body.append(dialog);
  const get = (attr) => dialog.querySelector("[data-" + attr + "]");
  const status = dialog.querySelector("[role=status]");
  const roots = [...settings.roots];
  let current = null;
  function render() {
    get("roots").replaceChildren();
    for (const path of roots) {
      const li = document.createElement("li");
      const remove = document.createElement("button");
      remove.textContent = ManaUI.t("Remove");
      remove.setAttribute("aria-label", ManaUI.t("Remove ") + path);
      remove.onclick = () => { roots.splice(roots.indexOf(path), 1); render(); };
      li.append(document.createTextNode(path + " "), remove);
      get("roots").append(li);
    }
  }
  async function browse(path) {
    current = await api(endpoint + "/browse", "POST", {path});
    get("path").value = current.path || "";
    get("list").replaceChildren();
    for (const dir of current.directories) {
      const label = current.path ? dir.split(/[\\/]/).filter(Boolean).pop() : dir;
      get("list").add(new Option(label, dir));
    }
    get("up").disabled = current.path === null;
    get("enter").disabled = !current.directories.length;
  }
  function bind(name, fn) {
    get(name).onclick = async () => {
      const controls = [...dialog.querySelectorAll("button, input, select")];
      const enabled = controls.filter(c => !c.disabled);
      enabled.forEach(c => { c.disabled = true; });
      status.textContent = "";
      try { await fn(); }
      catch (error) { status.textContent = error.message; }
      finally {
        enabled.forEach(c => { c.disabled = false; });
        get("up").disabled = !current?.path;
        get("enter").disabled = !get("list").options.length;
      }
    };
  }
  bind("open", () => browse(get("path").value.trim()));
  bind("home", () => browse(null));
  bind("up", () => browse(current.parent));
  bind("enter", () => browse(get("list").value));
  get("list").ondblclick = () => get("enter").click();
  get("path").onkeydown = event => {
    if (event.key === "Enter") { event.preventDefault(); get("open").click(); }
  };
  bind("add", async () => {
    const value = get("path").value.trim();
    if (!value) throw Error(ManaUI.t("Select or enter a folder."));
    await browse(value);
    if (!roots.includes(current.path)) roots.push(current.path);
    render();
  });
  bind("save", async () => {
    await api(endpoint, "POST", {roots});
    await refresh();
    dialog.close();
  });
  get("cancel").onclick = () => dialog.close();
  dialog.onclose = () => dialog.remove();
  render();
  dialog.showModal();
  get("home").click();
}
