// Render pending messages separately so queue updates never replace a streaming reply.
export function renderOutbox(box, items, {active, paused, onRemove, onSteer, onQueue, onResume}) {
  const t = ManaUI.t;
  box.replaceChildren();
  box.hidden = !items.length;
  const button = (text, fn) => {
    const b = document.createElement("button");
    b.type = "button"; b.textContent = t(text); b.onclick = fn;
    return b;
  };
  for (const item of items) {
    const row = document.createElement("div");
    row.className = "outbox-row";
    const label = document.createElement("span");
    const prefix = item.failed ? "Could not send" : item.kind === "steer" ? "Guidance" : "Queued";
    label.textContent = t(prefix) + " · " + item.text;
    label.title = item.content;
    row.append(label);
    if (!item.sending) {
      if (item.kind === "queue" && active) row.append(button("Steer", () => onSteer(item)));
      if (item.kind === "steer" && item.failed) row.append(button("Queue", () => onQueue(item)));
      row.append(button("Remove", () => onRemove(item)));
    }
    box.append(row);
  }
  if (!active && paused && items.some(i => i.kind === "queue"))
    box.append(button("Send queued messages", onResume));
}
