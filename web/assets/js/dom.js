// Building the page. Text from the data (law names, expressions, arm names) is always inserted
// as text nodes, never parsed as HTML: some of it was written by an LLM.

const SVG = "http://www.w3.org/2000/svg";

/**
 * An element. `props` are attributes, but for `class`, `text`, `dataset` (an object) and `on*`
 * handlers; a null or false attribute is left out. Children are nodes or strings (text).
 */
export function el(tag, props = {}, ...children) {
  const node = document.createElement(tag);
  setProps(node, props);
  append(node, children);
  return node;
}

export function svg(tag, props = {}, ...children) {
  const node = document.createElementNS(SVG, tag);
  for (const [key, value] of Object.entries(props)) {
    if (value !== null && value !== undefined && value !== false) node.setAttribute(key, String(value));
  }
  append(node, children);
  return node;
}

function setProps(node, props) {
  for (const [key, value] of Object.entries(props)) {
    if (value === null || value === undefined || value === false) continue;
    if (key === "class") node.className = value;
    else if (key === "text") node.textContent = value;
    else if (key === "dataset") Object.assign(node.dataset, value);
    else if (key.startsWith("on")) node.addEventListener(key.slice(2).toLowerCase(), value);
    else node.setAttribute(key, value === true ? "" : String(value));
  }
}

function append(node, children) {
  for (const child of children.flat(Infinity)) {
    if (child === null || child === undefined || child === false) continue;
    node.append(child instanceof Node ? child : document.createTextNode(String(child)));
  }
}

/**
 * Add children to `node`, as `el` does: nodes or strings, with a null, undefined or false child
 * left out. The DOM's own `append` would write such a child as the text "null".
 */
export function add(node, ...children) {
  append(node, children);
  return node;
}

export function clear(node) {
  node.replaceChildren();
  return node;
}

/** Replace the children of `node` with `children`, added as `add` does. */
export function fill(node, ...children) {
  return add(clear(node), ...children);
}

/**
 * A table. `columns` are `{label, value(row), num?, header?}`: `value` gives a string or a node,
 * `num` right-aligns, and `header` makes the cell the row's header. `groupBy(row)` draws a rule
 * above the first row of each group.
 */
export function table({ caption, columns, rows, groupBy, className }) {
  const head = el(
    "tr",
    {},
    columns.map((c) => el("th", { scope: "col", class: c.num ? "num" : null }, c.label)),
  );
  let last;
  const body = rows.map((row) => {
    const group = groupBy ? groupBy(row) : undefined;
    const tr = el("tr", { class: groupBy && group !== last ? "group-start" : null });
    last = group;
    for (const c of columns) {
      const cell = c.header ? el("th", { scope: "row" }) : el("td", { class: c.num ? "num" : null });
      append(cell, [c.value(row)]);
      add(tr, cell);
    }
    return tr;
  });
  return el(
    "div",
    { class: "table-wrap" },
    el(
      "table",
      { class: className },
      caption ? el("caption", {}, caption) : null,
      el("thead", {}, head),
      el("tbody", {}, body),
    ),
  );
}

/** A collapsed block: the table view of a chart, or details a reader may skip. */
export function details(summary, content, open = false) {
  return el("details", { open }, el("summary", {}, summary), content);
}

let ids = 0;
function nextId(prefix) {
  ids += 1;
  return `${prefix}-${ids}`;
}

/** A labelled `<select>`. `options` are `{value, label}`; `onChange(value)`. */
export function select({ label, options, value, onChange }) {
  const id = nextId("select");
  const control = el(
    "select",
    { id, onChange: (event) => onChange(event.target.value) },
    options.map((o) => el("option", { value: o.value, selected: o.value === value }, o.label)),
  );
  const wrapper = el("div", { class: "control" }, el("label", { for: id }, label), control);
  wrapper.control = control;
  return wrapper;
}

/** A labelled group of radio buttons drawn as one segmented control. `onChange(value)`. */
export function segmented({ label, options, value, onChange }) {
  const name = nextId("segmented");
  const group = el(
    "fieldset",
    { class: "control" },
    el("legend", {}, label),
    el(
      "div",
      { class: "segmented" },
      options.map((o) =>
        el(
          "label",
          {},
          el("input", {
            type: "radio",
            name,
            value: String(o.value),
            checked: o.value === value,
            onChange: () => onChange(o.value),
          }),
          el("span", {}, o.label),
        ),
      ),
    ),
  );
  group.set = (next) => {
    for (const input of group.querySelectorAll("input")) input.checked = input.value === String(next);
  };
  return group;
}

/** An arm's label over its name, for a table cell. */
export function armCell(label, name) {
  return label === name ? name : [label, el("span", { class: "arm-id" }, name)];
}
