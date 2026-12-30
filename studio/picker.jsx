import { toChildArray } from "preact";
import {
  useEffect,
  useId,
  useLayoutEffect,
  useRef,
  useState,
} from "preact/hooks";
import {
  autoUpdate,
  computePosition,
  offset,
  flip,
  shift,
  size,
} from "@floating-ui/dom";
import { Check, ChevronDown, Search } from "lucide-preact";

// Keep the familiar option markup so the same control works for short and long lists.
export function Picker({ children, value, onChange, "aria-label": label }) {
  const items = toChildArray(children).map(({ props }) => ({
    text: toChildArray(props.children).join(""),
    disabled: !!props.disabled,
    value: String(props.value),
  }));
  const selected = items.find((item) => item.value === String(value));
  const id = useId();
  const root = useRef(null),
    trigger = useRef(null),
    popup = useRef(null),
    search = useRef(null);
  const [open, toggle] = useState(false),
    [term, filter] = useState(""),
    [cursor, move] = useState(-1);
  const visible = items.filter((item) =>
    item.text.toLowerCase().includes(term.trim().toLowerCase()),
  );
  const enabled = visible.filter((item) => !item.disabled);
  const current = enabled[cursor] || enabled[0];
  function close(restore = true) {
    toggle(false);
    filter("");
    if (restore) trigger.current?.focus();
  }
  function choose(item) {
    if (!item || item.disabled) return;
    close();
    onChange({ target: { value: item.value } });
  }
  function show() {
    move(enabled.indexOf(selected));
    toggle(true);
  }
  useLayoutEffect(() => {
    if (!open) return;
    const button = trigger.current,
      box = popup.current;
    const stop = autoUpdate(button, box, () =>
      computePosition(button, box, {
        strategy: "fixed",
        placement: "bottom-start",
        middleware: [
          offset(6),
          flip({ padding: 10 }),
          shift({ padding: 10 }),
          size({
            padding: 10,
            apply({ availableHeight, rects }) {
              box.style.maxHeight = Math.min(365, availableHeight) + "px";
              box.style.minWidth = rects.reference.width + "px";
            },
          }),
        ],
      }).then(({ x, y }) =>
        Object.assign(box.style, { left: x + "px", top: y + "px" }),
      ),
    );
    (search.current || box.querySelector('[role="listbox"]')).focus({
      preventScroll: true,
    });
    const outside = (e) => {
      if (!root.current?.contains(e.target)) close(false);
    };
    document.addEventListener("pointerdown", outside);
    document.addEventListener("focusin", outside);
    return () => {
      stop();
      document.removeEventListener("pointerdown", outside);
      document.removeEventListener("focusin", outside);
    };
  }, [open]);
  useEffect(() => {
    if (open)
      popup.current
        ?.querySelector("[data-focus=true]")
        ?.scrollIntoView({ block: "nearest" });
  }, [open, cursor, term]);
  function keyboard(e) {
    if (e.key === "Escape") {
      close();
      e.preventDefault();
      return;
    }
    if (e.key === "Tab") {
      close(false);
      return;
    }
    if (e.key === "Enter" || (e.key === " " && !search.current)) {
      e.preventDefault();
      choose(current);
      return;
    }
    if (
      ["ArrowUp", "ArrowDown", "Home", "End"].includes(e.key) &&
      enabled.length
    ) {
      e.preventDefault();
      const direction = e.key === "ArrowUp" ? -1 : 1;
      move(
        e.key === "Home"
          ? 0
          : e.key === "End"
            ? enabled.length - 1
            : (enabled.indexOf(current) + direction + enabled.length) %
              enabled.length,
      );
    }
  }
  const active = current ? id + "-" + visible.indexOf(current) : undefined;
  return (
    <div class="picker" ref={root}>
      <button
        ref={trigger}
        class="pickerButton"
        aria-haspopup="listbox"
        aria-expanded={open}
        aria-controls={open ? id : undefined}
        aria-label={label}
        title={selected?.text}
        onClick={() => (open ? close() : show())}
        onKeyDown={(e) => {
          if (["ArrowDown", "ArrowUp"].includes(e.key)) {
            e.preventDefault();
            show();
          }
        }}
      >
        <span>{selected?.text || label}</span>
        <ChevronDown size={15} />
      </button>
      {open && (
        <div class="pickerPop" ref={popup} onKeyDown={keyboard} tabIndex={-1}>
          {items.length > 6 && (
            <div class="findOption">
              <Search size={15} />
              <input
                role="combobox"
                aria-expanded="true"
                aria-controls={id}
                aria-activedescendant={active}
                placeholder="Search options"
                aria-label={"Search " + label}
                ref={search}
                value={term}
                onInput={(e) => {
                  filter(e.target.value);
                  move(0);
                }}
              />
            </div>
          )}
          <div
            id={id}
            tabIndex={-1}
            role="listbox"
            aria-label={label}
            aria-activedescendant={active}
          >
            {visible.map((item, i) => (
              <div
                role="option"
                id={id + "-" + i}
                aria-disabled={item.disabled}
                aria-selected={item === selected}
                data-focus={item === current}
                onClick={() => choose(item)}
              >
                <span>{item.text}</span>
                {item === selected && <Check size={16} />}
              </div>
            ))}
            {!visible.length && <p>No matches</p>}
          </div>
        </div>
      )}
    </div>
  );
}
