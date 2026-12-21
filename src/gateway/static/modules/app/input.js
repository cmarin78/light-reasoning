/* Composer input: autogrow, slash menu navigation and send. */

export function wireInput(app) {
  const el = app.el;

  el.prompt.addEventListener("input", function () {
    app.composer.autoGrow();
    app.slashMenu.update();
  });
  el.prompt.addEventListener("keydown", function (event) {
    if (app.slashMenu.visible()) {
      if (event.key === "ArrowDown") {
        event.preventDefault();
        app.slashMenu.move(1);
        return;
      }
      if (event.key === "ArrowUp") {
        event.preventDefault();
        app.slashMenu.move(-1);
        return;
      }
      if (event.key === "Tab" || (event.key === "Enter" && !event.shiftKey)) {
        if (el.prompt.value.startsWith("/") && !el.prompt.value.includes(" ")) {
          event.preventDefault();
          app.slashMenu.select();
          return;
        }
      }
      if (event.key === "Escape") {
        app.slashMenu.hide();
        return;
      }
    }
    if (event.key === "Enter" && !event.shiftKey) {
      event.preventDefault();
      app.turnSender.send(el.prompt.value);
    }
  });

  document.addEventListener("click", function (e) {
    if (el.composer && !el.composer.contains(e.target)) {
      app.slashMenu.hide();
    }
  });

  el.sendBtn.addEventListener("click", function () {
    if (app.state.streaming) {
      if (app.state.controller) app.state.controller.abort();
      return;
    }
    app.turnSender.send(el.prompt.value);
  });

  Array.prototype.forEach.call(el.chips.children, function (chip) {
    chip.addEventListener("click", function () {
      el.prompt.value = chip.textContent;
      app.composer.autoGrow();
      app.turnSender.send(chip.textContent);
    });
  });
}
