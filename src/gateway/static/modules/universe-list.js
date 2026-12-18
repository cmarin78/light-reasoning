/* Universe switcher list of the web UI. */

export function createUniverseList({ el, state, setUniverse, toggleSidebar }) {
  function renderUniverses(universes) {
  el.universeList.innerHTML = "";
  universes.forEach(function (universe) {
    const button = document.createElement("button");
    button.className = "universe-item";
    button.dataset.universe = universe;
    button.innerHTML = '<i class="universe-dot"></i><span class="universe-name"></span>';
    button.querySelector(".universe-name").textContent = universe;
    button.addEventListener("click", function () {
      setUniverse(universe);
      if (window.innerWidth <= 860) toggleSidebar(false);
    });
    el.universeList.appendChild(button);
  });
  if (!universes.includes(state.universe)) setUniverse(universes[0] || "univ-default");
  else setUniverse(state.universe, { silentTag: true });
}

  return { renderUniverses };
}
