// Tabs (hash routes) and the table-of-contents highlight on the results page.
(function () {
  "use strict";
  const $ = (id) => document.getElementById(id);
  const TABS = ["demo", "results"];
  const scrollMemory = {};
  let current = null;

  // ------------------------------------------------------------------ routing
  // #demo, #results, and #results/glare style links to one section
  function route() {
    const [tabRaw, sec] = location.hash.replace(/^#/, "").split("/");
    const tab = TABS.includes(tabRaw) ? tabRaw : "demo";
    if (current && current !== tab) scrollMemory[current] = window.scrollY;
    const changed = current !== tab;
    current = tab;
    TABS.forEach((t) => $("page-" + t).classList.toggle("on", t === tab));
    document.querySelectorAll("nav.tabs a").forEach((a) => a.classList.toggle("on", a.dataset.tab === tab));
    document.title = { demo: "Live demo", results: "Results" }[tab] +
      " · Drone Lifeguard";
    const target = sec && $(tab + "-" + sec);
    if (target) {
      if (target.tagName === "DETAILS") target.open = true;
      target.scrollIntoView({ block: "start" });
    } else if (changed) {
      window.scrollTo(0, scrollMemory[tab] || 0);
    }
    highlightToc();
  }

  // highlight the section you're reading in the left menu and keep the URL pointing at it
  function highlightToc() {
    const page = $("page-" + current);
    const toc = page && page.querySelector(".toc");
    if (!toc) return;
    const secs = [...page.querySelectorAll("article > section[id]")];
    let on = secs[0];
    for (const s of secs) if (s.getBoundingClientRect().top < 140) on = s;
    // at the very bottom the last (short) sections can't reach the top, so pick the last one
    if (window.innerHeight + window.scrollY >= document.documentElement.scrollHeight - 2 && window.scrollY > 0) {
      const want = location.hash.split("/")[1];
      on = (want && secs.find((s) => s.id === current + "-" + want)) || secs[secs.length - 1];
    }
    if (!on) return;
    const key = on.id.slice(current.length + 1);
    toc.querySelectorAll("a").forEach((a) => a.classList.toggle("on", a.getAttribute("href") === `#${current}/${key}`));
    return key;
  }

  let ticking = false;
  window.addEventListener("scroll", () => {
    if (ticking) return;
    ticking = true;
    requestAnimationFrame(() => {
      ticking = false;
      const key = highlightToc();
      if (key && window.scrollY > 40) history.replaceState(null, "", `#${current}/${key}`);
    });
  });
  window.addEventListener("hashchange", route);

  if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", route);
  else route();
})();
