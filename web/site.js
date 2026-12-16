/* Commun à toutes les pages : surligne dans le sommaire la section en cours de lecture,
   et replie le sommaire sur les petits écrans. */
(function () {
  "use strict";
  const toc = document.querySelector(".toc");
  if (!toc) return;

  const details = toc.querySelector("details");
  if (details && window.matchMedia("(max-width: 980px)").matches) details.open = false;

  const links = Array.from(toc.querySelectorAll('a[href^="#"]'));
  const targets = links
    .map((a) => document.getElementById(decodeURIComponent(a.getAttribute("href").slice(1))))
    .filter(Boolean);
  if (!targets.length) return;

  function update() {
    // la section active est la dernière dont le titre est passé sous la barre du haut
    let current = targets[0];
    for (const t of targets) {
      if (t.getBoundingClientRect().top < 120) current = t;
      else break;
    }
    links.forEach((a) => a.classList.toggle("active", a.getAttribute("href") === "#" + current.id));
    // ne déplie que la section en cours
    toc.querySelectorAll("li").forEach((li) => li.classList.toggle("open", !!li.querySelector("a.active")));
  }
  let queued = false;
  window.addEventListener(
    "scroll",
    () => {
      if (queued) return;
      queued = true;
      requestAnimationFrame(() => {
        queued = false;
        update();
      });
    },
    { passive: true }
  );
  update();
})();
