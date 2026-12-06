document.querySelectorAll(".listen").forEach((box) => {
  const selector = box.querySelector("select");
  const player = box.querySelector("audio");
  let pending = null;

  selector.addEventListener("change", () => {
    const time = pending?.time ?? player.currentTime;
    const playing = pending?.playing ?? !player.paused;
    player.src = selector.value;
    pending = {url: player.src, time, playing};
    player.load();
  });

  player.addEventListener("loadedmetadata", () => {
    if (!pending || player.currentSrc !== pending.url) return;
    const {time, playing} = pending;
    pending = null;
    player.currentTime = Math.min(time, player.duration);
    if (playing) player.play().catch(() => {});
  });

  player.addEventListener("error", () => {
    if (pending && player.src === pending.url) pending = null;
  });

  player.addEventListener("play", () => {
    document.querySelectorAll("audio").forEach((other) => {
      if (other !== player) other.pause();
    });
  });
});

const filter = document.querySelector("#domain-filter");
if (filter) {
  filter.hidden = false;
  const selector = filter.querySelector("select");
  selector.addEventListener("change", () => {
    document.querySelectorAll(".case[data-domain]").forEach((panel) => {
      panel.hidden = Boolean(selector.value && panel.dataset.domain !== selector.value);
      const link = document.querySelector('nav[aria-label="Test cases"] a[href="#' + CSS.escape(panel.id) + '"]');
      if (link) link.hidden = panel.hidden;
      if (panel.hidden) panel.querySelector("audio")?.pause();
    });
  });
}
