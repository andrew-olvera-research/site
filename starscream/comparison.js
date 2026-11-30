(() => {
  const get = id => document.getElementById(id);
  // Keep native media controls available for scrubbing once the film starts.
  const filmButton = get('play-film');
  if (filmButton) {
    const film = filmButton.parentElement.querySelector('video');
    film.controls = false;
    filmButton.hidden = false;
    filmButton.onclick = async () => {
      film.controls = true;
      filmButton.hidden = true;
      try {
        await film.play();
      } catch {
        // Native controls remain available if the browser rejects playback.
      }
      film.focus();
    };
    film.addEventListener('ended', () => {
      film.controls = false;
      filmButton.textContent = 'Replay flight';
      filmButton.hidden = false;
    });
  }
  const course = get('course');
  const comparison = get('compare');
  const left = get('left-policy'), right = get('right-policy');
  for (const option of left.options) right.add(new Option(option.text, option.value));
  right.value = right.dataset.default;
  const policies = Array.from(left.options, option => option.value);
  const panels = ['left', 'right'].map((side, i) => {
    const select = get(side + '-policy');
    const scene = new Scene3D(get(side + '-flight'), {
      sharedClock: true, trailColor: i === 0 ? '#21578a' : '#a95732',
    });
    scene.canvas.setAttribute('role', 'img');
    return { select, scene, readout: get(side + '-readout') };
  });

  const timeline = get('timeline'), play = get('play');
  let flights, framingPositions, request;
  let time = 0, duration = 0, frame = null, previousTick = null, topView = false;

  function pause() {
    if (frame !== null) cancelAnimationFrame(frame);
    frame = null;
    play.textContent = time >= duration && duration > 0 ? 'Replay both' : 'Play both';
  }

  function render() {
    timeline.value = time >= duration ? timeline.max : time;
    get('clock').textContent = time.toFixed(2) + ' / ' + duration.toFixed(2) + ' s';
    timeline.setAttribute('aria-valuetext', time.toFixed(2) + ' simulated seconds');
    for (const {scene, readout} of panels) {
      scene.t = Math.min(time, scene.T);
      scene.draw();
      const episode = scene.data.episode;
      const terminal = time >= scene.T;
      const sample = Math.min(scene.traj.passed.length - 1, Math.floor(scene.t / scene.traj.dt + 1e-8));
      const crossings = terminal ? episode.gates : scene.traj.passed[sample];
      const state = terminal ? (episode.clean ? 'Clean lap' : 'Stopped') : 'In flight';
      if (episode.lap_seconds !== undefined) {
        const lap = terminal ? episode.lap_seconds : Math.max(0, scene.t - episode.gate_times[0]);
        readout.textContent = (crossings ? state + ' \u00b7 ' + lap.toFixed(3) + ' s lap' : 'Approach to gate 1') +
          ' \u00b7 ' + crossings + '/' + episode.course_gates + ' crossings';
        continue;
      }
      readout.textContent = state + ' \u00b7 ' + crossings + '/' + episode.course_gates +
        ' crossings \u00b7 ' + scene.t.toFixed(2) + ' s';
    }
  }

  function setCamera() {
    for (const {scene} of panels) {
      scene.view.az = -1.96;
      scene.view.el = topView ? Math.PI/2 - .001 : .67;
      scene.fitSharedView();
    }
    get('view').textContent = topView ? 'Oblique view' : 'Top view';
  }

  function showPair(resetTime) {
    pause();
    panels.forEach(({select, scene}, i) => {
      for (const option of select.options) option.disabled = option.value === panels[1-i].select.value;
      scene.load(flights[select.value], framingPositions);
      scene.canvas.setAttribute('aria-label', select.selectedOptions[0].text + ' trajectory on ' + (course ? course.selectedOptions[0].text : comparison.dataset.course));
    });
    duration = Math.max(...panels.map(p => p.scene.T));
    timeline.max = Math.ceil(duration * 1000) / 1000;
    time = resetTime ? 0 : Math.min(time, duration);
    for (const control of [play, timeline, get('view'), ...panels.map(p => p.select)]) control.disabled = false;
    setCamera();
    render();
    pause();
  }

  async function loadCourse() {
    pause();
    request?.abort();
    const controller = new AbortController();
    request = controller;
    flights = null;
    for (const control of [play, timeline, get('view'), ...panels.map(p => p.select)]) control.disabled = true;
    for (const {scene,readout} of panels) {
      scene.data = null;
      scene.ctx.clearRect(0,0,scene.w,scene.h);
      readout.textContent = '';
    }
    get('clock').textContent = '\u2014';
    get('load-status').textContent = 'Loading flightsâ€¦';
    try {
      const directory = course ? 'assets/publication/' + course.value : comparison.dataset.directory;
      const records = await Promise.all(policies.map(async id => {
        const response = await fetch(directory + '/' + id + '.json', {signal:controller.signal});
        if (!response.ok) throw new Error('Flight unavailable');
        return response.json();
      }));
      if (controller.signal.aborted) return;
      flights = Object.fromEntries(records.map(r => [r.policy, r]));
      framingPositions = records.flatMap(r => r.trajectory.pos);
      get('load-status').textContent = '';
      showPair(true);
    } catch (error) {
      if (!controller.signal.aborted) get('load-status').textContent = 'Could not load these flights. Reload the page to try again.';
    }
  }

  function advance(now) {
    const elapsed = previousTick === null ? 0 : Math.max(0, now - previousTick);
    time = Math.min(duration, time + elapsed / 1000 * Number(get('speed').value));
    previousTick = now;
    render();
    if (time >= duration) pause();
    else frame = requestAnimationFrame(advance);
  }

  play.onclick = () => {
    if (frame !== null) { pause(); return; }
    if (time >= duration) time = 0;
    previousTick = null;
    render();
    play.textContent = 'Pause';
    frame = requestAnimationFrame(advance);
  };
  timeline.oninput = () => { time = Math.min(Number(timeline.value), duration); pause(); render(); };
  get('view').onclick = () => { topView = !topView; setCamera(); render(); };
  if (course) course.onchange = loadCourse;
  for (const {select} of panels) select.onchange = () => showPair(false);
  document.addEventListener('visibilitychange', () => { if (document.hidden) pause(); });
  loadCourse();
})();
