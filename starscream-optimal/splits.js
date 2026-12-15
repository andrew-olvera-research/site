// Gate crossings are recorded in simulator ticks. No 3D positions are inferred.
(() => {
  const get = id => document.getElementById(id);
  const starts = get('starts'), trial = get('trial'), race = get('race'), scrub = get('scrub');
  const policies = ['pretrained', 'scratch'];
  const labels = ['Approach', '1 → 2', '2 → 3', '3 → 4', '4 → 5', '5 → 6', '6 → 7', '7 → 1'];
  const hz = 130;
  const sectors = labels.map(label => {
    const row = get('sectors').insertRow();
    row.innerHTML = '<th scope="row">' + label + '</th>' +
      '<td aria-hidden="true"><span class="bar"></span><span class="bar"></span></td><td></td><td></td>';
    return { bars: row.querySelectorAll('.bar'), cells: row.cells };
  });
  const totals = ['Lap', 'From reset'].map(label => {
    const row = get('totals').insertRow();
    row.innerHTML = '<th scope="row" colspan="2">' + label + '</th><td></td><td></td>';
    return row.cells;
  });
  let flights, scale, duration, time, frame;

  function draw(seconds) {
    time = Math.min(seconds, duration);
    scrub.value = time;
    get('elapsed').textContent = time.toFixed(3) + ' / ' + duration.toFixed(3) + ' s';
    flights.forEach(({ gates, end }, side) => {
      sectors.forEach(({ bars, cells }, index) => {
        const from = index ? gates[index - 1] : 0;
        const to = gates[index];
        const elapsed = to == null ? 0 : Math.max(0, Math.min(time, to) - from);
        bars[side].style.transform = 'scaleX(' + elapsed / scale + ')';
        cells[side + 2].textContent = to != null && time >= to ? (to - from).toFixed(3) : '—';
      });
      const finished = time >= end;
      const unavailable = finished ? 'DNF' : '—';
      totals[0][side + 1].textContent = finished && gates[7] != null ? (end - gates[0]).toFixed(3) : unavailable;
      totals[1][side + 1].textContent = finished && gates[7] != null ? end.toFixed(3) : unavailable;
    });
  }

  function pause() {
    cancelAnimationFrame(frame);
    frame = null;
    race.textContent = time < duration ? 'Play splits' : 'Replay splits';
  }

  race.onclick = () => {
    if (frame != null) return pause();
    if (time === duration) draw(0);
    const origin = performance.now() - time * 1000;
    race.textContent = 'Pause';
    function tick(now) {
      draw(Math.max(0, (now - origin) / 1000));
      if (time < duration) frame = requestAnimationFrame(tick);
      else pause();
    }
    frame = requestAnimationFrame(tick);
  };
  scrub.oninput = () => { draw(Number(scrub.value)); pause(); };

  async function load() {
    const response = await fetch('split-s-v3.1.csv');
    if (!response.ok) throw new Error('Could not load gate times');
    const panels = { local: new Map(), published: new Map() };
    // Numeric timing columns, with blank cells after a failed attempt.
    for (const line of (await response.text()).trim().split(/\r?\n/).slice(1)) {
      const [start, id, policy, mode, clean, end, ...ticks] = line.split(',');
      if (!policies.includes(policy)) continue;
      const pairs = panels[start];
      if (!pairs.has(id)) pairs.set(id, {});
      pairs.get(id)[policy] = { mode, clean: clean === '1', end: +end / hz,
        gates: ticks.map(t => t === '' ? null : +t / hz) };
    }

    function select() {
      const pairs = panels[starts.value];
      const paired = [...pairs.values()].filter(pair => policies.every(p => pair[p].clean));
      if (trial.value === 'mean') {
        flights = policies.map(p => {
          const gates = labels.map((_, i) =>
            paired.reduce((sum, pair) => sum + pair[p].gates[i], 0) / paired.length);
          return { gates, end: gates[7] };
        });
        get('pair-note').textContent = 'Mean crossing times for the ' + paired.length + ' of ' +
          pairs.size + ' pairs that both policies finished cleanly. Times in seconds.';
      } else {
        const pair = pairs.get(trial.value);
        flights = policies.map(p => pair[p]);
        const mode = flights[0].mode === 'mean' ? 'Mean actions.' : 'Sampled actions.';
        get('pair-note').textContent = mode + ' Recorded crossings in seconds.' +
          (flights.some(f => !f.clean) ? ' DNF means the flight ended before the finish. Only completed sectors are shown.' : '');
      }
      scale = Math.max(1 / hz, ...flights.flatMap(f => f.gates.map((t, i) =>
        t == null ? 0 : t - (i ? f.gates[i - 1] : 0))));
      duration = Math.max(...flights.map(f => f.end));
      scrub.max = Math.ceil(duration * 1000) / 1000;
      draw(duration);
      pause();
    }
    function changeStart() {
      const previous = trial.value;
      trial.options.length = 1;
      for (const [id, pair] of panels[starts.value]) {
        const suffix = policies.every(p => pair[p].clean) ? '' : ' · DNF';
        trial.add(new Option('Trial ' + id + suffix, id));
      }
      trial.value = previous;
      select();
    }
    starts.onchange = changeStart;
    trial.onchange = select;
    changeStart();
    get('timing').hidden = false;
  }
  load().catch(() => {
    get('timing').insertAdjacentText('afterend', 'The timing replay is unavailable. The recorded times are in the CSV below.');
  });
})();
