(() => {
  const get = id => document.getElementById(id);
  const percent = value => (100 * value).toFixed(1) + '%';
  const number = value => value.toLocaleString('en-US');

  function bar(label, share, text, contrast = false, signed = false) {
    const row = document.createElement('div');
    row.className = 'measure';
    const name = document.createElement('span');
    name.textContent = label;
    const rail = document.createElement('span');
    rail.className = 'rail';
    rail.setAttribute('aria-hidden', 'true');
    const fill = document.createElement('i');
    if (contrast) fill.className = 'contrast';
    fill.style.left = signed ? (50 + 50 * Math.min(0, share)) + '%' : '0';
    fill.style.width = Math.abs(share) * (signed ? 50 : 100) + '%';
    rail.append(fill);
    const value = document.createElement('span');
    value.textContent = text;
    row.append(name, rail, value);
    return row;
  }

  async function read(path) {
    const response = await fetch(path);
    if (!response.ok) throw new Error('Failed to load ' + path);
    return response.text();
  }

  async function races() {
    const csv = await read('races.csv');
    const records = csv.trim().split(/\r?\n/).slice(1).map(line => line.split(','));
    const profile = get('profile'), band = get('band');
    function update() {
      const selected = records.filter(([vehicle, course]) =>
        (!profile.value || vehicle === profile.value) && course.startsWith(band.value));
      const n = selected.length;
      const labels = ['Starscream', 'LeStarscream', 'Model-only search', 'Simulator-assisted'];
      get('race-bars').replaceChildren(...labels.map((label, i) => {
        const clean = selected.filter(r => r[5 + i] === '1').length;
        return bar(label, clean / n, number(clean) + ' · ' + percent(clean / n), i === 3);
      }));
      const changes = column => {
        const gained = selected.filter(r => r[6] === '0' && r[column] === '1').length;
        const lost = selected.filter(r => r[6] === '1' && r[column] === '0').length;
        return 'gained ' + gained + ' and lost ' + lost;
      };
      get('changes').textContent = 'Clean laps out of ' + number(n) +
        ' paired starts. Compared with LeStarscream alone, model-only search ' + changes(7) +
        '. Simulator-assisted search ' + changes(8) + '.';
    }
    profile.onchange = band.onchange = update;
    update();
    get('counts').hidden = false;
  }

  async function probes() {
    const data = JSON.parse(await read('representations.json'));
    const directions = get('directions');
    function sensitivity() {
      const metrics = { observed_z: 'State embedding', position: 'Position', velocity: 'Velocity' };
      const bars = [];
      for (const [key, label] of Object.entries(metrics)) {
        for (const type of ['matched', 'shuffled']) {
          const share = data.geometry[key][type + '_' + directions.value][1];
          const shuffled = type === 'shuffled';
          bars.push(bar(shuffled ? 'Shuffled' : label, share, percent(share), shuffled));
        }
      }
      get('response-bars').replaceChildren(...bars);
    }
    directions.onchange = sensitivity;
    sensitivity();
    get('response').hidden = false;

    const embedding = get('embedding'), components = get('components');
    function readout() {
      const probe = data.probes[embedding.value];
      const { dim, dims90, effective_rank } = probe.spectrum;
      const scores = probe.components[components.value === 'full' ? dim : components.value];
      get('probe-bars').replaceChildren(...['Motion at 300 ms', 'Second passage', 'Failure'].map(
        (label, i) => bar(label, scores[i], scores[i].toFixed(3))));
      get('rank').textContent = 'Prediction skill on held-out windows. The full representation has an effective rank of ' +
        effective_rank.toFixed(1) + '. The first ' + dims90 + ' of ' + dim + ' components explain 90% of its variance.';
    }
    embedding.onchange = components.onchange = readout;
    readout();
    get('probe-chart').hidden = false;

    get('outcome-bars').replaceChildren(...data.quintiles.map((value, i) =>
      bar(['Lowest fifth', 'Second', 'Middle', 'Fourth', 'Highest fifth'][i],
          value, value.toFixed(3), value < 0, true)));
    get('quintiles').hidden = false;
  }

  // The static tables and downloads remain readable if a figure fails to load.
  races().catch(console.error);
  probes().catch(console.error);
})();
