(() => {
  const examples = {
    sort_two: [
      'Red to green first', 'Red to purple first',
      'Both requests start with red. On the right, the gripper reaches for yellow instead and carries it to purple, a pairing it saw during training.'
    ],
    object_choice: [
      'Pick the red cube', 'Pick the yellow cube',
      'The ring stays fixed. The gripper approaches a different cube in each trial and holds the requested cube in the green ring.'
    ],
    ring_choice: [
      'Reach the green ring', 'Reach the purple ring',
      'Both trials start with the same grasp. As the cube lifts, the paths diverge toward the two requested rings.'
    ]
  };
  const get = id => document.getElementById(id);
  const select = get('example');
  function changeClip() {
    const name = select.value;
    const [left, right, note] = examples[name];
    const player = get('replay');
    player.pause();
    player.poster = 'clips/' + name + '.poster.jpg';
    player.src = 'clips/' + name + '.mp4';
    get('gif').href = 'clips/' + name + '.gif';
    get('commands').children[0].textContent = left;
    get('commands').children[1].textContent = right;
    get('explanation').textContent = note;
  }
  select.onchange = changeClip;
  select.labels[0].hidden = false;
  document.querySelector('a[href="#replays"]').addEventListener('click', () => {
    select.value = 'sort_two';
    changeClip();
  });

  async function loadMetrics() {
    const response = await fetch('results.json');
    if (!response.ok) throw new Error('Could not load Atom evaluation results');
    const { families } = await response.json();
    const selector = get('metric');
    const labels = {
      end: 'Terminal successes out of 256 requests per family',
      strict: 'Strict successes out of 256 requests per family',
      both: 'Both requests correct out of 128 layouts per family'
    };
    selector.onchange = () => {
      for (const row of document.querySelectorAll('[data-task]')) {
        const task = families[row.dataset.task];
        ['jepa', 'bc', 'ppo', 'relative', 'direct'].forEach((key, i) => {
          row.cells[i + 1].textContent = task[key][selector.value];
        });
      }
      get('denominator').textContent = labels[selector.value];
    };
    selector.onchange();
    selector.labels[0].hidden = false;
  }
  // The original terminal counts are also available without JavaScript.
  loadMetrics().catch(console.error);
})();
