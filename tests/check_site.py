"""Dependency-free portfolio regression checks. Run from any working directory."""
from pathlib import Path
from html.parser import HTMLParser
from urllib.parse import urlsplit, unquote
import json
ROOT = Path(__file__).resolve().parents[1]
PAGES = ['index.html', 'world-modeling/index.html', 'starscream-optimal/index.html', 'decentralized-teaming/index.html', 'starscream/index.html', 'starscream/earlier-study.html', 'microrts/index.html', 'microrts/tells.html', 'microrts/assets/microrts-report/data/index.html', 'token-level-rewards/index.html', 'flowdreamer-microrts/index.html']
PAGES.extend(['lestarscream/index.html', 'atom/index.html'])
class Page(HTMLParser):
    def __init__(self, text):
        super().__init__(convert_charrefs=True)
        self.ids=[]; self.links=[]; self.h1=0; self.errors=[]
        self.feed(text)
    def handle_starttag(self, tag, attrs):
        a=dict(attrs)
        if 'id' in a: self.ids.append(a['id'])
        if tag=='h1': self.h1+=1
        for key in ['href','src','poster']:
            if a.get(key): self.links.append(a[key])
        if tag=='img' and not a.get('alt'): self.errors.append('image missing alt')
        if tag=='video' and ('autoplay' in a or 'controls' not in a): self.errors.append('video must have user controls without autoplay')
pages={p:Page((ROOT/p).read_text(encoding='utf-8')) for p in PAGES}
errors=[]; checked=0
for path,page in pages.items():
    errors += [f'{path}: {x}' for x in page.errors]
    if len(page.ids)!=len(set(page.ids)): errors.append(f'{path}: duplicate IDs')
    if path!='flowdreamer-microrts/index.html' and page.h1!=1: errors.append(f'{path}: expected one h1')
    for link in page.links:
        u=urlsplit(link)
        if u.scheme or u.netloc: continue
        target=((ROOT/path).parent/unquote(u.path)).resolve() if u.path else ROOT/path
        if target.is_dir(): target=target/'index.html'
        if not target.exists(): errors.append(f'{path}: missing {link}')
        elif u.fragment and target.suffix=='.html':
            target_page=Page(target.read_text(encoding='utf-8'))
            if unquote(u.fragment) not in target_page.ids: errors.append(f'{path}: missing anchor {link}')
        checked+=1
    if path!='flowdreamer-microrts/index.html':
        text=(ROOT/path).read_text(encoding='utf-8')
        for phrase in ['Preprint forthcoming','Paper (coming soon)','href="../manippo','href="manippo']:
            if phrase in text: errors.append(f'{path}: retired claim/link {phrase}')
star=pages['starscream/earlier-study.html']
for hook in ['nominal-charts','recovery-charts','geometry-summary','data-status','replay-status']:
    if hook not in star.ids: errors.append(f'missing visual hook {hook}')
assert 'manippo' in (ROOT/'_config.yml').read_text()
assert not (ROOT/'.nojekyll').exists(), 'Jekyll exclusion requires Jekyll deployment'
data=json.loads((ROOT/'starscream/assets/data/development-comparison.json').read_text())
import csv, statistics
source=list(csv.DictReader((ROOT/'starscream/assets/data/policy-summary.csv').open()))
assert data['schema']==2
for phase,panel in data['panels'].items():
    for model,values in panel['models'].items():
        assert len(values['seeds'])==3
        for seed in values['seeds']:
            row=next(r for r in source if r['architecture']==model and r['phase']==phase and int(r['training_seed'])==seed['training_seed'])
            assert seed['denominator']==int(row['denominator'])
            for metric,key in [('clean_timely','clean_timely_success'),('clean','clean_success'),('eventual','success'),('rejoin','rejoin')]:
                assert seed['counts'][metric]==int(row[key])
        for metric,stat in values['statistics'].items():
            rates=[100*x['counts'][metric]/x['denominator'] for x in values['seeds']]
            assert abs(stat['mean']-statistics.mean(rates))<1e-9
            assert abs(stat['sample_sd']-statistics.stdev(rates))<1e-9
assert round(data['panels']['nominal']['models']['transformer']['statistics']['clean_timely']['mean'],2)==66.72
assert '<details' not in (ROOT/'starscream/index.html').read_text(encoding='utf-8')
geometry=json.loads((ROOT/'starscream/assets/data/course-geometry.json').read_text())
assert [geometry['sets'][x]['courses'] for x in ['pretrain65','eval100','eval60']]==[65,100,60]
assert geometry['sets']['eval100']['transitions']==929
if errors: raise SystemExit('\n'.join(errors))
# Publication playback pairs all four checkpoints on the same recorded trial.
pub = ROOT/'starscream/assets/publication'
import hashlib
assert hashlib.sha256((pub/'starscream.pdf').read_bytes()).hexdigest() == '765e7046bd71cae9a1987124a18404af5cf8bebfa950e4d04b0cd4a8f44b4c41'
assert (pub/'starscream_paper.pdf').read_bytes().startswith(b'%PDF-')
current = pages['starscream/index.html']
assert current.links.count('assets/publication/starscream_paper.pdf') == 2
assert 'assets/publication/starscream.pdf' not in current.links
assert {'course', 'play', 'timeline', 'left-flight', 'right-flight'} <= set(current.ids)
assert not any(urlsplit(link).path.endswith(('.json', '.csv', '.npz')) for link in current.links)
courses = {p.name for p in pub.iterdir() if p.is_dir()}
assert courses == {'id-019','id-036','near-016','near-018','outer-002','outer-014'}
for course in courses:
    flights = [json.loads(path.read_bytes()) for path in (pub/course).glob('*.json')]
    assert {f['policy'] for f in flights} == {'full-transformer','full-mlp','scratch-transformer','scratch-mlp'}
    assert len({(f['track_sha256'], f['episode']['action_noise_identity']) for f in flights}) == 1
    for f in flights:
        t, e = f['trajectory'], f['episode']
        assert len(t['pos']) == len(t['quat']) == len(t['passed'])
        assert abs((len(t['pos'])-1)*t['dt']-e['seconds']) < 1e-6
        assert t['passed'][-1] == e['gates']
# LeStarscream compares three ways to fly the same checkpoint. Pair by course and noise.
less = ROOT/'lestarscream'
with (less/'races.csv').open(newline='') as f:
    races = list(csv.DictReader(f))
assert len(races) == len({(r['profile'], r['course'], r['trial']) for r in races}) == 1440
assert [sum(int(r[k]) for r in races) for k in ['starscream','policy','imagined','physical']] == [644,820,818,914]
nominal_id = [r for r in races if r['profile']=='nominal' and r['course'].startswith('id-')]
assert [sum(int(r[k]) for r in nominal_id) for k in ['starscream','bc','policy']] == [256,221,317]
evidence = json.loads((less/'representations.json').read_bytes())
assert round(evidence['axis']['scaled']['auc'],3) == .963
assert round(evidence['geometry']['observed_z']['matched_3'][1],3) == .849
examples = list((less/'assets/publication').iterdir())
assert len(examples) == 6
for course in examples:
    runs = [json.loads(path.read_bytes()) for path in course.glob('*.json')]
    assert {r['policy'] for r in runs} == {'plain','physical','imagined'}
    assert len({(r['track_sha256'],r['episode']['action_noise_identity']) for r in runs}) == 1
    for run in runs:
        e, t = run['episode'], run['trajectory']
        assert run['course'] == course.name and run['checkpoint_sha256'] == evidence['LeStarscream']['checkpoint_sha256']
        row, = [r for r in races if r['profile']=='nominal' and r['course']==course.name and int(r['noise_id'])==e['action_noise_identity']]
        assert int(row['policy' if run['policy']=='plain' else run['policy']]) == e['clean']
        assert len(t['pos']) == len(t['quat']) == len(t['passed'])
        assert abs((len(t['pos'])-1)*t['dt']-e['seconds']) < 1e-6 and t['passed'][-1]==e['gates']
# Split-S uses a gate-to-gate lap clock distinct from time since reset.
optimal = ROOT/'starscream-optimal'
available = {path.stem for path in (optimal/'flights').glob('*.json')}
assert available == {'scratch','pretrained-d-recent','pretrained-green','pretrained-d-frozen','pretrained-e'}
for name in available:
    flight = json.loads((optimal/'flights'/f'{name}.json').read_bytes())
    e, t = flight['episode'], flight['trajectory']
    assert len(t['pos']) == len(t['quat']) == len(t['passed'])
    assert abs((len(t['pos'])-1)*t['dt'] - e['seconds']) < 1e-6
    assert abs(e['gate_times'][-1] - e['gate_times'][0] - e['lap_seconds']) < 1e-6
    assert t['passed'][-1] == len(e['gate_times']) == 8
    assert e['clean'] and e['lane'] == 0 and flight['policy'] == name
# Recompute the perturbed results from 130 Hz crossings, excluding failed laps only from times.
optimal_html = (optimal/'index.html').read_text(encoding='utf-8')
with (optimal/'split-s-v3.1.csv').open(newline='') as f:
    runs = list(csv.DictReader(f))
assert len(runs) == 400
laps = {}
for policy in ['pretrained', 'scratch', 'scratch_selected', 'timed']:
    cells = ''
    for start in ['local', 'published']:
        rows = [r for r in runs if r['start'] == start and r['policy'] == policy]
        assert sorted(int(r['trial']) for r in rows) == list(range(1,51))
        clean = laps[start, policy] = {}
        for r in rows:
            assert bool(r['finish']) == (r['clean_timely'] == '1')
            if r['finish']:
                assert r['finish'] == r['end_tick'] and int(r['finish']) <= 20*130
                clean[r['trial']] = (int(r['finish']) - int(r['gate1'])) / 130
        cells += f'<td>{len(clean)}/50</td><td>{statistics.mean(clean.values()):.3f}</td>'
    assert cells in optimal_html, policy
for start, count, gain in [('local',50,.516), ('published',42,.584)]:
    a, b = laps[start,'pretrained'], laps[start,'scratch']
    gains = [b[i]-a[i] for i in a.keys() & b.keys()]
    assert len(gains) == count and min(gains) > 0 and round(statistics.mean(gains),3) == gain
# MicroRTS report: headline table and homepage card match the bundled records.
report=(ROOT/'microrts/index.html').read_text(encoding='utf-8')
home=(ROOT/'index.html').read_text(encoding='utf-8')
assert all(path in pages['index.html'].links for path in ['atom/', 'lestarscream/'])
atom = ROOT/'atom'
results = json.loads((atom/'results.json').read_bytes())
families = results['families']
assert len(families) == 12
assert [sum(f[k]['end'] for f in families.values()) for k in ('jepa','bc','ppo')] == [2007,2516,2640]
assert [sum(f['ppo'][k] for f in families.values()) for k in ('strict','both')] == [2531,1115]
markers = [f for f in families.values() if 'swap_intent' in f]
assert len(markers) == 5 and [sum(f[k]['end'] for f in markers) for k in ('ppo','swap_intent')] == [1126,58]
assert [families['sort_two'][k]['end'] for k in ('ppo','cross','cross_direct','expert')] == [222,0,0,256]
atom_html = (atom/'index.html').read_text(encoding='utf-8')
for name, family in families.items():
    row = next(line for line in atom_html.splitlines() if f'data-task="{name}"' in line)
    assert ''.join(f'<td>{family[k]["end"]}</td>' for k in ('jepa','bc','ppo','relative','direct')) in row
for clip in ('sort_two','ring_choice','object_choice'):
    for ext in ('mp4','gif','poster.jpg'):
        assert (atom/'clips'/f'{clip}.{ext}').stat().st_size > 0
assert '<title>Learning under fog of war | Andrew Olvera</title>' in report and '<h1 class="title">Learning under fog of war</h1>' in report
assert 'World modeling in MicroRTS' in home and 'href="world-modeling/"' in home
assert all(section in pages['index.html'].ids for section in ['publications','ongoing','reports'])
for hook in ['method','results','tells','sources']: assert hook in pages['microrts/index.html'].ids, hook
assert 'Archived project page' in (ROOT/'microrts/tells.html').read_text(encoding='utf-8')
MR=ROOT/'microrts/assets/microrts-report/data'
games=list(csv.DictReader((MR/'match-outcomes.csv').open()))
prov=json.loads((MR/'provenance.json').read_text())
steps=sorted({int(g['transitions']) for g in games})
assert len(games)==640 and steps[-1]==prov['factorial']['budget']['real_transitions_per_arm_seed']
for arm in 'ABCD':
    wins=[sum(g['arm']==arm and int(g['transitions'])==s and g['outcome']=='win' for g in games) for s in (steps[0],steps[-1])]
    loss=prov['factorial']['means_critic_loss_last_quarter'][arm]
    row=f'<td class="n">{loss:.2f}</td><td class="n">{wins[0]}/32</td><td class="n">{wins[1]}/32</td>'
    assert row in report, (arm,row)
final=[g for g in games if int(g['transitions'])==steps[-1]]
assert len(final)==128 and sum(g['outcome']=='timeout' for g in final)==19 and sum(g['outcome']=='win' for g in final)==14
assert '/home/' not in (MR/'provenance.json').read_text() and 'C:/' not in (MR/'provenance.json').read_text()
# Ground reports appear at their first recorded receipt, including after a seek.
city = ROOT / 'decentralized-teaming' / 'city'
receipts = json.loads((city / 'reports.json').read_bytes())
for planner in ('nbvp', 'mmpf'):
    run = json.loads((city / f'{planner}.json').read_bytes())
    order, frames = run['cellOrder'], run['frames']
    events = receipts[planner]
    assert sorted(order) == list(range(10000))
    assert len(events) == len({event['cell'] for event in events}) == 16
    first_seen = {cell: i for i, cell in enumerate(order)}
    for count, event in enumerate(events, 1):
        arrival = next(frame for frame in frames if frame['reports'] >= count)
        assert arrival['t'] == event['t']
        assert first_seen[event['cell']] < arrival['seen']
    for frame in frames:
        assert 0 <= frame['received'] <= frame['seen'] <= len(order)
        assert frame['reports'] == sum(event['t'] <= frame['t'] for event in events)
    assert frames[-1]['received'] == 10000 and frames[-1]['landed'] == 10
assert {e['cell'] for e in receipts['nbvp']} == {e['cell'] for e in receipts['mmpf']}
print(f'PASS: {len(pages)} routes; {checked} local links/assets/anchors; chart hooks, image alt text, video controls, and editorial guardrails.')
