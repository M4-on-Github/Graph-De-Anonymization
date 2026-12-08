import { useCallback, useEffect, useMemo, useState } from 'react';
import MatchGraph from '../components/MatchGraph';
import {
  getGraphs, getMethods, postPair, postAnchors, postAlign, postPropagate,
  postFingerprint, postCandidates, postG2ta,
} from '../api/deanon';
import '../css/deanonymize.css';

const fmt = (x, d = 4) => (x === null || x === undefined ? '—' : Number(x).toFixed(d));

function Deanonymize() {
  const [graphs, setGraphs] = useState([]);
  const [methods, setMethods] = useState({});
  const [graph, setGraph] = useState('');
  const [beta, setBeta] = useState(0.1);
  const [pairSeed, setPairSeed] = useState(1);
  const [method, setMethod] = useState('centrality');
  const [gaeSeed, setGaeSeed] = useState(0);
  const [g2taGraphType, setG2taGraphType] = useState('undirected');
  const [g2taNoiseMode, setG2taNoiseMode] = useState('individual');
  const [g2taCalibration, setG2taCalibration] = useState(0.2);
  const [g2taMinGap, setG2taMinGap] = useState(0.0);

  const [pair, setPair] = useState(null);
  const [anchorInfo, setAnchorInfo] = useState(null);
  const [run, setRun] = useState(null);
  const [g2taResult, setG2taResult] = useState(null);
  const [sweep, setSweep] = useState(0);
  const [showTruth, setShowTruth] = useState(false);
  const [status, setStatus] = useState('');
  const [error, setError] = useState('');
  const [busy, setBusy] = useState(false);

  const [selected, setSelected] = useState(null);
  const [details, setDetails] = useState({ inputs: null, fingerprint: null, candidates: null });

  useEffect(() => {
    getGraphs().then((g) => {
      setGraphs(g);
      if (g.length) setGraph(g[0].name);
    }).catch((e) => setError(`Backend not reachable: ${e.message}`));
    getMethods().then(setMethods).catch(() => {});
  }, []);

  const inputs = useMemo(() => ({ graph, beta, pair_seed: pairSeed }), [graph, beta, pairSeed]);
  const isG2ta = method === 'g2ta';
  const g2taInputs = useMemo(() => ({
    graph,
    edge_noise: beta,
    seed: pairSeed,
    graph_type: g2taGraphType,
    noise_mode: g2taGraphType === 'directed' ? g2taNoiseMode : 'individual',
    calibration_fraction: g2taCalibration,
    min_gap: g2taMinGap,
  }), [graph, beta, pairSeed, g2taGraphType, g2taNoiseMode, g2taCalibration, g2taMinGap]);
  const slow = methods[method]?.slow;

  const start = async () => {
    setBusy(true);
    setError('');
    setRun(null);
    setG2taResult(null);
    setAnchorInfo(null);
    setSelected(null);
    setDetails({ inputs: null, fingerprint: null, candidates: null });
    const onStatus = (job) => setStatus(`${job.step}: ${job.status}…`);
    try {
      if (isG2ta) {
        setStatus('Running G2TA structural features and assignment...');
        const result = await postG2ta(g2taInputs, onStatus);
        setG2taResult(result);
        setPair(result.pair);
        setAnchorInfo({
          found: result.calibration.length,
          correct: result.calibration.length,
          precision: 1,
          rounds: [],
        });
        setRun({
          anchors: result.calibration,
          sweeps: [{ sweep: 1, stage: 0, added: result.links }],
          mapped: result.metrics.predicted + result.calibration.length,
          correct: result.metrics.correct + result.calibration.length,
          chi: null,
          gamma: null,
          seconds: result.seconds,
          params: result.params,
        });
        setSweep(1);
        setStatus('');
        return;
      }
      setStatus('Making the noisy pair…');
      const p = await postPair(inputs);
      if (slow) setPair(p);
      setStatus(slow ? 'Training GAE embeddings and aligning (background job)…' : 'Finding centrality anchors…');
      const a = method === 'centrality'
        ? await postAnchors(inputs, method)
        : await postAlign(inputs, method, gaeSeed, onStatus);
      setAnchorInfo(a);
      setStatus('Propagating…');
      const r = await postPropagate(inputs, method, gaeSeed, onStatus);
      setPair(p);
      setRun(r);
      setSweep(r.sweeps.length);
      setStatus('');
    } catch (e) {
      setError(e.message);
      setStatus('');
    } finally {
      setBusy(false);
    }
  };

  const matches = useMemo(() => {
    if (!run) return [];
    const out = run.anchors.map((m) => ({ pair: m, anchor: true }));
    run.sweeps.slice(0, sweep).forEach((s) => s.added.forEach((m) => out.push({ pair: m, anchor: false })));
    return out;
  }, [run, sweep]);

  const shown = useMemo(() => {
    const correct = matches.filter((m) => m.pair[2]).length;
    return { mapped: matches.length, correct };
  }, [matches]);

  const onSelectNode = useCallback((id) => setSelected(id), []);

  useEffect(() => {
    if (!selected || !pair) return;
    if (isG2ta) return;
    const same = details.inputs === pair.inputs;
    if (same && details.fingerprint && (method !== 'centrality' || details.candidates)) return;
    const jobs = [same && details.fingerprint ? Promise.resolve(details.fingerprint) : postFingerprint(pair.inputs)];
    jobs.push(method === 'centrality'
      ? (same && details.candidates ? Promise.resolve(details.candidates) : postCandidates(pair.inputs))
      : Promise.resolve(null));
    Promise.all(jobs)
      .then(([fingerprint, candidates]) => setDetails({ inputs: pair.inputs, fingerprint, candidates }))
      .catch((e) => setError(e.message));
  }, [selected, pair, method, details, isG2ta]);

  const nodeInfo = useMemo(() => {
    if (!selected || !pair) return null;
    const truthPartner = pair.truth.find(([a, u]) => a === selected || u === selected);
    const truePartner = truthPartner ? truthPartner.find((x) => x !== selected) : null;
    const mapped = matches.find((m) => m.pair[0] === selected || m.pair[1] === selected);
    const side = selected.startsWith('a:') ? 'a' : 'u';
    const features = details.fingerprint?.[side]?.[selected];
    const candidates = side === 'a'
      ? (isG2ta
        ? g2taResult?.candidates
          ?.filter((candidate) => candidate.a === selected)
          .map((candidate) => [candidate.u, candidate.correct, candidate.score])
        : details.candidates?.candidates?.[selected])
      : null;
    return { truePartner, mapped, features, candidates };
  }, [selected, pair, matches, details, g2taResult, isG2ta]);

  return (
    <div className="deanon-page">
      <h1>Seed-free de-anonymization</h1>
      <p className="hint">
        Pick a graph and a noise level. The backend deletes each edge with chance β in two copies,
        renames the nodes, and the method has to find which node is which.
      </p>

      <div className="controls">
        <label>Graph
          <select value={graph} onChange={(e) => setGraph(e.target.value)} disabled={busy}>
            {graphs.map((g) => (
              <option key={g.name} value={g.name}>{g.name} ({g.nodes} nodes, {g.edges} edges)</option>
            ))}
          </select>
        </label>
        <label>Noise β = {beta.toFixed(2)}
          <input type="range" min="0" max="0.8" step="0.05" value={beta}
                 onChange={(e) => setBeta(Number(e.target.value))} disabled={busy} />
        </label>
        <label>Pair seed
          <input type="number" min="0" value={pairSeed}
                 onChange={(e) => setPairSeed(Math.max(0, Math.floor(Number(e.target.value) || 0)))} disabled={busy} />
        </label>
        {isG2ta && (
          <>
            <label>Graph type
              <select value={g2taGraphType} onChange={(e) => setG2taGraphType(e.target.value)} disabled={busy}>
                <option value="undirected">undirected</option>
                <option value="directed">directed</option>
              </select>
            </label>
            {g2taGraphType === 'directed' && (
              <label>Noise mode
                <select value={g2taNoiseMode} onChange={(e) => setG2taNoiseMode(e.target.value)} disabled={busy}>
                  <option value="individual">individual</option>
                  <option value="reciprocal">reciprocal</option>
                  <option value="density">density</option>
                </select>
              </label>
            )}
            <label>Calibration {Math.round(g2taCalibration * 100)}%
              <input type="range" min="0.1" max="0.8" step="0.05" value={g2taCalibration}
                     onChange={(e) => setG2taCalibration(Number(e.target.value))} disabled={busy} />
            </label>
            <label>Min score gap {g2taMinGap.toFixed(2)}
              <input type="range" min="0" max="1" step="0.05" value={g2taMinGap}
                     onChange={(e) => setG2taMinGap(Number(e.target.value))} disabled={busy} />
            </label>
          </>
        )}
        <label>Method
          <select value={method} onChange={(e) => setMethod(e.target.value)} disabled={busy}>
            {Object.entries(methods).map(([id, m]) => (
              <option key={id} value={id}>{m.label}{m.slow ? ' (slow)' : ''}</option>
            ))}
          </select>
        </label>
        {slow && (
          <label>GAE seed
            <input type="number" min="0" value={gaeSeed}
                   onChange={(e) => setGaeSeed(Math.max(0, Math.floor(Number(e.target.value) || 0)))} disabled={busy} />
          </label>
        )}
        <button className="run" onClick={start} disabled={busy || !graph}>{busy ? 'Running…' : 'Run'}</button>
      </div>
      {methods[method] && <p className="hint">{methods[method].description}</p>}
      <p className={`status-line ${error ? 'error' : 'status'}`}>{error || status}</p>

      {pair && (
        <div className="workspace">
          <div className="canvas">
            <div className="legend">
              <span><i className="dot a" /> copy Ga</span>
              <span><i className="dot u" /> copy Gu</span>
              <span><i className="line shared" /> edge in both copies</span>
              <span><i className="line only" /> edge in one copy only</span>
              <span><i className="line correct" /> correct match</span>
              <span><i className="line wrong" /> wrong match</span>
              <span><i className="line anchor" /> anchor</span>
              <label className="toggle">
                <input type="checkbox" checked={showTruth} onChange={(e) => setShowTruth(e.target.checked)} /> show true pairs
              </label>
            </div>
            <MatchGraph pair={pair} matches={matches} showTruth={showTruth} selected={selected}
                        onSelectNode={onSelectNode} />
            {run && (
              <div className="sweeps">
                <label>
                  Propagation: {sweep === 0 ? 'anchors only' : `after sweep ${sweep} of ${run.sweeps.length}`}
                  <input type="range" min="0" max={run.sweeps.length} step="1" value={sweep}
                         onChange={(e) => setSweep(Number(e.target.value))} />
                </label>
                <span>{shown.correct} correct of {shown.mapped} mapped</span>
              </div>
            )}
          </div>

          <aside className="panel">
            {nodeInfo ? (
              <div className="node-card">
                <h3>Node {selected}</h3>
                <table><tbody>
                  <tr><td>true partner</td><td className="ok">{nodeInfo.truePartner || 'none (not matchable)'}</td></tr>
                  <tr><td>mapped to</td><td className={nodeInfo.mapped ? (nodeInfo.mapped.pair[2] ? 'ok' : 'bad') : ''}>{nodeInfo.mapped
                    ? `${nodeInfo.mapped.pair.find((x) => x !== selected && typeof x === 'string')} ${nodeInfo.mapped.pair[2] ? '✓' : '✗'}`
                    : 'not mapped'}</td></tr>
                </tbody></table>
                {nodeInfo.features && details.fingerprint && (
                  <table className="small"><tbody>
                    {details.fingerprint.features.map((f, i) => (
                      <tr key={f}><td>{f}</td><td>{fmt(nodeInfo.features[i], 3)}</td></tr>
                    ))}
                  </tbody></table>
                )}
                {nodeInfo.candidates && (
                  <p className="hint">top-10 candidates: {nodeInfo.candidates.map(([u, ok, score]) => `${u}${ok ? '✓' : ''}${score === undefined ? '' : ` (${fmt(score, 2)})`}`).join(', ')}</p>
                )}
              </div>
            ) : (
              <p className="hint">Click a node to see its true partner, its match and its fingerprint.</p>
            )}
            <h3>Pair</h3>
            <table><tbody>
              <tr><td>Ga</td><td>{pair.stats.nodes_a} nodes, {pair.stats.edges_a} edges</td></tr>
              <tr><td>Gu</td><td>{pair.stats.nodes_u} nodes, {pair.stats.edges_u} edges</td></tr>
              <tr><td>shared edges</td><td>{pair.stats.shared_edges} (overlap {fmt(pair.stats.overlap_ratio, 3)})</td></tr>
              <tr><td>matchable nodes</td><td>{pair.stats.matchable_nodes}</td></tr>
            </tbody></table>

            {anchorInfo && (
              <>
                <h3>Anchors</h3>
                <table><tbody>
                  <tr><td>found</td><td>{anchorInfo.found}</td></tr>
                  <tr><td>correct</td><td>{anchorInfo.correct} (precision {fmt(anchorInfo.precision, 3)})</td></tr>
                  {anchorInfo.rounds?.length > 0 && (
                    <tr><td>refine rounds</td><td>{anchorInfo.rounds.map((r) => `${r.correct}/${r.found}`).join(' → ')}</td></tr>
                  )}
                </tbody></table>
              </>
            )}

            {run && (
              <>
                <h3>Result</h3>
                <table><tbody>
                  <tr><td>mapped</td><td>{run.mapped}</td></tr>
                  <tr><td>correct</td><td>{run.correct}</td></tr>
                  <tr><td>χ (chi)</td><td>{fmt(run.chi)} {run.chi >= 0.1 ? '— ignites' : ''}</td></tr>
                  <tr><td>γ (gamma)</td><td>{fmt(run.gamma)}</td></tr>
                  <tr><td>time</td><td>{fmt(run.seconds, 1)} s</td></tr>
                </tbody></table>
                {g2taResult && (
                  <>
                    <h3>G2TA metrics</h3>
                    <table><tbody>
                      <tr><td>predicted links</td><td>{g2taResult.metrics.predicted}</td></tr>
                      <tr><td>precision</td><td>{fmt(g2taResult.metrics.precision, 3)}</td></tr>
                      <tr><td>recall</td><td>{fmt(g2taResult.metrics.recall, 3)}</td></tr>
                      <tr><td>F1</td><td>{fmt(g2taResult.metrics.f1, 3)}</td></tr>
                      <tr><td>coverage</td><td>{fmt(g2taResult.metrics.coverage, 3)}</td></tr>
                    </tbody></table>
                    <h3>G2TA stages</h3>
                    <table className="small"><tbody>
                      {g2taResult.stages.map((stage) => (
                        <tr key={stage.stage}><td>{stage.stage}</td><td>{fmt(stage.seconds, 3)} s</td></tr>
                      ))}
                    </tbody></table>
                  </>
                )}
                <h3>Sweeps</h3>
                <table className="small"><thead><tr><th>sweep</th><th>stage</th><th>added</th><th>correct</th></tr></thead>
                  <tbody>
                    {run.sweeps.map((s) => (
                      <tr key={s.sweep} className={s.sweep <= sweep ? '' : 'muted'}>
                        <td>{s.sweep}</td><td>{s.stage}</td><td>{s.added.length}</td>
                        <td>{s.added.filter((m) => m[2]).length}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
                <p className="hint">params: {Object.entries(run.params).map(([k, v]) => `${k}=${v}`).join(', ')}</p>
              </>
            )}

          </aside>
        </div>
      )}
    </div>
  );
}

export default Deanonymize;
