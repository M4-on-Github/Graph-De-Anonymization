import { useEffect, useRef } from 'react';
import cytoscape from '/cytoscape';

const GAP = 160;
const BOX = 560;

const STYLE = [
  { selector: 'node', style: { width: 9, height: 9, 'border-width': 0 } },
  { selector: 'node[side = "a"]', style: { 'background-color': '#3b5bfd' } },
  { selector: 'node[side = "u"]', style: { 'background-color': '#e6ab6d' } },
  { selector: 'node[!matchable]', style: { opacity: 0.35 } },
  {
    selector: 'node.focus',
    style: { width: 18, height: 18, 'border-width': 3, 'border-color': '#7c3aed', opacity: 1, 'z-index': 10 },
  },
  {
    selector: 'node.true-partner',
    style: { width: 16, height: 16, 'border-width': 3, 'border-color': '#2e9e6a', opacity: 1, 'z-index': 10 },
  },
  {
    selector: 'node.wrong-partner',
    style: { width: 16, height: 16, 'border-width': 3, 'border-color': '#d0574f', opacity: 1, 'z-index': 10 },
  },
  {
    selector: 'edge.graph',
    style: { width: 1, 'line-color': '#9a9a9a', 'curve-style': 'haystack', opacity: 0.45 },
  },
  {
    selector: 'edge.graph[!shared]',
    style: { 'line-color': '#e07b39', 'line-style': 'dashed', opacity: 0.9 },
  },
  { selector: 'edge.match', style: { width: 1.4, 'curve-style': 'straight', opacity: 0.85, 'z-index': 5 } },
  { selector: 'edge.match.correct', style: { 'line-color': '#2e9e6a' } },
  { selector: 'edge.match.wrong', style: { 'line-color': '#d0574f' } },
  { selector: 'edge.match.anchor', style: { width: 3.5 } },
  { selector: 'edge.truth', style: { width: 1, 'line-color': '#8a8a8a', 'line-style': 'dotted', opacity: 0.6 } },
];

function toElements(pair) {
  const matchable = new Set(pair.truth.flat());
  const node = (n, side) => ({
    group: 'nodes',
    data: { ...n.data, side, matchable: matchable.has(n.data.id) },
  });
  const edge = (e) => ({ group: 'edges', data: e.data, classes: 'graph' });
  return [
    ...pair.Ga.nodes.map((n) => node(n, 'a')),
    ...pair.Gu.nodes.map((n) => node(n, 'u')),
    ...pair.Ga.edges.map(edge),
    ...pair.Gu.edges.map(edge),
  ];
}

function mirrorCopies(cy, pair) {
  const partner = new Map(pair.truth.map(([a, u]) => [u, a]));
  const bb = cy.nodes('[side = "a"]').boundingBox();
  const dx = bb.x2 + GAP - bb.x1;
  const loose = [];
  cy.batch(() => {
    cy.nodes('[side = "u"]').forEach((n) => {
      const a = partner.get(n.id());
      if (!a) {
        loose.push(n);
        return;
      }
      const p = cy.getElementById(a).position();
      n.position({ x: p.x + dx, y: p.y });
    });
    loose.forEach((n, i) => {
      const placed = n.neighborhood('node[?matchable]');
      if (placed.length) {
        const c = placed.reduce((s, m) => ({ x: s.x + m.position('x'), y: s.y + m.position('y') }), { x: 0, y: 0 });
        n.position({ x: c.x / placed.length + 12, y: c.y / placed.length + 12 });
      } else {
        n.position({ x: bb.x2 + dx + 30, y: bb.y1 + i * 14 });
      }
    });
  });
}

function MatchGraph({ pair, matches, showTruth, selected, onSelectNode }) {
  const container = useRef(null);
  const cyRef = useRef(null);

  // Each instance gets its own host div: a stopped cose still runs one last frame that moves
  // nodes, so the old instance is destroyed only after that frame, off-screen.
  useEffect(() => {
    if (!pair) return undefined;
    const host = document.createElement('div');
    host.className = 'match-graph-host';
    container.current.appendChild(host);
    const cy = cytoscape({
      container: host,
      elements: toElements(pair),
      style: STYLE,
      layout: { name: 'preset' },
      autounselectify: true,
    });
    const layout = cy.elements('node[side = "a"], edge[source ^= "a:"]').layout({
      name: 'cose',
      animate: true,
      animationThreshold: 0,
      refresh: 4,
      fit: false,
      randomize: true,
      boundingBox: { x1: 0, y1: 0, w: BOX, h: BOX },
      nodeRepulsion: 6000,
      idealEdgeLength: 40,
      coolingFactor: 0.95,
    });
    let frame = 0;
    const follow = () => {
      mirrorCopies(cy, pair);
      cy.fit(undefined, 30);
      frame = requestAnimationFrame(follow);
    };
    layout.one('layoutstop', () => {
      cancelAnimationFrame(frame);
      mirrorCopies(cy, pair);
      cy.fit(undefined, 30);
    });
    follow();
    layout.run();
    cy.on('tap', 'node', (evt) => onSelectNode?.(evt.target.id()));
    cy.on('tap', (evt) => {
      if (evt.target === cy) onSelectNode?.(null);
    });
    // Cytoscape caches the canvas's page offset and misses moves caused by content above it,
    // which makes clicks hit the wrong node. Re-measure whenever the pointer enters.
    host.addEventListener('mouseenter', () => cy.resize());
    cyRef.current = cy;
    return () => {
      cancelAnimationFrame(frame);
      layout.stop();
      cyRef.current = null;
      host.remove();
      requestAnimationFrame(() => cy.destroy());
    };
  }, [pair, onSelectNode]);

  useEffect(() => {
    const cy = cyRef.current;
    if (!cy) return;
    cy.batch(() => {
      cy.remove('edge.match, edge.truth');
      if (showTruth) {
        cy.add(pair.truth.map(([a, u]) => ({
          group: 'edges', data: { id: `t:${a}|${u}`, source: a, target: u }, classes: 'truth',
        })));
      }
      cy.add(matches.map(({ pair: [a, u, correct], anchor }) => ({
        group: 'edges',
        data: { id: `m:${a}|${u}`, source: a, target: u },
        classes: `match ${correct ? 'correct' : 'wrong'}${anchor ? ' anchor' : ''}`,
      })));
    });
  }, [pair, matches, showTruth]);

  useEffect(() => {
    const cy = cyRef.current;
    if (!cy) return;
    cy.batch(() => {
      cy.nodes('.focus, .true-partner, .wrong-partner').removeClass('focus true-partner wrong-partner');
      if (!selected) return;
      cy.getElementById(selected).addClass('focus');
      const truth = pair.truth.find(([a, u]) => a === selected || u === selected);
      if (truth) cy.getElementById(truth.find((x) => x !== selected)).addClass('true-partner');
      const m = matches.find(({ pair: [a, u] }) => a === selected || u === selected);
      if (m && !m.pair[2]) cy.getElementById(m.pair[0] === selected ? m.pair[1] : m.pair[0]).addClass('wrong-partner');
    });
  }, [pair, matches, selected]);

  return <div ref={container} className="match-graph" />;
}

export default MatchGraph;
