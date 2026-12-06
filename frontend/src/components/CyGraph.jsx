import { useEffect, useRef } from 'react';
import cytoscape from '../../cytoscape';

function CyGraph({ leftGraph, rightGraph }) {
  const cyRef = useRef(null);
  const leftGroupID = leftGraph.dataset.nodes[0].data.groupID;
  const rightGroupID = rightGraph.dataset.nodes[0].data.groupID;

  useEffect(() => {
    if (!leftGraph?.dataset || !rightGraph?.dataset) return;

    // Combine both datasets
    const sharedElements = [
      ...leftGraph.dataset.nodes, 
      ...leftGraph.dataset.edges,
      ...rightGraph.dataset.nodes,
      ...rightGraph.dataset.edges
    ];

    console.log(leftGroupID);
    console.log(rightGroupID);

    const cy = cytoscape({
      container: cyRef.current,

      elements: sharedElements,

      style: [
        {
          selector: `node[groupID = "${leftGroupID}"]`,
          style: {
            'background-color': '#4a2ff9',
            'label': 'data(label)',
            'color': '#fff'
          }
        },
        {
          selector: `node[groupID = "${rightGroupID}"]`,
          style: {
            'background-color': '#e6ab6d',
            'label': 'data(label)',
            'color': '#fff'
          }
        },
        {
          selector: 'edge',
          style: {
            'width': 2,
            'line-color': '#999',
            'curve-style': 'bezier'
          }
        }
      ],
      layout: {
        name: 'cose',
        animate: true,
        animationDuration: 100,
        fit: true,
        padding: 50,
        nodeRepulsion: 8000,
        idealEdgeLength: 80,
        edgeElasticity: 100,
        gravity: 0.1,
        numIter: 1000
      }
    });

    // Separate the two graphs after initial layout
    const leftNodes = cy.nodes(
      `[groupID = "${leftGroupID}"]`
    );

    const rightNodes = cy.nodes(
      `[groupID = "${rightGroupID}"]`
    );

    // Calculate the center of each graph
    const leftCenter = leftNodes.boundingBox({
      includeLabels: false
    });

    const rightCenter = rightNodes.boundingBox({
      includeLabels: false
    });

    // Move each graph into its own region
    const leftMid = {
      x: (leftCenter.x1 + leftCenter.x2) / 2,
      y: (leftCenter.y1 + leftCenter.y2) / 2
    };

    const rightMid = {
      x: (rightCenter.x1 + rightCenter.x2) / 2,
      y: (rightCenter.y1 + rightCenter.y2) / 2
    };

    const separation = 300;

    leftNodes.positions(node => ({
      x: node.position('x') - leftMid.x - separation / 2,
      y: node.position('y') - leftMid.y
    }));

    rightNodes.positions(node => ({
      x: node.position('x') - rightMid.x + separation / 2,
      y: node.position('y') - rightMid.y
    }));

    cy.fit(undefined, 50);

    return () => cy.destroy();

  }, [leftGraph, rightGraph]);

  return (
    <div
      ref={cyRef}
      style={{
        width: '100%',
        height: '600px',
        border: '1px solid #ddd'
      }}
    />
  );
}

export default CyGraph;