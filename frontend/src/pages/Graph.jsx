import SelectGraph from "../components/SelectGraph";
import SelectMethod from "../components/SelectMethod";
import CyGraph from "../components/CyGraph";
import "../css/graphpage.css"
import { useState } from "react";


function renderGraph(selectedGraph) {
  if (!selectedGraph) return null;

  return (
    <CyGraph selectedGraph={selectedGraph}></CyGraph>
  );
}


function Graph() {
  const [selectedMethod, setSelectedMethod] = useState(null);
  const [leftGraph, setLeftGraph] = useState(null);
  const [rightGraph, setRightGraph] = useState(null);

  return (
    <div className="graph-page">
      <h1>Graph Datasets</h1>

      <div className="graph-selection">
        <div className="select-graph-container">
          <SelectGraph onGraphSelect={setLeftGraph} />
        </div>
        <SelectMethod onMethodSelect={setSelectedMethod} />
        <div className="select-graph-container">
          <SelectGraph onGraphSelect={setRightGraph} />
        </div>
      </div>

      {selectedMethod !== null && (
        <div>
          <CyGraph leftGraph={leftGraph} rightGraph={rightGraph}/>
        </div>
      )}
    </div>
  );
}
export default Graph;