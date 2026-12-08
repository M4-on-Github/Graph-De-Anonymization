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
  const [selectedMethod, setSelectedMethod] = useState('');
  const [leftGraph, setLeftGraph] = useState(null)
  const [rightGraph, setRightGraph] = useState(null)

  return (
    <div className="graph-page">
      <h1>Graph Datasets</h1>

      <div className="graph-selection">
        <SelectGraph onGraphSelect={setLeftGraph}/>
        <SelectMethod onMethodSelect={setSelectedMethod} />
        <SelectGraph onGraphSelect={setRightGraph}/>
      </div>

      {selectedMethod && (
        <div>
          <CyGraph leftGraph={leftGraph} rightGraph={rightGraph}></CyGraph>
        </div>
      )}
    </div>


  );
}
export default Graph;